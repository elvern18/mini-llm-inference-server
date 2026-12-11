"""Draws the README figures in docs/img, in a hand-drawn style (sketch.py).

Every number in them comes from running this repo's code: demo.py, recorded one
decode step (tick) at a time; the server loop on eight requests; and the benchmark.
Needs matplotlib and brotli: pip install matplotlib brotli

    python docs/figures/make_figures.py                     # all eleven figures
    python docs/figures/make_figures.py one-step paged-kv   # just these two
"""

import contextlib
import functools
import io
import re
import sys
from pathlib import Path

import numpy as np
from sketch import (FAINT, INK, MUTED, Canvas, arrow, badge, cell, check, dark, ellipse, hachure,
                    light, line, mid, rect, text, width_of)

ROOT = Path(__file__).resolve().parents[2]
IMG = ROOT / "docs" / "img"
sys.path.insert(0, str(ROOT))

import mini_infer as mi  # noqa: E402
import mini_infer.bench as bench_module  # noqa: E402
import mini_infer.server as server_module  # noqa: E402
import mini_infer.transformer as transformer_module  # noqa: E402

W = 838  # GitHub's README column, in pixels
CORPUS = ["hello world this is a tiny llm", "the quick brown fox jumps over the lazy dog",
          "paged attention enables continuous batching"]
SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]
PROMPTS = ["hello world", "the quick brown", "paged attention", "tiny llm"]  # as in demo.py
REQS = ["req-0", "req-1", "req-2", "req-3"]
HUE = dict(zip(REQS, ["blue", "green", "orange", "violet"]))
BLOCK = 8  # token slots per KV block in the demo


# ------------------------------------------------------------------- data ---

def _snapshot(allocator, running):
    return {"tables": {k: list(v) for k, v in allocator["seq_tables"].items()},
            "rows": dict(allocator.get("seq_lengths", {})), "free": len(allocator["free_list"]),
            "running": [s["request_id"] for s in running]}


class DemoRecorder:
    """Wraps three functions while demo.py runs, without changing what they return."""

    def __init__(self):
        self.ticks, self.weights, self.on = [], [], False
        self.real = (server_module.continuous_batch_step, transformer_module.causal_attention)

    def step(self, params, running, allocator, cfg):
        if not self.on:  # the demo's benchmark steps a server too; leave it out
            return self.real[0](params, running, allocator, cfg)
        self.ticks[-1]["after_admit"] = _snapshot(allocator, running)
        out = self.real[0](params, running, allocator, cfg)
        self.ticks[-1]["after_decode"] = _snapshot(allocator, running)
        return out

    def attention(self, q, k, v, is_causal=True):
        if q.shape[0] == 1 and k.shape[0] == 13 and not self.weights:  # the single request writes row 13
            self.weights.extend(mi.stable_softmax(q @ k.T / q.shape[1] ** 0.5)[0].tolist())
        return self.real[1](q, k, v, is_causal)

    def drive(self, state, params, allocator, cfg, vocab, max_steps):
        """The demo's server run, one tick per call, the way the benchmark drives it."""
        chunks, self.on = [], True
        for _ in range(max_steps):
            self.ticks.append({"tick": len(self.ticks) + 1})
            self.ticks[-1]["chunks"] = server_module.drive_until_complete(state, params, allocator, cfg, vocab, 1)
            self.ticks[-1]["after_retire"] = _snapshot(allocator, state["running"])
            chunks += self.ticks[-1]["chunks"]
            if not state["running"] and not state["waiting_heap"]:
                break
        self.on = False
        return chunks


@functools.cache
def demo_trace():
    """Runs demo.py while recording, and checks that it printed what it always prints."""
    import demo

    rec, real_drive = DemoRecorder(), demo.drive_until_complete
    demo.drive_until_complete = rec.drive
    server_module.continuous_batch_step, transformer_module.causal_attention = rec.step, rec.attention
    try:
        with contextlib.redirect_stdout(io.StringIO()) as out:
            demo.main()
    finally:
        demo.drive_until_complete = real_drive
        server_module.continuous_batch_step, transformer_module.causal_attention = rec.real
    expected = (ROOT / "tests" / "data" / "demo_output.txt").read_text()
    assert re.sub(r"wall=\d+(\.\d+)?s", "wall=<t>s", out.getvalue()) == expected, "recording changed the demo"
    single = re.search(r"\[single\].* text='(\w+)'", out.getvalue())[1]
    return rec.ticks, rec.weights, single


def prompt_ids():
    vocab = mi.build_vocab(CORPUS, SPECIALS)
    return {f"req-{i}": mi.encode_prompt(p, vocab) for i, p in enumerate(PROMPTS)}


def heap_entries():
    """The waiting queue right after the demo's four submits: (priority, counter, request id)."""
    vocab = mi.build_vocab(CORPUS, SPECIALS)
    state = {"waiting_heap": [], "next_request_id": 0}
    for i, prompt in enumerate(PROMPTS):
        mi.submit_request(state, prompt, 5, i, vocab)
    return sorted((prio, count, req["request_id"]) for prio, count, req in state["waiting_heap"])


def sampling_stages():
    """The demo's sampling example: five made-up logits through each stage."""
    raw = np.array([[2.0, 1.0, 0.1, -1.0, 3.0]])
    tempered = mi.apply_temperature(raw, 0.8)
    top_k = mi.top_k_filter(tempered, 3)
    top_p = mi.top_p_filter(top_k, 0.9)
    return [raw[0], tempered[0], top_k[0], top_p[0], mi.stable_softmax(top_p)[0]]


def toy_model(seed=0, d_model=16):
    vocab = mi.build_vocab(CORPUS, SPECIALS)
    rng = np.random.default_rng(seed)
    size, scale = len(vocab["id_to_token"]), 1.0 / np.sqrt(d_model)
    shapes = {"embedding": (size, d_model), "Wq": (d_model, d_model), "Wk": (d_model, d_model),
              "Wv": (d_model, d_model), "Wo": (d_model, d_model), "W_out": (d_model, size)}
    params = {k: rng.standard_normal(s) * scale for k, s in shapes.items()}
    params.update(d_model=d_model, max_seq_len=64)
    return vocab, params


def continuous_schedule(lengths, max_running=4):
    """Which decode steps each request emits a token in, from the real server loop."""
    vocab, params = toy_model()
    allocator = mi.init_block_allocator(64, 8, 16)
    state = {"waiting_heap": [], "running": [], "next_request_id": 0, "completed": {},
             "streams": {}, "eos_token_id": -1, "max_running": max_running}
    ids = [mi.submit_request(state, "hello", n, 0, vocab) for n in lengths]
    steps, tick = {rid: [] for rid in ids}, 0
    while state["running"] or state["waiting_heap"]:
        tick += 1
        for chunk in mi.drive_until_complete(state, params, allocator, {"greedy": True}, vocab, max_steps=1):
            steps[chunk["request_id"]].append(tick)
    return [steps[rid] for rid in ids]


def benchmark_trace():
    vocab, params = toy_model()
    real, calls = bench_module.drive_until_complete, []

    def record(*args, **kwargs):
        calls.append(real(*args, **kwargs))
        return calls[-1]

    bench_module.drive_until_complete = record
    try:
        report = mi.run_throughput_latency_benchmark(
            params, mi.init_block_allocator(32, 8, 16), vocab,
            ["hello world", "tiny llm", "the quick brown"], {"greedy": True}, max_new_tokens=5, max_steps=64)
    finally:
        bench_module.drive_until_complete = real
    steps = {}
    for tick, chunks in enumerate(calls, start=1):
        for chunk in chunks:
            steps.setdefault(chunk["request_id"], []).append(tick)
    return report, steps


# ---------------------------------------------------------------- drawing ---

def label(cv, x, y, s, size=14.5, color=INK, **kw):
    return text(cv, x, y, s, size=size, color=color, **kw)


def small(cv, x, y, s, size=13, color=MUTED, **kw):
    return text(cv, x, y, s, size=size, color=color, **kw)


def step_title(cv, x, y, number, name, lines, hue="grey"):
    """A numbered step: badge, name and a few short lines under it."""
    badge(cv, x + 12, y, number, hue=hue)
    label(cv, x + 30, y + 5, name, size=16.5)
    for i, s in enumerate(lines):
        small(cv, x, y + 26 + i * 16, s, size=12.5)


def block_strip(cv, x, y, rows, hue, new=None, slot=5.5, h=13):
    """One KV block drawn as its 8 slots: the first `rows` hold K/V rows, slot `new` is written now."""
    rect(cv, x, y, BLOCK * slot, h, fill="#ffffff", width=1.1, radius=2, roughness=0.4)
    if rows:
        rect(cv, x, y, rows * slot, h, fill=mid(hue), color=None, radius=1)
    if new is not None:
        rect(cv, x + new * slot, y, slot, h, fill=dark("red"), color=None, radius=1)
    for i in range(1, BLOCK):
        line(cv, x + i * slot, y + 1, x + i * slot, y + h - 1, FAINT, 0.6, roughness=0.15)


def blocks_row(cv, x, y, table, rows, hue, new_pos=None, slot=5.5):
    """A request's blocks side by side, numbered underneath, filled up to `rows` rows."""
    width = BLOCK * slot
    for i, block in enumerate(table):
        filled = max(0, min(BLOCK, rows - i * BLOCK))
        new = new_pos % BLOCK if new_pos is not None and new_pos // BLOCK == i else None
        bx = x + i * (width + 7)
        block_strip(cv, bx, y, filled, hue, new=new, slot=slot)
        small(cv, bx + width / 2, y + 28, str(block), size=12, anchor="middle")


def num_change(cv, x, y, before, after, prefix="free blocks:", color=INK):
    """'free blocks: 32 -> 24' with a drawn arrow, since the font has no arrow glyph."""
    w = small(cv, x, y, f"{prefix} {before}", size=12.5, color=color)
    arrow(cv, (x + w + 5, y - 4), (x + w + 22, y - 4), color=color, width=1.1, head=6)
    small(cv, x + w + 27, y, str(after), size=12.5, color=color)


def chunk_card(cv, x, y, chunk):
    rect(cv, x, y, 130, 44, fill=light("green"), width=1.1, radius=6, roughness=0.6)
    small(cv, x + 10, y + 19, f"{chunk['request_id']} · {chunk['token_id']} · '{chunk['text']}'", size=13, color=INK)
    small(cv, x + 10, y + 36, f"finished: {chunk['finished']}", size=12)


def progress(cv, x, y, done, total, hue):
    for i in range(total):
        rect(cv, x + i * 18, y, 14, 14, fill=mid(hue) if i < done else "#ffffff", width=1.0, radius=3,
             roughness=0.4)


# ------------------------------------------------------------ 1. overview ---

STATIONS = [  # x, width, title, note, file
    (168, 122, "admit", "if blocks are free", "server.py"),
    (310, 116, "decode", "attend over K/V", "scheduler.py"),
    (446, 110, "sample", "top-k, top-p", "sampling.py"),
    (576, 110, "stream", "one chunk", "server.py"),
    (706, 110, "retire", "if done", "server.py"),
]
ST_Y, ST_H = 122, 58


def station(cv, x, y, w, h, title, note, fill):
    rect(cv, x, y, w, h, fill=fill, width=1.3, radius=8)
    label(cv, x + w / 2, y + 23, title, size=16, anchor="middle")
    small(cv, x + w / 2, y + 44, note, size=12, anchor="middle")


def overview_stations(cv):
    station(cv, 14, 14, 124, ST_H, "client", "sends a prompt", "#ffffff")
    station(cv, 14, ST_Y, 124, ST_H, "waiting queue", "by priority", light("grey"))
    arrow(cv, (76, 74), (76, ST_Y - 2))
    small(cv, 84, 102, "submit", size=12)
    arrow(cv, (138, ST_Y + 29), (166, ST_Y + 29))
    rect(cv, 154, 92, 676, 120, fill=None, color=MUTED, width=1.1, radius=12, dash="6 5", roughness=0.6)
    small(cv, 168, 110, "repeated every decode step (one tick)", size=12.5)
    for i, (x, w, title, note, file) in enumerate(STATIONS):
        station(cv, x, ST_Y, w, ST_H, title, note, light("blue"))
        badge(cv, x + 2, ST_Y + 2, i + 1, hue="blue", size=22)
        small(cv, x + w / 2, ST_Y + 76, file, size=12, anchor="middle")
        if i:
            px, pw = STATIONS[i - 1][:2]
            arrow(cv, (px + pw + 1, ST_Y + 29), (x - 2, ST_Y + 29))


def overview_return(cv, y, x_from, words):
    line(cv, x_from, ST_Y, x_from, y, dark("green"), 1.3)
    arrow(cv, (x_from, y), (140, y), color=dark("green"), width=1.3, head=9)
    small(cv, 360, y - 6, words, size=12.5, color=dark("green"), anchor="middle")


def overview_pool(cv, owners):
    rect(cv, 168, 244, 654, 86, fill=light("yellow"), width=1.3, radius=10)
    label(cv, 184, 268, "paged KV cache", size=15.5)
    small(cv, 184, 288, "32 blocks of 8 token slots,", size=12.5)
    small(cv, 184, 304, "shared by every request", size=12.5)
    small(cv, 184, 321, "paged_kv.py", size=12)
    for b in range(32):
        bx, by = 474 + (b % 16) * 21.5, 256 + (b // 16) * 25
        owner = owners.get(b)
        rect(cv, bx, by, 17, 19, fill=mid(HUE[owner]) if owner else "#ffffff", width=1.0, radius=3,
             roughness=0.4)
    for i, rid in enumerate(REQS):
        x = 474 + i * 70
        rect(cv, x, 309, 12, 12, fill=mid(HUE[rid]), width=0.9, radius=2, roughness=0.3)
        small(cv, x + 17, 320, rid, size=12)
    small(cv, 754, 320, "white: free", size=12)


def overview_pool_links(cv):
    for (x, w, *_), words, both in zip([STATIONS[0], STATIONS[1], STATIONS[4]],
                                      ["allocate", "write, gather", "free"], [False, True, False]):
        cx = x + w / 2
        arrow(cv, (cx, ST_Y + 84), (cx, 242), width=1.2, head=8)
        if both:
            arrow(cv, (cx + 9, 242), (cx + 9, ST_Y + 84), width=1.2, head=8)
        small(cv, cx + (16 if both else 7), 228, words, size=12)


def fig_overview(ticks):
    cv = Canvas(W, 340, "overview")
    owners = {b: rid for rid, table in ticks[-1]["after_decode"]["tables"].items() for b in table}
    overview_stations(cv)
    overview_return(cv, 60, STATIONS[3][0] + STATIONS[3][1] / 2, "one chunk per new token")
    overview_return(cv, 30, STATIONS[4][0] + STATIONS[4][1] / 2, "the final response")
    overview_pool(cv, owners)
    overview_pool_links(cv)
    cv.save(IMG / "fig-overview.svg")


# ----------------------------------------------------- 2. one decode step ---

COL_X = [196, 356, 516, 676]  # left edge of each request's column


def one_step_header(cv, ids):
    for i, s_ in enumerate(["the demo's", "first decode step", "(tick 1)"]):
        small(cv, 40, 24 + i * 17, s_, size=13, color=INK)
    small(cv, 40, 75, "1 token = 1 character", size=13, color=dark("green"))
    for x, rid, prompt in zip(COL_X, REQS, PROMPTS):
        rect(cv, x, 10, 64, 24, fill=mid(HUE[rid]), width=1.1, radius=6, roughness=0.6)
        label(cv, x + 32, 22, rid, size=14, anchor="middle", middle=True)
        small(cv, x, 56, f'"{prompt}"', size=13, color=INK)
        small(cv, x, 73, f"{len(ids[rid])} token ids", size=12)


def one_step_admit(cv, t1, y, total):
    step_title(cv, 40, y + 10, 1, "admit", ["while fewer than 4 run", "and its prompt's blocks", "are free"])
    num_change(cv, 40, y + 92, total, t1["after_admit"]["free"])
    state = t1["after_admit"]
    for x, rid in zip(COL_X, REQS):
        rows = state["rows"][rid]
        small(cv, x, y + 16, f"prefill: {rows} K/V rows", size=12.5, color=INK)
        blocks_row(cv, x, y + 30, state["tables"][rid], rows, HUE[rid])


def one_step_decode(cv, t1, y):
    step_title(cv, 40, y + 10, 2, "decode", ["add 1 K/V row (red),", "attend over all rows"])
    num_change(cv, 40, y + 76, t1["after_admit"]["free"], t1["after_decode"]["free"])
    before, after = t1["after_admit"], t1["after_decode"]
    for x, rid in zip(COL_X, REQS):
        rows, table = after["rows"][rid], after["tables"][rid]
        grew = len(table) > len(before["tables"][rid])
        where = f"new block {table[-1]}" if grew else f"block {table[(rows - 1) // BLOCK]}"
        small(cv, x, y + 16, f"row {rows}: {where}", size=12.5, color=dark("red") if grew else INK)
        blocks_row(cv, x, y + 30, table, rows, HUE[rid], new_pos=rows - 1)


def one_step_sample(cv, t1, y):
    step_title(cv, 40, y + 10, 3, "sample", ["temperature 1.0,", "top-k 5, top-p 0.9"])
    for x, chunk in zip(COL_X, t1["chunks"]):
        cell(cv, x, y + 4, chunk["text"], fill=mid("green"), size=30, font=17)
        small(cv, x + 40, y + 24, f"token id {chunk['token_id']}", size=12.5, color=INK)


def one_step_stream(cv, t1, y):
    step_title(cv, 40, y + 10, 4, "stream", ["one chunk per token,", "back to the client"])
    for x, chunk in zip(COL_X, t1["chunks"]):
        chunk_card(cv, x, y + 2, chunk)


def one_step_retire(cv, y, budget):
    step_title(cv, 40, y + 10, 5, "retire", ["done at its budget", f"({budget} tokens) or at EOS"])
    for x, rid in zip(COL_X, REQS):
        progress(cv, x, y + 4, 1, budget, HUE[rid])
        small(cv, x, y + 38, f"1 of {budget} tokens: stays", size=12.5)


def one_step_footer(cv, last, y, total):
    rect(cv, 196, y, 626, 54, fill=light("grey"), width=1.0, radius=8, dash="5 4", roughness=0.6)
    freed, tick = sum(len(b) for b in last["after_decode"]["tables"].values()), last["tick"]
    small(cv, 210, y + 22, f'tick {tick}: all four reach {tick} tokens and finish with reason "length".', size=13, color=INK)
    small(cv, 210, y + 41, f"They give back their {freed} blocks, so all {total} are free again.", size=13, color=INK)
    small(cv, 40, y + 22, "then the next tick", size=12.5)
    small(cv, 40, y + 39, "starts again at 1", size=12.5)
    arrow(cv, (22, y + 30), (22, 104), bend=-12, color=MUTED, width=1.2, head=9)


def fig_one_step(ticks):
    cv = Canvas(W, 590, "onestep")
    t1, last, total = ticks[0], ticks[-1], ticks[-1]["after_retire"]["free"]
    one_step_header(cv, prompt_ids())
    tops = {"admit": 92, "decode": 204, "sample": 304, "stream": 378, "retire": 452, "footer": 524}
    for y in list(tops.values())[:-1]:
        line(cv, 40, y - 6, 822, y - 6, FAINT, 0.8, dash="3 5", roughness=0.3)
    one_step_admit(cv, t1, tops["admit"], total)
    one_step_decode(cv, t1, tops["decode"])
    one_step_sample(cv, t1, tops["sample"])
    one_step_stream(cv, t1, tops["stream"])
    one_step_retire(cv, tops["retire"], len(ticks))
    one_step_footer(cv, last, tops["footer"], total)
    cv.save(IMG / "fig-one-step.svg")


# ------------------------------------------------------------ 3. code map ---

FILES = {  # name: (centre x, row, steps, role, hue)
    "bench.py": (419, 0, "47-51", "TTFT, latency, throughput", "grey"),
    "server.py": (419, 1, "42-46", "submit, drive, stream", "green"),
    "scheduler.py": (280, 2, "34-41", "continuous batching", "orange"),
    "tokenizer.py": (630, 2, "7-9", "text to token ids", "green"),
    "paged_kv.py": (140, 3, "17-25", "blocks, block tables", "yellow"),
    "sequence.py": (419, 3, "26-33", "one request, static batch", "orange"),
    "transformer.py": (280, 4, "10-16", "prefill, decode, KV cache", "blue"),
    "sampling.py": (580, 4, "1-6", "temperature, top-k, top-p", "blue"),
}
IMPORTS = [("bench.py", "server.py"), ("server.py", "scheduler.py"), ("server.py", "tokenizer.py"),
           ("scheduler.py", "paged_kv.py"), ("scheduler.py", "sequence.py"), ("paged_kv.py", "transformer.py"),
           ("sequence.py", "transformer.py"), ("transformer.py", "sampling.py")]
FILE_W, FILE_H, ROW_GAP = 246, 50, 74


def file_top(name):
    cx, row, *_ = FILES[name]
    return cx, 12 + row * ROW_GAP


def code_map_edges(cv):
    for a, b in IMPORTS:
        (xa, ya), (xb, yb) = file_top(a), file_top(b)
        if ya == yb:
            arrow(cv, (xa + FILE_W / 2 + 2, ya + FILE_H / 2), (xb - FILE_W / 2 - 3, yb + FILE_H / 2))
        else:
            arrow(cv, (xa, ya + FILE_H + 2), (xb, yb - 3))


def code_map_legend(cv):
    for i, (hue, words) in enumerate([("blue", "model"), ("yellow", "memory"), ("orange", "batching"),
                                      ("green", "serving"), ("grey", "measuring")]):
        y = 22 + i * 21
        rect(cv, 712, y - 11, 16, 13, fill=mid(hue), width=0.9, radius=3, roughness=0.3)
        small(cv, 736, y, words, size=12.5, color=INK)


def fig_code_map():
    cv = Canvas(W, 380, "codemap")
    code_map_edges(cv)
    for name, (cx, row, steps, role, hue) in FILES.items():
        x, y = cx - FILE_W / 2, 12 + row * ROW_GAP
        rect(cv, x, y, FILE_W, FILE_H, fill=light(hue), width=1.3, radius=8)
        label(cv, cx, y + 21, name, size=15.5, anchor="middle")
        small(cv, cx, y + 40, f"steps {steps}: {role}", size=12, anchor="middle")
    code_map_legend(cv)
    cv.save(IMG / "fig-code-map.svg")


# ------------------------------------------------------------- 4. journey ---

LANES = {"client": 92, "server loop": 300, "model": 516, "KV pool": 736}


def lane_heads(cv, bottom):
    for name, x in LANES.items():
        rect(cv, x - 64, 10, 128, 32, fill=light("yellow" if name == "KV pool" else "grey"), width=1.2, radius=7)
        label(cv, x, 26, name, size=15, anchor="middle", middle=True)
        line(cv, x, 44, x, bottom, FAINT, 1.0, dash="4 6", roughness=0.3)


def message(cv, y, a, b, words, dashed=False, color=INK):
    xa, xb = LANES[a], LANES[b]
    step = 4 if xb > xa else -4
    arrow(cv, (xa + step, y), (xb - step, y), color=color, width=1.2, head=9, dash="5 4" if dashed else None)
    w = width_of(words, 12.5)
    mid_x = (xa + xb) / 2
    rect(cv, mid_x - w / 2 - 4, y - 19, w + 8, 16, fill="#ffffff", color=None)
    small(cv, mid_x, y - 7, words, size=12.5, color=color, anchor="middle")


def journey_rows(ticks):
    """req-0's messages, from the demo's recorded ticks: (y, from, to, words, dashed)."""
    tokens = [c["text"] for t in ticks for c in t["chunks"] if c["request_id"] == "req-0"]
    start, end = ticks[0]["after_admit"], ticks[-1]["after_decode"]
    rows, first, final = start["rows"]["req-0"], start["tables"]["req-0"], end["tables"]["req-0"]
    return [
        (72, "client", "server loop", 'submit "hello world"', False),
        (126, "server loop", "KV pool", f"allocate {len(first)} blocks: {', '.join(map(str, first))}", False),
        (152, "server loop", "KV pool", f"prefill: write {rows} K/V rows", False),
        (184, "server loop", "model", "decode step", False),
        (210, "model", "KV pool", f"write row {rows + 1}, read all {rows + 1}", False),
        (236, "model", "server loop", f"token {tokens[0]}", True),
        (262, "server loop", "client", f"chunk: {tokens[0]}", False),
        (310, "server loop", "client", f"chunks: {', '.join(tokens[1:-1])}", False),
        (358, "model", "KV pool", f"row {end['rows']['req-0']}: new block {final[-1]}", False),
        (384, "server loop", "client", f"chunk: {tokens[-1]} (finished)", False),
        (410, "server loop", "KV pool", f"free blocks {', '.join(map(str, final))}", False),
        (442, "server loop", "client", f'response: "{"".join(tokens)}", length', False),
    ]


def fig_journey(ticks):
    cv = Canvas(W, 462, "journey")
    lane_heads(cv, 452)
    for y in (100, 284, 334):
        line(cv, 8, y, 830, y, FAINT, 0.8, dash="2 6", roughness=0.2)
    last = len(ticks)
    for y, words in ((76, "tick 0"), (130, "tick 1"), (314, "ticks"), (330, f"2 to {last - 1}"), (362, f"tick {last}")):
        small(cv, 8, y, words, size=12)
    for y, a, b, words, dashed in journey_rows(ticks):
        message(cv, y, a, b, words, dashed, color=dark("green") if b == "client" else INK)
    rows = ticks[0]["after_admit"]["rows"]["req-0"]
    small(cv, 308, 92, f"{rows} token ids, queued at priority 0", size=12)
    cv.save(IMG / "fig-journey.svg")


# ------------------------------------------------------------ 5. KV cache ---

def kv_work_panel(cv, x0, base, rows):
    label(cv, x0, 26, "(a) K/V rows computed", size=14.5)
    label(cv, x0, 44, "for each new token", size=14.5)
    for i in range(5):
        gx = x0 + 10 + i * 42
        no_cache, cached = rows + i, rows if i == 0 else 1
        h1, h2 = no_cache * 8.5, cached * 8.5
        rect(cv, gx, base - h1, 15, h1, fill=light("grey"), width=1.0, radius=2, roughness=0.5)
        hachure(cv, gx + 1, base - h1 + 1, 13, h1 - 2, FAINT, gap=4.5, width=0.8)
        rect(cv, gx + 17, base - h2, 15, h2, fill=mid("blue"), width=1.0, radius=2, roughness=0.5)
        small(cv, gx + 7.5, base - h1 - 5, str(no_cache), size=11.5, anchor="middle")
        small(cv, gx + 24.5, base - h2 - 5, str(cached), size=11.5, anchor="middle")
        small(cv, gx + 16, base + 16, str(i + 1), size=12, anchor="middle")
    line(cv, x0, base, x0 + 214, base, INK, 1.1, roughness=0.3)
    small(cv, x0 + 107, base + 32, "new token", size=12, anchor="middle")


def kv_work_legend(cv, x0, y, rows):
    rect(cv, x0, y - 11, 14, 13, fill=light("grey"), width=0.9, radius=2, roughness=0.3)
    hachure(cv, x0 + 1, y - 10, 12, 11, FAINT, gap=4, width=0.7)
    small(cv, x0 + 20, y, f"no cache: {sum(rows + i for i in range(5))} rows in all", size=12.5, color=INK)
    rect(cv, x0, y + 9, 14, 13, fill=mid("blue"), width=0.9, radius=2, roughness=0.3)
    small(cv, x0 + 20, y + 20, f"KV cache: {rows + 4} rows in all", size=12.5, color=INK)


KV_X, KV_Y, KV_ROW = 436, 72, 11  # left edge of the K matrix, top of row 1, row height
KV_ROWS = 13  # rows in the cache after the step drawn: the 12 prompt rows and the new one


def kv_matrix(cv, x, title, rows=KV_ROWS):
    label(cv, x + 40, KV_Y - 12, title, size=15, anchor="middle")
    for r in range(rows):
        fill = dark("red") if r == rows - 1 else mid("blue")
        rect(cv, x, KV_Y + r * KV_ROW, 80, KV_ROW - 2, fill=fill, color=None, radius=1)
    rect(cv, x - 2, KV_Y - 2, 84, rows * KV_ROW + 2, fill=None, width=1.1, radius=3, roughness=0.5)


def kv_weights(cv, x, weights):
    label(cv, x + 32, KV_Y - 12, "weight", size=13.5, anchor="middle")
    top = max(weights)
    for r, w in enumerate(weights):
        length = 58 * w / top
        rect(cv, x, KV_Y + r * KV_ROW + 1, length, KV_ROW - 4, fill=mid("orange"), color=None, radius=1)
    small(cv, x + 32, KV_Y + KV_ROWS * KV_ROW + 16, "add up to 1", size=11.5, anchor="middle")


def kv_row_numbers(cv):
    for r, words in ((0, "1"), (KV_ROWS - 2, str(KV_ROWS - 1)), (KV_ROWS - 1, str(KV_ROWS))):
        color = dark("red") if r == KV_ROWS - 1 else MUTED
        small(cv, KV_X - 8, KV_Y + r * KV_ROW + 8, words, size=11.5, color=color, anchor="end")


def step_note(cv, x, y, number, lines):
    badge(cv, x + 11, y - 5, number, hue="grey", size=22)
    for i, s_ in enumerate(lines):
        small(cv, x + 28, y + i * 16, s_, size=12.5, color=INK if i == 0 else MUTED)


def kv_vectors(cv):
    y = 306
    for x, name, hue in ((KV_X - 126, "q", "orange"), (KV_X, "k", "red"), (KV_X + 168, "v", "red")):
        rect(cv, x, y, 80, 10, fill=mid(hue), width=0.9, radius=2, roughness=0.4)
        small(cv, x + 40, y + 26, name, size=13, color=INK, anchor="middle")
    for x in (KV_X + 40, KV_X + 208):
        arrow(cv, (x, y - 3), (x, KV_Y + KV_ROWS * KV_ROW + 3), color=dark("red"), width=1.2, head=8)
    arrow(cv, (KV_X - 42, y - 2), (KV_X - 5, KV_Y + 8 * KV_ROW), bend=12, color=dark("orange"), width=1.2, head=8)


def kv_mechanism(cv, weights, single, vocab_size):
    kv_matrix(cv, KV_X, "K")
    kv_weights(cv, KV_X + 92, weights)
    kv_matrix(cv, KV_X + 168, "V")
    kv_row_numbers(cv)
    rows = KV_ROWS - 1
    step_note(cv, 254, 84, 1, ["prefill: the", f"prompt's {rows} tokens,", "one pass, fill", f"rows 1 to {rows}"])
    step_note(cv, 254, 236, 2, [f"newest token '{single[0]}':", "embed it, make", "q, k and v"])
    step_note(cv, 526, 268, 3, ["k and v become", f"row {KV_ROWS}"])
    step_note(cv, 694, 84, 4, ["q meets each key:", "one weight per", "row; the V rows", "are summed by", "those weights"])
    step_note(cv, 694, 236, 5, ["Wo and W_out", "turn that into", f"{vocab_size} logits; sample", f"'{single[1]}' from them"])
    kv_vectors(cv)


def fig_kv_cache(weights, single):
    """single is the text the demo's single request generated; the step drawn feeds its first letter."""
    rows = len(prompt_ids()["req-0"])  # "hello world", the single request's prompt too
    assert len(weights) == KV_ROWS == rows + 1
    cv = Canvas(W, 346, "kvcache")
    kv_work_panel(cv, 14, 236, rows)
    kv_work_legend(cv, 18, 296, rows)
    line(cv, 240, 16, 240, 330, FAINT, 0.9, dash="3 6", roughness=0.3)
    label(cv, 254, 26, "(b) one decode step with the cache", size=14.5)
    kv_mechanism(cv, weights, single, len(mi.build_vocab(CORPUS, SPECIALS)["id_to_token"]))
    cv.save(IMG / "fig-kv-cache.svg")


# -------------------------------------------------------------- 6. paging ---

SLOT = 15  # a token slot in the logical blocks, in pixels


def paged_logical(cv, rows, table):
    label(cv, 16, 26, f"(a) req-0's {rows} K/V rows,", size=14.5)
    label(cv, 16, 44, "in logical blocks of 8", size=14.5)
    for b in range(len(table)):
        y = 66 + b * 40
        small(cv, 16, y + 15, f"block {b}", size=12.5, color=INK)
        x = 76
        used = max(0, min(BLOCK, rows - b * BLOCK))
        rect(cv, x, y, BLOCK * SLOT, 20, fill="#ffffff", width=1.1, radius=3, roughness=0.4)
        rect(cv, x, y, used * SLOT, 20, fill=mid("blue"), color=None, radius=2)
        if used < BLOCK:
            hachure(cv, x + used * SLOT + 1, y + 1, (BLOCK - used) * SLOT - 2, 18, dark("red"), gap=5, width=0.8)
        for i in range(1, BLOCK):
            line(cv, x + i * SLOT, y + 1, x + i * SLOT, y + 19, FAINT, 0.6, roughness=0.15)
    small(cv, 76, 206, f"{len(table) * BLOCK - rows} empty slots: waste", size=12.5, color=dark("red"))


def paged_table(cv, table):
    label(cv, 246, 26, "(b) its block", size=14.5)
    label(cv, 246, 44, "table", size=14.5)
    for b, phys in enumerate(table):
        y = 66 + b * 40
        rect(cv, 246, y - 2, 88, 24, fill="#ffffff", width=1.1, radius=4, roughness=0.5)
        label(cv, 262, y + 15, str(b), size=14)
        arrow(cv, (276, y + 10), (300, y + 10), width=1.0, head=6)
        label(cv, 308, y + 15, str(phys), size=14, color=dark("blue"))
    small(cv, 246, 206, "logical: physical", size=12.5)


POOL_X, POOL_CELL, POOL_H = 426, 49, 30
POOL_ROWS = [60, 96, 132, 186]  # a wider gap above the last row leaves a lane for the arrows


def pool_cell_xy(block):
    r, c = divmod(block, 8)
    return POOL_X + c * POOL_CELL, POOL_ROWS[r]


def paged_pool(cv, owners, total, tick):
    label(cv, POOL_X, 26, "(c) the pool every request shares:", size=14.5)
    label(cv, POOL_X, 44, f"{total} blocks at tick {tick}", size=14.5)
    for block in range(total):
        x, y = pool_cell_xy(block)
        owner = owners.get(block)
        fill = mid("blue") if owner == "req-0" else light("grey") if owner else "#ffffff"
        rect(cv, x, y, POOL_CELL - 7, POOL_H, fill=fill, width=1.0, radius=4, roughness=0.4,
             dash=None if owner else "3 3", color=INK if owner else FAINT)
        small(cv, x + 4, y + 12, str(block), size=11, color=MUTED)
        if owner:
            small(cv, x + (POOL_CELL - 7) / 2, y + 26, owner.replace("req-", "r"), size=12, color=INK, anchor="middle")
    small(cv, POOL_X, 252, "dashed: free     grey: the other three requests", size=12)


def elbow_arrow(cv, points, color):
    """Straight segments through the points, with an arrowhead on the last one."""
    for (x1, y1), (x2, y2) in zip(points[:-2], points[1:-1]):
        line(cv, x1, y1, x2, y2, color, 1.2, roughness=0.5)
    arrow(cv, points[-2], points[-1], color=color, width=1.2, head=8)


def paged_links(cv, table):
    """Each table entry to its physical block, along the gaps between the pool's rows."""
    for b, phys in enumerate(table):
        x, y = pool_cell_xy(phys)
        cx, below = x + (POOL_CELL - 7) / 2, y + POOL_H + 2
        lane = 230 - b * 6 if phys >= 24 else 172
        turn = 388 + b * 8
        elbow_arrow(cv, [(336, 76 + b * 40), (turn, 76 + b * 40), (turn, lane), (cx, lane), (cx, below)], dark("blue"))


def address_steps(rows, table):
    """How append_to_paged_cache places the last row: (badge, lines) for each step."""
    pos = rows - 1
    entry, slot = divmod(pos, BLOCK)
    return [
        (1, [f"the {rows}th row has", f"position {pos}"]),
        (2, [f"table entry {pos} // {BLOCK} = {entry},", f"slot {pos} % {BLOCK} = {slot}"]),
        (3, [f"entry {entry} doesn't exist yet:", "allocate_block pops", f"block {table[entry]} off the free list"]),
        (4, ["write k and v into", f"block {table[entry]}, slot {slot}"]),
    ]


def paged_address(cv, y, rows, table, tick):
    label(cv, 16, y, f"(d) where row {rows} goes (append_to_paged_cache, tick {tick})", size=14.5)
    x, steps = 16, address_steps(rows, table)
    for i, (number, lines) in enumerate(steps):
        w = 200 if number == 3 else 182
        rect(cv, x, y + 14, w, 74, fill=light("yellow") if number == 3 else "#ffffff", width=1.1, radius=8)
        badge(cv, x + 16, y + 32, number, hue="grey", size=22)
        for j, s_ in enumerate(lines):
            small(cv, x + 34, y + 37 + j * 16, s_, size=12.5, color=INK)
        if i < len(steps) - 1:
            arrow(cv, (x + w + 3, y + 51), (x + w + 17, y + 51), width=1.1, head=7)
        x += w + 20


def fig_paged(ticks):
    cv = Canvas(W, 352, "paged")
    last = ticks[-1]["after_decode"]
    owners = {b: rid for rid, table in last["tables"].items() for b in table}
    rows, table, tick = last["rows"]["req-0"], last["tables"]["req-0"], ticks[-1]["tick"]
    paged_logical(cv, rows, table)
    paged_table(cv, table)
    paged_pool(cv, owners, ticks[-1]["after_retire"]["free"], tick)
    paged_links(cv, table)
    paged_address(cv, 262, rows, table, tick)
    cv.save(IMG / "fig-paged-kv.svg")


# ------------------------------------------------------------ 7. batching ---

LENGTHS = [3, 7, 2, 5, 6, 2, 4, 3]
GX, GSTEP, GROW = 74, 44, 15  # x of step 0, pixels per step, pixels per request row


def static_schedule(lengths, slots=4):
    out, start = [], 0
    for wave in range(0, len(lengths), slots):
        group = lengths[wave:wave + slots]
        out += [(start, n, max(group)) for n in group]
        start += max(group)
    return out, start


def gantt_rows(cv, y0, bars):
    for i, (start, n, held) in enumerate(bars):
        y = y0 + i * GROW
        small(cv, 16, y + 10, f"req {i}", size=11.5)
        rect(cv, GX + start * GSTEP, y, n * GSTEP - 2, GROW - 4, fill=mid("blue"), width=0.9, radius=3, roughness=0.4)
        if held > n:
            x = GX + (start + n) * GSTEP
            rect(cv, x, y, (held - n) * GSTEP - 2, GROW - 4, fill=light("red"), color=None, radius=3)
            hachure(cv, x + 1, y + 1, (held - n) * GSTEP - 4, GROW - 6, dark("red"), gap=5, width=0.7)


def gantt_grid(cv, y0, y1, steps):
    for t in range(steps + 1):
        line(cv, GX + t * GSTEP, y0, GX + t * GSTEP, y1, "#dee2e6", 0.7, roughness=0.1)


def gantt_total(cv, y, steps, busy):
    label(cv, GX + steps * GSTEP + 14, y, f"{steps} steps", size=15)
    small(cv, GX + steps * GSTEP + 14, y + 18, f"{busy:.0%} of slots busy", size=12.5, color=INK)


def batching_legend(cv, x, y):
    rect(cv, x, y - 11, 22, 12, fill=mid("blue"), width=0.9, radius=3, roughness=0.3)
    small(cv, x + 30, y, "making a token", size=12.5, color=INK)
    rect(cv, x + 150, y - 11, 22, 12, fill=light("red"), color=None, radius=3)
    hachure(cv, x + 151, y - 10, 20, 10, dark("red"), gap=5, width=0.7)
    small(cv, x + 180, y, "slot held, idle", size=12.5, color=INK)


def fig_batching():
    cv = Canvas(W, 384, "batching")
    static, end_static = static_schedule(LENGTHS)
    cont = continuous_schedule(LENGTHS)
    end_cont, busy = max(max(t) for t in cont), sum(LENGTHS)
    label(cv, 16, 22, "(a) static: a batch of 4 runs until its longest request is done", size=14.5)
    gantt_grid(cv, 34, 34 + 8 * GROW, 13)
    gantt_rows(cv, 36, static)
    line(cv, GX + 7 * GSTEP, 30, GX + 7 * GSTEP, 40 + 8 * GROW, MUTED, 1.2, dash="5 4", roughness=0.3)
    small(cv, GX + 7 * GSTEP + 10, 52, "the second batch", size=12.5)
    small(cv, GX + 7 * GSTEP + 10, 68, "can start only here", size=12.5)
    gantt_total(cv, 70, end_static, busy / (4 * end_static))
    label(cv, 16, 192, "(b) continuous: a free slot is refilled on the next step", size=14.5)
    gantt_grid(cv, 204, 204 + 8 * GROW, 13)
    gantt_rows(cv, 206, [(t[0] - 1, len(t), len(t)) for t in cont])
    gantt_total(cv, 240, end_cont, busy / (4 * end_cont))
    for t in range(0, 14):
        small(cv, GX + t * GSTEP, 350, str(t), size=11.5, anchor="middle")
    small(cv, GX + 6.5 * GSTEP, 370, "decode step", size=12.5, anchor="middle")
    batching_legend(cv, 470, 180)
    cv.save(IMG / "fig-batching.svg")


# ----------------------------------------------------------- 8. scheduler ---

def sched_box(cv, x, w, hue, title, sub):
    rect(cv, x, 40, w, 206, fill=light(hue), width=1.3, radius=10)
    label(cv, x + 14, 64, title, size=16)
    small(cv, x + 14, 82, sub, size=12.5)


def sched_queue(cv):
    sched_box(cv, 14, 194, "grey", "waiting queue", "a min-heap on priority")
    small(cv, 28, 106, "(priority, counter, request)", size=12)
    for i, (prio, count, rid) in enumerate(heap_entries()):
        y = 116 + i * 25
        rect(cv, 28, y, 166, 21, fill="#ffffff", width=1.0, radius=4, roughness=0.4)
        small(cv, 40, y + 15, f"({prio}, {count}, {rid})", size=13, color=INK)
    small(cv, 28, 232, "smallest priority first", size=12.5)


def sched_admit(cv):
    sched_box(cv, 236, 236, "yellow", "admit?", "checked at the start of each step")
    for i, (a, b) in enumerate([("fewer than 4 running", "(max_running)"),
                                ("its prompt's blocks fit", "in the free list")]):
        y = 114 + i * 44
        badge(cv, 260, y - 4, i + 1, hue="grey", size=20)
        small(cv, 276, y, a, size=13, color=INK)
        small(cv, 276, y + 16, b, size=12)
    small(cv, 250, 212, "both yes: pop it, prefill it, run it", size=12.5, color=dark("green"))
    small(cv, 250, 230, "a no: stop until the next step", size=12.5, color=dark("red"))


def sched_running(cv):
    sched_box(cv, 502, 166, "blue", "running batch", "at most 4 requests")
    for i, rid in enumerate(REQS):
        rect(cv, 516 + (i % 2) * 72, 100 + (i // 2) * 32, 64, 24, fill=mid(HUE[rid]), width=1.0, radius=5,
             roughness=0.5)
        small(cv, 548 + (i % 2) * 72, 116 + (i // 2) * 32, rid, size=12.5, color=INK, anchor="middle")
    small(cv, 516, 196, "every step: one more", size=12.5, color=INK)
    small(cv, 516, 212, "token for each one", size=12.5, color=INK)


def sched_finished(cv):
    sched_box(cv, 698, 128, "green", "finished", "")
    lines = ["done at its budget", "(\"length\") or at", "EOS (\"eos\")", "", "its blocks go back", "to the free list"]
    for i, s_ in enumerate(lines):
        small(cv, 710, 100 + i * 16, s_, size=12, color=INK if i < 3 else MUTED)


def fig_scheduler():
    cv = Canvas(W, 300, "scheduler")
    sched_queue(cv)
    sched_admit(cv)
    sched_running(cv)
    sched_finished(cv)
    for x in (208, 472, 668):
        arrow(cv, (x + 1, 132), (x + 27, 132), width=1.3)
    arrow(cv, (330, 250), (112, 250), bend=-20, color=dark("red"), width=1.1, head=8, dash="5 4")
    small(cv, 222, 290, "it stays at the top of the queue", size=12.5, color=dark("red"), anchor="middle")
    cv.save(IMG / "fig-scheduler.svg")


# -------------------------------------------------------------- 9. stream ---

ST_COL, ST_CELL = 64, 34


def stream_grid(cv, ticks):
    grid = {rid: [] for rid in REQS}
    for t in ticks:
        for chunk in t["chunks"]:
            grid[chunk["request_id"]].append(chunk)
    for t in range(5):
        small(cv, 262 + t * ST_COL + ST_CELL / 2, 22, f"tick {t + 1}", size=12.5, anchor="middle")
    for r, (rid, prompt) in enumerate(zip(REQS, PROMPTS)):
        y = 34 + r * 44
        rect(cv, 16, y + 4, 62, 24, fill=mid(HUE[rid]), width=1.0, radius=5, roughness=0.5)
        small(cv, 47, y + 21, rid, size=12.5, color=INK, anchor="middle")
        small(cv, 90, y + 21, f'"{prompt}"', size=13, color=INK)
        stream_row(cv, y, grid[rid])
    return grid


def stream_row(cv, y, chunks):
    for t, chunk in enumerate(chunks):
        x = 262 + t * ST_COL
        cell(cv, x, y, chunk["text"], fill=mid("green") if chunk["finished"] else light("green"), size=ST_CELL, font=17)
        if chunk["finished"]:
            check(cv, x + ST_CELL + 9, y + 10, s=9)
    end = 262 + 5 * ST_COL
    arrow(cv, (end - 4, y + 17), (end + 26, y + 17), width=1.1, head=7)
    text_ = "".join(c["text"] for c in chunks)
    label(cv, end + 36, y + 23, f'"{text_}"', size=15)


def stream_cards(cv, grid, y):
    first = grid["req-0"][0]
    chunk = "{" + ", ".join(f"'{k}': {v!r}" for k, v in first.items()) + "}"
    out = [c["token_id"] for c in grid["req-0"]]
    text_ = "".join(c["text"] for c in grid["req-0"])
    rect(cv, 16, y, 806, 84, fill=light("grey"), width=1.0, radius=8, dash="5 4", roughness=0.5)
    small(cv, 30, y + 22, "one chunk", size=12.5)
    small(cv, 150, y + 22, chunk, size=13, color=INK)
    small(cv, 30, y + 48, "the response", size=12.5)
    small(cv, 150, y + 48, f"{{'request_id': 'req-0', 'text': '{text_}', 'output_ids': {out},", size=13, color=INK)
    small(cv, 150, y + 68, "'finish_reason': 'length'}", size=13, color=INK)


def fig_stream(ticks):
    cv = Canvas(W, 324, "stream")
    grid = stream_grid(cv, ticks)
    small(cv, 600, 22, "the text so far", size=12.5)
    check(cv, 712, 17, s=8)
    small(cv, 724, 22, "finished: True", size=12.5)
    stream_cards(cv, grid, 222)
    cv.save(IMG / "fig-stream.svg")


# ------------------------------------------------------------ 10. sampling ---

SAMPLING_TITLES = ["(a) logits", "(b) divide by 0.8", "(c) top-k, k = 3", "(d) top-p, p = 0.9", "(e) softmax"]


def fmt_value(v, is_prob):
    if is_prob:
        return "0" if v == 0 else f"{v:.2f}"
    return f"{round(v, 3):g}"


def sampling_panel(cv, x0, values, title, is_prob, base=150):
    label(cv, x0, 24, title, size=14)
    scale = 110 if is_prob else 22
    for i, v in enumerate(values):
        bx = x0 + 8 + i * 28
        if v == float("-inf"):
            rect(cv, bx, base + 2, 18, 22, fill=light("grey"), color=None, radius=2)
            hachure(cv, bx + 1, base + 3, 16, 20, FAINT, gap=4, width=0.7)
            small(cv, bx + 9, base + 40, "-inf", size=10.5, anchor="middle")
            continue
        hue = "green" if is_prob and v == max(values) else "blue"
        h = abs(v) * scale
        top = base - h if v >= 0 else base
        rect(cv, bx, top, 18, max(h, 1.5), fill=mid(hue), width=0.9, radius=2, roughness=0.4)
        ly = top - 5 if v >= 0 else base + h + 13
        small(cv, bx + 9, ly, fmt_value(v, is_prob), size=11, color=INK, anchor="middle")
    line(cv, x0 + 2, base, x0 + 146, base, INK, 1.0, roughness=0.3)
    for i in range(5):
        small(cv, x0 + 17 + i * 28, 208, str(i), size=11.5, anchor="middle")


def fig_sampling():
    cv = Canvas(W, 236, "sampling")
    stages = sampling_stages()
    for k, (values, title) in enumerate(zip(stages, SAMPLING_TITLES)):
        x0 = 14 + k * 166
        sampling_panel(cv, x0, list(values), title, is_prob=k == 4)
        if k < 4:
            arrow(cv, (x0 + 148, 96), (x0 + 162, 96), width=1.1, head=6)
    small(cv, 14, 228, "token id", size=12)
    small(cv, 680, 228, "token 4 is drawn here", size=12, color=dark("green"))
    cv.save(IMG / "fig-sampling.svg")


# ------------------------------------------------------------- 11. metrics ---

MX, MSTEP = 104, 74  # x of step 0, pixels per step


def metrics_rows(cv, steps):
    for r, rid in enumerate(sorted(steps)):
        y = 64 + r * 40
        small(cv, 16, y + 5, rid, size=13, color=INK)
        line(cv, MX, y, MX + 5 * MSTEP, y, "#dee2e6", 1.0, roughness=0.2)
        ellipse_mark(cv, MX, y, "#ffffff")
        for t in steps[rid][:-1]:
            ellipse_mark(cv, MX + t * MSTEP, y, mid("blue"))
        last = MX + steps[rid][-1] * MSTEP
        rect(cv, last - 7, y - 7, 14, 14, fill=mid("green"), width=1.0, radius=2, roughness=0.4)


def ellipse_mark(cv, x, y, fill):
    ellipse(cv, x, y, 13, 13, fill=fill, width=1.0)


def bracket(cv, x1, x2, y, words):
    arrow(cv, ((x1 + x2) / 2, y), (x1 + 2, y), width=1.0, head=6)
    arrow(cv, ((x1 + x2) / 2, y), (x2 - 2, y), width=1.0, head=6)
    small(cv, (x1 + x2) / 2, y - 7, words, size=12.5, color=INK, anchor="middle")


def fig_metrics():
    cv = Canvas(W, 236, "metrics")
    report, steps = benchmark_trace()
    metrics_rows(cv, steps)
    bracket(cv, MX, MX + MSTEP, 40, f"TTFT = {report['ttft']['req-0']:.0f} step")
    bracket(cv, MX + 2 * MSTEP, MX + 3 * MSTEP, 168, f"ITL = {report['itl']['req-2']:.0f} step")
    for t in range(6):
        small(cv, MX + t * MSTEP, 196, str(t), size=12, anchor="middle")
    small(cv, MX + 2.5 * MSTEP, 220, "decode step: the benchmark's clock", size=12.5, anchor="middle")
    tput = report["throughput"]
    for i, (s_, color) in enumerate([(f"{tput['total_tokens']} tokens in {report['total_time']:.0f} steps", INK),
                                     (f"= {tput['tokens_per_second']:.0f} tokens per step", INK),
                                     ("the report calls this", MUTED), ("tokens_per_second", MUTED)]):
        label(cv, 540, 60 + i * 21, s_, size=14.5 if i < 2 else 13, color=color)
    small(cv, 540, 168, "circle: submit   dot: a token", size=12.5)
    small(cv, 540, 186, "square: the last token", size=12.5)
    cv.save(IMG / "fig-metrics.svg")


FIGURES = {  # name: how to draw it
    "overview": lambda: fig_overview(demo_trace()[0]),
    "one-step": lambda: fig_one_step(demo_trace()[0]),
    "code-map": fig_code_map,
    "journey": lambda: fig_journey(demo_trace()[0]),
    "kv-cache": lambda: fig_kv_cache(*demo_trace()[1:]),
    "paged-kv": lambda: fig_paged(demo_trace()[0]),
    "batching": fig_batching,
    "scheduler": fig_scheduler,
    "stream": lambda: fig_stream(demo_trace()[0]),
    "sampling": fig_sampling,
    "metrics": fig_metrics,
}


def main():
    names = sys.argv[1:] or list(FIGURES)
    unknown = [n for n in names if n not in FIGURES]
    if unknown:
        sys.exit(f"unknown figure {', '.join(unknown)}; choose from: {', '.join(FIGURES)}")
    IMG.mkdir(parents=True, exist_ok=True)
    for name in names:
        FIGURES[name]()
    print(f"wrote {len(names)} figure{'' if len(names) == 1 else 's'} to {IMG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
