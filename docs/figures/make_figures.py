"""Draws the README figures.

The numbers in every figure come from running the code in this repo (the demo,
the server loop and the benchmark), so the pictures can't drift away from it.
Needs matplotlib: pip install matplotlib

    python docs/figures/make_figures.py              # writes docs/img/*.svg
    python docs/figures/make_figures.py --png out/   # plus PNG previews
"""

import argparse
import contextlib
import io
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
IMG = ROOT / "docs" / "img"
sys.path.insert(0, str(ROOT))

import mini_infer as mi  # noqa: E402
import mini_infer.bench as bench_module  # noqa: E402
import mini_infer.paged_kv as paged_module  # noqa: E402
import mini_infer.server as server_module  # noqa: E402

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral"], "font.monospace": ["DejaVu Sans Mono"],
    "mathtext.fontset": "stix", "axes.unicode_minus": False, "axes.formatter.use_mathtext": True,
    "font.size": 10.6, "axes.linewidth": 0.8, "axes.edgecolor": "#333333",
    "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    "legend.fontsize": 9.5, "legend.frameon": False,
    "svg.fonttype": "path", "svg.hashsalt": "mini-infer",
    "figure.facecolor": "white", "savefig.facecolor": "white",
})

INK, EDGE, MUTED = "#1a1a1a", "#3a3a3a", "#505050"
BLUE, ORANGE = "#1f77b4", "#ff7f0e"
FILL = {"blue": "#dbe8f5", "orange": "#fde5cf", "green": "#e3f1df", "gray": "#ececec",
        "purple": "#e8e1f0", "white": "#ffffff"}
CORPUS = ["hello world this is a tiny llm", "the quick brown fox jumps over the lazy dog",
          "paged attention enables continuous batching"]
SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]

# Sized for a normal (1x) screen, where small, thin, grey text blurs: labels are drawn
# 12% bigger than the sizes given below and never under 8.6 pt, and every figure is
# 7.6 in wide but shown 838 px wide, the width of GitHub's README column.
GROW, SMALLEST, PAD = 1.12, 8.6, 0.08
SHOW_PX = 838


# ---------------------------------------------------------------- drawing ---

def fs(size, mono=False):
    """Font size on screen. DejaVu Sans Mono runs large, so code is set 10% smaller."""
    size = max(SMALLEST, size * GROW)
    return round(size * 0.9 if mono else size, 2)


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def text(ax, x, y, s, size=9, mono=False, color=INK, backed=False, **kw):
    kw.setdefault("ha", "center")
    kw.setdefault("va", "center")
    if backed:
        kw["bbox"] = dict(fc="white", ec="none", pad=0.8)
    ax.text(x, y, s, size=fs(size, mono), family="monospace" if mono else "serif", color=color, **kw)


def box(ax, x, y, w, h, fill="white", ls="-", lw=0.8, edge=EDGE, r=0.05):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=FILL.get(fill, fill), ec=edge, lw=lw, ls=ls))


def node(ax, x, y, w, h, title, sub=None, fill="white", mono=False, size=9.5):
    box(ax, x, y, w, h, fill)
    if sub is None:
        text(ax, x + w / 2, y + h / 2, title, size, mono)
    else:
        text(ax, x + w / 2, y + h * 0.64, title, size, mono)
        text(ax, x + w / 2, y + h * 0.30, sub, 7.8, color=MUTED)


def arrow(ax, a, b, rad=0.0, ls="-", color=INK, lw=0.9, halo=False):
    patch = FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, lw=lw, color=color,
                            ls=ls, shrinkA=1.5, shrinkB=1.5, connectionstyle=f"arc3,rad={rad}")
    if halo:
        patch.set_path_effects([patheffects.withStroke(linewidth=3.2, foreground="white")])
    ax.add_patch(patch)


def drawn_extent(fig):
    """What is drawn, in inches: plots with their labels, and the shapes and text on
    a blank canvas, but not the canvas's empty margins."""
    renderer = fig.canvas.get_renderer()
    boxes = [t.get_window_extent(renderer) for t in fig.texts if t.get_text()]
    for ax in fig.axes:
        if ax.axison:
            boxes.append(ax.get_tightbbox(renderer))
            continue
        for artist in [*ax.patches, *ax.lines, *ax.texts, *ax.collections]:
            empty_text = isinstance(artist, matplotlib.text.Text) and not artist.get_text()
            if artist.get_visible() and not empty_text:
                boxes.append(artist.get_window_extent(renderer))
    return Bbox.union(boxes).transformed(fig.dpi_scale_trans.inverted())


def show_wide(path, width_in):
    """Change the SVG's display size, not its drawing, so it shows SHOW_PX wide."""
    svg = path.read_text()
    size = re.search(r'width="([\d.]+)pt" height="([\d.]+)pt"', svg)
    k = SHOW_PX * 0.75 / (width_in * 72)  # 1 px is 0.75 pt
    new = f'width="{float(size[1]) * k:.2f}pt" height="{float(size[2]) * k:.2f}pt"'
    path.write_text(svg.replace(size[0], new, 1))


def save(fig, name, png_dir):
    """Keep the full width, crop the empty space above and below, and save."""
    IMG.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    width, height = fig.get_size_inches()
    drawn = drawn_extent(fig)
    if drawn.x0 < 0 or drawn.x1 > width or drawn.y0 < 0 or drawn.y1 > height:
        print(f"warning: {name} draws outside its canvas: {drawn}")
    frame = Bbox.from_extents(0, max(0, drawn.y0 - PAD), width, min(height, drawn.y1 + PAD))
    fig.savefig(IMG / f"{name}.svg", metadata={"Date": None}, bbox_inches=frame)
    show_wide(IMG / f"{name}.svg", width)
    if png_dir:
        fig.savefig(Path(png_dir) / f"{name}.png", dpi=170, bbox_inches=frame)
    plt.close(fig)


# ------------------------------------------------------------------- data ---

def toy_model(seed=0, d_model=16):
    vocab = mi.build_vocab(CORPUS, SPECIALS)
    rng = np.random.default_rng(seed)
    size, scale = len(vocab["id_to_token"]), 1.0 / np.sqrt(d_model)
    shapes = {"embedding": (size, d_model), "Wq": (d_model, d_model), "Wk": (d_model, d_model),
              "Wv": (d_model, d_model), "Wo": (d_model, d_model), "W_out": (d_model, size)}
    params = {k: rng.standard_normal(s) * scale for k, s in shapes.items()}
    params.update(d_model=d_model, max_seq_len=64)
    return vocab, params


def trace_demo():
    """Run demo.py unchanged, but drive its server one decode step at a time and log the blocks."""
    import demo

    log = {"tick": 0, "on": False, "ticks": [], "retired": {}, "allocated": []}
    real_drive = server_module.drive_until_complete
    real_free, real_alloc = server_module.free_sequence_blocks, paged_module.allocate_block

    def step_by_step(state, params, allocator, cfg, vocab, max_steps):
        chunks, log["on"] = [], True
        for _ in range(max_steps):
            log["tick"] += 1
            new = real_drive(state, params, allocator, cfg, vocab, 1)
            log["ticks"].append(new)
            chunks += new
            if not state["running"] and not state["waiting_heap"]:
                break
        log["on"] = False
        return chunks

    def free(allocator, seq_id):
        if log["on"]:
            log["retired"][seq_id] = (log["tick"], list(allocator["seq_tables"].get(seq_id, [])))
        return real_free(allocator, seq_id)

    def alloc(allocator, seq_id):
        block = real_alloc(allocator, seq_id)
        if log["on"]:
            log["allocated"].append((log["tick"], seq_id, block))
        return block

    demo.drive_until_complete = step_by_step
    server_module.free_sequence_blocks, paged_module.allocate_block = free, alloc
    try:
        with contextlib.redirect_stdout(io.StringIO()) as out:
            demo.main()
    finally:
        demo.drive_until_complete = real_drive
        server_module.free_sequence_blocks, paged_module.allocate_block = real_free, real_alloc
    expected = (ROOT / "tests" / "data" / "demo_output.txt").read_text()
    assert re.sub(r"wall=\d+(\.\d+)?s", "wall=<t>s", out.getvalue()) == expected, "trace changed the demo"
    return log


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


# ---------------------------------------------------------------- figures ---

def fig_overview(trace, png):
    fig, ax = canvas(7.6, 3.85)
    y, h = 1.95, 0.62
    stations = [  # x, w, title, subtitle, file
        (0.10, 0.80, "Client", "sends a prompt", None),
        (1.18, 1.02, "Waiting queue", "by priority", "server.py"),
        (2.55, 0.92, "Admit", "if blocks are free", "server.py"),
        (3.69, 0.98, "Decode", "attend over K/V", "scheduler.py"),
        (4.89, 0.86, "Sample", "top-k, top-p", "sampling.py"),
        (5.97, 0.70, "Stream", "a chunk", "server.py"),
        (6.89, 0.66, "Retire", "if done", "server.py"),
    ]
    for x, w, title, sub, file in stations:
        node(ax, x, y, w, h, title, sub, fill="blue" if title != "Client" else "white")
        if file:
            text(ax, x + w / 2, y - 0.13, file, 7.2, mono=True, color=MUTED)
    for (x0, w0, *_), (x1, *_) in zip(stations, stations[1:]):
        arrow(ax, (x0 + w0, y + h / 2), (x1, y + h / 2))
    box(ax, 2.45, 1.62, 5.08, 1.28, fill="none", ls=(0, (3, 2)), lw=0.7, edge=MUTED, r=0.08)
    text(ax, 2.55, 2.74, "repeated every decode step (one tick)", 8, color=MUTED, ha="left")
    # the paged KV pool underneath
    box(ax, 2.55, 0.12, 4.95, 1.02, fill="purple")
    text(ax, 2.68, 0.93, "Paged KV cache", 9, ha="left")
    text(ax, 2.68, 0.72, "32 blocks of 8 token slots,", 7.8, ha="left", color=MUTED)
    text(ax, 2.68, 0.56, "shared by all requests", 7.8, ha="left", color=MUTED)
    text(ax, 2.68, 0.30, "paged_kv.py", 7.2, ha="left", mono=True, color=MUTED)
    owners = {blk: int(rid[-1]) for rid, (_, blks) in trace["retired"].items() for blk in blks}
    for b in range(32):
        bx, by = 4.38 + (b % 16) * 0.19, 0.67 - (b // 16) * 0.27
        fc = BLUE if owners.get(b) == 0 else ("#9fb7cf" if b in owners else "white")
        ax.add_patch(Rectangle((bx, by), 0.15, 0.2, fc=fc, ec=EDGE, lw=0.7))
    for x_mid, label, up in [(3.01, "allocate", False), (4.18, "write, gather", True), (7.22, "free", False)]:
        arrow(ax, (x_mid, y - 0.25), (x_mid, 1.16))
        if up:
            arrow(ax, (x_mid + 0.1, 1.16), (x_mid + 0.1, y - 0.25))
        text(ax, x_mid + (0.2 if up else 0.07), 1.36, label, 7.5, ha="left")
    # chunks and the final response travel back to the client
    for yy, x_from, label in [(3.25, 6.32, "one chunk per new token"), (3.55, 7.22, "final response")]:
        ax.plot([x_from, x_from, 0.5, 0.5], [y + h, yy, yy, y + h + 0.04], color=INK, lw=0.8)
        arrow(ax, (0.5, y + h + 0.1), (0.5, y + h), lw=0.8)
        text(ax, 3.9, yy + 0.11, label, 7.8)
    save(fig, "fig1-overview", png)


def fig_code_map(png):
    fig, ax = canvas(7.6, 3.35)
    w, h = 1.95, 0.5
    nodes = {  # name: (center x, y, steps, role, group)
        "bench.py": (3.8, 2.75, "47-51", "TTFT, latency, throughput", "gray"),
        "server.py": (3.8, 2.1, "42-46", "submit, drive, stream", "green"),
        "scheduler.py": (2.55, 1.45, "34-41", "continuous batching", "orange"),
        "tokenizer.py": (6.05, 1.45, "7-9", "text to token ids", "green"),
        "paged_kv.py": (1.3, 0.8, "17-25", "blocks, block tables", "purple"),
        "sequence.py": (3.8, 0.8, "26-33", "one request, static batch", "orange"),
        "transformer.py": (2.55, 0.15, "10-16", "prefill, decode, KV cache", "blue"),
        "sampling.py": (5.05, 0.15, "1-6", "temperature, top-k, top-p", "blue"),
    }
    edges = [("bench.py", "server.py"), ("server.py", "scheduler.py"), ("server.py", "tokenizer.py"),
             ("scheduler.py", "paged_kv.py"), ("scheduler.py", "sequence.py"), ("paged_kv.py", "transformer.py"),
             ("sequence.py", "transformer.py"), ("transformer.py", "sampling.py")]
    for a, b in edges:
        (xa, ya, *_), (xb, yb, *_) = nodes[a], nodes[b]
        if ya == yb:
            arrow(ax, (xa + w / 2, ya + h / 2), (xb - w / 2, yb + h / 2))
        else:
            arrow(ax, (xa, ya), (xb, yb + h))
    for name, (cx, y0, steps, role, group) in nodes.items():
        box(ax, cx - w / 2, y0, w, h, group)
        text(ax, cx, y0 + 0.33, name, 9, mono=True)
        text(ax, cx, y0 + 0.14, f"steps {steps}: {role}", 7.5, color=MUTED)
    legend = [("blue", "model"), ("purple", "memory"), ("orange", "batching"), ("green", "serving"),
              ("gray", "measuring")]
    for i, (group, label) in enumerate(legend):
        ax.add_patch(Rectangle((5.35, 3.1 - i * 0.2), 0.16, 0.12, fc=FILL[group], ec=EDGE, lw=0.7))
        text(ax, 5.6, 3.16 - i * 0.2, label, 7.8, ha="left")
    save(fig, "fig2-code-map", png)


def fig_journey(trace, png):
    fig, ax = canvas(7.6, 4.85)
    lanes = {"Client": 1.05, "Server loop": 2.9, "Model": 4.75, "KV pool": 6.6}
    top = 4.42
    for name, x in lanes.items():
        node(ax, x - 0.6, top, 1.2, 0.34, name, fill="gray" if name != "KV pool" else "purple")
        ax.plot([x, x], [top, 0.3], color=MUTED, lw=0.8, ls=(0, (2, 2)))
    c, s, m, p = lanes.values()
    retire_tick, retire_blocks = trace["retired"]["req-0"]
    tokens = "".join(ch["text"] for tick in trace["ticks"] for ch in tick if ch["request_id"] == "req-0")
    extra = [blk for tick, rid, blk in trace["allocated"] if rid == "req-0"][2:]
    rows = [  # y, from, to, label, mono, dashed
        (4.12, c, s, "submit “hello world”", False, False),
        (3.62, s, p, "allocate 2 blocks: 31, 30", False, False),
        (3.37, s, p, "prefill: 12 K/V rows", False, False),
        (3.07, s, m, "decode step", False, False),
        (2.82, m, p, "write row 13, gather all 13", False, False),
        (2.57, m, s, f"token {tokens[0]}", False, True),
        (2.32, s, c, f"chunk: {tokens[0]}", False, False),
        (1.9, s, c, f"chunks: {', '.join(tokens[1:4])}", False, False),
        (1.45, m, p, f"row 17 needs a new block: {extra[0]}", False, False),
        (1.2, s, c, f"chunk: {tokens[4]} (finished)", False, False),
        (0.88, s, p, f"free blocks {', '.join(map(str, retire_blocks))}", False, False),
        (0.52, s, c, f"response: {tokens}, length", False, False),
    ]
    for yy, a, b, label, mono, dashed in rows:
        arrow(ax, (a, yy), (b, yy), ls=(0, (3, 2)) if dashed else "-")
        text(ax, (a + b) / 2, yy + 0.1, label, 7.8, mono, backed=True)
    text(ax, s + 0.08, 3.9, "12 token ids, queued at priority 0", 7.4, color=MUTED, ha="left")
    for yy, label in [(4.12, "tick 0"), (3.5, "tick 1"), (1.9, "ticks 2-4"), (1.06, f"tick {retire_tick}")]:
        text(ax, 0.05, yy, label, 7.8, color=MUTED, ha="left")
    for yy in (3.8, 2.12, 1.66):
        ax.plot([0.05, 7.5], [yy, yy], color="#bdbdbd", lw=0.7)
    save(fig, "fig3-journey", png)


def fig_kv_cache(png):
    fig = plt.figure(figsize=(7.6, 2.9))
    ax = fig.add_axes((0.08, 0.27, 0.38, 0.66))
    steps = np.arange(1, 6)
    without, with_cache = 12 + steps - 1, np.array([12, 1, 1, 1, 1])
    ax.bar(steps - 0.19, without, 0.36, color=BLUE, label="no cache: recompute everything")
    ax.bar(steps + 0.19, with_cache, 0.36, color=ORANGE, label="KV cache: one new row")
    for x, v in zip(steps - 0.19, without):
        ax.text(x, v + 0.4, str(v), ha="center", size=fs(7.5))
    for x, v in zip(steps + 0.19, with_cache):
        ax.text(x, v + 0.4, str(v), ha="center", size=fs(7.5))
    ax.set_xticks(steps)
    ax.set_xlabel("token being generated")
    ax.set_ylabel("K/V rows computed")
    ax.set_ylim(0, 22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", handlelength=1.0)
    fig.text(0.27, 0.03, f"(a) Work per new token ({without.sum()} vs {with_cache.sum()} rows in total)", ha="center", size=fs(9))
    cv = fig.add_axes((0.52, 0.12, 0.46, 0.84))
    cv.set_xlim(0, 3.5)
    cv.set_ylim(0, 2.45)
    cv.axis("off")
    for label, x0 in [("K", 0.55), ("V", 1.7)]:
        cv.text(x0 + 0.4, 2.33, label, ha="center", size=fs(9))
        for r in range(16):
            yy = 2.2 - (r + 1) * 0.125
            for col in range(8):
                fc = FILL["blue"] if r < 12 else FILL["orange"]
                cv.add_patch(Rectangle((x0 + col * 0.1, yy), 0.1, 0.125, fc=fc, ec="#8a8a8a", lw=0.45))
    cv.plot([0.45, 0.45], [2.2 - 12 * 0.125, 2.2], color=INK, lw=0.7)
    cv.text(0.38, 2.2 - 6 * 0.125, "prefill:\n12 rows\nat once", ha="right", va="center", size=fs(7.5))
    for r in range(12, 16):
        cv.text(2.6, 2.2 - (r + 0.5) * 0.125, f"+1 row, step {r - 10}", va="center", size=fs(7.3))
    cv.text(1.75, 0.02, "(b) The cache when token 5 comes out", ha="center", size=fs(9))
    save(fig, "fig4-kv-cache", png)


def fig_paged(trace, png):
    fig, ax = canvas(7.6, 3.0)
    _, blocks = trace["retired"]["req-0"]
    rows_used = 17
    cell = 0.17
    for b in range(3):
        y0 = 2.35 - b * 0.42
        text(ax, 0.72, y0 + cell / 2, f"block {b}", 7.8, ha="right")
        for slot in range(8):
            used = b * 8 + slot < rows_used
            ax.add_patch(Rectangle((0.8 + slot * cell, y0), cell, cell, fc=FILL["blue"] if used else "white",
                                   ec=EDGE if used else "#8a8a8a", lw=0.7, ls="-" if used else (0, (1.5, 1.5))))
    text(ax, 1.48, 1.32, "7 empty slots: internal fragmentation", 7.3, color=MUTED)
    text(ax, 1.48, 0.72, "(a) req-0's 17 K/V rows,\nin logical blocks of 8", 8.6)
    tx = 2.6
    text(ax, tx + 0.5, 2.78, "logical   physical", 7.6, color=MUTED)
    for b, phys in enumerate(blocks):
        y0 = 2.35 - b * 0.42
        box(ax, tx, y0 - 0.02, 1.0, 0.22, "white", r=0.02)
        text(ax, tx + 0.5, y0 + 0.09, f"{b}   ->   {phys}", 8.2, mono=True)
    text(ax, tx + 0.5, 0.72, "(b) its block table", 8.6)
    owners = {blk: rid for rid, (_, blks) in trace["retired"].items() for blk in blks}
    px, py, size, gap = 4.15, 2.6, 0.38, 0.05
    centres = {}
    for blk in range(32):
        r, col = divmod(blk, 8)
        x0, y0 = px + col * (size + gap), py - r * (size + gap)
        owner = owners.get(blk)
        fc = FILL["blue"] if owner == "req-0" else (FILL["gray"] if owner else "white")
        ax.add_patch(Rectangle((x0, y0 - size), size, size, fc=fc, ec=BLUE if owner == "req-0" else EDGE,
                               lw=1.2 if owner == "req-0" else 0.7, ls="-" if owner else (0, (1.5, 1.5))))
        text(ax, x0 + 0.05, y0 - 0.07, str(blk), 6.3, color=MUTED, ha="left", bbox=dict(fc=fc, ec="none", pad=0.3))
        if owner:
            text(ax, x0 + size / 2, y0 - size * 0.62, owner.replace("req-", "r"), 7.2, mono=True)
        centres[blk] = (x0, y0 - size / 2)
    for b, phys in enumerate(blocks):
        y0 = 2.35 - b * 0.42 + 0.09
        arrow(ax, (tx + 1.0, y0), centres[phys], rad=-0.12 if b < 2 else 0.1, color=BLUE, lw=1.0, halo=True)
    text(ax, px + 1.71, 0.72, "(c) the shared pool of 32 blocks at tick 5", 8.6)
    save(fig, "fig5-paged-kv", png)


def fig_batching(png):
    lengths = [3, 7, 2, 5, 6, 2, 4, 3]
    continuous = continuous_schedule(lengths)
    static, start = [], 0
    for wave in range(0, len(lengths), 4):
        group = lengths[wave:wave + 4]
        static += [(start, n, max(group)) for n in group]
        start += max(group)
    end_static, end_cont = start, max(max(s) for s in continuous)
    busy = sum(lengths)
    fig, axes = plt.subplots(2, 1, figsize=(7.6, 4.1), sharex=True)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.91, bottom=0.12, hspace=0.5)
    for ax in axes:
        ax.set_ylim(len(lengths) - 0.4, -0.6)
        ax.set_yticks(range(len(lengths)), [f"req {i}" for i in range(len(lengths))])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(0, 15.8)
        ax.grid(axis="x", color="#e5e5e5", lw=0.5)
        ax.set_axisbelow(True)
    for i, (t0, n, wave_len) in enumerate(static):
        axes[0].barh(i, n, left=t0, height=0.62, color=BLUE)
        if wave_len > n:
            axes[0].barh(i, wave_len - n, left=t0 + n, height=0.62, color=FILL["gray"], hatch="////",
                         edgecolor="#b0b0b0", lw=0)
    axes[0].axvline(7, color=MUTED, lw=0.7, ls=(0, (3, 2)))
    axes[0].legend(handles=[Patch(color=BLUE, label="generating a token"),
                            Patch(fc=FILL["gray"], hatch="////", ec="#b0b0b0", lw=0, label="slot held, idle")],
                   loc="upper right", handlelength=1.4)
    axes[0].text(7.1, -0.45, "second wave can start", size=fs(7.5), color=MUTED, va="center")
    for i, ticks in enumerate(continuous):
        axes[1].barh(i, len(ticks), left=ticks[0] - 1, height=0.62, color=BLUE)
    axes[1].set_xlabel("decode step")
    for ax, end, letter, name in [(axes[0], end_static, "a", "Static batching: a batch of 4 runs until its longest request is done"),
                                  (axes[1], end_cont, "b", "Continuous batching: a free slot is refilled on the next step")]:
        ax.text(end + 0.12, len(lengths) - 2, f"{end} steps\n{busy / (4 * end):.0%} of slots busy", size=fs(7.8),
                va="center")
        ax.set_title(f"({letter}) {name}", size=fs(9), loc="left", pad=6)
    save(fig, "fig6-batching", png)


def fig_scheduler(png):
    fig, ax = canvas(7.6, 2.3)
    y, h = 0.82, 0.6
    node(ax, 1.15, y, 1.4, h, "Waiting", "priority queue", fill="gray")
    node(ax, 3.75, y, 1.4, h, "Running", "in the batch", fill="blue")
    node(ax, 6.05, y, 1.4, h, "Finished", "blocks returned", fill="green")
    ax.add_patch(plt.Circle((0.35, y + h / 2), 0.07, color=INK))
    arrow(ax, (0.42, y + h / 2), (1.15, y + h / 2))
    text(ax, 0.78, y + h / 2 + 0.16, "submit", 7.8)
    arrow(ax, (2.55, y + h / 2 + 0.1), (3.75, y + h / 2 + 0.1))
    text(ax, 3.15, y + h + 0.38, "admit: its prompt fits in", 7.6)
    text(ax, 3.15, y + h + 0.22, "free blocks, fewer than 4 run", 7.6)
    arrow(ax, (5.15, y + h / 2), (6.05, y + h / 2))
    text(ax, 5.6, y + h / 2 + 0.3, "EOS or", 7.6)
    text(ax, 5.6, y + h / 2 + 0.15, "budget", 7.6)
    ax.add_patch(FancyArrowPatch((4.2, y + h), (4.7, y + h), arrowstyle="-|>", mutation_scale=9, lw=0.9,
                                 color=INK, connectionstyle="arc3,rad=-1.6"))
    text(ax, 4.45, y + h + 0.62, "one token per step", 7.6)
    save(fig, "fig7-scheduler", png)


def fig_stream(trace, png):
    fig, ax = canvas(7.6, 2.5)
    prompts = {"req-0": "hello world", "req-1": "the quick brown", "req-2": "paged attention", "req-3": "tiny llm"}
    grid = {rid: [] for rid in prompts}
    for tick in trace["ticks"]:
        for ch in tick:
            grid[ch["request_id"]].append(ch)
    x0, cw, ch_h = 2.65, 0.5, 0.33
    for t in range(5):
        text(ax, x0 + t * cw + cw / 2, 2.38, f"tick {t + 1}", 7.8, color=MUTED)
    for r, (rid, prompt) in enumerate(prompts.items()):
        yy = 1.95 - r * (ch_h + 0.07)
        text(ax, 0.1, yy + ch_h / 2, rid, 8.2, mono=True, ha="left")
        text(ax, 0.75, yy + ch_h / 2, prompt, 8.2, mono=True, ha="left", color=MUTED)
        for t, chunk in enumerate(grid[rid]):
            fc = FILL["orange"] if chunk["finished"] else FILL["blue"]
            ax.add_patch(Rectangle((x0 + t * cw + 0.03, yy), cw - 0.06, ch_h, fc=fc, ec=EDGE, lw=0.7))
            text(ax, x0 + t * cw + cw / 2, yy + ch_h / 2, chunk["text"], 9, mono=True)
        final = "".join(c["text"] for c in grid[rid])
        arrow(ax, (x0 + 5 * cw + 0.08, yy + ch_h / 2), (x0 + 5 * cw + 0.45, yy + ch_h / 2))
        text(ax, x0 + 5 * cw + 0.55, yy + ch_h / 2, final, 9, mono=True, ha="left")
    ax.add_patch(Rectangle((5.95, 2.31), 0.15, 0.13, fc=FILL["orange"], ec=EDGE, lw=0.7))
    text(ax, 6.15, 2.38, "finished=True", 7.5, mono=True, ha="left")
    first = grid["req-0"][0]
    sample = "{" + ", ".join(f"'{k}': {v!r}" for k, v in first.items()) + "}"
    text(ax, 0.1, 0.3, "one chunk:", 8, ha="left", color=MUTED)
    text(ax, 0.9, 0.3, sample, 7.8, mono=True, ha="left")
    save(fig, "fig8-stream", png)


def fig_sampling(png):
    raw = np.array([[2.0, 1.0, 0.1, -1.0, 3.0]])
    tempered = mi.apply_temperature(raw, 0.8)
    top_k = mi.top_k_filter(tempered, 3)
    top_p = mi.top_p_filter(top_k, 0.9)
    probs = mi.stable_softmax(top_p)
    stages = [(raw[0], "(a) logits"), (tempered[0], r"(b) $\div$ 0.8 (temperature)"),
              (top_k[0], "(c) top-k, k = 3"), (top_p[0], "(d) top-p, p = 0.9"), (probs[0], "(e) softmax")]
    fig, axes = plt.subplots(1, 5, figsize=(7.6, 2.35))
    fig.subplots_adjust(left=0.05, right=0.99, top=0.93, bottom=0.31, wspace=0.42)
    for ax, (values, title) in zip(axes, stages):
        is_prob = title.endswith("softmax")
        ids = np.arange(5)
        for i, v in zip(ids, values):
            if np.isfinite(v):
                colour = ORANGE if (is_prob and v == values.max()) else BLUE
                ax.bar(i, v, 0.7, color=colour)
                offset = 0.03 if is_prob else (0.15 if v >= 0 else -0.5)
                label = "$0$" if is_prob and v == 0 else f"${v:.2f}$"
                ax.text(i, v + offset, label, ha="center", size=fs(6.5))
            else:
                ax.bar(i, -0.6, 0.7, color=FILL["gray"], hatch="////", edgecolor="#b0b0b0", lw=0)
        masked = [i for i, v in enumerate(values) if not np.isfinite(v)]
        if masked:
            ax.text(np.mean(masked), -0.95, r"$-\infty$", ha="center", size=fs(7))
        ax.axhline(0, color=EDGE, lw=0.8)
        ax.set_xticks(ids)
        ax.set_ylim((0, 1.08) if is_prob else (-2.4, 4.6))
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("token id", size=fs(7.5), labelpad=1)
        ax.tick_params(labelsize=fs(7))
        ax.text(0.5, -0.44, title, transform=ax.transAxes, ha="center", size=fs(8.2))
    save(fig, "fig9-sampling", png)


def fig_metrics(png):
    report, steps = benchmark_trace()
    rids = sorted(steps)
    fig = plt.figure(figsize=(7.6, 2.15))
    ax = fig.add_axes((0.1, 0.27, 0.56, 0.66))
    for r, rid in enumerate(rids):
        ax.plot([0], [r], "o", mfc="white", mec=INK, ms=5.5)
        ax.plot(steps[rid][:-1], [r] * (len(steps[rid]) - 1), "o", color=BLUE, ms=5.5)
        ax.plot(steps[rid][-1:], [r], "s", color=ORANGE, ms=5.5)
    ax.set_yticks(range(len(rids)), rids, family="monospace")
    ax.set_ylim(len(rids) - 0.4, -0.9)
    ax.set_xticks(range(0, 6))
    ax.set_xlabel("decode step (the benchmark's clock)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.annotate("", (1, -0.45), (0, -0.45), arrowprops=dict(arrowstyle="<->", lw=0.7, shrinkA=0, shrinkB=0))
    ax.text(0.5, -0.62, f"TTFT = {report['ttft'][rids[0]]:.0f} step", ha="center", size=fs(7.6))
    ax.annotate("", (3, 0.55), (2, 0.55), arrowprops=dict(arrowstyle="<->", lw=0.7, shrinkA=0, shrinkB=0))
    ax.text(2.5, 0.42, f"ITL = {report['itl'][rids[1]]:.0f} step", ha="center", size=fs(7.6))
    tput = report["throughput"]
    lines = [(f"{tput['total_tokens']} tokens in {report['total_time']:.0f} steps", INK, False),
             (f"= {tput['tokens_per_second']:.0f} tokens per step", INK, False),
             ("the report calls this", MUTED, False),
             ("tokens_per_second", MUTED, True)]
    for i, (line, colour, mono) in enumerate(lines):
        fig.text(0.7, 0.8 - i * 0.12, line, size=fs(8.2 if i < 2 else 7.6, mono), color=colour,
                 family="monospace" if mono else "serif")
    fig.text(0.7, 0.24, "open circle: submit, dot: token,", size=fs(7.6), color=MUTED)
    fig.text(0.7, 0.12, "square: last token", size=fs(7.6), color=MUTED)
    save(fig, "fig10-metrics", png)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--png", help="also write PNG previews to this folder")
    args = parser.parse_args()
    if args.png:
        Path(args.png).mkdir(parents=True, exist_ok=True)
    trace = trace_demo()
    fig_overview(trace, args.png)
    fig_code_map(args.png)
    fig_journey(trace, args.png)
    fig_kv_cache(args.png)
    fig_paged(trace, args.png)
    fig_batching(args.png)
    fig_scheduler(args.png)
    fig_stream(trace, args.png)
    fig_sampling(args.png)
    fig_metrics(args.png)
    print(f"wrote {len(list(IMG.glob('fig*.svg')))} figures to {IMG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
