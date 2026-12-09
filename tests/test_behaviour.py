"""Checks behind the claims the README makes.

Each test says which break it would catch.
"""

import numpy as np

from mini_infer import (
    append_to_paged_cache,
    apply_temperature,
    blocks_needed,
    build_completion_response,
    causal_attention,
    decode_tokens,
    drive_until_complete,
    encode_prompt,
    gather_kv_from_blocks,
    init_block_allocator,
    kv_blocks_in_use,
    model_decode_step,
    model_prefill,
    paged_attention_step,
    run_throughput_latency_benchmark,
    submit_request,
    top_k_filter,
    top_p_filter,
)


def step_by_step(state, params, allocator, cfg, vocab, max_steps=64):
    """Drive the server one decode step at a time; return the chunks of each step."""
    ticks = []
    for _ in range(max_steps):
        ticks.append(drive_until_complete(state, params, allocator, cfg, vocab, max_steps=1))
        if not state["running"] and not state["waiting_heap"]:
            break
    return ticks


# --- tokenizer ---------------------------------------------------------------

def test_tokenizer_round_trips_text_and_maps_unknown_characters(vocab):
    # breaks if ids shift (specials first, then sorted characters) or <bos> is lost
    ids = encode_prompt("hello world", vocab)
    assert ids == [1, 12, 9, 16, 16, 19, 4, 27, 19, 22, 16, 8]
    assert decode_tokens(ids, vocab) == "hello world"
    assert encode_prompt("h!", vocab, add_bos=False) == [12, 3]


# --- sampling ----------------------------------------------------------------

def test_temperature_scales_logits_and_zero_leaves_them_alone():
    logits = np.array([2.0, 1.0, -1.0])
    assert np.allclose(apply_temperature(logits, 0.5), [4.0, 2.0, -2.0])
    assert np.array_equal(apply_temperature(logits, 0), logits)


def test_top_k_keeps_exactly_the_k_largest_logits():
    # breaks on an off-by-one in the threshold
    logits = np.array([[2.0, 1.0, 0.1, -1.0, 3.0]])
    kept = np.isfinite(top_k_filter(logits, 3))
    assert kept.tolist() == [[True, True, False, False, True]]


def test_top_p_keeps_the_smallest_set_that_reaches_p():
    # probabilities 0.5, 0.3, 0.15, 0.05: p = 0.75 needs the first two,
    # p = 0.5 needs only the first; breaks if the token that crosses p is dropped
    logits = np.log(np.array([0.5, 0.3, 0.15, 0.05]))
    assert np.isfinite(top_p_filter(logits, 0.75)).tolist() == [True, True, False, False]
    assert np.isfinite(top_p_filter(logits, 0.5)).tolist() == [True, False, False, False]


# --- KV cache ----------------------------------------------------------------

def test_prefill_writes_one_cache_row_per_prompt_token_and_decode_adds_one(vocab, params):
    prompt = encode_prompt("hello world", vocab)
    _, cache = model_prefill(prompt, params)
    assert cache["length"] == 12
    model_decode_step(5, cache, params)
    assert cache["length"] == 13


def test_decoding_with_the_cache_matches_recomputing_from_scratch(vocab, params):
    # the KV cache's whole promise: reusing old rows gives the same logits
    prompt = encode_prompt("hello world", vocab)
    _, cache = model_prefill(prompt, params)
    cached_logits, _ = model_decode_step(5, cache, params)
    recomputed_logits, _ = model_prefill(prompt + [5], params)
    assert np.allclose(cached_logits, recomputed_logits, atol=1e-5)


# --- paged KV cache ----------------------------------------------------------

def test_blocks_needed_rounds_up_to_whole_blocks():
    assert [blocks_needed(n, 8) for n in (0, 1, 8, 12, 16, 17)] == [0, 1, 1, 2, 2, 3]


def test_paged_cache_gives_back_exactly_the_rows_written(params):
    # 13 rows in blocks of 4 spread over 4 blocks; breaks if the block or slot
    # arithmetic is off, because rows would come back scrambled
    rng = np.random.default_rng(1)
    k, v = rng.standard_normal((13, 16)), rng.standard_normal((13, 16))
    allocator = init_block_allocator(num_blocks=32, block_size=4, d_model=16)
    append_to_paged_cache(allocator, "s", k[:5], v[:5])
    append_to_paged_cache(allocator, "s", k[5:], v[5:])
    assert allocator["seq_tables"]["s"] == [31, 30, 29, 28]
    k_out, v_out = gather_kv_from_blocks(allocator, "s")
    assert np.allclose(k_out, k, atol=1e-6) and np.allclose(v_out, v, atol=1e-6)


def test_paged_attention_equals_attention_over_the_same_contiguous_rows():
    rng = np.random.default_rng(2)
    k, v, q = rng.standard_normal((11, 16)), rng.standard_normal((11, 16)), rng.standard_normal((1, 16))
    allocator = init_block_allocator(num_blocks=8, block_size=4, d_model=16)
    append_to_paged_cache(allocator, "s", k, v)
    assert np.allclose(paged_attention_step(q, allocator, "s"), causal_attention(q, k, v), atol=1e-5)


# --- the server loop ---------------------------------------------------------

def test_every_block_goes_back_once_requests_finish(vocab, params, new_server):
    allocator = init_block_allocator(32, 8, 16)
    state = new_server()
    for prompt in ["hello world", "the quick brown", "paged attention", "tiny llm"]:
        submit_request(state, prompt, 5, 0, vocab)
    drive_until_complete(state, params, allocator, {"greedy": True}, vocab, max_steps=64)
    assert len(state["completed"]) == 4
    assert kv_blocks_in_use(allocator) == {"used": 0, "free": 32, "total": 32}


def test_stream_chunks_spell_out_the_final_response(vocab, params, new_server):
    allocator = init_block_allocator(32, 8, 16)
    state = new_server()
    rid = submit_request(state, "hello world", 5, 0, vocab)
    drive_until_complete(state, params, allocator, {"greedy": True}, vocab, max_steps=64)
    chunks = state["streams"][rid]
    assert [list(c) for c in chunks[:1]] == [["request_id", "token_id", "text", "finished"]]
    assert [c["finished"] for c in chunks] == [False, False, False, False, True]
    response = build_completion_response(state, rid, vocab)
    assert "".join(c["text"] for c in chunks) == response["text"]
    assert response["finish_reason"] == "length"


def test_smaller_priority_number_is_served_first(vocab, params, new_server):
    allocator = init_block_allocator(32, 8, 16)
    state = new_server(max_running=1)
    late = submit_request(state, "tiny llm", 2, 5, vocab)
    urgent = submit_request(state, "hello world", 2, 0, vocab)
    ticks = step_by_step(state, params, allocator, {"greedy": True}, vocab)
    order = [c["request_id"] for chunks in ticks for c in chunks]
    assert order == [urgent, urgent, late, late]


def test_a_waiting_request_joins_as_soon_as_a_slot_frees_up(vocab, params, new_server):
    # continuous batching: with room for two, the third request starts the step
    # after the first one finishes, not after the whole batch drains
    allocator = init_block_allocator(32, 8, 16)
    state = new_server(max_running=2)
    a = submit_request(state, "hello", 1, 0, vocab)
    b = submit_request(state, "world", 3, 0, vocab)
    c = submit_request(state, "tiny", 3, 0, vocab)
    ticks = step_by_step(state, params, allocator, {"greedy": True}, vocab)
    who = [sorted(ch["request_id"] for ch in chunks) for chunks in ticks]
    assert who == [sorted([a, b]), sorted([b, c]), sorted([b, c]), [c]]


# --- benchmark ---------------------------------------------------------------

def test_benchmark_time_is_counted_in_decode_steps(vocab, params):
    # three prompts, five tokens each, all running at once: the first token
    # lands one step after submit, and the run takes five steps
    allocator = init_block_allocator(32, 8, 16)
    report = run_throughput_latency_benchmark(
        params, allocator, vocab, ["hello world", "tiny llm", "the quick brown"],
        {"greedy": True}, max_new_tokens=5, max_steps=64,
    )
    assert report["total_time"] == 5.0
    assert set(report["ttft"].values()) == {1.0}
    assert report["throughput"]["tokens_per_second"] == 3.0
