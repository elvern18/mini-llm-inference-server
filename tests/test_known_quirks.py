"""Known quirks, written as tests of what *should* happen.

They are marked as expected failures, so the suite stays green while the
quirks are still there. They're strict: if one starts passing (someone fixed
the quirk), pytest flags it so the README can be updated too.
"""

import numpy as np
import pytest

from mini_infer import (
    drive_until_complete,
    encode_prompt,
    generate_single_sequence,
    init_block_allocator,
    make_request,
    priority_queue_pop,
    priority_queue_push,
    run_continuous_batching,
    submit_request,
)

NO_EOS = -1  # no token has this id, so only the budget ends a request


@pytest.mark.xfail(strict=True, reason=(
    "sequence_decode_step keeps top_p_filter's result in `probs`, "
    "then overwrites it with softmax of the unfiltered logits"
))
def test_top_p_is_applied_on_the_single_request_path(vocab, params):
    # with a tiny p only the most likely token survives, so every seed
    # should produce the same output
    prompt = encode_prompt("hello world", vocab)
    outputs = set()
    for seed in range(5):
        request = make_request("r", prompt, 6, {"temperature": 1.0, "top_p": 1e-9})
        outputs.add(tuple(generate_single_sequence(request, params, NO_EOS, np.random.default_rng(seed))))
    assert len(outputs) == 1


@pytest.mark.xfail(strict=True, reason=(
    "admission writes K/V for the whole prompt, then the first decode step "
    "feeds the last prompt token again and writes its K/V a second time"
))
def test_paged_path_gives_the_same_greedy_tokens_as_the_contiguous_path(vocab, make_params):
    params = make_params(seed=1)
    prompt = encode_prompt("hello world", vocab)
    contiguous = generate_single_sequence(make_request("r", prompt, 8, {"greedy": True}), params, NO_EOS, None)
    allocator = init_block_allocator(32, 8, 16)
    paged = run_continuous_batching(
        params, [make_request("r", prompt, 8, {})], allocator,
        {"greedy": True, "eos_token_id": NO_EOS}, max_steps=64,
    )[0]["output_ids"]
    assert paged == contiguous


@pytest.mark.xfail(strict=True, raises=RuntimeError, reason=(
    "drive_until_complete admits by prompt size and never calls preempt_sequence, "
    "so a growing batch runs the pool dry and allocate_block raises OOM"
))
def test_server_preempts_instead_of_crashing_when_blocks_run_out(vocab, params, new_server):
    allocator = init_block_allocator(num_blocks=4, block_size=4, d_model=16)
    state = new_server()
    for prompt in ["hello", "tiny", "fox", "dog"]:
        submit_request(state, prompt, 12, 0, vocab)
    drive_until_complete(state, params, allocator, {"greedy": True}, vocab, max_steps=64)
    assert len(state["completed"]) == 4


@pytest.mark.xfail(strict=True, raises=TypeError, reason=(
    "the tie-breaker is len(heap), which repeats once something has been popped, "
    "so two equal entries make heapq compare the request dicts"
))
def test_equal_priorities_still_work_after_a_pop():
    heap = []
    priority_queue_push(heap, 0, {"request_id": "A"})
    priority_queue_push(heap, 0, {"request_id": "B"})
    priority_queue_pop(heap)
    priority_queue_push(heap, 0, {"request_id": "C"})
    assert [priority_queue_pop(heap)["request_id"] for _ in range(2)] == ["B", "C"]
