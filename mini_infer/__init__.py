"""mini_infer: a small LLM inference server, built step by step.

The 51 functions come from Deep-ML's "Build a Mini LLM Inference Server"
project, one per step, grouped into eight files by the part of the project
they belong to.
"""

from .sampling import (
    apply_temperature,
    greedy_select,
    sample_from_probs,
    stable_softmax,
    top_k_filter,
    top_p_filter,
)
from .tokenizer import (
    build_vocab,
    decode_tokens,
    encode_prompt,
)
from .transformer import (
    append_kv,
    causal_attention,
    embed_tokens,
    init_kv_cache,
    linear_projection,
    model_decode_step,
    model_prefill,
)
from .paged_kv import (
    allocate_block,
    append_to_paged_cache,
    blocks_needed,
    free_block,
    free_sequence_blocks,
    gather_kv_from_blocks,
    init_block_allocator,
    kv_blocks_in_use,
    paged_attention_step,
)
from .sequence import (
    batched_decode_step,
    build_batch_step_input,
    generate_single_sequence,
    init_sequence_state,
    is_sequence_done,
    make_request,
    sequence_decode_step,
    static_batch_generate,
)
from .scheduler import (
    continuous_batch_step,
    has_free_capacity,
    preempt_sequence,
    priority_queue_pop,
    priority_queue_push,
    run_continuous_batching,
    schedule_step,
    select_admissions,
)
from .server import (
    build_completion_response,
    collect_request_output,
    drive_until_complete,
    format_stream_chunk,
    submit_request,
)
from .bench import (
    aggregate_throughput,
    inter_token_latency,
    latency_percentiles,
    run_throughput_latency_benchmark,
    time_to_first_token,
)

__all__ = [
    "stable_softmax",
    "apply_temperature",
    "top_k_filter",
    "top_p_filter",
    "sample_from_probs",
    "greedy_select",
    "build_vocab",
    "encode_prompt",
    "decode_tokens",
    "embed_tokens",
    "linear_projection",
    "init_kv_cache",
    "append_kv",
    "causal_attention",
    "model_prefill",
    "model_decode_step",
    "blocks_needed",
    "init_block_allocator",
    "allocate_block",
    "free_block",
    "append_to_paged_cache",
    "gather_kv_from_blocks",
    "paged_attention_step",
    "free_sequence_blocks",
    "kv_blocks_in_use",
    "make_request",
    "init_sequence_state",
    "sequence_decode_step",
    "is_sequence_done",
    "generate_single_sequence",
    "build_batch_step_input",
    "batched_decode_step",
    "static_batch_generate",
    "has_free_capacity",
    "continuous_batch_step",
    "run_continuous_batching",
    "priority_queue_push",
    "priority_queue_pop",
    "select_admissions",
    "preempt_sequence",
    "schedule_step",
    "format_stream_chunk",
    "submit_request",
    "drive_until_complete",
    "collect_request_output",
    "build_completion_response",
    "time_to_first_token",
    "inter_token_latency",
    "aggregate_throughput",
    "latency_percentiles",
    "run_throughput_latency_benchmark",
]
