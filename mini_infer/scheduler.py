"""Continuous batching and scheduling.

continuous_batch_step moves every running sequence forward by one token on
top of the paged cache. The rest is the scheduler: a priority queue,
admission when there are free blocks, and preemption. Deep-ML steps 34-41.
"""

import heapq

import numpy as np

from .paged_kv import (
    append_to_paged_cache,
    blocks_needed,
    free_sequence_blocks,
    gather_kv_from_blocks,
    kv_blocks_in_use,
)
from .sampling import (
    apply_temperature,
    greedy_select,
    sample_from_probs,
    stable_softmax,
    top_k_filter,
    top_p_filter,
)
from .sequence import is_sequence_done
from .transformer import causal_attention, embed_tokens, linear_projection


# Step 34 - has_free_capacity
def has_free_capacity(allocator, required_blocks):
    '''
    return True only when the number of free blocks is at least required_blocks
    Else, return False
    '''
    return required_blocks <= len(allocator['free_list'])


# Step 35 - continuous_batch_step
def continuous_batch_step(params, running, allocator, sampling_config):
    """
    Advances every active sequence in `running` by one decoded token using the paged allocator.
    
    Each sequence carries its own block table inside the shared paged allocator, 
    so the step must project Q/K/V for the sequence's last input token, 
    write into its paged cache, attend, sample with the shared sampling_config, 
    and append the new token to that sequence's records. 
    
    Sequences already marked done are skipped, 
    and a sequence becomes done when it hits its max_new_tokens budget or emits eos_token_id. 
    
    The function mutates running and allocator in place and returns the updated running list.
    """
    greedy = sampling_config.get("greedy", False)
    temperature = sampling_config.get("temperature", None)
    top_k = sampling_config.get("top_k", None)
    top_p = sampling_config.get("top_p", None)
    rng = sampling_config.get("rng", None)
    default_eos = sampling_config.get("eos_token_id", None)

    for seq in running:
        if seq.get("done", False):
            continue

        if "token_ids" in seq and seq["token_ids"]:
            last_token_id = int(seq["token_ids"][-1])
        else:
            prompt_ids = seq.get("prompt_token_ids", [])
            gen_ids = seq.get("generated", [])
            last_token_id = int((list(prompt_ids) + list(gen_ids))[-1])

        seq_id = seq["request_id"]

        embedding = embed_tokens([last_token_id], params["embedding"])
        q = linear_projection(embedding, params["Wq"])
        k = linear_projection(embedding, params["Wk"])
        v = linear_projection(embedding, params["Wv"])

        append_to_paged_cache(allocator, seq_id, k, v)

        k_cached, v_cached = gather_kv_from_blocks(allocator, seq_id)
        attn_out = causal_attention(q, k_cached, v_cached, is_causal=True)
        hidden = linear_projection(attn_out, params["Wo"])
        logits = linear_projection(hidden[-1], params["W_out"]).astype(np.float64)

        if temperature:
            logits = apply_temperature(logits, temperature)

        if top_k:
            logits = top_k_filter(logits, top_k)

        if top_p:
            logits = top_p_filter(logits, top_p)

        probs = stable_softmax(logits)

        if greedy:
            token_id = int(greedy_select(probs))
        else:
            token_id = int(sample_from_probs(probs, rng))

        token_ids = seq.setdefault("token_ids", [])
        token_ids.append(token_id)

        generated = seq.setdefault("generated", [])
        generated.append(token_id)

        seq["length"] = len(token_ids)

        eos_token_id = seq.get("eos_token_id", default_eos)
        if "max_new_tokens" in seq and is_sequence_done(seq, eos_token_id):
            seq["done"] = True

    return running


# Step 36 - run_continuous_batching
def run_continuous_batching(params, requests, allocator, sampling_config, max_steps):
    '''
    drive the full continuous-batching generation loop

    Given a list of pending requests and a paged allocator, 
    the function should keep a running batch of in-flight sequences, 
    advance them one synchronized decode step at a time, 
    retire any sequence that hits EOS or its max_new_tokens budget, 
    and return a list of completion dicts (one per finished request) 
    with keys 'request_id' and 'output_ids'. 
    
    Sequences should be admitted from the waiting list whenever there is room, 
    and the loop must terminate when either everyone is done or max_steps decode iterations have elapsed.
    '''

    waiting = list(requests)
    running = []
    completed = []
    default_eos = sampling_config.get("eos_token_id", None)

    for _ in range(max_steps):
        still_waiting = []
        for req in waiting:
            prompt_ids = list(req["prompt_token_ids"])
            if blocks_needed(len(prompt_ids), allocator["block_size"]) > kv_blocks_in_use(allocator)["free"]:
                still_waiting.append(req)
                continue

            if prompt_ids:
                emb = embed_tokens(prompt_ids, params["embedding"])
                k = linear_projection(emb, params["Wk"])
                v = linear_projection(emb, params["Wv"])
                append_to_paged_cache(allocator, req["request_id"], k, v)

            running.append({
                "request_id": req["request_id"],
                "token_ids": prompt_ids,
                "generated": [],
                "length": len(prompt_ids),
                "done": False,
                "max_new_tokens": req["max_new_tokens"],
                "eos_token_id": req.get("eos_token_id", default_eos),
            })
        waiting = still_waiting

        if not running and not waiting:
            break

        if running:
            continuous_batch_step(params, running, allocator, sampling_config)

            still_running = []
            for seq in running:
                if is_sequence_done(seq, seq.get("eos_token_id", default_eos)):
                    completed.append({"request_id": seq["request_id"], "output_ids": list(seq["generated"])})
                    free_sequence_blocks(allocator, seq["request_id"])
                else:
                    still_running.append(seq)
            running = still_running

        if not running and not waiting:
            break

    for seq in running:
        completed.append({"request_id": seq["request_id"], "output_ids": list(seq["generated"])})
        free_sequence_blocks(allocator, seq["request_id"])

    return completed


# Step 37 - priority_queue_push
def priority_queue_push(heap, priority, request):
    '''
    insert a request onto a min-heap priority queue keyed by priority (smaller value = higher priority). 
    Each heap entry is a tuple (priority, counter, request) 
    where counter provides a stable, deterministic tie-breaker 
    so two requests with the same priority preserve their insertion order.
    '''
    heapq.heappush(heap, (priority, len(heap), request))
    return heap


# Step 38 - priority_queue_pop
def priority_queue_pop(heap):
    '''
    remove and return the request with the smallest priority value from a min-heap built with priority_queue_push
    The heap stores tuples of the form (priority, counter, request). 
    If the heap is empty, return None. Only the request payload is returned, not the priority or counter.
    '''

    if not heap:
        return None 

    priority, counter, req = heapq.heappop(heap)

    return req


# Step 39 - select_admissions
def select_admissions(waiting_heap, allocator, block_size, max_admit):
    '''
    Walk the waiting priority queue 
    and admit as many high-priority requests as the paged allocator can currently host, 
    up to max_admit
    '''
    if block_size is None:
        block_size = allocator.get("block_size", 1)

    free_blocks = len(allocator["free_list"])
    admitted = []

    while waiting_heap:
        if max_admit is not None and len(admitted) >= max_admit:
            break

        req = priority_queue_pop(waiting_heap)
        if req is None:
            break

        prompt_ids = req.get("prompt_ids") or req.get("prompt_token_ids") or []
        needed = blocks_needed(len(prompt_ids), block_size)

        if needed <= free_blocks:
            admitted.append(req)
            free_blocks -= needed
        else:
            priority_queue_push(waiting_heap, req.get("priority", 0), req)
            break

    return admitted


# Step 40 - preempt_sequence
def preempt_sequence(sequence, allocator, waiting_heap):
    """
    Evict a running sequence, free its paged KV blocks, re-enqueue a rebuilt
    request onto `waiting_heap` at its original priority, and return the request.

    The function should release every paged block held by the sequence back to the allocator 
    and re-enqueue the sequence's request onto the waiting priority queue at its original priority, 
    so the scheduler can resume it later. 
    
    Return the request dict that was pushed back. 
    The sequence dict carries the keys request_id, token_ids, block_ids, prompt_ids, max_new_tokens, and priority; 
    rebuild the request record from these fields. Both allocator and waiting_heap are mutated in place.
    """
    seq = sequence
    seq_id = seq["request_id"]
    priority = seq.get("priority", 0)

    if (
        seq.get("block_ids")
        and isinstance(allocator, dict)
        and "seq_tables" in allocator
        and seq_id not in allocator["seq_tables"]
    ):
        allocator["seq_tables"][seq_id] = list(seq["block_ids"])

    free_sequence_blocks(allocator, seq_id)

    raw_prompt = (
        seq.get("prompt_token_ids")
        if seq.get("prompt_token_ids") is not None
        else seq.get("prompt_ids", [])
    )
    prompt_tokens = list(raw_prompt)

    request = {
        "request_id": seq_id,
        "prompt_token_ids": prompt_tokens,
        "prompt_ids": list(prompt_tokens),
        "max_new_tokens": seq["max_new_tokens"],
        "priority": priority,
    }

    priority_queue_push(waiting_heap, priority, request)
    return request


# Step 41 - schedule_step
def schedule_step(waiting_heap, running, allocator, block_size, max_running):
    '''
    Given the current running batch and a waiting priority queue, 
    enforce the max_running cap by preempting excess sequences, 
    then admit as many waiting requests as the paged allocator can fit. 

    Return a dict with the updated running list and the list of newly admitted requests that still need prefi
    '''
    evicted = [] 

    while len(running) > max_running:
        evicted_seq = running.pop(-1)
        evicted_req = preempt_sequence(evicted_seq, allocator, waiting_heap) 

        evicted.append(evicted_req)

    max_admit = max(0, max_running - len(running)) 
    admitted = select_admissions(waiting_heap, allocator, block_size, max_admit) 

    return {
        'running': running,
        'newly_admitted': admitted
    }
