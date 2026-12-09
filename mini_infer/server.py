"""The serving loop.

submit_request queues a prompt. drive_until_complete admits, decodes and
streams one chunk per new token until everything is finished. The last two
functions turn a finished request into a response. Deep-ML steps 42-46.
"""

import heapq

from .paged_kv import append_to_paged_cache, blocks_needed, free_sequence_blocks
from .scheduler import continuous_batch_step, priority_queue_push
from .sequence import is_sequence_done, make_request
from .tokenizer import decode_tokens, encode_prompt
from .transformer import embed_tokens, linear_projection


# Step 42 - format_stream_chunk
def format_stream_chunk(request_id, token_id, token_text, finished):
    """
    packages a single streaming token event into a chunk dict that the serving API yields back to clients. 
    The returned dict must contain exactly the keys 'request_id', 'token_id', 'text', and 'finished', 
    in that order, holding the corresponding inputs. 

    This is the unit of output that a streaming endpoint emits once per generated token.
    """

    return {
        "request_id": request_id,
        'token_id': token_id,
        'text': token_text,
        'finished': finished
    }


# Step 43 - submit_request
def submit_request(server_state, prompt, max_new_tokens, priority, vocab):
    '''
    adds a new generation request to a running mini-LLM server. 

    The function must encode the prompt, 
    build a request record, 
    and enqueue it in the waiting priority queue, 
    while also assigning and returning a fresh string request id (e.g. 'req-0', 'req-1', ...). 

    The integer counter at server_state['next_request_id'] must be bumped so subsequent calls get unique ids. 
    The request is pushed with the given numeric priority; 
    smaller priority values will be popped first by the scheduler.
    '''

    encoding = encode_prompt(prompt, vocab)
    req_id = f"req-{server_state['next_request_id']}"

    server_state['next_request_id'] += 1 
    req = make_request(req_id, encoding, max_new_tokens, {})
    priority_queue_push(server_state['waiting_heap'], priority, req)

    return req_id


# Step 44 - drive_until_complete
def drive_until_complete(server_state, params, allocator, sampling_config, vocab, max_steps):
    '''
    the server's main driver loop. 

    Repeatedly admit waiting requests, 
    decode the running batch, 
    emit a stream chunk for every newly generated token, 
    retire finished sequences (freeing their KV blocks),
    and stop when the queues are drained or max_steps is reached.

    Mutate server_state in place and return the list of new stream chunks produced during this call
    do not return the server-state dictionary. 
    An empty run (max_steps == 0, or nothing waiting/running) returns [].

    server_state uses these keys (create any that are missing, leave any extra keys untouched):
    waiting_heap: priority heap of pending request records (the same shape submit_request pushes)
    running: list of in-flight sequence dicts
    completed: dict mapping request_id to {request_id, output_ids, chunks, finish_reason}
    streams: dict mapping request_id to the ordered list of chunks so far
    max_running (optional, default 4): concurrency cap
    eos_token_id (optional): stop token; fall back to sampling_config['eos_token_id'], then -1
    The paged allocator is the separate allocator argument and already carries block_size and the free list. 
    Do not require block_size on server_state. 
    Each returned chunk must match format_stream_chunk: keys request_id, token_id, text, and finished.
    '''
    waiting_heap = server_state.setdefault("waiting_heap", [])
    running = server_state.setdefault("running", [])
    completed = server_state.setdefault("completed", {})
    streams = server_state.setdefault("streams", {})
    max_running = server_state.get("max_running", 4)

    eos_token_id = server_state.get("eos_token_id")
    if eos_token_id is None:
        eos_token_id = (sampling_config or {}).get("eos_token_id", -1)
    if eos_token_id is None:
        eos_token_id = -1

    new_chunks = []
    if max_steps <= 0:
        return new_chunks

    def retire(seq, reason):
        rid = seq["request_id"]
        completed[rid] = {
            "request_id": rid,
            "output_ids": list(seq["generated"]),
            "chunks": streams.setdefault(rid, []),
            "finish_reason": reason,
        }
        free_sequence_blocks(allocator, rid)

    for _ in range(max_steps):
        # 1) admit waiting requests (highest priority first, stop at first that doesn't fit)
        while waiting_heap and len(running) < max_running:
            req = waiting_heap[0][2]
            prompt_ids = list(req["prompt_token_ids"])
            if blocks_needed(len(prompt_ids), allocator["block_size"]) > len(allocator.get("free_list", [])):
                break
            heapq.heappop(waiting_heap)

            rid = req["request_id"]
            streams.setdefault(rid, [])
            seq = {
                "request_id": rid,
                "token_ids": prompt_ids,
                "generated": [],
                "length": len(prompt_ids),
                "done": False,
                "max_new_tokens": req["max_new_tokens"],
                "eos_token_id": eos_token_id,
            }

            if req["max_new_tokens"] <= 0 or not prompt_ids:
                seq["done"] = True
                retire(seq, "length")
                continue

            # prefill: write the prompt's K/V into the paged cache (same as step 36)
            emb = embed_tokens(prompt_ids, params["embedding"])
            append_to_paged_cache(allocator, rid,
                                  linear_projection(emb, params["Wk"]),
                                  linear_projection(emb, params["Wv"]))
            running.append(seq)
            
        # 2) decode one step
        active = [s for s in running if not s["done"]]
        continuous_batch_step(params, running, allocator, sampling_config)

        # 3) stream chunks
        for seq in active:
            tok = seq["generated"][-1]
            done = bool(seq["done"]) or is_sequence_done(seq, eos_token_id)
            seq["done"] = done
            chunk = format_stream_chunk(seq["request_id"], tok,
                                        decode_tokens([tok], vocab), done)
            streams[seq["request_id"]].append(chunk)
            new_chunks.append(chunk)

        # 4) retire finished, free KV blocks
        still_running = []
        for seq in running:
            if seq["done"]:
                hit_eos = bool(seq["generated"]) and seq["generated"][-1] == eos_token_id
                retire(seq, "eos" if hit_eos else "length")
            else:
                still_running.append(seq)
        running[:] = still_running

        if not running and not waiting_heap:
            break

    return new_chunks


# Step 45 - collect_request_output
def collect_request_output(server_state, request_id):
    """
    Fetch the finished generation record for `request_id` from server_state['completed'].
    Returns {'request_id', 'output_ids', 'chunks'} or None if there is no completed record.
    """
    record = server_state.get("completed", {}).get(request_id)
    if record is None:
        return None

    return {
        "request_id": request_id,
        "output_ids": list(record.get("output_ids", [])),
        "chunks": list(record.get("chunks", [])),
    }


# Step 46 - build_completion_response
def build_completion_response(server_state, request_id, vocab):
    """
    Assemble the final completion payload for a finished request, or None if not completed.

    Look up the completed record, decode its output token ids into a string, 
    and return a response dict with keys 'request_id', 'text', 'output_ids', and 'finish_reason'
    """
    output = collect_request_output(server_state, request_id)
    if output is None:
        return None

    # collect_request_output omits finish_reason, so read it from the raw record
    record = server_state.get("completed", {}).get(request_id, {})

    return {
        "request_id": request_id,
        "text": decode_tokens(output["output_ids"], vocab),
        "output_ids": output["output_ids"],
        "finish_reason": record.get("finish_reason", "stop"),
    }
