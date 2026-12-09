"""Measuring the server: TTFT, inter-token latency, throughput, percentiles.

The clock here counts decode steps, not seconds. Deep-ML steps 47-51.
"""

import numpy as np

from .server import drive_until_complete, submit_request


# Step 47 - time_to_first_token
def time_to_first_token(events: list[dict]):
    '''
 
    Each event is a dict with keys request_id, event (one of 'submit', 'token', 'finish'), and time (float seconds)

    return ttft for each request_id 
    '''
    reqs = {}
    ttfts = {} 
    for event in events:
        if event['event'] == "submit":
            reqs[event['request_id']] = event['time']
        
        elif event['event'] == 'token':
            time_from_start = event['time'] - reqs[event['request_id']]

            if event['request_id'] not in ttfts:
                ttfts[event['request_id']] = time_from_start
            else:
                ttfts[event['request_id']] = min(ttfts[event['request_id']], time_from_start) 
    
    return ttfts


# Step 48 - inter_token_latency
def inter_token_latency(events):
    """
    Mean gap between consecutive 'token' events, per request_id.
    Timestamps are sorted per request, so out-of-order logs are handled.
    Requests with fewer than two token events map to 0.0.
    """
    token_times_by_request = {} # req_id -> [] of times 

    for event in events:
        if event["event"] != "token":
            continue
        token_times_by_request.setdefault(event["request_id"], []).append(event["time"])

    mean_latency_by_request = {}
    for request_id, token_times in token_times_by_request.items():
        sorted_times = sorted(token_times)

        if len(sorted_times) < 2:
            mean_latency_by_request[request_id] = 0.0
            continue

        total_gap = 0
        for i in range(1, len(sorted_times)):
            total_gap += sorted_times[i] - sorted_times[i - 1]

        num_gaps = len(sorted_times) - 1
        mean_latency_by_request[request_id] = total_gap / num_gaps

    return mean_latency_by_request


# Step 49 - aggregate_throughput
def aggregate_throughput(events, total_time):
    """
    Overall throughput for a benchmark run.
    Tokens = events of type 'token' or 'first_token'; requests = events of type 'finish'.
    """
    total_tokens = 0
    total_requests = 0

    for event in events:
        event_type = event["type"]

        if event_type == "token" or event_type == "first_token":
            total_tokens += 1
        elif event_type == "finish":
            total_requests += 1

    return {
        "tokens_per_second": total_tokens / total_time,
        "requests_per_second": total_requests / total_time,
        "total_tokens": total_tokens,
        "total_requests": total_requests,
    }


# Step 50 - latency_percentiles
def latency_percentiles(latencies, percentiles):
    """
    Map each requested percentile (0-100) to its latency value (linear interpolation).
    Empty input returns 0.0 for every requested percentile.
    """
    if len(latencies) == 0:
        return {float(percentile): 0.0 for percentile in percentiles}

    latency_array = np.asarray(latencies, dtype=np.float64)

    percentile_to_latency = {}
    for percentile in percentiles:
        percentile_to_latency[float(percentile)] = float(np.percentile(latency_array, percentile))

    return percentile_to_latency


# Step 51 - run_throughput_latency_benchmark
def run_throughput_latency_benchmark(params, allocator, vocab, prompts, sampling_config, max_new_tokens, max_steps):
    """
    Top-level benchmark harness: submit every prompt, drive the server one step at a time,
    timestamp every emitted chunk, and aggregate TTFT / ITL / throughput / percentiles.
    """
    server_state = {
        "waiting_heap": [],
        "running": [],
        "next_request_id": 0,
        "completed": {},
        "streams": {},
    }
    events = []
    tick = 0  # logical clock: all submits happen at tick 0, decode step n happens at tick n

    # 1) submit every prompt at priority 0, logging a submit event for each
    for prompt in prompts:
        request_id = submit_request(server_state, prompt, max_new_tokens, 0, vocab)
        events.append({
            "request_id": request_id,
            "event": "submit",
            "type": "submit",
            "time": float(tick),
        })

    # 2) drive one decode step at a time so every chunk gets its own timestamp
    seen_first_token = set()
    for _ in range(max_steps):
        step_chunks = drive_until_complete(
            server_state, params, allocator, sampling_config, vocab, max_steps=1
        )
        tick += 1

        for chunk in step_chunks:
            request_id = chunk["request_id"]

            if request_id in seen_first_token:
                token_type = "token"
            else:
                token_type = "first_token"
                seen_first_token.add(request_id)

            events.append({
                "request_id": request_id,
                "event": "token",
                "type": token_type,
                "time": float(tick),
            })

            if chunk["finished"]:
                events.append({
                    "request_id": request_id,
                    "event": "finish",
                    "type": "finish",
                    "time": float(tick),
                })

        nothing_left = not server_state["running"] and not server_state["waiting_heap"]
        stuck = not step_chunks and not server_state["running"]
        if nothing_left or stuck:
            break

    total_time = float(max(tick, 1))  # must be positive for the throughput division

    # 3) aggregate metrics
    ttft_by_request = time_to_first_token(events)
    percentiles = sampling_config.get("percentiles", [50, 90, 99])

    return {
        "ttft": ttft_by_request,
        "itl": inter_token_latency(events),
        "throughput": aggregate_throughput(events, total_time),
        "percentiles": latency_percentiles(list(ttft_by_request.values()), percentiles),
        "total_time": total_time,
    }
