"""One request at a time, then a static batch.

A request becomes a sequence state (prompt, cache, generated tokens) that is
decoded until it hits EOS or its token budget. static_batch_generate steps a
fixed group of sequences together. Deep-ML steps 26-33.
"""

import numpy as np

from .sampling import (
    apply_temperature,
    greedy_select,
    sample_from_probs,
    stable_softmax,
    top_k_filter,
    top_p_filter,
)
from .transformer import model_decode_step, model_prefill


# Step 26 - make_request
def make_request(request_id: int, prompt_token_ids: list[int], max_new_tokens: int, sampling_params: dict):
    """
    packages a single inference request into a dictionary record. 
    The returned dict must carry the request id, 
    the prompt token ids (as a fresh list copy so later mutation of the caller's list does not leak in), 
    the max new tokens budget, 
    and the sampling parameters dict. 

    Keys must be exactly 'request_id', 'prompt_token_ids', 'max_new_tokens', and 'sampling_params'.
    """

    return {
        "request_id": request_id,
        "prompt_token_ids": prompt_token_ids.copy(),
        "max_new_tokens": max_new_tokens,
        "sampling_params": sampling_params
    }


# Step 27 - init_sequence_state
def init_sequence_state(request, params):
    """
    Bootstraps one inference sequence by running model prefill on the prompt 
    and packaging the resulting per-sequence state. 

    The returned dict must hold the request id, 
    the original prompt token ids, 
    an empty generated token list, 
    the KV cache produced by prefill, 
    the logits for the next-token decision, 
    a done flag, 
    and the sampling configuration. 

    Downstream decode helpers will read from this dict and mutate it in place each step.
    """

    logits, cache = model_prefill(request['prompt_token_ids'], params)

    state = {
        "request_id": request['request_id'],
        "prompt_token_ids": request['prompt_token_ids'].copy(),
        "max_new_tokens": request['max_new_tokens'],
        "sampling_params": request['sampling_params'].copy()
    }

    state['last_logits'] = logits
    state['cache'] = cache 
    state['done'] = False 
    state['generated'] = [] 

    return state


# Step 28 - sequence_decode_step
def sequence_decode_step(state, params, rng):
    """
    The sequence state dict has keys cache (KV cache), 
    last_logits (1D logits array for the next token), 
    generated (list of produced token ids), 
    request (carrying sampling_params), and status. 

    Your job is to pick the next token from last_logits according to the sampling params, 
    run one decode step to refresh the cache and logits, and append the new token to generated. 

    Sampling params may include greedy (bool), temperature (float), top_k (int), and top_p (float). 
    Return (next_token_id, state).
    """



    logits = state['last_logits']
    sampling_params = (
            state.get("sampling_params")
            or state.get("request", {}).get("sampling_params")
            or {}
        )

    greedy = sampling_params.get("greedy", False)
    temperature = sampling_params.get("temperature", None)
    top_k = sampling_params.get("top_k", None)
    top_p = sampling_params.get("top_p", None)

    if temperature:
        logits = apply_temperature(logits, temperature)

    if top_k: 
        logits = top_k_filter(logits, top_k)

    if top_p:
        probs = top_p_filter(logits, top_p)

    probs = stable_softmax(logits)

    if greedy:
        token_id = int(greedy_select(probs))
    else:
        token_id = int(sample_from_probs(probs, rng))

    next_logits, cache = model_decode_step(token_id, state['cache'], params)

    state['last_logits'] = next_logits 
    state['generated'].append(token_id)

    return (token_id, state)


# Step 29 - is_sequence_done
def is_sequence_done(state, eos_token_id):
    """
    Given a sequence state dict (with at least a generated list of token ids and a max_new_tokens budget) 
    and an EOS token id, return True if generation should stop, otherwise False. 

    Stop when the number of generated tokens has reached the budget, 
    or when the most recently generated token equals eos_token_id. 

    An empty generated list with a positive budget means the sequence has just started and is not done.
    """

    if state['max_new_tokens'] == 0:
        return True 

    return (len(state['generated']) == state['max_new_tokens']) or (
        bool(state['generated']) and state['generated'][-1] == eos_token_id
    )


# Step 30 - generate_single_sequence
def generate_single_sequence(request, params, eos_token_id, rng):
    '''
    drive end-to-end generation for one request: 
    1. initialize the per-sequence state from the prompt
    2. then keep producing tokens until the sequence is finished (EOS or the per-request budget is hit),
    3. and finally return the list of generated token ids (the prompt tokens are NOT included).

    Helpers used: init_sequence_state, sequence_decode_step, and is_sequence_done
    The returned value is a plain list[int] of the newly generated ids in the order they were produced.
    '''

    state = init_sequence_state(request, params)
    token_ids = [] 

    while not is_sequence_done(state, eos_token_id):
        token_id, state = sequence_decode_step(state, params, rng)
        token_ids.append(token_id)

    return token_ids


# Step 31 - build_batch_step_input
def build_batch_step_input(sequences):
    '''
    Given a list of sequence-state dicts (each with token_ids list, a done flag, and request_id), 
    collect the next input token id for every sequence that is still active. 

    Return a dict with active_indices (positions of active sequences in the original list, in order) 
    and input_ids (an int64 NumPy array of shape (B,) holding the last token id of each active sequence).
    '''
    active_indices = [] 
    input_ids = [] 
    for i, seq in enumerate(sequences):
        
        if seq['done']: 
            continue 
            
        last_token_id = seq['token_ids'][-1] 
        
        active_indices.append(i)
        input_ids.append(last_token_id)


    return {
        "active_indices": active_indices,
        "input_ids": np.array(input_ids, dtype = np.int64) 
    }


# Step 32 - batched_decode_step
def batched_decode_step(params, sequences, sampling_config):
    '''
    advances every active sequence in a batch by exactly one token in lockstep. 

    For each sequence whose done flag is False, 
    run a single decode forward pass on its own KV cache, 
    turn the returned logits into a sampled (or greedy) next token, 
    and append that token to seq['token_ids']. 

    Sequences already marked done must be left untouched. 
    The function mutates sequences in place and also returns it.
    '''

    batch = build_batch_step_input(sequences)

    greedy = sampling_config.get("greedy", False)
    temperature = sampling_config.get("temperature", None)
    top_k = sampling_config.get("top_k", None)
    top_p = sampling_config.get("top_p", None)
    rng = sampling_config.get('rng', None)

    for i, active_idx in enumerate(batch['active_indices']):

        input_id = batch['input_ids'][i]
        
        logits, cache = model_decode_step(input_id, sequences[active_idx]['kv_cache'], params)

        if temperature:
            logits = apply_temperature(logits, temperature)

        if top_k: 
            logits = top_k_filter(logits, top_k)

        if top_p:
            probs = top_p_filter(logits, top_p)

        probs = stable_softmax(logits)

        if greedy:
            token_id = int(greedy_select(probs))
        else:
            token_id = int(sample_from_probs(probs, rng))

        sequences[active_idx]['token_ids'].append(token_id)

    return sequences


# Step 33 - static_batch_generate
def static_batch_generate(params, requests, sampling_config, max_new_tokens):
    '''
    drive end-to-end generation across a batch of requests with synchronized decode steps. 
    
    For each request,
    run prefill to build its KV cache and obtain the first set of logits,
    then repeatedly sample 
    and feed back the next token for every still-active sequence until each one hits its per-request budget 
    or the global max_new_tokens cap. 
    
    Return one record per request with the request id 
    and the list of generated token ids (the prompt is NOT included in the output).
    '''
    states = [None] * len(requests)
    for i, req in enumerate(requests):
        state = init_sequence_state(req, params)
        states[i] = state 

    greedy = sampling_config.get("greedy", False)
    temperature = sampling_config.get("temperature", None)
    top_k = sampling_config.get("top_k", None)
    top_p = sampling_config.get("top_p", None)
    rng = sampling_config.get('rng', None)

    while True:
        is_all_seq_done = True 

        for i, state in enumerate(states):
            if state['done']: 
                continue 

            if len(state['generated']) == min(max_new_tokens, state['max_new_tokens']):
                state['done'] = True 
                continue 

            if state['generated']: 
                last_token_id = state['generated'][-1] 
                logits, cache = model_decode_step(last_token_id, state['cache'], params)
            
            else: 
                logits = state['last_logits']

            if temperature:
                logits = apply_temperature(logits, temperature)

            if top_k: 
                logits = top_k_filter(logits, top_k)

            if top_p:
                probs = top_p_filter(logits, top_p)

            probs = stable_softmax(logits)

            if greedy:
                token_id = int(greedy_select(probs))
            else:
                token_id = int(sample_from_probs(probs, rng))

            state['generated'].append(token_id)
            
            is_all_seq_done = False

        if is_all_seq_done:
            break 
    
    return [
        {
            "request_id": state['request_id'],
            "output_ids": state['generated']
        }
        for state in states 
    ]
