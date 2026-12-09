"""The model: a one-layer, attention-only transformer with a KV cache.

model_prefill runs the whole prompt at once and fills the cache.
model_decode_step feeds one new token and reuses everything already cached.
Deep-ML steps 10-16.
"""

import numpy as np

from .sampling import stable_softmax


# Step 10 - embed_tokens
def embed_tokens(token_ids, embedding_matrix):
    """
    convert seq of token ids into token embedding (dense vector representation)
    
    this is the 1st operation in the transformer forward pass 
    
    Args:
        token_ids: list[int] of size T 
        embedding_matrix: matrix of shape V x D, where V is |vocab| size 

    Returns: 
        token embedding: T x D embedding vectors 
    """

    return embedding_matrix[token_ids]


# Step 11 - linear_projection
def linear_projection(x, weight, bias=None):
    """
    applies y = x @ weight + bias, with bias optional and broadcasting over leading axes.

    Given x of shape (..., D_in), a weight of shape (D_in, D_out), 
    and an optional bias of shape (D_out,), 

    return an array of shape (..., D_out) computing y = x @ weight + bias. 
    """
    y = x @ weight
    if bias is not None: 
        y += bias 

    return y


# Step 12 - init_kv_cache
def init_kv_cache(max_seq_len, d_model):

    """
    allocates an empty contiguous KV cache for a single seq.

    Returns:
        Dictionary of K and V empty matrices of shape (max_seq_len, d_model)
        and 'length' key, which keep tracks of how many positions have been written so far 
    """
    return {
        "K": np.zeros((max_seq_len, d_model), dtype = np.float32),
        "V": np.zeros((max_seq_len, d_model), dtype = np.float32),
        "length": 0 
    }


# Step 13 - append_kv
def append_kv(cache, k_new, v_new):
    """
    write new key and value rows into a contiguous KV cache

    Args:   
        cache: {
            "K": np.array((max_seq_len, d_model), dtype = np.float32),
            "V": np.array((max_seq_len, d_model), dtype = np.float32),
            "length": 0 
        }
        k_new, v_new: np.array of (t, d_model) shape 

    Returns:
        new_cache: same Dict format as `cache` arg
    """

    t, d_model = k_new.shape
    start = cache["length"]
    end = start + t

    max_len, cache_d_model = cache["K"].shape
    if end > max_len:
        raise ValueError(
            f"KV cache overflow: cannot append {t} rows starting at {start} "
            f"into cache of max length {max_len}."
        )

    cache["K"][start:end] = k_new
    cache["V"][start:end] = v_new
    cache["length"] = end
    return cache


# Step 14 - causal_attention
def causal_attention(q, k, v, is_causal=True):
    """
    given query, key, and value matrices of shape (Tq, D) and (Tk, D), 
    compute scaled dot-product attention and return the attended output of shape (Tq, D). 

    when is_causal=True, 
    position i in the queries must not attend to keys at positions j > i + (Tk - Tq) 
    (so the standard causal mask applies when Tq == Tk, 
    and a single decode query Tq=1 attends to all Tk keys).

    Formula:
    softmax(qk^T / sqrt(dim)) * v 
    """

    tq, d_model = q.shape
    tk = k.shape[0]  # tk = tv 

    scores = q @ k.T / (d_model ** 0.5)
    
    if is_causal:
        # np.triu() is upper trinagle of an array, where True marks the disallowed (maskeed-out) future positions
        # hence, thee allowed attention pattern is lower triangular
        # k refers to the diagonal offset relative to the main diagonal k = 0 ,   
        mask = np.triu(np.ones((tq, tk), dtype = bool), k = tk - tq + 1)
        scores = np.where(mask, -np.inf, scores)
    
    return stable_softmax(scores) @ v


# Step 15 - model_prefill
def model_prefill(token_ids, params):
    """
    prefill pass of a tiny single-layer transformer. 
    1. embed the token_ids of shape (T,), 
    2. project them to Q, K, V with the weight matrices in params, 
    3. write the K and V rows into a freshly initialized KV cache, 
    4. run a single causal self-attention block, project the attention output with Wo, 
    5. project the LAST position's hidden state through W_out to return next-token logits. 
    
    The function returns (logits, cache) where logits has shape (V,) and cache is the populated KV cache dict.

    Wq, Wk, Wv should be d_model x d{k/q/v}
    """
    d_model = params['embedding'].shape[-1]

    embedding = embed_tokens(token_ids, params["embedding"]) # T x d_model

    q = linear_projection(embedding, params['Wq']) # (T, d_model) @ (d_model, dq) = (T, dq) 
    k = linear_projection(embedding, params['Wk'])
    v = linear_projection(embedding, params['Wv'])

    cache = init_kv_cache(params['max_seq_len'], d_model)
    cache = append_kv(cache, k, v)

    attention_score = causal_attention(q, k, v, True)
    hidden_state = linear_projection(attention_score, params["Wo"])

    logits = linear_projection(hidden_state[-1], params['W_out']) # (V,)

    return (logits.astype(np.float64), cache)


# Step 16 - model_decode_step
def model_decode_step(token_id: int, cache: dict, params: dict):
    """
    advance generation by one token using existing KV cache.

    1. embed the single incoming token_id
    2. project it to Q/K/V using the shared params
    3. update the cache in place with the new key/value row
    4. attend over every stored entry
    5. project the attention output to next-token logits

    The params dict carries the same keys used by model_prefill 
    (token embedding E, attention projections Wq/Wk/Wv/Wo, and output head W_out). 
    
    Return the logits vector of shape (V,) together with the updated cache.
    """

    embedding = embed_tokens([token_id], params['embedding'])

    q = linear_projection(embedding, params['Wq']) # (T, d_model) @ (d_model, dq) = (T, dq), but T = 1 here
    k = linear_projection(embedding, params['Wk'])
    v = linear_projection(embedding, params['Wv'])
    

    append_kv(cache, k, v)
    seq_len = cache["length"]
    attention_score = causal_attention(q, cache["K"][:seq_len], cache["V"][:seq_len], True)
    hidden_state = linear_projection(attention_score, params["Wo"])

    
    logits = linear_projection(hidden_state[-1], params['W_out']) # (V,)

    return (logits.astype(np.float64), cache)
