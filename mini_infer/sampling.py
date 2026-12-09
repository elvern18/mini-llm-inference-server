"""Picking the next token from the model's logits.

Temperature, top-k and top-p reshape the distribution, then we either take
the argmax or draw a sample. Deep-ML steps 1-6.
"""

import numpy as np
import torch


# Step 1 - stable_softmax
def stable_softmax(logits):
    '''
    The problem with normal softmax is numerical instability when the input logits are very large or very small.

    e.g. 
    1. if logits = [10000, -10000, 0] 
    e^10000 because `inf` in fp16/bf16/fp32 
    
    2. if logits = [-1000, -1000, -100] 
    e^-1000 tends to 0, and sum of all e^logit = 0 
    when we `xp_x / exp_x.sum(dim=-1, keepdim=True)` => results in NaN.
    hence, underflow causes NaN
    
    '''
    logits = torch.tensor(logits) 
    max_logit = logits.max(dim=-1, keepdim = True).values
    exp_logit = torch.exp(logits - max_logit) 
    probs = exp_logit / exp_logit.sum(dim=-1, keepdim=True)
    return probs.numpy()


# Step 2 - apply_temperature
def apply_temperature(logits, temperature):
    """
    scale logits array by 1/temperature to sharpen / flatten next-token distribution. 
    When temperature is positive, return the scaled logits. 
    When temperature <= 0, treat this as a greedy request 
    and return the logits unchanged so downstream argmax behavior is preserved.
    """
    
    if temperature == 0:
        return logits 

    return logits / abs(temperature)


# Step 3 - top_k_filter
def top_k_filter(logits, k):
    """
    Mask logits outside the top-k per row to -inf.
    top-k per row retains their value 
    if k is >= vocab size (ie dim of row), do nothing.
    """
    
    if k >= logits.shape[-1]:
        return logits.copy()

    threshold = np.partition(logits, -k, axis=-1)[..., -k]

    return np.where(logits >= np.expand_dims(threshold, axis=-1),
                    logits,
                    -np.inf)


# Step 4 - top_p_filter
def top_p_filter(logits, p):
    """
    Given logits over a vocabulary and a probability threshold p in (0, 1], 
    keep the smallest set of tokens whose probabilities (sorted highest first) sum to at least p, 
    and mask every other entry to -inf. Works for both 1D logits of shape (V,) 
    and 2D batched logits of shape (B, V), filtering along the last axis. 
    """
    probs = stable_softmax(logits) 

    sorted_indices = np.argsort(-probs, axis=-1)
    sorted_probs = np.take_along_axis(probs, sorted_indices, axis=-1)
    cumulative_probs = np.cumsum(sorted_probs, axis=-1)

    # keep tokens until cumulative probability reaches p. sorted_keep is bool array 
    sorted_keep = cumulative_probs - sorted_probs < p

    # scatter the mask back to original token positions 
    # -> `keep` is bool array, sets `keep` values based on sorted_indices on their corresponding sorted_keep values
    # ie sorted_indices and sorted_keep are in the same order (in terms of indices)
    # then those indices in `keep` to their corresponding `sorted_keep` value 
    # this boolean array will be a mask for `logits` 
    keep = np.zeros_like(probs, dtype=bool)
    np.put_along_axis(keep, sorted_indices, sorted_keep, axis=-1)

    # mask filtered logits
    return np.where(keep, logits, -np.inf)


# Step 5 - sample_from_probs
def sample_from_probs(probs, rng):
    """
    sample a single token id from a categorical distribution `probs`.
    Args:
        `probs`: 1D numpy array of length V, whose sum(probs) = 1 
        `rng`: numpy.random.Generator 
    Returns:
        sampled index as a python int in range of [0, V) 
    """

    # rng.choice() takes in an int and samples from np.arange(n) 
    # also takes in `p` whereby they sample from that probability distribution (must sum to 1)
    
    idx = rng.choice(probs.size, p=probs)
    return int(idx)


# Step 6 - greedy_select
def greedy_select(logits):
    """
    choose index of largest logit value (and thus implicitly largest probability)
    """
    return np.argmax(logits)
