"""The paged KV cache.

K and V live in one shared pool of fixed-size blocks. Each sequence has a
block table that maps its positions to physical blocks, and a finished
sequence hands its blocks back to the free list. Deep-ML steps 17-25.
"""

import numpy as np

from .transformer import causal_attention


# Step 17 - blocks_needed
def blocks_needed(num_tokens, block_size):
    """
    compute num fixed-size kv blocks required to store `num_tokens` 

    paged KV cache stores tokens in equally sized blocks

    if tokens dont fill the last block exactly, that partial block still counts (internal fragmentation) 

    return 0 when they are no tokens 
    """

    if num_tokens <= 0:
        return 0 
    
    num_blocks = num_tokens // block_size

    # check if last block is partial block 
    if num_tokens % block_size:
        num_blocks += 1

    return num_blocks


# Step 18 - init_block_allocator
def init_block_allocator(num_blocks, block_size, d_model):
    """
    set up paged KV cache allocator for use across many seqs 

    The allocator pre-allocates two global zeroed storage tensors (one for key, one for values) 
    shaped `(num_blocks, block_size, d_model)`, tracks a free list of block ids
    and keeps a per-sequence table mapping seq_id to the blocks it owns and how many tokens it currently holds

    Returns:
        dict of K_blocks, V_blocks, free_list, block_size, num_blocks, d_model, and seq_tables.
    """

    K = np.zeros((num_blocks, block_size, d_model))
    V = K.copy() 

    free_list = np.arange(num_blocks).tolist()

    seq_tables = {} 

    return {
        "K_blocks": K,
        "V_blocks": V,
        "free_list": free_list,
        "block_size": block_size,
        "num_blocks": num_blocks,
        "d_model": d_model,
        "seq_tables": seq_tables
    }


# Step 19 - allocate_block
def allocate_block(allocator, seq_id):
    """
    reserve one KV block for a sequence. 
    Pop a single block id from the allocator's free list, 
    append it to that sequence's block table 
    (creating an empty list entry if the sequence has never been seen), 
    and return the allocated block id. 

    If no free blocks remain,
    raise a RuntimeError with a clear out-of-memory message. 
    The allocator dict is mutated in place.
    """
    
    if not allocator["free_list"]:
        raise RuntimeError("OOM")

    free_block_id = allocator['free_list'].pop()    

    allocator['seq_tables'].setdefault(seq_id, []).append(free_block_id)

    return free_block_id


# Step 20 - free_block
def free_block(allocator, block_id):
    """
    return a single block id back to the allocator's free list by appending `block_id` 

    Thus, this makes block_id available again for future allocations. 
    The function should mutate the allocator in place and return None.
    """

    allocator['free_list'].append(block_id)


# Step 21 - append_to_paged_cache
def append_to_paged_cache(allocator, seq_id, k_new, v_new):
    """
    write the t new key/value rows into the sequence's paged blocks, 
    allocating fresh blocks from the free list when the current block table cannot hold the new positions. 

    the function must update the sequence's running length so later attention steps know how many valid slots exist. 

    k_new and v_new have shape (t, d_model) 
    and are written into consecutive logical positions starting just after the sequence's current length. 

    track the per-sequence length under allocator['seq_lengths'][seq_id] (initialize to 0 on first call).
    """
    block_size = allocator['block_size']
    
    t, d_model = k_new.shape

    seq_lengths = allocator.setdefault("seq_lengths", {})
    cur_len = seq_lengths.get(seq_id, 0)
    new_len = cur_len + t

    # only allocate blocks beyond what the sequence already holds
    # note that we can continue to use the last existing block (to reduce internal fragmentation) 
    existing_blocks = len(allocator["seq_tables"].get(seq_id, []))
    target_blocks = blocks_needed(new_len, block_size)
    for _ in range(max(0, target_blocks - existing_blocks)):
        allocate_block(allocator, seq_id)

    block_table = allocator["seq_tables"][seq_id]

    for i in range(t):
        logical_pos = cur_len + i
        tbl_idx = logical_pos // block_size
        slot_idx = logical_pos % block_size
        phys_block_id = block_table[tbl_idx]

        allocator["K_blocks"][phys_block_id, slot_idx] = k_new[i]
        allocator["V_blocks"][phys_block_id, slot_idx] = v_new[i]

    seq_lengths[seq_id] = new_len


# Step 22 - gather_kv_from_blocks
def gather_kv_from_blocks(allocator, seq_id):
    '''
    reconstructs a contiguous view of a sequence's keys and values from its paged blocks. 
    
    Use the sequence's block table 
    (
        allocator['seq_tables'][seq_id] 
        as a list of block ids plus its length in allocator['seq_lengths'][seq_id]
    ) 
    to copy out the valid rows from K_blocks and V_blocks into two (length, d_model) arrays. 
    
    Return the pair (K, V) as np.float32 arrays. 
    This is the bridge that lets attention treat a paged cache as if it were contiguous.
    '''

    block_ids = allocator['seq_tables'][seq_id] # list 

    seq_len = allocator['seq_lengths'].get(seq_id, 0)
    d_model = allocator['d_model']
    block_size = allocator["block_size"]
    
    K = np.zeros((seq_len, d_model), dtype=np.float32)
    V = np.zeros((seq_len, d_model), dtype=np.float32)

    remaining_seq_len = seq_len
    for pos in range(seq_len): 

        tbl_idx = pos // block_size 
        slot_idx = pos % block_size
        phys_block_id = block_ids[tbl_idx]
        
        K[pos] = allocator["K_blocks"][phys_block_id, slot_idx]
        V[pos] = allocator["V_blocks"][phys_block_id, slot_idx]
    
    return K, V


# Step 23 - paged_attention_step
def paged_attention_step(q, allocator, seq_id):
    '''
    Given a single-query row q of shape (1, d_model), the allocator, and a seq_id, 
    gather that sequence's keys and values from its blocks and run scaled-dot-product attention over them. 
    
    Treat the decode step as causal: the lone query token may attend to every cached key. 
    Return the attention output as a (1, d_model) array.
    '''

    K, V = gather_kv_from_blocks(allocator, seq_id)

    return causal_attention(q, K, V, True).astype(np.float64)


# Step 24 - free_sequence_blocks
def free_sequence_blocks(allocator, seq_id):
    '''
    release every block held by the given sequence back to the allocator's free pool 
    and then remove the sequence's entry from the allocator's seq table. 

    The function mutates the allocator in place and return None. 

    Use free_block to return each block id, 
    so the free-list bookkeeping stays consistent with the rest of the paged cache code.
    '''

    if seq_id not in allocator['seq_tables']:
        return 


    block_ids = allocator['seq_tables'][seq_id]

    for block_id in block_ids:
        free_block(allocator, block_id)
    
    allocator['seq_tables'].pop(seq_id)

    if 'seq_lengths' in allocator:
        if seq_id in allocator['seq_lengths']:
            allocator['seq_lengths'].pop(seq_id)


# Step 25 - kv_blocks_in_use
def kv_blocks_in_use(allocator):
    """
    report the current paged KV allocator occupancy. 

    Return a dict with keys 'used', 'free', and 'total', 
    where total is the allocator's configured block count, 
    free is the number of blocks still on the free list, and used is total minus free. 

    This is a small accounting helper used by the scheduler to decide whether new sequences can be admitted.
    """

    free = len(allocator['free_list'])
    seq_tables = allocator['seq_tables'] 
    used = 0 

    for seq_id, block_ids in seq_tables.items():
        used += len(block_ids)

    return {
        "used": used,
        "free": free, 
        "total": used + free 
    }
