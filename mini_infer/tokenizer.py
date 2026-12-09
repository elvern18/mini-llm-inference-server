"""A character-level tokenizer.

Every character in the training sentences becomes a token, plus four special
ones: <pad>, <bos>, <eos> and <unk>. Deep-ML steps 7-9.
"""

from typing import Dict, List


# Step 7 - build_vocab
def build_vocab(corpus, special_tokens):
    
    # tokens -> int ids 
    # id-to-token list 

    special_set = set(special_tokens)
    unique_chars = sorted(
        {ch for word in corpus for ch in word if ch not in special_set}
    )

    id_to_token = list(special_tokens) + unique_chars
    token_to_id = {token: idx for idx, token in enumerate(id_to_token)}

    return {
        "token_to_id": token_to_id,
        "id_to_token": id_to_token,
    }


# Step 8 - encode_prompt
def encode_prompt(text, vocab, add_bos=True):
    """
    Note: a token is a char in this repo 

    token_to_id: Dict[char, int]
    id_to_token: List[char], where id maps to char 

    convert `text: str` to token ids  

    There are usually 2 parts to converting string to embeddings:
    1. tokenization (ie this encode_prompt func)
    2. embedding lookup: List[int] → `Tensor` of shape `(seq_len, dim)`
    each integer ID indexes into a learned matrix of shape `(vocab_size, dim)` 
    and pulls out a `dim`-dimensional vector.

    This function is only doing (1) 
    """

    token_to_id: Dict[str, int] = vocab["token_to_id"]
    id_to_token: List[str] = vocab['id_to_token']

    ids = [token_to_id["<bos>"]] if add_bos else [] 

    ids.extend([token_to_id.get(char, token_to_id["<unk>"]) for char in text]) 

    return ids


# Step 9 - decode_tokens
def decode_tokens(token_ids, vocab, skip_special=True):
    """
    Note: a token is a char in this repo 

    token_to_id: Dict[char, int]
    id_to_token: List[char], where id maps to char 

    convert `token_ids`: List[int] into original string: str
    
        (softmax)  (sample)   (decode_token)
    logits -> probs -> token_id -> string

    """

    id_to_token: List[str] = vocab['id_to_token']

    tokens = [] 
    if skip_special: 
        tokens = [
            token
            for token_id in token_ids
            if (token := id_to_token[token_id])[0] != "<"
        ]

    else:
        tokens = [id_to_token[token_id] for token_id in token_ids]

    return "".join(tokens)
