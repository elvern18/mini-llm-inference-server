import numpy as np
import pytest

from mini_infer import build_vocab

CORPUS = [
    "hello world this is a tiny llm",
    "the quick brown fox jumps over the lazy dog",
    "paged attention enables continuous batching",
]
SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]
NO_EOS = -1  # an id no token has, so only the token budget ends a request


@pytest.fixture
def vocab():
    return build_vocab(CORPUS, SPECIALS)


@pytest.fixture
def make_params(vocab):
    """Random weights with the same shapes the demo uses (16-dim model)."""

    def make(seed=0, d_model=16, max_seq_len=64):
        rng = np.random.default_rng(seed)
        size = len(vocab["id_to_token"])
        scale = 1.0 / np.sqrt(d_model)
        weights = {
            "embedding": (size, d_model),
            "Wq": (d_model, d_model),
            "Wk": (d_model, d_model),
            "Wv": (d_model, d_model),
            "Wo": (d_model, d_model),
            "W_out": (d_model, size),
        }
        params = {k: rng.standard_normal(shape) * scale for k, shape in weights.items()}
        params.update(d_model=d_model, max_seq_len=max_seq_len)
        return params

    return make


@pytest.fixture
def params(make_params):
    return make_params()


@pytest.fixture
def new_server():
    def make(max_running=4, eos_token_id=NO_EOS):
        return {
            "waiting_heap": [],
            "running": [],
            "next_request_id": 0,
            "completed": {},
            "streams": {},
            "eos_token_id": eos_token_id,
            "max_running": max_running,
        }

    return make
