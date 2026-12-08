"""Bonus tests: speculative decoding must return exactly the target's greedy output.

Run: pytest -q   (tiny random GPT-2 models in float32, no downloads)."""
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from src.specdec import greedy_generate, speculative_generate


def tiny(seed, layers=2, d=32):
    torch.manual_seed(seed)
    cfg = GPT2Config(n_layer=layers, n_head=2, n_embd=d, vocab_size=60, n_positions=128)
    return GPT2LMHeadModel(cfg).eval()


def test_our_greedy_matches_hf_generate():
    m = tiny(0)
    ids = torch.randint(0, 60, (1, 7), generator=torch.Generator().manual_seed(1))
    ours = greedy_generate(m, ids, 20)
    hf = m.generate(ids, max_new_tokens=20, do_sample=False, pad_token_id=0)
    assert torch.equal(ours, hf)


@pytest.mark.parametrize("k", [1, 2, 3, 4, 6])
@pytest.mark.parametrize("prompt_seed", [0, 1, 2])
def test_speculative_equals_greedy(k, prompt_seed):
    target, draft = tiny(0, layers=3, d=48), tiny(1)   # different models: drafts often rejected
    ids = torch.randint(0, 60, (1, 5 + prompt_seed), generator=torch.Generator().manual_seed(prompt_seed))
    ref = greedy_generate(target, ids, 25)
    out, st = speculative_generate(target, draft, ids, 25, k=k)
    assert torch.equal(out, ref)
    assert 0 <= st["accepted"] <= st["proposed"]
    assert st["target_calls"] <= 25


def test_identical_draft_accepts_everything():
    m = tiny(3)
    ids = torch.randint(0, 60, (1, 6), generator=torch.Generator().manual_seed(3))
    out, st = speculative_generate(m, m, ids, 24, k=4)
    assert torch.equal(out, greedy_generate(m, ids, 24))
    assert st["acceptance_rate"] == 1.0
    assert st["target_calls"] < 24 / 4 + 1          # about one target pass per k+1 tokens
