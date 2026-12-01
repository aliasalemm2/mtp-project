"""Run:  pytest -q   (from repo root). Uses a tiny random GPT-2, no downloads."""
import torch
import pytest
from transformers import GPT2Config, GPT2LMHeadModel

from src.mtp import IGNORE, MTPModel, mtp_loss


def tiny_model(k, weights=None, monkeypatch=None):
    cfg = GPT2Config(n_layer=2, n_head=2, n_embd=32, vocab_size=50, n_positions=64)
    m = MTPModel.__new__(MTPModel)
    torch.nn.Module.__init__(m)
    from src.mtp import ExtraHead
    m.backbone = GPT2LMHeadModel(cfg)
    m.k, m.weights = k, weights or [1.0] * k
    m.extra = torch.nn.ModuleList([ExtraHead(32) for _ in range(k - 1)])
    return m


def test_shifted_targets():
    # logits are one-hot "perfect" predictions of the token at offset +i
    B, T, V, k = 2, 8, 10, 3
    labels = torch.randint(0, V, (B, T))
    logits = []
    for i in range(1, k + 1):
        lg = torch.full((B, T, V), -50.0)
        for t in range(T - i):
            lg[torch.arange(B), t, labels[:, t + i]] = 50.0
        logits.append(lg)
    loss, per = mtp_loss(logits, labels, [1.0] * k)
    assert loss.item() < 1e-4 and all(p.item() < 1e-4 for p in per)
    # shifting head 2 by the WRONG offset must give a large loss
    wrong, _ = mtp_loss([logits[1], logits[1]], labels, [1.0, 1.0])
    assert wrong.item() > 1.0


def test_k1_equals_standard_ntp_loss():
    B, T, V = 2, 8, 10
    labels = torch.randint(0, V, (B, T))
    lg = torch.randn(B, T, V)
    loss, _ = mtp_loss([lg], labels, [1.0])
    ref = torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, V), labels[:, 1:].reshape(-1))
    assert torch.allclose(loss, ref, atol=1e-6)


def test_masking_ignores_padding_and_tail():
    B, T, V = 1, 6, 10
    labels = torch.randint(0, V, (B, T))
    lg = torch.randn(B, T, V)
    base, _ = mtp_loss([lg, lg], labels, [1.0, 1.0])
    # corrupt a masked target and the last positions of the sequence
    lab2 = labels.clone(); lab2[0, 3] = IGNORE
    masked, per = mtp_loss([lg, lg], lab2, [1.0, 1.0])
    assert not torch.allclose(base, masked)
    # head 2 compares logits[t] with labels[t+2]; target idx 3 is IGNORE -> t=1 dropped
    ref2 = torch.nn.functional.cross_entropy(
        lg[0, [0, 2, 3]], torch.stack([labels[0, 2], labels[0, 4], labels[0, 5]]))
    assert torch.allclose(per[1], ref2, atol=1e-6)


def test_weights_are_applied():
    B, T, V = 2, 8, 10
    labels = torch.randint(0, V, (B, T))
    lg = [torch.randn(B, T, V), torch.randn(B, T, V)]
    _, per = mtp_loss(lg, labels, [1.0, 1.0])
    tot, _ = mtp_loss(lg, labels, [1.0, 0.5])
    assert torch.allclose(tot, per[0] + 0.5 * per[1], atol=1e-6)


def test_gradient_flow_all_params_and_heads():
    torch.manual_seed(0)
    m = tiny_model(k=3, weights=[1.0, 0.5, 0.25])
    ids = torch.randint(0, 50, (2, 16))
    out = m(ids, torch.ones_like(ids), ids.clone())
    out["loss"].backward()
    for n, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"no grad: {n}"
    # each extra head receives non-zero gradient
    for h in m.extra:
        assert sum(p.grad.abs().sum() for p in h.parameters()) > 0


def test_head1_independent_of_extra_heads():
    # main next-token head output must not depend on the extra heads
    torch.manual_seed(0)
    m = tiny_model(k=2).eval()
    ids = torch.randint(0, 50, (1, 10))
    a = m(ids)["logits"][0]
    for p in m.extra.parameters():
        torch.nn.init.normal_(p, std=1.0) if p.dim() > 1 else None
    b = m(ids)["logits"][0]
    assert torch.allclose(a, b)
