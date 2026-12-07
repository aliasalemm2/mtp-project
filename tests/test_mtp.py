"""Run:  pytest -q   (from repo root). Uses a tiny random GPT-2, no downloads."""
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from src.mtp import IGNORE, MTPModel, mtp_loss, shift_left


def tiny_model(k, weights=None, head="parallel"):
    cfg = GPT2Config(n_layer=2, n_head=2, n_embd=32, vocab_size=50, n_positions=64)
    return MTPModel(k=k, weights=weights or [1.0] * k, head=head, backbone=GPT2LMHeadModel(cfg))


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
    with torch.no_grad():
        for p in m.extra.parameters():
            if p.dim() > 1:
                torch.nn.init.normal_(p, std=1.0)
    b = m(ids)["logits"][0]
    assert torch.allclose(a, b)


# --------------------------------------------------------------------------
# Phase 2: sequential MTP head (Improved MTP) and its no-cond control
# --------------------------------------------------------------------------

def test_shift_left():
    ids = torch.tensor([[1, 2, 3, 4]])
    assert shift_left(ids, 1).tolist() == [[2, 3, 4, 0]]
    assert shift_left(ids, 2).tolist() == [[3, 4, 0, 0]]
    assert shift_left(ids, 0).tolist() == ids.tolist()


@pytest.mark.parametrize("head", ["sequential", "sequential_nocond"])
@pytest.mark.parametrize("k", [2, 3])
def test_sequential_no_future_leak(head, k):
    """Head i at position t may use tokens up to x_{t+i-1} (teacher forcing) but
    never x_{t+i} or later. Changing token j must leave head i's prediction at
    every position t <= j - i unchanged (its target x_{t+i} is at or before j)."""
    torch.manual_seed(0)
    m = tiny_model(k=k, head=head).eval()
    T, j = 12, 8
    ids = torch.randint(0, 50, (1, T))
    ids2 = ids.clone()
    ids2[0, j] = (ids[0, j] + 1) % 50
    a, b = m(ids)["logits"], m(ids2)["logits"]
    for i in range(1, k + 1):
        assert torch.allclose(a[i - 1][:, : j - i + 1], b[i - 1][:, : j - i + 1], atol=1e-5), \
            f"head {i} leaks the future"


def test_sequential_uses_next_token():
    """The improved head must actually depend on x_{t+1}: changing x_{t+1} changes
    head 2 at position t. The no-cond control must NOT depend on it beyond what
    the trunk sees (the trunk at position t never sees x_{t+1})."""
    torch.manual_seed(0)
    T, t = 10, 4
    ids = torch.randint(0, 50, (1, T))
    ids2 = ids.clone()
    ids2[0, t + 1] = (ids[0, t + 1] + 1) % 50
    seq = tiny_model(k=2, head="sequential").eval()
    assert not torch.allclose(seq(ids)["logits"][1][:, t], seq(ids2)["logits"][1][:, t])
    noc = tiny_model(k=2, head="sequential_nocond").eval()
    assert torch.allclose(noc(ids)["logits"][1][:, t], noc(ids2)["logits"][1][:, t], atol=1e-6)


def test_nocond_is_parameter_matched():
    torch.manual_seed(0)
    n = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    assert n(tiny_model(k=2, head="sequential")) == n(tiny_model(k=2, head="sequential_nocond"))


def test_sequential_gradient_flow():
    torch.manual_seed(0)
    m = tiny_model(k=3, weights=[1.0, 0.5, 0.25], head="sequential")
    ids = torch.randint(0, 50, (2, 16))
    m(ids, torch.ones_like(ids), ids.clone())["loss"].backward()
    for n, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"no grad: {n}"
    for h in m.extra:
        assert sum(p.grad.abs().sum() for p in h.parameters()) > 0


@pytest.mark.parametrize("head", ["sequential", "sequential_nocond"])
def test_head1_unchanged_by_sequential_head(head):
    """Head 1 (used for the main metrics) must be identical to the plain GPT-2
    lm_head output, whatever the extra head is."""
    torch.manual_seed(0)
    m = tiny_model(k=2, head=head).eval()
    ids = torch.randint(0, 50, (2, 10))
    ref = m.backbone(input_ids=ids).logits
    assert torch.allclose(m(ids)["logits"][0], ref, atol=1e-5)

