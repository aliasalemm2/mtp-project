"""Multi-Token Prediction (MTP) model + loss.

Convention: head i (i = 1..k) at position t predicts token at t + i.
  head 1  -> next token (the ORIGINAL GPT-2 lm_head, so k=1 == plain NTP)
  head 2+ -> small residual MLP on the shared hidden state, then the SAME
             (tied) unembedding matrix as head 1  (cheap, Gloeckle-style).
"""
from typing import List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel

IGNORE = -100


def mtp_loss(
    logits_list: Sequence[torch.Tensor],  # k tensors, each (B, T, V)
    labels: torch.Tensor,                 # (B, T), IGNORE where invalid (padding)
    weights: Sequence[float],
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Weighted sum of per-head cross-entropy with correct shifting + masking.

    labels[b, t] is the token AT position t (not shifted). For head i we compare
    logits[:, t] with labels[:, t + i], so we drop the last i logits and the
    first i labels. Positions whose target is IGNORE are masked out of the mean.
    """
    assert len(logits_list) == len(weights)
    T = labels.size(1)
    total, per_head = 0.0, []
    for i, (logits, w) in enumerate(zip(logits_list, weights), start=1):
        if T <= i:  # sequence too short for this head
            per_head.append(logits.new_zeros(()))
            continue
        lg = logits[:, : T - i, :].reshape(-1, logits.size(-1)).float()
        tg = labels[:, i:].reshape(-1)
        li = F.cross_entropy(lg, tg, ignore_index=IGNORE)  # mean over valid targets
        per_head.append(li.detach())
        total = total + w * li
    return total, per_head


class ExtraHead(nn.Module):
    """Residual MLP:  h -> h + W2 gelu(W1 LN(h))."""

    def __init__(self, d: int):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, d)
        self.fc2 = nn.Linear(d, d)
        for m in (self.fc1, self.fc2):
            nn.init.normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)

    def forward(self, h):
        return h + self.fc2(F.gelu(self.fc1(self.ln(h))))


class MTPModel(nn.Module):
    def __init__(self, name: str = "gpt2", k: int = 1, weights: Sequence[float] = (1.0,)):
        super().__init__()
        assert k >= 1 and len(weights) == k
        self.backbone = GPT2LMHeadModel.from_pretrained(name)
        self.k = k
        self.weights = list(weights)
        d = self.backbone.config.n_embd
        self.extra = nn.ModuleList([ExtraHead(d) for _ in range(k - 1)])

    def forward(self, input_ids, attention_mask=None, labels=None):
        hs = self.backbone.transformer(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state
        lm_head = self.backbone.lm_head  # tied with wte
        logits = [lm_head(hs)] + [lm_head(h(hs)) for h in self.extra]
        out = {"logits": logits}
        if labels is not None:
            out["loss"], out["per_head"] = mtp_loss(logits, labels, self.weights)
        return out
