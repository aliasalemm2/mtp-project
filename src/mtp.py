"""Multi-Token Prediction (MTP) model + loss.

Convention: head i (i = 1..k) at position t predicts the token at t + i.
  head 1  -> next token (the ORIGINAL GPT-2 lm_head, so k=1 == plain NTP)
  head 2+ -> one of three extra-head types (chosen with `head=`):

  "parallel"          Standard MTP (Phase 1). Residual MLP on the shared hidden
                      state h_t, then the SAME (tied) unembedding as head 1
                      (independent heads, Gloeckle et al. 2024).
  "sequential"        Improved MTP (Phase 2). DeepSeek-V3 style sequential module:
                      z_t = M [LN(h_t) ; LN(E(x_{t+1}))]  ->  one causal Transformer
                      block  ->  LN  ->  shared unembedding  ->  predicts x_{t+2}.
                      For depth i >= 3 the previous depth's output is used as h and
                      the embedding of x_{t+i-1} as the token input.
  "sequential_nocond" Ablation / parameter-matched control. Exactly the same module
                      and parameter count as "sequential", but the token embedding
                      input is replaced by zeros, so the head gets NO information
                      about x_{t+1}. Any gain of "sequential" over this control comes
                      from the conditioning, not from the extra parameters.
"""
import math
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel

IGNORE = -100
HEAD_TYPES = ("parallel", "sequential", "sequential_nocond")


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


def _init_linear(m: nn.Linear, std: float = 0.02):
    nn.init.normal_(m.weight, std=std)
    if m.bias is not None:
        nn.init.zeros_(m.bias)


class ExtraHead(nn.Module):
    """Parallel head (Standard MTP): h -> h + W2 gelu(W1 LN(h))."""

    def __init__(self, d: int):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, d)
        self.fc2 = nn.Linear(d, d)
        for m in (self.fc1, self.fc2):
            _init_linear(m)

    def forward(self, h):
        return h + self.fc2(F.gelu(self.fc1(self.ln(h))))


class CausalBlock(nn.Module):
    """One pre-LayerNorm GPT-2 style Transformer block with causal self-attention.

    Written by us (not transformers' GPT2Block) so it does not depend on the
    internal API of a specific transformers version. Our blocks have no padding,
    so only the causal mask is needed.
    """

    def __init__(self, d: int, n_head: int):
        super().__init__()
        assert d % n_head == 0
        self.n_head = n_head
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.attn_out = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc = nn.Linear(d, 4 * d)
        self.mlp_out = nn.Linear(4 * d, d)
        for m in (self.qkv, self.fc):
            _init_linear(m)
        for m in (self.attn_out, self.mlp_out):  # GPT-2 scaled init of residual outputs
            _init_linear(m, 0.02 / math.sqrt(2))

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(d, dim=-1)
        q, k, v = (t.view(B, T, self.n_head, d // self.n_head).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.attn_out(a.transpose(1, 2).reshape(B, T, d))
        x = x + self.mlp_out(F.gelu(self.fc(self.ln2(x))))
        return x


class SequentialHead(nn.Module):
    """DeepSeek-V3 style MTP module (LayerNorm instead of RMSNorm, as in GPT-2)."""

    def __init__(self, d: int, n_head: int, use_token: bool = True):
        super().__init__()
        self.use_token = use_token
        self.ln_h = nn.LayerNorm(d)
        self.ln_e = nn.LayerNorm(d)          # kept in the no-cond control so params match
        self.proj = nn.Linear(2 * d, d, bias=False)   # M in R^{d x 2d}
        _init_linear(self.proj)
        self.block = CausalBlock(d, n_head)
        self.ln_out = nn.LayerNorm(d)

    def forward(self, h_prev, emb_tok):
        """h_prev: (B,T,d) previous depth's hidden state; emb_tok: (B,T,d) E(x_{t+i-1})."""
        e = self.ln_e(emb_tok) if self.use_token else torch.zeros_like(h_prev)
        z = self.proj(torch.cat([self.ln_h(h_prev), e], dim=-1))
        return self.block(z)


def shift_left(ids: torch.Tensor, s: int, pad_id: int = 0) -> torch.Tensor:
    """out[:, t] = ids[:, t + s]; the last s positions are padded with pad_id.

    Padded positions only feed predictions whose target is beyond the sequence,
    and those predictions are dropped by the loss / evaluation shifting.
    """
    if s == 0:
        return ids
    pad = ids.new_full((ids.size(0), min(s, ids.size(1))), pad_id)
    return torch.cat([ids[:, s:], pad], dim=1)


class MTPModel(nn.Module):
    def __init__(
        self,
        name: str = "gpt2",
        k: int = 1,
        weights: Sequence[float] = (1.0,),
        head: str = "parallel",
        backbone: Optional[GPT2LMHeadModel] = None,  # tests pass a tiny random GPT-2
    ):
        super().__init__()
        assert k >= 1 and len(weights) == k
        assert head in HEAD_TYPES, f"head must be one of {HEAD_TYPES}"
        self.backbone = backbone if backbone is not None else GPT2LMHeadModel.from_pretrained(name)
        self.k = k
        self.weights = list(weights)
        self.head_type = head
        cfg = self.backbone.config
        d = cfg.n_embd
        if head == "parallel":
            self.extra = nn.ModuleList([ExtraHead(d) for _ in range(k - 1)])
        else:
            use_tok = head == "sequential"
            self.extra = nn.ModuleList([SequentialHead(d, cfg.n_head, use_tok) for _ in range(k - 1)])

    def forward(self, input_ids, attention_mask=None, labels=None):
        hs = self.backbone.transformer(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state
        lm_head = self.backbone.lm_head  # tied with wte
        logits = [lm_head(hs)]
        if self.head_type == "parallel":
            logits += [lm_head(h(hs)) for h in self.extra]
        else:
            wte = self.backbone.transformer.wte   # shared (tied) token embedding
            prev = hs
            for depth, h in enumerate(self.extra, start=2):
                # head `depth` at position t predicts x_{t+depth}; it is given x_{t+depth-1}
                tok = shift_left(input_ids, depth - 1)
                prev = h(prev, wte(tok))
                logits.append(lm_head(h.ln_out(prev)))
        out = {"logits": logits}
        if labels is not None:
            out["loss"], out["per_head"] = mtp_loss(logits, labels, self.weights)
        return out
