"""Bonus: greedy speculative decoding (Leviathan et al. 2023; Chen et al. 2023).

NOT multi-token prediction and NOT using our MTP heads: a separate, smaller
DRAFT model (DistilGPT2) proposes k tokens one by one; the TARGET model (GPT-2)
checks all k in ONE forward pass and keeps the longest prefix it agrees with,
plus one token of its own. With greedy decoding the result is exactly the
target's own greedy output (in exact arithmetic), only produced with fewer
sequential target forward passes.

Both models must share the tokenizer (DistilGPT2 and the GPT-2 family do).
Batch size 1, as in interactive generation.

Code written by the team (with AI assistance). The algorithm follows
Leviathan et al. (ICML 2023) and Chen et al. (2023); Hugging Face's built-in
`generate(assistant_model=...)` is used only as a reference in the benchmark.
"""
import torch
from transformers import DynamicCache


def _step(model, ids, cache):
    """One forward pass that extends `cache` with `ids`; returns logits (1, n, V)."""
    out = model(input_ids=ids, past_key_values=cache, use_cache=True)
    return out.logits


@torch.no_grad()
def greedy_generate(model, input_ids, max_new_tokens):
    """Plain greedy decoding with a KV cache (our baseline): one target pass per token."""
    cache = DynamicCache()
    logits = _step(model, input_ids, cache)
    nxt = logits[:, -1].argmax(-1, keepdim=True)
    out = [input_ids, nxt]
    for _ in range(max_new_tokens - 1):
        logits = _step(model, nxt, cache)
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        out.append(nxt)
    return torch.cat(out, dim=1)


@torch.no_grad()
def speculative_generate(target, draft, input_ids, max_new_tokens, k=4):
    """Greedy speculative decoding. Returns (tokens (1, L+max_new_tokens), stats).

    Invariant between rounds: both caches hold at most seq[:-1]; every token of
    `seq` not yet in a cache is fed to that model at the start of its next pass.
    """
    assert input_ids.size(0) == 1, "batch size 1"
    seq = input_ids
    total = input_ids.size(1) + max_new_tokens
    tcache, dcache = DynamicCache(), DynamicCache()
    stats = {"target_calls": 0, "draft_calls": 0, "proposed": 0, "accepted": 0}

    while seq.size(1) < total:
        k_now = min(k, total - seq.size(1))

        # 1) DRAFT: k_now greedy tokens from the small model
        inp = seq[:, dcache.get_seq_length():]
        drafts = []
        for _ in range(k_now):
            lg = _step(draft, inp, dcache)
            inp = lg[:, -1].argmax(-1, keepdim=True)
            drafts.append(inp)
            stats["draft_calls"] += 1
        drafts = torch.cat(drafts, dim=1)                          # (1, k_now)

        # 2) VERIFY: one target pass over [uncached tokens of seq] + drafts
        t_len = tcache.get_seq_length()
        lg = _step(target, torch.cat([seq[:, t_len:], drafts], dim=1), tcache)
        stats["target_calls"] += 1
        first = seq.size(1) - t_len - 1          # logits index that predicts the token after seq
        preds = lg[:, first:].argmax(-1)          # (1, k_now + 1): target's choice at each step

        # 3) ACCEPT the longest agreeing prefix, then add the target's own next token
        agree = (preds[0, :k_now] == drafts[0]).long()
        n = int(agree.cumprod(0).sum())
        new = torch.cat([drafts[:, :n], preds[:, n:n + 1]], dim=1)   # n + 1 tokens
        stats["proposed"] += k_now
        stats["accepted"] += n
        seq = torch.cat([seq, new], dim=1)

        # 4) ROLL BACK the caches past the rejected drafts
        keep = seq.size(1) - 1
        for c in (tcache, dcache):
            extra = c.get_seq_length() - keep
            if extra > 0:
                c.crop(-extra)   # negative = remove that many tokens (transformers 4.x and 5.x)

    stats["new_tokens"] = max_new_tokens
    stats["acceptance_rate"] = stats["accepted"] / max(stats["proposed"], 1)
    stats["tokens_per_target_call"] = max_new_tokens / max(stats["target_calls"], 1)
    return seq[:, :total], stats
