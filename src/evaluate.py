"""Single evaluation routine used by ALL models (same code => fair comparison).

Main metrics (loss, ppl, top1) use head 1 (next-token) only, so every model is
compared on the same task. Extra heads' loss and top-1 accuracy are reported
separately (head{i}_loss, head{i}_top1). head2_top1 is the Phase 2 target metric.
"""
import math

import torch

from .mtp import IGNORE


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    k = model.k
    loss_sum = [0.0] * k
    correct = [0] * k
    n_tok = [0] * k
    for b in loader:
        ids = b["input_ids"].to(device)
        am = b["attention_mask"].to(device)
        lab = b["labels"].to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            logits = model(ids, am)["logits"]
        T = lab.size(1)
        for i in range(1, k + 1):
            if T <= i:
                continue
            lg = logits[i - 1][:, : T - i].float()   # prediction made at position t
            tg = lab[:, i:]                           # true token at t + i
            mask = tg != IGNORE
            lp = torch.log_softmax(lg, -1)
            nll = -lp.gather(-1, tg.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            loss_sum[i - 1] += (nll * mask).sum().item()
            correct[i - 1] += ((lg.argmax(-1) == tg) & mask).sum().item()
            n_tok[i - 1] += mask.sum().item()
    res = {}
    for i in range(k):
        res[f"head{i+1}_loss"] = loss_sum[i] / n_tok[i]
        res[f"head{i+1}_top1"] = correct[i] / n_tok[i]
    res["loss"] = res["head1_loss"]
    res["ppl"] = math.exp(res["loss"])
    res["top1"] = res["head1_top1"]
    return res
