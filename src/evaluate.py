"""Single evaluation routine used by ALL models (same code => fair comparison).

Main metrics use head 1 (next-token) only. Extra heads' loss/accuracy are
reported separately as diagnostics.
"""
import math

import torch

from .mtp import IGNORE


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    k = model.k
    loss_sum = [0.0] * k
    n_tok = [0] * k
    correct1, n1 = 0, 0
    for b in loader:
        ids = b["input_ids"].to(device)
        am = b["attention_mask"].to(device)
        lab = b["labels"].to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            logits = model(ids, am)["logits"]
        T = lab.size(1)
        for i in range(1, k + 1):
            lg = logits[i - 1][:, : T - i].float()
            tg = lab[:, i:]
            mask = tg != IGNORE
            lp = torch.log_softmax(lg, -1)
            nll = -lp.gather(-1, tg.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            loss_sum[i - 1] += (nll * mask).sum().item()
            n_tok[i - 1] += mask.sum().item()
            if i == 1:
                correct1 += ((lg.argmax(-1) == tg) & mask).sum().item()
                n1 += mask.sum().item()
    res = {}
    for i in range(k):
        res[f"head{i+1}_loss"] = loss_sum[i] / n_tok[i]
    res["loss"] = res["head1_loss"]
    res["ppl"] = math.exp(res["loss"])
    res["top1"] = correct1 / n1
    return res
