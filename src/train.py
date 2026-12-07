"""Train Base NTP (k=1), Standard MTP or Improved MTP under an identical budget.

Usage (from repo root):
  python -m src.train --name ntp      --k 1 --seed 0
  python -m src.train --name mtp2     --k 2 --weights 1.0 0.5 --head parallel   --seed 0
  python -m src.train --name seqmtp2  --k 2 --weights 1.0 0.5 --head sequential --seed 0
  python -m src.train --name nocond2  --k 2 --weights 1.0 0.5 --head sequential_nocond --seed 0
"""
import argparse
import json
import os
import random
import time

import platform

import datasets
import numpy as np
import torch
import transformers

from .data import build_splits, make_loader
from .evaluate import evaluate
from .mtp import HEAD_TYPES, MTPModel


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--k", type=int, default=1)
    p.add_argument("--weights", type=float, nargs="+", default=None)
    p.add_argument("--head", default="parallel", choices=HEAD_TYPES)  # extra-head type (k>=2)
    p.add_argument("--model", default="gpt2")
    p.add_argument("--block_size", type=int, default=256)
    # Defaults = the exact settings used for all reported runs (Colab T4, 16 GB).
    # On a smaller GPU use e.g. --batch_size 4 --accum 4 (same effective batch 16,
    # but peak memory will differ from the reported table).
    p.add_argument("--batch_size", type=int, default=16)    # micro-batch
    p.add_argument("--accum", type=int, default=1)          # effective batch = batch_size*accum = 16
    p.add_argument("--eval_batch_size", type=int, default=16)
    p.add_argument("--max_steps", type=int, default=1500)   # SAME budget for all models
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--eval_every", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results")
    p.add_argument("--no_ckpt", action="store_true")      # do not save model.pt
    p.add_argument("--skip_done", action="store_true")    # skip if results.json exists
    a = p.parse_args()
    a.weights = a.weights or [1.0] + [0.5] * (a.k - 1)
    assert len(a.weights) == a.k

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(a.seed)
    run_dir = os.path.join(a.out, f"{a.name}_seed{a.seed}")
    if a.skip_done and os.path.exists(os.path.join(run_dir, "results.json")):
        print("SKIP (already done):", run_dir)
        return
    os.makedirs(run_dir, exist_ok=True)
    cfg = vars(a) | {
        "device": dev, "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__, "datasets": datasets.__version__},
    }
    json.dump(cfg, open(os.path.join(run_dir, "config.json"), "w"), indent=2)

    _, ds = build_splits(a.model, a.block_size)
    tr = make_loader(ds["train"], a.batch_size, True, a.seed)
    va = make_loader(ds["validation"], a.eval_batch_size, False, 0)
    te = make_loader(ds["test"], a.eval_batch_size, False, 0)

    model = MTPModel(a.model, a.k, a.weights, head=a.head).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * max(0.0, 1 - s / a.max_steps))
    scaler = torch.cuda.amp.GradScaler(enabled=dev == "cuda")

    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    log, step, t0 = [], 0, time.time()
    train_time = 0.0
    micro = 0
    opt.zero_grad(set_to_none=True)
    while step < a.max_steps:
        for b in tr:
            if step >= a.max_steps:
                break
            model.train()
            ts = time.time()
            ids, am, lab = (b[k].to(dev) for k in ("input_ids", "attention_mask", "labels"))
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                out = model(ids, am, lab)
            scaler.scale(out["loss"] / a.accum).backward()
            micro += 1
            if micro % a.accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if dev == "cuda":
                    torch.cuda.synchronize()
                train_time += time.time() - ts
                if step % 50 == 0:
                    rec = {"step": step, "train_loss": out["loss"].item(),
                           "head_losses": [h.item() for h in out["per_head"]]}
                    if step % a.eval_every == 0:
                        rec["val"] = evaluate(model, va, dev)
                    log.append(rec)
                    print(rec, flush=True)
            else:
                if dev == "cuda":
                    torch.cuda.synchronize()
                train_time += time.time() - ts

    peak = torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else None
    final = {
        "val": evaluate(model, va, dev), "test": evaluate(model, te, dev),
        "train_time_s": train_time, "peak_mem_MB": peak,
        "n_params": n_params, "steps": step,
    }
    json.dump(log, open(os.path.join(run_dir, "train_log.json"), "w"), indent=1)
    json.dump(final, open(os.path.join(run_dir, "results.json"), "w"), indent=2)
    if not a.no_ckpt:
        torch.save(model.state_dict(), os.path.join(run_dir, "model.pt"))
    print("FINAL", json.dumps(final, indent=2))


if __name__ == "__main__":
    main()
