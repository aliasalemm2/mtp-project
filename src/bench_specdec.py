"""Bonus benchmark: standard greedy decoding vs speculative decoding.

Same target model, same GPU, same prompts, same decoding settings (greedy, exactly
`--max_new` new tokens, batch 1). Only the decoding method changes.

Methods
  baseline_hf      target.generate(greedy)                 (reference baseline)
  baseline_ours    our greedy loop with KV cache            (same loop style as ours)
  spec_ours_k{k}   our speculative decoding, draft length k (src/specdec.py)
  hf_assisted      target.generate(assistant_model=draft)   (Hugging Face's built-in version)

Reported per method: latency per prompt (s), throughput (new tokens/s), speedup vs
baseline_hf, peak GPU memory (MB), acceptance rate, tokens per target pass, and
output agreement with baseline_hf (exact-sequence match and token-level agreement).

Usage:  python -m src.bench_specdec --target gpt2-large --draft distilgpt2
"""
import argparse
import json
import os
import statistics as st
import time

import torch
from transformers import AutoModelForCausalLM

from .data import build_splits
from .specdec import greedy_generate, speculative_generate


def load(name, dtype, dev, ckpt=None):
    m = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    if ckpt:  # our fine-tuned Base NTP checkpoint (MTPModel state dict, keys 'backbone.*')
        sd = torch.load(ckpt, map_location="cpu", weights_only=True)
        sd = {k[len("backbone."):]: v for k, v in sd.items() if k.startswith("backbone.")}
        missing, unexpected = m.load_state_dict(sd, strict=False)
        assert not unexpected and set(missing) <= {"lm_head.weight"}, (missing, unexpected)
        m.tie_weights()
        m.to(dtype)
    return m.to(dev).eval()


def sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


def run_method(fn, prompts, warmup, dev):
    for p in prompts[:warmup]:
        fn(p)
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times, outs, stats = [], [], []
    for p in prompts:
        sync(dev)
        t0 = time.perf_counter()
        out = fn(p)
        sync(dev)
        times.append(time.perf_counter() - t0)
        if isinstance(out, tuple):
            out, s = out
            stats.append(s)
        outs.append(out[0, p.size(1):].tolist())
    mem = torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else None
    return times, outs, stats, mem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="gpt2")
    ap.add_argument("--target_ckpt", default=None, help="optional: our fine-tuned NTP model.pt")
    ap.add_argument("--label", default=None, help="name used in the output file")
    ap.add_argument("--draft", default="distilgpt2")
    ap.add_argument("--ks", type=int, nargs="+", default=[2, 4, 6])
    ap.add_argument("--n_prompts", type=int, default=50)
    ap.add_argument("--prompt_len", type=int, default=32)
    ap.add_argument("--max_new", type=int, default=128)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "fp32"])
    ap.add_argument("--no_hf", action="store_true", help="skip the HF baseline/assisted runs")
    ap.add_argument("--out", default="results/bonus")
    a = ap.parse_args()

    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if (a.dtype == "fp16" and dev == "cuda") else torch.float32
    label = a.label or a.target

    # Fixed prompts: the first prompt_len tokens of the first n_prompts WikiText-2 TEST blocks
    tok, splits = build_splits("gpt2", 256)
    prompts = [splits["test"].x[i, : a.prompt_len].unsqueeze(0).to(dev) for i in range(a.n_prompts)]
    N, eos = a.max_new, tok.eos_token_id

    target = load(a.target, dtype, dev, a.target_ckpt)
    results = {}

    def hf_greedy(p):
        return target.generate(p, do_sample=False, max_new_tokens=N, min_new_tokens=N, pad_token_id=eos)

    methods = []
    if not a.no_hf:
        methods.append(("baseline_hf", hf_greedy))
    methods.append(("baseline_ours", lambda p: greedy_generate(target, p, N)))
    for name, fn in methods:  # baselines BEFORE the draft model is loaded (fair memory)
        results[name] = run_method(fn, prompts, a.warmup, dev)

    draft = load(a.draft, dtype, dev)
    spec = [(f"spec_ours_k{k}", (lambda k: lambda p: speculative_generate(target, draft, p, N, k=k))(k)) for k in a.ks]
    if not a.no_hf:
        spec.append(("hf_assisted", lambda p: target.generate(
            p, assistant_model=draft, do_sample=False, max_new_tokens=N, min_new_tokens=N, pad_token_id=eos)))
    for name, fn in spec:
        results[name] = run_method(fn, prompts, a.warmup, dev)

    ref_name = "baseline_hf" if "baseline_hf" in results else "baseline_ours"
    ref_outs = results[ref_name][1]
    ref_lat = st.mean(results[ref_name][0])
    rows = {}
    for name, (times, outs, stats, mem) in results.items():
        lat = st.mean(times)
        exact = sum(o == r for o, r in zip(outs, ref_outs)) / len(outs)
        agree = sum(sum(x == y for x, y in zip(o, r)) for o, r in zip(outs, ref_outs)) / sum(len(r) for r in ref_outs)
        row = {"latency_s": lat, "latency_std_s": st.stdev(times), "tokens_per_s": N / lat,
               "ms_per_token": 1000 * lat / N, "speedup": ref_lat / lat, "peak_mem_MB": mem,
               "exact_match": exact, "token_agreement": agree}
        if stats:
            row["acceptance_rate"] = sum(s["accepted"] for s in stats) / sum(s["proposed"] for s in stats)
            row["tokens_per_target_call"] = st.mean(s["tokens_per_target_call"] for s in stats)
            row["target_calls"] = st.mean(s["target_calls"] for s in stats)
        rows[name] = row

    cfg = vars(a) | {"device": dev, "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
                     "dtype_used": str(dtype), "reference": ref_name,
                     "params_M": {"target": sum(p.numel() for p in target.parameters()) / 1e6,
                                  "draft": sum(p.numel() for p in draft.parameters()) / 1e6}}
    os.makedirs(a.out, exist_ok=True)
    fname = os.path.join(a.out, f"{label}_{a.dtype}.json".replace("/", "_"))
    json.dump({"config": cfg, "results": rows}, open(fname, "w"), indent=2)

    print(f"\n{label} ({cfg['params_M']['target']:.0f}M) + draft {a.draft} ({cfg['params_M']['draft']:.0f}M), "
          f"{cfg['gpu']}, {dtype}, {a.n_prompts} prompts x {N} new tokens")
    print(f"{'method':16s} {'latency s':>10s} {'tok/s':>8s} {'speedup':>8s} {'mem MB':>8s} "
          f"{'accept':>7s} {'tok/pass':>8s} {'exact':>6s} {'agree':>6s}")
    for name, r in rows.items():
        print(f"{name:16s} {r['latency_s']:10.3f} {r['tokens_per_s']:8.1f} {r['speedup']:7.2f}x "
              f"{(r['peak_mem_MB'] or 0):8.0f} {r.get('acceptance_rate', float('nan')):7.2f} "
              f"{r.get('tokens_per_target_call', float('nan')):8.2f} {r['exact_match']:6.2f} {r['token_agreement']:6.3f}")
    print("saved", fname)


if __name__ == "__main__":
    main()
