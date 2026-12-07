"""Build comparison tables from <out>/*/results.json.

Writes <out>/comparison.md with:
  1. one row per run
  2. one row per model (runs grouped by name, seeds averaged): mean ± std
Usage:  python -m src.compare results
"""
import glob
import json
import os
import re
import statistics as st
import sys

out = sys.argv[1] if len(sys.argv) > 1 else "results"


def get(r, split, key):
    return r[split].get(key)


def fmt(vals, scale=1.0, nd=2):
    vals = [v * scale for v in vals if v is not None]
    if not vals:
        return "-"
    if len(vals) == 1:
        return f"{vals[0]:.{nd}f}"
    return f"{st.mean(vals):.{nd}f} ± {st.stdev(vals):.{nd}f}"


runs = {}
for f in sorted(glob.glob(os.path.join(out, "*", "results.json"))):
    name = os.path.basename(os.path.dirname(f))
    runs[name] = json.load(open(f))

# 1. per run
hdr1 = ("| run | val loss | val PPL | val top1 % | test PPL | test top1 % | val head2 top1 % "
        "| train s | peak MB | params M |\n|---|---|---|---|---|---|---|---|---|---|")
rows1 = []
for name, r in runs.items():
    h2 = get(r, "val", "head2_top1")
    rows1.append(
        f"| {name} | {r['val']['loss']:.4f} | {r['val']['ppl']:.2f} | {r['val']['top1']*100:.2f} | "
        f"{r['test']['ppl']:.2f} | {r['test']['top1']*100:.2f} | "
        f"{'-' if h2 is None else f'{h2*100:.2f}'} | {r['train_time_s']:.0f} | "
        f"{r['peak_mem_MB'] or 0:.0f} | {r['n_params']/1e6:.2f} |")

# 2. grouped by model name (strip the _seedN suffix)
groups = {}
for name, r in runs.items():
    groups.setdefault(re.sub(r"_seed\d+$", "", name), []).append(r)
hdr2 = ("| model | seeds | val loss | val PPL | val top1 % | test loss | test PPL | test top1 % "
        "| val head2 top1 % | test head2 top1 % | train s | peak MB | params M |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|")
rows2 = []
for g, rs in groups.items():
    c = lambda s, k: [get(r, s, k) for r in rs]  # noqa: E731
    rows2.append(
        f"| {g} | {len(rs)} | {fmt(c('val', 'loss'), nd=4)} | {fmt(c('val', 'ppl'))} | "
        f"{fmt(c('val', 'top1'), 100)} | {fmt(c('test', 'loss'), nd=4)} | {fmt(c('test', 'ppl'))} | "
        f"{fmt(c('test', 'top1'), 100)} | {fmt(c('val', 'head2_top1'), 100)} | "
        f"{fmt(c('test', 'head2_top1'), 100)} | {fmt([r['train_time_s'] for r in rs], nd=0)} | "
        f"{fmt([r['peak_mem_MB'] for r in rs], nd=0)} | {rs[0]['n_params']/1e6:.2f} |")

text = ("## Per run\n\n" + hdr1 + "\n" + "\n".join(rows1) +
        "\n\n## Per model (mean ± std over seeds)\n\n" + hdr2 + "\n" + "\n".join(rows2) + "\n")
print(text)
open(os.path.join(out, "comparison.md"), "w").write(text)
