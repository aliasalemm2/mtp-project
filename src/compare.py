"""Build the Base-vs-MTP table from results/*/results.json."""
import glob
import json
import os
import sys

out = sys.argv[1] if len(sys.argv) > 1 else "results"
rows = []
for f in sorted(glob.glob(os.path.join(out, "*", "results.json"))):
    r, name = json.load(open(f)), os.path.basename(os.path.dirname(f))
    v, t = r["val"], r["test"]
    rows.append(f"| {name} | {v['loss']:.4f} | {v['ppl']:.2f} | {v['top1']*100:.2f} | "
                f"{t['loss']:.4f} | {t['ppl']:.2f} | {t['top1']*100:.2f} | "
                f"{r['train_time_s']:.0f} | {r['peak_mem_MB']:.0f} | {r['n_params']/1e6:.1f} |")
hdr = ("| run | val loss | val PPL | val top1 % | test loss | test PPL | test top1 % "
       "| train s | peak MB | params M |\n|---|---|---|---|---|---|---|---|---|---|")
table = hdr + "\n" + "\n".join(rows)
print(table)
open(os.path.join(out, "comparison.md"), "w").write(table + "\n")
