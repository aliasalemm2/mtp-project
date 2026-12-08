"""Bonus: collect results/bonus/*.json into one markdown table and one figure.
Usage: python scripts/bonus_report.py results/bonus"""
import glob, json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = sys.argv[1] if len(sys.argv) > 1 else "results/bonus"
os.makedirs(d, exist_ok=True)
runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "*.json")))]
order = {"gpt2": 0, "gpt2-medium": 1, "gpt2-large": 2}
runs.sort(key=lambda r: (order.get(r["config"]["target"], 9), r["config"]["dtype"]))
lines = ["| target (params) | dtype | method | latency s | tokens/s | speedup | peak MB | acceptance | tokens/target pass | exact match | token agreement |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
for r in runs:
    c = r["config"]; tgt = f"{c['label'] or c['target']} ({c['params_M']['target']:.0f}M)"
    for m, x in r["results"].items():
        acc = f"{x['acceptance_rate']:.2f}" if "acceptance_rate" in x else "-"
        tpp = f"{x['tokens_per_target_call']:.2f}" if "tokens_per_target_call" in x else "1.00"
        mem = f"{x['peak_mem_MB']:.0f}" if x["peak_mem_MB"] else "-"
        lines.append(f"| {tgt} | {c['dtype']} | {m} | {x['latency_s']:.3f} | {x['tokens_per_s']:.1f} | {x['speedup']:.2f}x | {mem} | {acc} | {tpp} | {x['exact_match']:.2f} | {x['token_agreement']:.3f} |")
md = "\n".join(lines)
open(os.path.join(d, "bonus_table.md"), "w").write(md + "\n")
print(md)

# figure: speedup per target model (fp16 runs), one bar per method
fp16 = [r for r in runs if r["config"]["dtype"] == "fp16"]
if fp16:
    methods = [m for m in fp16[0]["results"] if m != "baseline_hf"]
    cols = {"baseline_ours": "#9aa5b1", "spec_ours_k2": "#7cc4ab", "spec_ours_k4": "#00b894",
            "spec_ours_k6": "#00795f", "hf_assisted": "#257de0"}
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=200)
    w = 0.8 / len(methods)
    for j, m in enumerate(methods):
        xs = [i + (j - (len(methods) - 1) / 2) * w for i in range(len(fp16))]
        ys = [r["results"][m]["speedup"] for r in fp16]
        ax.bar(xs, ys, width=w * 0.92, color=cols.get(m, "#888"), label=m)
        for x, y in zip(xs, ys):
            ax.text(x, y + 0.03, f"{y:.2f}", ha="center", fontsize=6)
    ax.axhline(1.0, color="#333", lw=0.8)
    ax.set_xticks(range(len(fp16)), [f"{r['config']['label'] or r['config']['target']}\n({r['config']['params_M']['target']:.0f}M)" for r in fp16])
    ax.set_ylabel("Speedup vs HF greedy (x)")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(d, "speedup.png"))
    print("figure saved")
