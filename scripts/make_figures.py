import json, glob, os, sys, statistics as st
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
R = sys.argv[1]; OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
C = {'ntp': '#257de0', 'mtp2': '#f47230', 'seqmtp2': '#00b894', 'nocond2': '#f2a600'}
NAME = {'ntp': 'Base NTP', 'mtp2': 'Standard MTP', 'seqmtp2': 'Improved MTP', 'nocond2': 'Ablation A (no x(t+1))'}
TXT, SEC, GRID = '#222222', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': SEC, 'axes.labelcolor': TXT,
                     'xtick.color': SEC, 'ytick.color': SEC, 'font.family': 'DejaVu Sans'})

def curves(m):
    per = []
    for f in sorted(glob.glob(f'{R}/{m}_seed[0-9]/train_log.json')):
        per.append({r['step']: r['val'] for r in json.load(open(f)) if 'val' in r})
    steps = sorted(set.intersection(*[set(p) for p in per]))
    return steps, per

# Figure 1: validation perplexity (head 1) over training, mean of 3 seeds
fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
ends = []
for m in ['ntp', 'mtp2', 'seqmtp2', 'nocond2']:
    steps, per = curves(m)
    y = [st.mean(p[s]['ppl'] for p in per) for s in steps]
    ax.plot(steps, y, color=C[m], lw=2, marker='o', ms=4, label=NAME[m])
    ends.append((y[-1], m, steps[-1]))
ends.sort()
last = None
for v, m, s in ends:  # direct labels at line ends, nudged apart
    yy = v if last is None or v - last > 0.25 else last + 0.25
    ax.text(s + 30, yy, f'{NAME[m]}  {v:.2f}', va='center', fontsize=8, color=TXT)
    last = yy
ax.set_xlim(200, 2050); ax.set_xticks(range(250, 1501, 250)); ax.set_xlabel('Training step'); ax.set_ylabel('Validation perplexity (head 1)')
ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=8, loc='upper right', bbox_to_anchor=(0.72, 1.0))
ax.set_title('Main-head perplexity during training (mean of 3 seeds, lower is better)', fontsize=10, color=TXT, loc='left')
fig.tight_layout(); fig.savefig(f'{OUT}/val_ppl_curves.png'); plt.close(fig)

# Figure 2: head-2 top-1 accuracy (target metric), validation
def h2(m):
    v = [json.load(open(f))['val']['head2_top1'] * 100 for f in sorted(glob.glob(f'{R}/{m}_seed[0-9]/results.json'))]
    return st.mean(v), (st.stdev(v) if len(v) > 1 else 0), len(v)
rows = [('mtp2', 'Standard MTP', C['mtp2']), ('nocond2', 'Ablation A\n(no x(t+1))', C['nocond2']),
        ('seqmtp2', 'Improved MTP\n(w2 = 0.5)', C['seqmtp2']),
        ('seqmtp2_w025', 'Improved MTP\nw2 = 0.25*', C['seqmtp2']), ('seqmtp2_w1', 'Improved MTP\nw2 = 1.0*', C['seqmtp2'])]
fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=200)
for i, (m, lab, col) in enumerate(rows):
    mu, sd, n = h2(m)
    ax.bar(i, mu, width=0.6, color=col, edgecolor='white', linewidth=2, hatch=None if n > 1 else '//')
    ax.text(i, mu + 0.5, f'{mu:.1f}%', ha='center', va='bottom', fontsize=9, color=TXT)
ax.set_xticks(range(len(rows)), [r[1] for r in rows], fontsize=8)
ax.set_ylabel('Head-2 top-1 accuracy (%)'); ax.set_ylim(0, 30)
ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
ax.set_title('Target metric: +2 token accuracy (validation, higher is better)', fontsize=10, color=TXT, loc='left')
fig.text(0.01, 0.01, '* single seed (0); others mean of 3 seeds, std <= 0.04 points', fontsize=7, color=SEC)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f'{OUT}/head2_top1.png'); plt.close(fig)
print('ok')
