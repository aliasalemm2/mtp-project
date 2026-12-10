# MTP on GPT-2 (AIE417)

Multi-Token Prediction (MTP) on GPT-2 small (124M), fine-tuned on WikiText-2-raw.
Three models are compared under the same data splits, tokenizer, starting point
(pretrained `gpt2`), step budget and evaluation code:

| Model | `--head` | What the extra head does |
|---|---|---|
| Base NTP | (k=1) | no extra head, plain next-token prediction |
| Standard MTP | `parallel` | residual MLP on the shared hidden state predicts x(t+2) |
| **Improved MTP** | `sequential` | DeepSeek-V3 style module: [LN(h_t) ; LN(E(x(t+1)))] -> projection -> one causal Transformer block -> predicts x(t+2) |
| Ablation A | `sequential_nocond` | same module and parameter count, but the x(t+1) input is replaced by zeros |

## Phase 2 results (validation, mean ± std over 3 seeds)

| Model | Main-head PPL ↓ | Main top-1 % | Head-2 top-1 % (target) | Train s | Peak MB | Params M |
|---|---|---|---|---|---|---|
| Base NTP | 24.58 ± 0.02 | 41.27 | n/a | 729 | 7694 | 124.44 |
| Standard MTP | 26.18 ± 0.01 | 40.69 | 18.59 ± 0.04 | 908 | 9312 | 125.62 |
| **Improved MTP** | **24.74 ± 0.03** | 41.20 | **25.51 ± 0.02** | 936 | 9540 | 132.71 |
| Ablation A (no x(t+1)) | 24.89 ± 0.02 | 41.17 | 18.64 ± 0.02 | 933 | 9526 | 132.71 |

Full tables (incl. test set and Ablation B loss weights): [`results/phase2/comparison.md`](results/phase2/comparison.md).
The seed-2 MTP runs and Ablation B ran in a second Colab session whose T4 was about 10% faster (about 860 s instead of about 960 s), so compare training times within a seed.

## Paper
- **Final paper (Phase 2, IEEE format):** [`paper/Final_Paper.pdf`](paper/Final_Paper.pdf)
- LaTeX source: [`paper/final/`](paper/final/) (also as [`paper/Final_Paper_source_overleaf.zip`](paper/Final_Paper_source_overleaf.zip) for Overleaf)
- Phase 1 draft: [`paper/Phase1_Draft_Paper.pdf`](paper/Phase1_Draft_Paper.pdf)

## Repository layout
```
src/data.py         data pipeline (official WikiText-2 splits, GPT-2 BPE, 256-token blocks)
src/mtp.py          MTP model (parallel / sequential / sequential_nocond heads) + weighted,
                    shifted, masked cross-entropy loss
src/train.py        training script (same script and budget for every model)
src/evaluate.py     one shared evaluation routine: head-1 loss / PPL / top-1 for every model,
                    plus per-head loss and top-1 (head2_top1 = Phase 2 target metric)
src/specdec.py      BONUS: our greedy speculative decoding (draft DistilGPT2 + target GPT-2)
src/bench_specdec.py BONUS: fair baseline vs speculative benchmark (latency, tok/s, speedup, memory, agreement)
src/compare.py      builds comparison.md (per run, and mean ± std per model)
tests/test_mtp.py   unit tests: shifting, masking, weights, gradient flow, head-1 independence,
                    and for the sequential head: no future leakage, uses x(t+1),
                    parameter-matched control
run.ipynb           Phase 1 Colab notebook
bonus_speculative.ipynb   BONUS: speculative decoding benchmark + live demo (not MTP)
demo.ipynb          live demo: comparison table, loads the 3 trained models, live eval, generation, +2 predictions
phase2_runs.ipynb   Phase 2 Colab notebook: tests + all Phase 2 runs, resumable, saves to Drive
paper/              final paper (PDF + LaTeX source) and Phase 1 draft
results/phase1/     config, training log and metrics for every Phase 1 run (seeds 0, 1, 2)
results/phase2/     Phase 2 runs (14 runs) + comparison.md + figures/
scripts/make_figures.py   builds the Phase 2 figures from the result files
```

## Reproduce (Colab T4)
Open `phase2_runs.ipynb` in Colab with a T4 GPU and run all cells, or by hand:
```
pip install -r requirements.txt
pytest -q
for s in 0 1 2; do
  python -m src.train --name ntp     --k 1 --seed $s
  python -m src.train --name mtp2    --k 2 --weights 1.0 0.5 --head parallel          --seed $s
  python -m src.train --name seqmtp2 --k 2 --weights 1.0 0.5 --head sequential        --seed $s
  python -m src.train --name nocond2 --k 2 --weights 1.0 0.5 --head sequential_nocond --seed $s
done
python -m src.train --name seqmtp2_w025 --k 2 --weights 1.0 0.25 --head sequential --seed 0
python -m src.train --name seqmtp2_w1   --k 2 --weights 1.0 1.0  --head sequential --seed 0
python -m src.compare results
```
The default arguments are the exact settings of all reported runs (batch 16, no gradient
accumulation, eval batch 16, 1500 steps, lr 5e-5, 100 warmup steps, fp16 autocast).
Every run saves its config (including Python / torch / transformers / datasets versions),
training log and final metrics. Model checkpoints (`model.pt`) are not stored in the repo
because of their size.

## Design notes
- Head i at position t predicts token t+i; head 1 = original tied lm_head (k=1 is exactly NTP).
- Loss = sum_i w_i * CE_i (default w = [1, 0.5]). Main metrics always use head 1 only.
- The sequential head is given the true x(t+1) during training and evaluation (teacher
  forcing), as in DeepSeek-V3; it never sees x(t+2) or later (checked by a unit test).
- Its Transformer block is our own small causal block (not transformers' `GPT2Block`), so it
  does not depend on internals of a specific transformers version.

## Bonus: speculative decoding (not MTP)
A separate draft model (DistilGPT2) proposes k tokens and the target GPT-2 verifies them in one pass
(Leviathan et al. 2023; Chen et al. 2023). Same target, GPU, 50 WikiText-2 test prompts, greedy decoding,
128 new tokens, batch 1. `tests/test_specdec.py` proves the output equals greedy decoding.
Results on a Colab T4 (fp16, 50 prompts, 128 new tokens), draft length k = 4:

| Target | Baseline tok/s | Ours tok/s | Speedup | Acceptance | Peak MB base / ours |
|---|---|---|---|---|---|
| GPT-2 (124M) | 94.8 | 116.1 | 1.22x | 0.70 | 259 / 420 |
| GPT-2 medium (355M) | 53.2 | 79.2 | 1.49x | 0.58 | 701 / 867 |
| GPT-2 large (774M) | 35.6 | 62.8 | **1.76x** | 0.58 | 1514 / 1675 |

In float32 the output equals greedy decoding on every prompt. Full table: `results/bonus/bonus_table.md`.

## Code provenance
MTP idea from Gloeckle et al. 2024; sequential MTP module idea from DeepSeek-V3 (2024).
All code in `src/` and `tests/` is our own, written with AI assistance (Claude, Anthropic).
GPT-2 model and tokenizer: Hugging Face Transformers. Dataset: Hugging Face Datasets.
