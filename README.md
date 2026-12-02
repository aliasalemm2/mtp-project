# MTP on GPT-2 (AIE417 Phase 1)

Base NTP vs Standard MTP (k=2), GPT-2 small (124M) fine-tuned on WikiText-2-raw.
Both models use the same data splits, tokenizer, starting point (pretrained `gpt2`),
step budget and evaluation code.

## Paper
Phase 1 draft research paper: [`paper/Phase1_Draft_Paper.pdf`](paper/Phase1_Draft_Paper.pdf) (Word source: [`paper/Phase1_Draft_Paper.docx`](paper/Phase1_Draft_Paper.docx)).

## Repository layout
```
src/data.py       data pipeline (official WikiText-2 splits, GPT-2 BPE, 256-token blocks)
src/mtp.py        MTP model wrapper + weighted, shifted, masked cross-entropy loss
src/train.py      training script (k=1 is Base NTP, k>=2 is Standard MTP)
src/evaluate.py   one shared evaluation routine for every model (head 1 metrics)
src/compare.py    builds results/comparison.md from all runs
tests/test_mtp.py unit tests: shifted targets, masking, loss weights, gradient flow
run.ipynb         the Colab notebook used for the reported runs
paper/            Phase 1 draft paper (PDF + Word source)
results/          config, training log and final metrics for every run (seeds 0, 1, 2)
```

## Reproduce (Colab T4)
The default arguments are the exact settings of the reported runs
(batch 16, no gradient accumulation, eval batch 16, 1500 steps, lr 5e-5).
```
pip install -r requirements.txt
pytest -q
for s in 0 1 2; do
  python -m src.train --name ntp  --k 1 --seed $s
  python -m src.train --name mtp2 --k 2 --weights 1.0 0.5 --seed $s
done
python -m src.compare results
```
Reported table: mean ± std over seeds 0, 1, 2 (see `results/comparison.md`).
Model checkpoints (`model.pt`) are not stored in the repo because of their size.

## Design
- Head i at position t predicts token t+i; head 1 = original tied lm_head (k=1 is exactly NTP).
- Extra heads: residual MLP on the shared hidden state + tied unembedding.
- Loss = sum_i w_i * CE_i (default w = [1, 0.5]); evaluation uses head 1 only.
- Code: MTP idea from Gloeckle et al. 2024 (reimplemented by us, original code).
