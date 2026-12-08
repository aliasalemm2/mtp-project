# Final paper source (IEEE conference format)

- `main.tex`: the paper, `\documentclass[conference]{IEEEtran}`
- `figures/`: the three figures (built by `scripts/make_figures.py` from `results/phase2`)

## Compile
**Overleaf (easiest):** New Project > Upload Project > upload a zip of this folder > Recompile.
Overleaf already includes the official `IEEEtran` class.

**Locally:** `pdflatex main.tex` twice (needs TeX Live with the `IEEEtran` package).

`../Final_Paper.pdf` was built in an environment without the official class, using a
close IEEE-style stand-in layout. For the version you submit, recompile `main.tex`
with the official class on Overleaf.

Before submitting, fill in the team names (author block) and member contributions
(last section).
