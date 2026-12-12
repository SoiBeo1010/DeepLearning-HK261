# Springer LNCS Report — SymDDAMFN + EAC v3 (FER2013)

This directory contains the complete **Springer LNCS** LaTeX source for the **CO3133 — Deep Learning and Applications** course report (based on the `sym-ddamfn-eac` architecture and the latest experimental results from `ablation-v3-2026-12-07`).

## File Structure

- `main.tex` — Complete English manuscript using `\documentclass[runningheads]{llncs}` and `\bibliographystyle{splncs04}` (without altering LNCS template margins or font sizes), featuring 8 tables (including official FER2013 `PrivateTest` 1-view & 10-crop benchmark results from `fer2013-sym-ddamfn-eac-effb0-160-v3-official-3seed-privatetest-2026-12-08.ipynb`) and 4 figures.
- `references.bib` — 30 verified academic references (FER2013, FERPlus, Tang 2013, Pramerdorfer & Kampel 2016, mini-Xception, Georgescu et al. 2019, Deep-Emotion, LHC-Net, ResMaskingNet, VGGNet, DDAMFN, EAC, SCN, RUL, Mitra & Liu 2004, Baddar & Ro 2016, Deep Ensembles, EfficientNet, MixConv, Coordinate Attention, CAM, MixUp, CutMix, Random Erasing, Multi-Sample Dropout, Calibration/ECE, Logit Adjustment, AdamW, Label Smoothing).
- `figures/` — 4 publication-quality figures generated directly from real experimental outputs:
  - `fig1_architecture.pdf` — `SymDDAMFN + EAC v3` architecture diagram (vector PDF).
  - `fig2_ablation_curves.pdf` — Validation $2\times 2$ ablation results and per-epoch Val NLL / ECE curves (vector PDF).
  - `fig3_test_confusion.pdf` — Row-normalized confusion matrix and per-class Precision/Recall/F1 on the test set (vector PDF).
  - `fig4_qualitative_maps.png` — Qualitative visualizations of BSD ($F_{\text{sym}}, |F_{\text{asym}}|$), Bounded DDAN Heads, and original vs. flipped Exact CAM on 4 real validation images (including one representative failure case `fear -> sad`).

## Compiling to PDF on Overleaf (Recommended)

1. Open the official **Springer Lecture Notes in Computer Science (LNCS)** template on Overleaf (which bundles `llncs.cls` and `splncs04.bst`).
2. Upload `main.tex`, `references.bib`, and the `figures/` directory (all 4 figure files), replacing `samplepaper.tex`.
3. Verify the author details (`\author`, `\institute`, emails/student IDs) at the top of `main.tex`.
4. Select the **pdfLaTeX** compiler and click **Recompile** to generate the submission PDF.

## Local Compilation (with TeX Live / MiKTeX and `llncs` installed)

```bash
cd report
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```
