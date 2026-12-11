# Fusion Architecture vs. Training Strategy in Brain Tumor Segmentation with Missing MRI Modalities

Code for the LODI student research project (SRC FU HCM Fall 2026).

A controlled 3 × 2 factorial study on BraTS 2020: three fusion strategies
(early, late = multi-encoder mean, adaptive = learned masked-softmax weights) ×
training with / without modality dropout, identical 2D U-Net backbone, 5 seeds,
evaluation on all 15 non-empty MRI modality subsets (Dice, HD95, cost).

## Files
| File | Purpose |
|---|---|
| `lodi_brats_missing_modality.ipynb` | Kaggle notebook: preprocessing, models, training, evaluation (one run per fusion × dropout × seed) |
| `split.json` | Fixed case-level train/val/test split (258/37/74, stratified by grade, seed 2026) used by all runs |
| `analyze_results.py` | Merges `results/` folders from several notebook versions and produces all tables, figures and LaTeX tables |
| `table*.csv`, `fig*.png` | Aggregated tables and figures (mean over seeds) |

## Reproduce
1. On Kaggle, create a notebook from `lodi_brats_missing_modality.ipynb`, add the BraTS 2020 training data (NIfTI) as input, enable a GPU (T4).
2. Run once with `PILOT = True` (smoke test), then set `PILOT = False`, choose `SEEDS`, and *Save & Run All*. Keep `EPOCHS = 10`, `BATCH = 32`, `IMG = 128`.
3. Download each version's output and run
   `python analyze_results.py <output_dir_1> <output_dir_2> ... <out_dir>`

## Data
BraTS 2020 must be obtained under the organizers' terms of use; it is not redistributed here.
Please cite Menze et al. (2015), Bakas et al. (2017) and Bakas et al. (2018).

## Requirements
Python 3, PyTorch, nibabel, numpy, pandas, scipy, matplotlib (all preinstalled on Kaggle).
