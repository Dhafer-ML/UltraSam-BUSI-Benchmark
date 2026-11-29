# Benchmarking UltraSam Adaptation and Prompting for Breast Lesion Segmentation in Ultrasound

Code, data splits and results for the paper by **Dhafer G. Honi** and **Laszlo Szathmary** (University of Debrecen).

The study is a controlled, externally validated benchmark of the ultrasound foundation model
[UltraSam](https://github.com/CAMMA-public/UltraSam) for breast-lesion segmentation. It compares
three zero-shot models (UltraSam, SAM ViT-B, MedSAM) with four BUSI-trained settings (frozen
UltraSam, a SAM-encoder control, rank-4 query/value LoRA and full fine-tuning), evaluates every
model unchanged on the external BUSI-WHU cohort, and tests prompt robustness and a fully automatic
detector-prompted pipeline.

## Main results (exact ground-truth box prompts, Dice)

| Model | BUSI (internal, 50 lesions) | BUSI-WHU (external, 927 images) |
|---|---|---|
| UltraSam, zero-shot | 0.919 | 0.918 |
| UltraSam + LoRA (3 seeds) | 0.921 | 0.918 |
| Full fine-tuning | 0.916 | 0.905 |
| MedSAM, zero-shot | 0.923 | 0.913 |
| SAM ViT-B, zero-shot | 0.793 | 0.889 |
| Detector + LoRA (fully automatic) | 0.722 | 0.552 |

## Repository structure

```
notebooks/      Steps 1-12 of the benchmark (training, evaluation, statistics, figures)
src/            LoRA implementation for the UltraSam encoder and evaluation metrics
data_splits/    Fixed split (seed 42) and the 582-image BUSI cohort manifest
results/        Per-seed and per-image results behind all tables and figures
figures/        Figure scripts and editable figure sources
```

### Notebooks

| Step | Content |
|---|---|
| 1 | UltraSam full fine-tuning (controlled baseline) |
| 2 | SAM ViT-B encoder control (frozen encoder) |
| 3 | Matched-seed repeats: frozen UltraSam vs SAM-encoder control |
| 4 | UltraSam + LoRA (query/value, rank 4), matched seeds |
| 5 | Prompt robustness (5/10/20% box jitter, centre point) |
| 6 | Benign vs malignant subgroup analysis |
| 7 | External validation on BUSI-WHU and qualitative figure |
| 8 | Zero-shot UltraSam and consolidated benchmark |
| 9 | Standalone SAM ViT-B and MedSAM, zero-shot |
| 10 | Paired statistics (bootstrap, sign-flip, Holm) and failure analysis |
| 12 | Fully automatic pipeline with Faster R-CNN detector prompts |

Step 11 was an exploratory analysis that is not part of the final study.

## Setup

1. Clone the official UltraSam repository and download its released checkpoint:
   ```bash
   git clone https://github.com/CAMMA-public/UltraSam.git
   ```
2. Copy the files in `src/` into the root of the UltraSam repository.
3. Create and activate the environment:
   ```bash
   conda env create -f environment.yml
   conda activate ultrasam-busi
   ```
4. Set the project root used by the notebooks:
   ```bash
   # Linux / macOS
   export BUSI_PROJECT_ROOT=/path/to/project
   # Windows (PowerShell)
   $env:BUSI_PROJECT_ROOT = "C:\path\to\project"
   ```
5. Run the notebooks in order (Step 1 to Step 12).

Experiments were run with Python 3.8, PyTorch 2.0.0 (CUDA 11.8), MMEngine 0.10.7, MMCV 2.1.0,
MMDetection 3.3.0 and MMPretrain 1.2.0.

## Data

The images are not redistributed in this repository. Download them from the original sources:

- **BUSI**: Al-Dhabyani W, Gomaa M, Khaled H, Fahmy A. Dataset of breast ultrasound images.
  *Data in Brief* 28 (2020) 104863.
- **BUSI-WHU Version 3**: Mendeley Data, https://doi.org/10.17632/k6cpmwybk3.3

Use the files in `data_splits/` to reproduce the 582-image quality-audited cohort and the fixed
465/58/59 split.

## Citation

If you use this code, data splits or results, please cite our paper. Citation details are in
[`CITATION.cff`](CITATION.cff).

## License

This code is released under the [MIT License](LICENSE). UltraSam, SAM, MedSAM and the datasets
are subject to their own licenses.
