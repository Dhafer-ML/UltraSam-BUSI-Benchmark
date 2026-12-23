# TL-UltraSam-BUSI: Data-Quality-Aware Breast Ultrasound Lesion Segmentation

Parameter-efficient adaptation, externally validated benchmarking, and automatic coarse-to-fine segmentation using UltraSam.

**Dhafer G. Honi — Doctoral School of Informatics, University of Debrecen, Hungary**

This repository is the research software and results package for the extended TL-UltraSam-BUSI study. It investigates the effect of dataset quality and duplicate-image leakage on breast ultrasound segmentation, evaluates foundation-model adaptation under a controlled protocol, and studies a fully automatic segmentation cascade that does not require ground-truth boxes at inference.

The earlier prompted benchmark is available at [UltraSam-BUSI-Benchmark](https://github.com/Dhafer-ML/UltraSam-BUSI-Benchmark). This extended package adds the data-quality analysis, same-protocol automatic baselines, a SegFormer–UltraSam cascade and quality-based referral experiments.

## Study overview

```mermaid
flowchart TD
    A["Original BUSI dataset: 780 images"] --> B["Data quality and duplicate audit"]
    B --> C["Audited cohort: 582 images"]
    C --> D["Fixed train / validation / test split"]
    D --> E["Reference-box foundation-model benchmark"]
    D --> F["Six automatic segmentation baselines"]
    E --> G["Rank-4 Q/V LoRA adaptation"]
    F --> H["Validation-selected SegFormer-B2"]
    H --> I["Predicted bounding box"]
    I --> J["UltraSam + LoRA mask refinement"]
    G --> J
    J --> K["Three-seed majority-vote ensemble"]
    K --> L["Optional second-pass refinement"]
    E --> M["BUSI and BUSI-WHU evaluation"]
    K --> M
    L --> M
    M --> N["Paired statistics, failure analysis and quality-based referral"]
```

### Main contributions

- An auditable BUSI cohort with a fixed split, duplicate-image analysis and assessment of annotation agreement.
- A controlled comparison of seven foundation-model settings, including a SAM encoder control and rank-4 query/value LoRA.
- External validation on BUSI-WHU without target-cohort fine-tuning, with prompt robustness, diagnosis-stratified analysis and paired statistical comparisons.
- Six image-only segmentation baselines trained under the same protocol.
- An automatic coarse-to-fine cascade using a validation-selected SegFormer-B2 localizer and UltraSam–LoRA refinement, followed by confidence-based referral analysis.

## Datasets and evaluation protocol

| Dataset / partition | All images | Lesion-positive images | Normal images |
|---|---:|---:|---:|
| Original BUSI | 780 | 647 | 133 |
| Audited BUSI training | 465 | 393 | 72 |
| Audited BUSI validation | 58 | 49 | 9 |
| Audited BUSI test | 59 | 50 | 9 |
| Audited BUSI total | 582 | 492 | 90 |
| BUSI-WHU external test | 927 | 927 | 0 |

The audited BUSI cohort comprises 319 benign, 173 malignant and 90 normal images. The fixed split is supplied in `busi_clean_benchmark/splits/split_seed42.csv`. The external cohort is evaluated unchanged. External grouping identifiers for 816 groups are used in the relevant original benchmark analyses; their provenance should be verified before interpreting these groups as independently established patient identifiers.

## Main results

### 1. Data-quality assessment

| Measure | Observed result |
|---|---:|
| Original images | 780 |
| Images retained after audit | 582 |
| Known duplicate pairs recovered | 230 / 237 (97.0%) |
| Identified duplicate groups | 153 |
| Median reference-mask Dice (171 lesion pairs) | 0.9199 |
| Simulated random-split test images with a training copy | 35.73% |
| Audited fixed-split test lesions with a training copy | 2.00% |

One residual duplicate group crosses the fixed partitions. The protocol is **leakage-aware, not demonstrably leakage-free**. Sensitivity analyses examine the effect of this and other residual data caveats. The controlled leakage experiment did not show a universally positive random-split Dice advantage.

### 2. Foundation-model benchmark — reference-box prompts

The following image-level Dice scores are from the archived exact-box benchmark. Ground-truth bounding boxes are supplied at inference; this is a prompted delineation task, not fully automatic segmentation.

| Method | Runs | BUSI Dice (50 lesions) | BUSI-WHU Dice (927 lesions) |
|---|---:|---:|---:|
| SAM ViT-B, zero-shot | 1 | 0.7925 | 0.8890 |
| MedSAM ViT-B, zero-shot | 1 | **0.9229** | 0.9127 |
| UltraSam, zero-shot | 1 | 0.9186 | 0.9180 |
| Frozen UltraSam | 3 | 0.9173 | 0.9169 |
| SAM encoder control | 3 | 0.9175 | 0.9037 |
| Full fine-tuning | 1 | 0.9157 | 0.9045 |
| UltraSam + Q/V LoRA (rank 4) | 3 | 0.9206 | 0.9180 |

LoRA and zero-shot UltraSam are nearly tied on the external image-level mean. The prespecified LoRA-versus-frozen comparison was not statistically significant after Holm correction in either cohort (internal p = 0.142; external p = 0.063). The study therefore does not claim that LoRA is universally superior to zero-shot models or MedSAM.

### 3. Image-only automatic segmentation

All scores below use the lesion-positive internal and external evaluation subsets. No ground-truth box is supplied as a prompt to the automatic models at inference. The six baseline rows are means across three training seeds.

| Method | BUSI Dice | BUSI-WHU Dice |
|---|---:|---:|
| U-Net / ResNet34 | 0.7573 | 0.6033 |
| U-Net++ / ResNet34 | 0.7854 | 0.6235 |
| MAnet / ResNet34 | 0.7781 | 0.6858 |
| FPN / ResNet34 | 0.7443 | 0.6157 |
| DeepLabV3+ / ResNet50 | 0.7385 | 0.5543 |
| SegFormer-B2 (mean of individual seeds) | 0.7834 | 0.7177 |
| Faster R-CNN + LoRA (alternative detector pipeline) | 0.7218 | 0.5524 |
| SegFormer-B2 (coarse probability-map ensemble) | 0.7974 | 0.7430 |
| **TL-UltraSam-Cascade (pass 1)** | **0.8274** | **0.8115** |
| TL-UltraSam-Cascade (pass 2) | 0.8257 | 0.8092 |

Pass 1 improves on the coarse ensemble by approximately **3.00 and 6.86 Dice percentage points** internally and externally, respectively. Pass 2 is slightly worse than pass 1 on both cohorts. The original paired cascade analysis uses per-image outcomes and compares pass 2 with the average direct SegFormer seed performance, not with the coarse ensemble. Its external confidence intervals are image-level.

Normal-image false-positive analysis is performed separately. The lesion-positive-only external cohort cannot establish population-screening specificity.

## Repository structure

```text
TL-UltraSam-BUSI/
├── TL_UltraSam_BUSI.ipynb          # Main study and execution controls
├── START_HERE.html                 # Offline archived report
├── START_WINDOWS.cmd               # Quick archive verification
├── RUN_NOTEBOOK_WINDOWS.cmd        # Re-execute notebook in replay mode
├── CHECK_GPU_ASSETS_WINDOWS.cmd    # Check original GPU assets
├── replay.py
├── run_notebook.py
├── check_assets.py
├── requirements_replay.txt
├── environment_ultrasam.yml
├── environment_baselines.yml
├── DATA_AND_WEIGHTS.md
├── asset_manifest.json
├── NOTICE.md
├── reference/original_benchmark/  # Original executed benchmark notebooks
├── busi_clean_benchmark/          # Fixed split and original configurations
├── results/archived/              # 34 archived aggregate artifacts
└── Advanced model/Ultrasam/
    ├── UltraSam-main/             # Study-specific source overlay
    └── TL-UltraSam_Final_Pipeline/
        ├── code/                  # Original Stages 1–9
        └── outputs_RTX3080/       # Archived aggregate results
```

### Original benchmark notebooks

| Step | Experiment |
|---|---|
| 1 | Controlled full fine-tuning |
| 2 | Frozen SAM ViT-B encoder control |
| 3 | Matched-seed frozen-encoder comparisons |
| 4 | Rank-4 Q/V LoRA, three seeds |
| 5 | Box perturbations (5%, 10%, 20%) and centre-point prompts |
| 6 | Benign/malignant subgroup analysis |
| 7 | External BUSI-WHU validation |
| 8 | Consolidated UltraSam benchmark |
| 9 | Standalone SAM and MedSAM zero-shot evaluation |
| 10 | Paired resampling, sign-flip testing, Holm correction and failure analysis |
| 12 | Alternative fully automatic Faster R-CNN prompt pipeline |

The exploratory Step 11 and later YOLO/EMGANet comparisons are excluded.

### Extended research pipeline

| Stage | Source / purpose |
|---|---|
| 1 | `s01_data_audit.py` — duplicate and cohort audit |
| 2 | `s02_mask_agreement.py` — agreement between reference masks |
| 3 | `s03_leakage_simulation.py` — expected leakage under split protocols |
| 4 | `s04_leakage_inflation.py` — controlled leakage experiment |
| 5 | `s05_sensitivity.py` — sensitivity analysis |
| 6 | `s06_same_protocol_baselines.py` — automatic segmentation baselines |
| 7 | `s07_cascade.py` — automatic coarse-to-fine cascade |
| 8 | `s08_quality_referral.py` — uncertainty and referral analysis |
| 9 | `s09_report.py` — final report and interpretation |

## Getting started

### A. Reproduce the archived tables and figures (CPU only)

Download or clone this repository. Open [START_HERE.html](START_HERE.html) to view the archived report without installing Python. On Windows, double-click `START_WINDOWS.cmd` to verify the archived snapshots using Python 3, or `RUN_NOTEBOOK_WINDOWS.cmd` to install the lightweight replay dependencies and execute the notebook.

Alternatively, from the repository root:

```bash
python -m pip install -r requirements_replay.txt
python run_notebook.py
```

For interactive Jupyter use:

```bash
python -m pip install notebook
python -m notebook
```

Open [TL_UltraSam_BUSI.ipynb](TL_UltraSam_BUSI.ipynb), keep the default controls and select **Run All**:

```python
TRAIN_MODE = False
MODE = "replay"
ULTRASAM_INFERENCE = "off"
```

This mode reconstructs the original tables and plots using 34 embedded aggregate artifacts. It does **not** load model weights, process medical images or carry out new training or inference. Existing archived results are preserved.

### B. Prepare the real GPU experiments

Follow [DATA_AND_WEIGHTS.md](DATA_AND_WEIGHTS.md) to obtain the original assets and prepare the separate UltraSam and baseline environments. The recorded UltraSam environment used Python 3.8.20, PyTorch 2.0.0 + CUDA 11.8, torchvision 0.15.1, MMCV 2.1.0, MMEngine 0.10.7, MMDetection 3.3.0 and MMPretrain 1.2.0. The baseline environment used PyTorch 2.0.0 + CUDA 11.8 and segmentation-models-pytorch 0.4.0. The supplied YAML definitions are reconstruction guides rather than verified platform-independent lockfiles.

The official upstream implementation is [CAMMA-public/UltraSam](https://github.com/CAMMA-public/UltraSam). Merge the study-specific source overlay with the appropriate original upstream version. The released UltraSam weights and original study checkpoints must be supplied separately.

Run the asset preflight from the repository root:

```bash
python check_assets.py
```

For reference-box inference with the eleven original Step-8 checkpoints, configure the main notebook in the UltraSam environment:

```python
MODE = "local"
TRAIN_MODE = False
ULTRASAM_INFERENCE = "smoke"  # two internal test images
# ULTRASAM_INFERENCE = "full"  # both lesion-positive test cohorts
```

Optional retraining is implemented for the three rank-4 LoRA runs, controlled leakage experiment and six automatic baselines. Select the corresponding `TRAIN_TARGETS` and set `BASELINE_PYTHON` for the separate baseline stack. Other historical training runs are represented by their original reference notebooks; the main notebook does not automatically regenerate every historical experiment or the complete cascade. Use the stage scripts and the original source/configuration files for those experiments.

**Validation status:** the archive was verified after fresh extraction, including 79 code-cell executions in replay mode without training. Full GPU execution of the redistributed package has not been independently validated.

## Data and model availability

- **BUSI:** Al-Dhabyani et al., *Dataset of Breast Ultrasound Images*, Data in Brief 28 (2020), 104863. [Dataset paper / DOI](https://doi.org/10.1016/j.dib.2019.104863).
- **BUSI-WHU, version 3:** [Mendeley Data / DOI](https://doi.org/10.17632/k6cpmwybk3.3).
- **Fixed split and audit catalogue:** supplied with the study code package.
- **Model weights:** see [asset_manifest.json](asset_manifest.json) and [DATA_AND_WEIGHTS.md](DATA_AND_WEIGHTS.md) for the required original assets and their expected paths. The public code archive does not contain medical images, masks, or binary model weights. Obtain authorized copies from the original sources or the study authors. No study-specific checkpoint download or archive DOI is claimed until it has been published.

## Citation

If you use this work, please cite the study using its final bibliographic details once available, and acknowledge this repository and the original [UltraSam-BUSI benchmark](https://github.com/Dhafer-ML/UltraSam-BUSI-Benchmark). Cite the relevant original models and dataset publications when using their assets.

## License and research-use statement

See [NOTICE.md](NOTICE.md). The authors must confirm the license for this extended repository before public distribution. UltraSam, SAM, MedSAM, the datasets and their respective weights remain governed by their own licensing and access conditions. This software is intended for research and reproducibility, not clinical use.
