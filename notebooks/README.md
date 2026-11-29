# TL-UltraSam-BUSI — Research extension (Steps 8–15)

These eight notebooks are **additional experiments**, not replacements for the seven existing notebooks. Keep `research_common.py` beside the notebooks. All new results are written under `busi_clean_benchmark/research_extension/`. The code writes uniquely named metric/hook/adapter modules inside the installed UltraSam repository; it does not overwrite the original LoRA module. No experiment was executed in the user's GPU environment. Notebook schemas and Python syntax were checked locally; actual MMDetection/CUDA compatibility remains to be verified.

## Setup
1. Extract the archive in a dedicated folder. Open Jupyter in that folder with the same Python kernel used for Steps 1–7.
2. Default root: `C:\Users\pro\Breast cancer aldubayani models` (Windows) or `/workspace/busi_project` (RunPod, if present). For any other path set `BUSI_PROJECT_ROOT` in the first cell before importing `research_common`.
3. Keep the original COCO splits, repository and pretrained checkpoint, exact validation-best checkpoints from the previous steps, and the Step-7 external COCO and patient manifest. Do not copy a last-iteration checkpoint over a missing validation-best checkpoint. Step 8 writes a missing-file inventory; use `OVERRIDES` only for checkpoints of verified provenance.
4. First run Step 8 preflight, then try one inference job before the full matrix if needed (restrict `models` and document the subset). Requires the existing UltraSam/OpenMMLab environment; Step 11 also requires scikit-learn, Step 13 requires the compatible official `segment_anything` package and full-model checkpoints, and Step 14 requires torchvision detection ops and pretrained detector weights (download may be needed). No installation, GPU purchase or download is performed automatically by the archive itself; Step 14's detector construction may fetch its torchvision weights when run.

## Priority / dependencies

| Step | Experiment | Data / compute | Dependency |
|---|---|---|---|
| 8 | Zero-shot UltraSam, all controlled models on BUSI and BUSI-WHU | inference only | Steps 1–4, 7 outputs |
| 9 | Rank 2/8, optional Q/V/QKV, scratch and matched full FT | training; default 6 runs | existing COCO and UltraSam |
| 10 | Paired bootstrap, case failure list, efficiency | analysis only | complete Step 8 paired matrix; optional Step 9 timing |
| 11 | Three near-duplicate-grouped alternative splits | 6 training runs | retained lesion COCO |
| 12 | Independent clinician boxes | external clinician CSV + inference | Step 4 & frozen checkpoints |
| 13 | Standalone SAM and MedSAM zero-shot | inference only | official full ViT-B checkpoints |
| 14 | Automatic detector prompts including normal BUSI cases | one detector training + inference | original 582-image split CSV and data, LoRA |
| 15 | Data-quality sensitivity | verified mapping + analysis; optional training | Step 8, authoritative cohort flags |

Suggested order: 8 → 10 → 13 → 9 → 14 → 11 → 12 (if clinician available) → 15. Do not use any test set to choose hyperparameters, thresholds, or ranks. In Step 9 the default rank runs are two variants x three seeds; explicitly add other method names to `RUN_METHODS` when ready, especially `scratch_full` and `full_ft_matched`. All Step 9 variants are matched-budget comparisons, not evidence that the scratch model was optimally tuned. The Step-1 training log records runtime seed 535457133, although its folder is named seed42; the Step-2 runtime seed is 1336012186. Step 3 reuses two historical runs; recover their exact checkpoints via explicit overrides if the inferred path is incorrect.

## Interpretation safeguards
- Do not interpret additional experiments as a new segmentation architecture. LoRA is established. Experimental conclusions must follow measured outcomes; do not claim superiority without supporting comparisons.
- Original UltraSam and MedSAM may have seen BUSI or related images in pretraining. Check available training manifests and compare image hashes where possible. BUSI-WHU independence from pretraining is not proven simply by the dataset name.
- The fixed original BUSI split is 393/49/50 lesion cases; 465/58/59 includes normal cases. The three seeds do not make a new split. The repeated group split protocol is exploratory because the original BUSI test has already been used; no patient-level guarantee is possible without IDs.
- Step 8 tests both cohorts with exact boxes. Step 10 confidence intervals are conditional on the fixed trained models, averaged over matched seeds. BUSI-WHU patient clustering is respected; BUSI image-level analysis is not patient-level inference.
- Step 12/14 use synthetic rectangle annotations to satisfy the existing prompt pipeline and true masks in separate scoring JSONs. Verify the installed GetPointBox/GetPromptType and model inference branches on a sample before reporting these results. Step 14 counts all missed lesion prompts as zero, but normal-case reporting is detector false positives only, not mask-level FP. It has one detector seed initially and no claim of clinically validated diagnosis. BUSI-WHU has no normal cohort here.
- Inference timing includes metric updates and is not pure forward latency. Peak GPU allocated memory and checkpoint bytes are recorded; checkpoint bytes are not adapter-only storage. Existing full training timings cannot be fairly compared across hardware, and new resumed training timings describe the current session only. For a strict training-cost comparison repeat all variants on the same GPU, precision and environment.
- Step 15 requires a verified image-level cohort map. Do not infer the 529/399 flags from aggregate counts. If cohort relations differ, revise the checks from the authoritative mapping.
- No statistical results or conclusions have been fabricated. The notebooks produce results only after execution with the real data and checkpoints.

## Primary outputs
`step8/all_models_summary.csv`, `step10/paired_bootstrap.csv`, `step10/inference_efficiency.csv`, `step9/ablation_per_seed.csv`, `step11/repeated_split_results.csv`, `step12/*_realistic_prompt_summary.csv`, `step13/standalone_zero_shot_summary.csv`, `step14/automatic_prompt_summary.csv`, and `step15/quality_case_metrics.csv`.
