# TL-UltraSam-BUSI — Final editor-response execution sequence

This package contains **only the experiments selected as necessary/high-value** for addressing the Editor-in-Chief's criticisms after Steps 1–7. Steps 12 and 15 are deliberately excluded.

## Run order

### 00_PRECHECK.ipynb
No training/inference. Checks paths, BUSI/BUSI-WHU, checkpoint inventory, SAM/MedSAM readiness, and detector dependencies.

### 01_STEP8_ZeroShot_AllModels.ipynb
**Inference only.** Produces the unified exact-box matrix on BUSI and BUSI-WHU for UltraSam zero-shot, frozen UltraSam, SAM-encoder control, LoRA-r4, and the existing full-FT run.

Required final output:
`busi_clean_benchmark/research_extension/step8/all_models_summary.csv`

Do not continue to Step 10-style statistics unless the matched LoRA/frozen/SAM runs are complete.

### 02_STEP13_SAM_MedSAM_Baselines.ipynb
**Inference only.** Standalone full-model SAM ViT-B and MedSAM ViT-B with identical GT boxes.

Required assets:
- `Advanced models/Ultrasam/_assets/sam_vit_b_01ec64.pth`
- `Advanced models/Ultrasam/_assets/medsam_vit_b.pth`
- compatible `segment_anything` package

Official SAM ViT-B checkpoint:
https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth

Official MedSAM instructions/checkpoint link:
https://github.com/bowang-lab/MedSAM

Required final output:
`busi_clean_benchmark/research_extension/step13/standalone_zero_shot_summary.csv`

### 03_STEP9_LoRA_Scratch_FullFT_Ablation.ipynb
**Training: 12 primary runs.** Exactly four primary methods × three matched seeds:
- LoRA rank 2 Q/V
- LoRA rank 8 Q/V
- scratch full model
- matched full fine-tuning

The existing Step-4 LoRA rank 4 Q/V is the reference and is not retrained here.
Q-only, V-only, and QKV are defined but intentionally excluded from `RUN_METHODS`.

Required final output:
`busi_clean_benchmark/research_extension/step9/ablation_per_seed.csv`

### 04_STEP10_Paired_Statistics_Efficiency.ipynb
**Analysis only.** Uses Step-8 per-image matched predictions for paired bootstrap CIs and failure review; because it is placed after Step 9, it can also collect Step-9 training-efficiency files in one run.

Required outputs:
- `step10/paired_bootstrap.csv`
- `step10/inference_efficiency.csv`
- `step10/new_training_efficiency.csv`

### 05_STEP11_Repeated_Grouped_Splits.ipynb
**Training: 6 runs.** Three grouped alternative BUSI splits × two methods (frozen UltraSam and LoRA-r4), with fixed hyperparameters. This is a repeated-split sensitivity analysis, not a new independent cohort.

Required output:
`step11/repeated_split_results.csv`

### 06_STEP14_Automatic_Detector_Prompts.ipynb
**Detector training + segmentation inference.** Trains a detector on the original BUSI training split including normals, selects epoch/threshold on validation only, then uses detector-predicted boxes as prompts. Test GT boxes/masks do not enter the segmentation prompt path. Missed lesion prompts count as zero in the primary all-lesion Dice/IoU.

Required output:
`step14/automatic_prompt_summary.csv`

## Execution rules

1. Keep `research_common.py` in the same folder as the notebooks.
2. Use the same `Python (UltraSam)` environment used in Steps 1–7.
3. Run **one notebook at a time, top to bottom**.
4. Do not change ranks, thresholds, or checkpoints based on test results.
5. Training notebooks are resume-safe within their own output folders. Do not mix old untracked checkpoints into those folders.
6. If `00_PRECHECK` reports a missing historical checkpoint, recover the exact validation-best checkpoint; do not substitute a final-iteration checkpoint.
7. Do not run Steps 12 or 15 for the current paper package.

## Scientific coverage of the editor's criticisms

- Alternative initialization / pretrained controls → Steps 2–3 + Step 8
- Full fine-tuning → Step 1 + matched Step 9
- Training from scratch → Step 9
- Alternative PEFT / rank sensitivity → Steps 4 + 9
- Fixed-split uncertainty → Step 11
- Statistical rigor → Step 10
- Prompt-guided contemporary baselines → Step 13
- GT-derived prompt limitation → Step 5 robustness + Step 14 detector-generated prompts
- External generalization → Step 7 + Step 8 matrix on BUSI-WHU
