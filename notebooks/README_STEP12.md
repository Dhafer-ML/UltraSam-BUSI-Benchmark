# Step 12 — Automatic Detector-Generated Prompts

Keep these files together:
- `Step12_Automatic_Detector_Prompts_READY.ipynb`
- `research_common_step12.py`

Use the same `Python (UltraSam)` environment used for Steps 1–10.

## Work performed
- One Faster R-CNN detector training seed.
- BUSI train/validation include lesion and normal images: 465 / 58.
- Epoch and score threshold selected on validation only.
- BUSI test: 59 images = 50 lesions + 9 normals.
- BUSI-WHU: 927 external lesions / 816 patients.
- Existing LoRA-r4 x3 checkpoints are reused; no segmentation retraining.
- Detector misses are zero in the primary lesion Dice/IoU.
- Automatic results are compared directly with Step-8 exact-box results.

## Torchvision
The notebook first tests `torchvision.ops.nms` and a train-mode Faster R-CNN forward pass on both a lesion and a normal image. If these fail, fix torchvision before training. COCO-pretrained detector weights may download automatically if not cached.

## Interpretation
Call this an automatic detector-guided segmentation workflow. Do not call it a clinically validated diagnostic classifier. One detector seed means detector-training variability remains exploratory.