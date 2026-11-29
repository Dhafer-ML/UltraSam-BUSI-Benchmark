# Step 8 corrected from the user's working Steps 1–7

Use these two files together in the same folder:

1. `research_common.py`
2. `Step8_ZeroShot_AllModels_CORRECTED_FROM_STEPS1_7.ipynb`

## What was corrected

- Removed the strict raw tensor-by-tensor checkpoint check that was not used in the successful Steps 1–7 and can reject the official `UltraSam.pth` even when MMEngine can load it correctly.
- Preserved SHA256 provenance in the result signature.
- Made subprocess failure output print the last 180 lines, matching the successful Step 3/4/7 style.
- Checkpoints from Step 3 and Step 4 are resolved from each run's own `step3_result.json` / `step4_result.json` when available.
- Added an UltraSam-zero smoke test before the full matrix.
- Preserved the exact BUSI 393/49/50 and BUSI-WHU 927/816 checks.

## Run order

Restart the Jupyter kernel, then run the corrected Step 8 notebook from the first cell.

Do not mix this notebook with the older `research_common.py`.

If a subprocess fails, the notebook now prints the actual last 180 log lines. Send those lines, not only the wrapper RuntimeError.
