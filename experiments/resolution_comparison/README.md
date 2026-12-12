# Controlled resolution comparison

Private Kaggle notebook: https://www.kaggle.com/code/divyashkigf/ps1-resolution-comparison-20261001

The notebook uses original-format `lordrovks/sku110k-fixed` images and annotations. All three CSV checksums must match the previously streamed author-linked archive. For images covered by that audit, file hashes must also match. New images have recorded hashes and mirror provenance; they have not individually been compared with the author archive.

Protocol frozen before submission: RF-DETR Nano 1.11.1, 512 training images, 64 validation images, seed 42, ten epochs per resolution (384 and 640), physical batch 4, accumulation 1, one Kaggle CUDA GPU (actual device recorded in each experiment JSON), FP16 mixed precision, same pretrained COCO initialization with resolution-dependent positional-grid interpolation, learning rate 1e-4 / encoder 1e-5, step drop at epoch 8. No EMA, multi-scale training or early stopping. This matches images/optimizer steps, not wall-clock cost. A single seed does not establish statistical significance.

`shelf_audit/original_data.py` verifies all CSVs before preparation, fully decodes each selected photo without repair, checks dimensions, preserves split membership and rejects exact-byte duplicates. Training boxes are clipped by their actual corners with per-box corrections recorded. Images losing more than 10% of any box require review and are quarantined; replacements stay in their original training split. Unreadable or dimension-mismatched train/validation images are logged and replaced within that split. Evaluation coordinates are untouched. The 24 original test names and hashes are embedded and cannot be replaced. There is no perceptual-near-duplicate audit yet.

The package chooses an epoch checkpoint from its validation mAP at maxDets300; its COCO loader clamps validation corners to image bounds. After training, each exported best checkpoint is reloaded and independently evaluated on raw original validation targets using pycocotools. The higher validation AP50:95 at maxDets300 wins; exact ties choose 384. Prediction floor .01 and count threshold .3 are fixed. Neither resolution runs inference on test in this notebook. After selection, the local GPU evaluates the winner once on the frozen original test. Counts refer to supplied labels, not hidden inventory or perfect physical ground truth.

The pinned package's Nano pretrained asset is `https://storage.googleapis.com/rfdetr/nano_coco/checkpoint_best_regular.pth`, expected MD5 `fb6504cce7fbdc783f7a46991f07639f`. The standard asset loader checks that digest when loading the shared cached initialization. Run logs record SciPy CPU assignment fallback and an initial AMP optimizer/scheduler warning; these are package runtime behavior, not a separately optimized training implementation.

Rebuild and submit from `ps1`:

```powershell
.\.venv-gpu\Scripts\python.exe experiments/resolution_comparison/build_notebook.py
.\.venv-kaggle\Scripts\kaggle.exe kernels push -p experiments/resolution_comparison --accelerator NvidiaTeslaT4 --timeout 3600
.\.venv-kaggle\Scripts\kaggle.exe kernels status divyashkigf/ps1-resolution-comparison-20261001
$env:PYTHONUTF8='1'
.\.venv-kaggle\Scripts\kaggle.exe kernels output divyashkigf/ps1-resolution-comparison-20261001 -p runs/resolution-comparison --file-pattern '^artifacts/(?!detector_(384|640)\.pth).+'
.\.venv-gpu\Scripts\python.exe -m experiments.resolution_comparison.compare_frozen_targets
.\.venv-gpu\Scripts\python.exe -m experiments.detector_smoke.evaluate_checkpoint --artifacts runs/resolution-comparison/artifacts --images runs/label-audit/canonical-test/images --output runs/resolution-selected-test
```

The output download keeps the selected weights and JSON/log artifacts, omitting the duplicate per-resolution weight exports. Retain the submitted notebook and all provenance. Research-only dataset/checkpoint terms still apply. RF-DETR's current parameter reference was checked on 1 October 2026: https://rfdetr.roboflow.com/latest/learn/train/training-parameters/. Actual arguments were also checked against the installed 1.11.1 package.

Completed version 1 selected 640; results are in `docs/RESOLUTION_COMPARISON.md`. Both fits used Tesla T4. Windows' default encoding rejected the final Unicode log after downloading all artifacts; the log was subsequently retrieved with UTF-8 and the model/targets were independently verified. Set `PYTHONUTF8=1` before future CLI output downloads.
