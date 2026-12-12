# SKU110K annotation and image-lineage audit

This audit preserves the first detector's fixed 128/24/24 split membership. It does not train a model, relabel benchmark targets or add test photos to training.

## First-party verification

The private CPU-only Kaggle notebook streams the archive linked by the [original authors](https://github.com/eg4000/SKU110K_CVPR19). The archive contains about 12.2 GB; photos precede the CSVs. The notebook retains only three original annotation CSVs, fingerprints and audit JSON. It uses no GPU and does not save the complete archive on the laptop.

The mounted YOLO mirror is compared against original annotations for all 176 selected photos plus the five excluded training photos. Original image bytes, decoded RGB pixels and dimensions are distinguished: a different JPEG file hash is recorded as a finding rather than stopping the audit. Mounted selected image and label hashes must still match the original training manifest.

```powershell
.\.venv-kaggle\Scripts\python.exe experiments\label_audit\build_notebook.py
.\.venv-kaggle\Scripts\kaggle.exe kernels push -p experiments\label_audit --timeout 1800
```

Private job: [PS1 original label audit](https://www.kaggle.com/code/divyashkigf/ps1-original-label-audit-20261001).

Download the completed version into a separate run directory to avoid mixing attempts. `audit.json` is the completion record; `failure.json` indicates that the notebook stopped. Version 1 extracted the original CSVs but stopped at the first image file-hash difference; version 2 records all differences and compares pixels.

## Local inspection and evaluation

- `inspect_references.py` reads the Kaggle mirror conversion notebook as text, without executing its cells. A 4 MB prefix of the original archive establishes that images are stored first.
- `interim_comparison.py` compares trial counts with original-format CSV copies from `lordrovks/sku110k-fixed`. Their complete file hashes were subsequently verified against the first-party extracted CSVs. Interim status remains historical.
- `measure_clipping.py` measures actual corner-clipping proposals across the original CSVs, preserving the source files. `clipping-review.jsonl` records every proposed change; no training or evaluation labels are changed by that command.
- `export_canonical_test.py` exports original, unclipped CSV boxes for the exact same 24 test names and IDs. It records source/output hashes and differences from the previous clipped conversion.
- `prepare_canonical_images.py` restores the one re-encoded test photo in a separate directory and verifies all 24 image files against first-party archive hashes. `inspect_image_example.py` documents the identified JPEG repair case.

```powershell
.\.venv-gpu\Scripts\python.exe -m experiments.label_audit.measure_clipping
.\.venv-gpu\Scripts\python.exe -m experiments.label_audit.export_canonical_test
.\.venv-gpu\Scripts\python.exe -m experiments.label_audit.prepare_canonical_images
.\.venv-gpu\Scripts\python.exe -m experiments.detector_smoke.evaluate_checkpoint --artifacts runs/detector-smoke-v3/artifacts --annotations runs/label-audit/canonical-test/test_annotations.coco.json --images runs/label-audit/canonical-test/images --image-manifest runs/label-audit/canonical-test/image_manifest.json --output runs/detector-evaluation-original
```

The evaluator verifies the saved checkpoint and test image hashes, requires matching test membership and dimensions, and records alternate annotation/image-manifest hashes. Model, 384-pixel resolution and both prediction thresholds remain frozen. Canonical re-evaluation is a protocol correction, not a model improvement. `detector-evaluation-canonical` is the intermediate run with original targets and mirror image bytes; `detector-evaluation-original` uses both original targets and original photos.

First-party CSVs are under `runs/label-audit/first-party/artifacts/`. The clipping helper and CSV/mirror comparison code are in `shelf_audit/label_audit.py`; 7 new regression tests cover missing labels, changed order, malformed metadata, center-versus-corner clipping and invisible boxes. The full project suite now has 29 passing tests.

Matching first-party labels establishes lineage, not annotation completeness. The original dataset remains academic/non-commercial research material. Test-photo visual review must not become tuning of model thresholds or cherry-picking evaluation membership.
