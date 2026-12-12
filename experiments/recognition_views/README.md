# Recognition representation and original-image views

Eight predeclared candidates use frozen DINOv2 base features or the existing trained projection with tight, context10, rotations4 or scales3 queries. Context10 adds 10% of bbox width/height on **each side**, clipped to the original image. Scales3 averages tight, context10 and 5%-per-side trimmed features. Rotations4 averages the four quarter-turn features. Normalize each view in its final representation, average then normalize.

The detector output, NMS geometry, original 180 validation/180 test scenes and 32-reference/quarter-turn training gallery membership remain fixed. No model fitting or detector inference occurs. Calibration uses all accepted outputs (including unknown/unmatched), targets95% all-accepted precision and5% conditional unknown acceptance, and chooses max correct-known coverage. Only the validation-selected representation/view strategy processes test photos after serialized selection. This is an already inspected public cohort, not a new blind shelf holdout.

```powershell
python experiments/recognition_views/build_notebook.py
kaggle kernels push -p experiments/recognition_views --accelerator NvidiaTeslaT4 --timeout 3600
python -m experiments.recognition_views.verify
python -m experiments.recognition_views.verify_local
```

Private cloud notebook: `divyashkigf/ps1-recognition-views-20261002`. Its actually submitted snapshot is preserved at `runs/recognition-views/submitted-v1.ipynb`. Mount the author-linked RPC dataset, the completed adapted encoder and completed full-image predictions. The raw known-only training gallery is reconstructed with original-photo hashes checked against prior history; its projected form must agree with the unchanged adapted gallery. Save raw validation view features and selected test features to reproduce every validation candidate and selected test result independently.

Selected policy uses the same `--postprocess` interface with explicit `query_method` and detector/encoder/gallery provenance. The required bundle/gallery may be the existing adapted pair or base encoder plus reconstructed raw gallery; use the paths reported by local verification. Derived RPC artifacts retain CC BY-NC-SA 4.0; detector research restrictions remain. No operational stockout alerts are validated by this experiment.

Version1 completed and all candidate/selected metrics independently verify. Validation selected `adapted_rotations4`; test correct-known recall 38.57%, all-accepted precision 94.13%, conditional unknown acceptance 5.33%. Neither operating target is met on test, despite increased coverage. Actual local recognition/full-pipeline decisions agree on28 products in three original photos. See [the complete measured report](../../docs/RECOGNITION_VIEWS.md). The current library adds extra target/grid input validation after submission, without changing any candidate grid or numeric rules; the actual version1 notebook snapshot remains unchanged.

```powershell
python -m experiments.recognition_views.write_report
python -m shelf_audit.image_pipeline --image runs/image-pipeline/artifacts/examples/test_hard.jpg --checkpoint runs/resolution-comparison/artifacts/detector_research.pth --metadata runs/resolution-comparison/artifacts/checkpoint.json --bundle runs/sku-adaptation/artifacts/encoder --gallery runs/sku-adaptation/artifacts/gallery_open --threshold 0.2 --postprocess runs/recognition-views/artifacts/selection.json --output runs/recognition-views-local/standalone
```
