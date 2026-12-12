# Frozen full-image benchmark

RF-DETR Nano 640 from the resolution experiment and the selected epoch-10 DINOv2 projection/gallery are fixed before inference. No fitting or SKU threshold search occurs. Mount the author-linked RPC dataset plus the two completed private model notebooks. Pin detector checksum/version, encoder fingerprint, gallery checksum, annotation hashes and prior scene-image hashes.

Use the original 180 validation and 180 test scenes (60 per easy/medium/hard). Confidence candidates are 0.1 through 0.8 in steps of 0.1. Select by class-independent validation detection F1 at IoU 0.5; exact ties prefer higher confidence. Save selection before accessing cached oracle test features or running test images. This is an operating-point diagnostic, not COCO AP or an agreed business-risk optimum.

Geometry matching is score-ordered, one-to-one and label independent. Include every annotated object in each scene, including both unknown pools. Original selected known/20-class unknown cohort denominators remain identifiable; the other unknown pool is retained as a distractor, not ignored as background. Correct end-to-end identity requires an IoU match and correct known SKU. All accepted unmatched/duplicate/background/unknown predictions reduce overall accepted identity precision. Missed known products, matched rejected crops and matched wrong identities are separate outcomes.

Report unknown errors both per ground-truth unknown object and conditional on geometric detection; detector misses must not masquerade as improved unknown rejection. Compare oracle-crop correctness against detector-crop correctness on the same matched known objects. Export predictions, complete scene ground truth, source hashes, operating-point table, timing and one original photo per clutter level per split. Local verification uses the existing hash-verified model bundles; duplicate model weights need not be downloaded again.

Validation timing measures all floor-0.1 crops; selected test timing measures only the validation-chosen confidence threshold. Timing includes detector, crop creation, recognition, transfer/retrieval/rejection, excluding disk decode/model load/camera scheduling. Neither image benchmark validates live camera events or operational stockout alerts.

```powershell
.\.venv-gpu\Scripts\python.exe experiments\image_pipeline\build_notebook.py
.\.venv-kaggle\Scripts\kaggle.exe kernels push -p experiments\image_pipeline --accelerator NvidiaTeslaT4 --timeout 3600
```

This is repeated-public-cohort research, not a new blind test. RPC and all data-derived artifacts retain CC BY-NC-SA 4.0 terms; the SKU110K-trained detector retains academic/non-commercial restrictions. Applying the shelf-trained detector to RPC checkout scenes explicitly tests domain transfer without adaptation. See the [RF-DETR inference reference](https://rfdetr.roboflow.com/latest/reference/rfdetr/) and [RPC author project](https://rpc-dataset.github.io/).

Version 1 is complete. Its actual submitted notebook is preserved in `runs/image-pipeline/submitted-v1.ipynb`. The current builder includes explicit CUDA precision controls and excludes standalone CLI entry points; it has been compiled but not resubmitted. See [the measured report](../../docs/IMAGE_PIPELINE.md).

```powershell
python -m experiments.image_pipeline.verify_results
python -m experiments.image_pipeline.verify_local
python -m experiments.image_pipeline.write_report
```

All 59 regression checks pass. Local verification agrees on all 33 sampled boxes' identity/rejection decisions, while one detector confidence exceeds the unchanged strict numeric tolerance; both outcomes are retained in the report. Post-hoc unmatched-prediction diagnosis describes duplicate/localization errors and does not change the validation-selected threshold.
