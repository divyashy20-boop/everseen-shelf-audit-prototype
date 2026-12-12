# First real detector trial

This research milestone connects actual shelf imagery to the product-detection interface. It does not establish SKU identity, reliable stockouts, or production accuracy.

## Protocol

- Model: RF-DETR Nano; pinned `rfdetr==1.11.1`.
- Dataset mirror: [SKU110K on Kaggle](https://www.kaggle.com/datasets/thedatasith/sku110k-annotations), attributed to the [original authors](https://github.com/eg4000/SKU110K_CVPR19).
- Original academic/non-commercial restrictions are retained. Mirror metadata additionally reports CC BY-NC-SA 3.0 IGO. The resulting checkpoint is a research artifact, not a commercial deployment candidate.
- Independently shuffle each original split with seed 42 and retain the first 128 valid train, 24 valid validation and 24 valid test images, preserving the mirror's train/val/test membership.
- Validate image readability, annotation bounds, generic class IDs, file names and exact duplicate hashes across the selected subset.
- Convert normalized YOLO boxes to COCO pixel xywh. A tiny boundary-rounding allowance is clipped. Exclude an entire image with invalid labels and record its path, offending line and reason before selecting a replacement from the same split. Missing files, unreadable images and exact duplicate hashes still stop the run.
- Train for two epochs at 384 pixels, batch 4, gradient accumulation 1, one T4; EMA disabled. This is a smoke test, not a fair model comparison or full benchmark.
- Evaluate reserved test images at a declared prediction floor of 0.01. Report AP50:95 with maximum detections of 100 and separately 300 to expose dense-scene truncation.
- Preview threshold 0.3 is fixed before testing. Count error at that threshold is descriptive and does not measure hidden stock.
- Save data hashes, package versions, training time, GPU memory, checkpoint hash, JSON predictions and three annotated previews.
- Explicitly reload the exported best checkpoint before test evaluation. Versions 2/3 trained successfully but predicted from the end-of-fit model; the saved version-3 checkpoint was independently evaluated locally. The submitted version-3 notebook is archived under `runs/detector-smoke-v3/submitted.ipynb`; the current source includes the explicit reload for future runs.

The model has 300 output queries. Shelves with more than 300 visible products and tiny items at 384-pixel input are important limitations. Higher resolution, tiling and full training remain later experiments. Excluding malformed labels changes the selected population: this cleaned subset is not an official SKU110K benchmark and may bias results. It may not represent all stores, and exact duplicate checks do not eliminate near-duplicate leakage in the original benchmark.

## Files and execution

`build_notebook.py` embeds `shelf_audit/public_data.py` and `run_body.py` into one notebook, so Kaggle runs the same preparation logic tested locally. The private job uses the mounted dataset; no 14 GB dataset download is needed on the laptop.

```powershell
.\.venv-kaggle\Scripts\python.exe experiments\detector_smoke\build_notebook.py
.\.venv-kaggle\Scripts\kaggle.exe kernels push -p experiments\detector_smoke --accelerator NvidiaTeslaT4 --timeout 1800
```

Private job: [PS1 first detector trial](https://www.kaggle.com/code/divyashkigf/ps1-first-detector-trial-20261001).

The job writes `artifacts/failure.json` on a caught exception and stops; failures must not be reported as completed training. `artifacts/results.json` is the success record. Its checkpoint and source photos can then be downloaded for local inference.

## Local image inference

After a completed job and artifact download:

```powershell
.\.venv-gpu\Scripts\python.exe -m shelf_audit.image_audit --image runs/detector-evaluation-images/test_440.jpg --checkpoint runs/detector-smoke-v3/artifacts/detector_research.pth --metadata runs/detector-smoke-v3/artifacts/checkpoint.json --output runs/image-audit-final --benchmark-runs 20
```

The adapter verifies the checkpoint checksum, model family, one-class label schema and package version. It uses RF-DETR's original-image xyxy output and converts it to normalized decision-core coordinates. Every detection retains `sku=None`; exact identity comes from the later recognition stage. A single image produces perception observations and a preview, without an operational alert.

For custom RF-DETR detection, slot 0 is product and slot 1 is the trailing no-object/background slot. Both the local adapter and notebook filter slot 1, and reject all other class slots. AP evaluation retains foreground predictions above 0.01; preview/counting uses 0.3.

The held-out photos can be downloaded with `download_test_images.py` from the project root using the Kaggle environment. The downloader verifies the recorded file hashes. Local evaluation requires `pycocotools==2.0.11` in addition to the inference environment:

```powershell
.\.venv-gpu\Scripts\python.exe -m experiments.detector_smoke.evaluate_checkpoint --artifacts runs/detector-smoke-v3/artifacts --output runs/detector-evaluation-final
.\.venv-gpu\Scripts\python.exe -m experiments.detector_smoke.render_examples
```

Install local inference dependencies with the pinned torch/torchvision constraints in this directory. The training extras are needed on Kaggle only. Current local and cloud CUDA versions differ; report actual latency separately after a successful checkpoint load.

## Sources

[Current training parameters](https://rfdetr.roboflow.com/latest/learn/train/training-parameters/) and [dataset formats](https://rfdetr.roboflow.com/latest/learn/train/dataset-formats/) were checked on 1 October 2026, together with the installed 1.11.1 package source. Older RF-DETR documentation describes different arguments; this trial uses the pinned package schema.
