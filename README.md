# Shelf audit demo

This project is a research prototype for checking products on a shelf. It can read product detections, compare them with a plan, and open a review task when a problem stays visible for long enough.

## Run the demo

You need Python 3.11 or newer. The small replay and its tests use only Python. No model download is needed for this demo.

Open PowerShell in this folder and run the short command:

```powershell
python make_demo.py
python -m shelf_audit replay --config configs/demo.json --frames data/demo.jsonl --output runs/demo
```

Or use the short command:

```powershell
.\run-demo.ps1
```

The demo uses made-up shelf observations. It shows how the existing decision code handles a shortage, an unknown view, and a restock. It is not a real camera test and does not show real stock accuracy. Results are written to `runs/demo`.

## Open the local video dashboard

Start the complete local demo from PowerShell in this folder:

```powershell
.\run-live-dashboard.ps1
```

The launcher finds the local GPU environment and model artifacts, then opens `http://127.0.0.1:8765`. Choose a video and press **Start live review**. The browser computes grayscale motion and focus estimates. After six stable seconds, it sends up to one frame per second to the local RF-DETR Nano detector and DINOv2 product retrieval pipeline on CUDA. It draws detector boxes and shows DINO's nearest RPC gallery candidates with an explicit unverified label. CPU use, GPU memory, inference calls, detected boxes, and model timing come from the live process.

Uploaded videos are saved locally under `runs/live-dashboard`. The RW-RL video and RPC gallery do not share a verified catalog binding, so the dashboard holds all SKU and stock alerts. The motion gate cannot reliably detect a stationary hand. A package box or DINO similarity is not proof of identity, visibility, stock level, or a refill. Press Ctrl+C in the server window to stop it. Model weights and the research gallery are local artifacts and are not included in GitHub.

## Run the fill monitor checks

```powershell
python -m unittest discover -s tests -p test_fill_monitor.py -v
```

The fill monitor is an optional prototype. It estimates the visible front width of products. It does not count units behind the front row. It needs a reviewed visibility signal and suitable fill settings for each camera before it can be used on real footage.

## What is in the code

- `shelf_audit` has the audit rules, image pipeline, video tools, storage code, and local dashboard.
- `tests` has unit and regression tests.
- `experiments` has research scripts. Some scripts need data or models that are not included here.
- `configs` and `data` contain a small synthetic demo.
- `docs` has selected design and validation notes.

## Real image and video use

The image pipeline needs a detector model, product references, a reviewed product mapping, a planogram, camera-specific zones, and visibility evidence. Those inputs are not included in this small demo package. Do not treat a missing detection as an empty shelf. Do not use the image-to-audit command until the required inputs are checked for the exact source image and camera.

One recorded physical removal and return case passed with supplied camera zones and visibility. That is one controlled case. It does not prove general store accuracy, automatic visibility, or production readiness. The shelf footage, model weights, catalogs, and datasets are not included in this repository.

The research data and some model weights have their own use limits. Check the source terms before using any external data or weights. No open source license is provided with this repository.

## Optional vision setup

For image work, install the `vision` extra from `pyproject.toml`. Other research code may need the `retrieval` or `video` extra. The model weights and image data must be obtained separately from their approved sources.

```powershell
python -m pip install -e ".[vision]"
```

The real image audit still needs a completed, source-bound config. See `docs/IMAGE_TO_AUDIT.md` for the required fields and checks.
