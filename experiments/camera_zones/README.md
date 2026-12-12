# Camera geometry / person-veto experiment

Run from `ps1` using `.venv-gpu`; existing detector/encoder/gallery/MERL artifacts are required. The downloader verifies official torchvision weights and refuses existing artifacts. Do not repeat it when verified weights already exist.

```powershell
.\.venv-gpu\Scripts\python.exe experiments/camera_zones/fetch_person_model.py
.\.venv-gpu\Scripts\python.exe experiments/camera_zones/run_local.py
.\.venv-gpu\Scripts\python.exe experiments/camera_zones/verify.py --video-run runs/camera-zones-video
.\.venv-gpu\Scripts\python.exe experiments/video_monitor/verify.py --run runs/camera-zones-video
.\.venv-gpu\Scripts\python.exe -m unittest discover -s tests
```

The matched experiment refuses measured summary/trace replacement. Preserve the protocol, manual configuration and source snapshots. Subsequent experiments need fresh output paths and separately versioned protocols/scripts. Eight original PTS samples and two warmups are fixed before inference; no sample-based tuning.

Integrated command:

```powershell
.\.venv-gpu\Scripts\python.exe -m shelf_audit.video_runner `
  --video runs/video-source/1_1_crop.mp4 --visibility-json runs/video-source/visibility.json `
  --realtime --max-seconds 10 --models --identity-cache `
  --camera-calibration configs/merl_camera_research.json `
  --person-mask-weights runs/person-mask-model/weights.pth --person-mask-metadata runs/person-mask-model/model.json `
  --checkpoint runs/resolution-comparison/artifacts/detector_research.pth `
  --metadata runs/resolution-comparison/artifacts/checkpoint.json `
  --bundle runs/sku-adaptation/artifacts/encoder --gallery runs/sku-adaptation/artifacts/gallery_open `
  --postprocess runs/image-postprocess/selection.json --output runs/camera-zones-video
```

Use fresh `--output` for subsequent CLI runs: video output is not overwrite-protected. Calibration binds source checksum/frame size. Without `--roi`, cheap checks use its crop; explicit `--roi` changes cheap checks only, while heavy detection retains the calibrated crop. Person weights/metadata require each other and calibration. Missing person detections stay unknown.

Saved-mask arithmetic verification is not model-accuracy evaluation; integrated raw masks are not saved. See `docs/CAMERA_ZONES.md`.
