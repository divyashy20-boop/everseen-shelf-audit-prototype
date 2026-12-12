# Version 2 lower-row geometry diagnostic

Run from `ps1/` using `.venv-gpu`. Protocols, configs and measured output are already frozen on this machine. Preserve them; preparation/model scripts refuse existing artifacts. Repeating a measurement needs an explicitly new protocol/output version, not deleting the recorded evidence. The video CLI itself can overwrite output, so always choose a fresh directory.

```powershell
# Already completed; do not rerun against populated paths.
.\.venv-gpu\Scripts\python.exe experiments/camera_coverage/setup_protocol.py
.\.venv-gpu\Scripts\python.exe experiments/camera_coverage/run_local.py
.\.venv-gpu\Scripts\python.exe experiments/visibility_eval/prepare.py --protocol experiments/camera_coverage/review_protocol.json --output runs/visibility-v2-review
.\.venv-gpu\Scripts\python.exe experiments/visibility_eval/build_review_ui.py --review runs/visibility-v2-review

# Safe read/audit regeneration of existing measurement reports.
.\.venv-gpu\Scripts\python.exe experiments/camera_coverage/verify.py
.\.venv-gpu\Scripts\python.exe experiments/camera_coverage/verify_video.py
.\.venv-gpu\Scripts\python.exe experiments/video_monitor/verify.py --run runs/camera-coverage-v2-video
.\.venv-gpu\Scripts\python.exe -m experiments.camera_coverage.verify_review
.\.venv-gpu\Scripts\python.exe -m unittest discover -s tests
```

The model runner alternates v1/v2 product inference on eight previously reviewed source frames and computes one shared original person mask per frame. No labels or mask predictions chose the v2 rectangles in this experiment. Frozen anchors are approximate assistant source-point diagnostics, not ground truth. Camera configuration is manual and partial. Product/SKU correctness, person/hand accuracy and automatic clear remain unverified.

For a separately recorded integrated run, replace the output with a fresh unused name:

```powershell
.\.venv-gpu\Scripts\python.exe -m shelf_audit.video_runner --video runs/video-source/1_1_crop.mp4 --visibility-json runs/video-source/visibility.json --realtime --max-seconds 54 --models --identity-cache --camera-calibration configs/merl_camera_research_v2.json --person-mask-weights runs/person-mask-model/weights.pth --person-mask-metadata runs/person-mask-model/model.json --checkpoint runs/resolution-comparison/artifacts/detector_research.pth --metadata runs/resolution-comparison/artifacts/checkpoint.json --bundle runs/sku-adaptation/artifacts/encoder --gallery runs/sku-adaptation/artifacts/gallery_open --postprocess runs/image-postprocess/selection.json --output runs/camera-coverage-v2-video-new
```

The new prediction-free page is served locally on port 8793; its PID/logs are in `runs/visibility-v2-review`. Do not start another server while this port is occupied. If the recorded server has stopped:

```powershell
.\.venv-gpu\Scripts\python.exe -m http.server 8793 --bind 127.0.0.1 --directory runs/visibility-v2-review
```

Open `http://127.0.0.1:8793/review.html`, independently review all five zones in each frame, enter a reason and reviewer ID, and export actual labels. Nothing is prefilled as human review or independent adjudication. Do not assert blinded review after seeing corresponding model predictions. Import an actual exported file with its real path:

```powershell
.\.venv-gpu\Scripts\python.exe experiments/visibility_eval/import_review.py --review runs/visibility-v2-review --labels-file 'C:\actual\download\labels_human.json' --name labels_human.json
.\.venv-gpu\Scripts\python.exe experiments/visibility_eval/run_local.py --review runs/visibility-v2-review --labels labels_human.json --output runs/visibility-v2-human-eval
.\.venv-gpu\Scripts\python.exe experiments/visibility_eval/verify.py --run runs/visibility-v2-human-eval
```

These final import/evaluation commands require actual independently reviewed labels; they have not been run. One reviewer is not independent adjudication. Old v1 labels fail manifest binding and cannot supply clear evidence for the added rows. Same-camera reused frames cannot establish camera-separated deployment accuracy. See `docs/CAMERA_COVERAGE_V2.md` for measured counts, timings and remaining gates.
