# Bounded original-video replay

Run from `ps1/` in the existing GPU environment. Video extras require PyAV 19.0.0, Pillow and NumPy. Download/label preparation additionally requires requests and SciPy; the model run uses the already verified RF-DETR/DINOv2 environment and artifacts.

The original author source and research terms are documented in [VIDEO_MONITOR.md](../../docs/VIDEO_MONITOR.md). The scripts choose subject 1/session 1 and extract that bounded member using HTTP ranges with CRC validation. Keep existing `runs/video-source/` as the provenance snapshot; the download script writes those paths, so use a separate checkout/output snapshot for a new download rather than overwriting the recorded source.

```powershell
# Initial source preparation; already completed on this machine.
.\.venv-gpu\Scripts\python.exe experiments/video_monitor/fetch_merl.py
.\.venv-gpu\Scripts\python.exe experiments/video_monitor/prepare_visibility.py

# Actual wall-clock-paced model replay. Choose a fresh output directory.
.\.venv-gpu\Scripts\python.exe -m shelf_audit.video_runner --video runs/video-source/1_1_crop.mp4 --visibility-json runs/video-source/visibility.json --realtime --max-seconds 40 --roi 0,0,1,0.5 --models --checkpoint runs/resolution-comparison/artifacts/detector_research.pth --metadata runs/resolution-comparison/artifacts/checkpoint.json --bundle runs/sku-adaptation/artifacts/encoder --gallery runs/sku-adaptation/artifacts/gallery_open --postprocess runs/image-postprocess/selection.json --output runs/video-monitor-new

# Audit the recorded final run. Produces verification.json and preview.jpg.
.\.venv-gpu\Scripts\python.exe experiments/video_monitor/verify.py --run runs/video-monitor-realtime-v2
.\.venv-gpu\Scripts\python.exe -m unittest discover -s tests -v
```

Omit `--models` and its model arguments for cheap monitoring alone. Omit `--realtime` only for a fast latest-slot stress replay: fast mode is not a throughput benchmark. `--max-frames` and `--max-result-age` bound work and result freshness. The ROI restricts cheap checks, not model inference. Visibility JSON accepts nonoverlapping `{start,end,visible}` intervals; missing times are unknown. The CLI checks its source-video hash when supplied. No command here issues operational alerts.

Outputs are streamed frame checks (`frames.jsonl`), consumed inference hypotheses/completion holds (`hypotheses.jsonl`) and a final `summary.json`. The verifier targets this declared MERL example and frozen one-view model policy; it is not a generic video accuracy evaluator. Keep earlier output directories to preserve measured histories.
