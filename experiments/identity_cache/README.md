# Accepted-identity caching experiment

Use the existing `.venv-gpu` environment from `ps1/`. No new model, training, dataset or cloud job is required. The ordinary image pipeline still runs complete recognition; caching is an explicit video-worker option for the frozen tight quality profile.

```powershell
# All regressions, including actual threaded synthetic video and changed-product tests.
.\.venv-gpu\Scripts\python.exe -m unittest discover -s tests

# Original MERL negative-visibility run; choose a fresh output directory.
.\.venv-gpu\Scripts\python.exe -m shelf_audit.video_runner --video runs/video-source/1_1_crop.mp4 --visibility-json runs/video-source/visibility.json --realtime --max-seconds 40 --roi 0,0,1,0.5 --models --identity-cache --checkpoint runs/resolution-comparison/artifacts/detector_research.pth --metadata runs/resolution-comparison/artifacts/checkpoint.json --bundle runs/sku-adaptation/artifacts/encoder --gallery runs/sku-adaptation/artifacts/gallery_open --postprocess runs/image-postprocess/selection.json --output runs/identity-cache-new

# Audit the actual saved paired comparison plus completed original-video run.
.\.venv-gpu\Scripts\python.exe experiments/identity_cache/verify.py

# Repeat the fixed paired GPU protocol with a fresh output directory.
.\.venv-gpu\Scripts\python.exe experiments/identity_cache/run_local.py --output runs/identity-cache-controlled-new
```

`run_local.py` implements the fixed `protocol.json` matched five-pair comparison. The actual run is already preserved at `runs/identity-cache-controlled/`; the script refuses to overwrite an existing summary. Use `--output` for a fresh output location. The cached and baseline arms share models and rotate execution order after five warmups. Only pipeline-stage timing is reported; source pacing is simulated in this static-photo experiment.

The original MERL actions are supplied blocked evidence; all missing intervals remain unknown. **Do not relabel the real video as automatically clear to manufacture cache hits.** Clear visibility is explicitly supplied only in the controlled static and synthetic decoded fixtures.

The verifier targets these declared saved experiments and checks hashes, independent confirmation/TTL counts, exact identity decisions, strict top-five order, view accounting and the original-video negative-visibility safeguards. Appearance thresholds are heuristic. See [IDENTITY_CACHE.md](../../docs/IDENTITY_CACHE.md) for measured work savings, timing limitations and remaining deployment gates.
