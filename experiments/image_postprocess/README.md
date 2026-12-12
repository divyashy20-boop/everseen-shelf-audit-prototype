# Frozen duplicate/identity quality experiment

Uses the existing original-image detector/candidate cache. No GPU fitting, gallery changes or new dataset download. `protocol.py` declares 15 geometry and 144 identity policies and engineering targets before replay; `run.py` selects only on validation, saves a hash-pinned selection, then accesses full test scenes. A frozen selection cannot be overwritten by rerunning the experiment.

```powershell
python -m experiments.image_postprocess.run
python -m experiments.image_postprocess.verify
python -m experiments.image_postprocess.verify_local
python -m experiments.image_postprocess.write_report
```

The first command has already completed and must not be repeated for tuning. Verification checks every policy against full matching, independently compares selected NMS to torchvision on all 360 original scenes, preserves both unknown pools and checks original source/output hashes. Local integration uses three original photos and paired interleaved warm timing on the hard example.

See [measured results](../../docs/IMAGE_POSTPROCESS.md). Duplicate errors improve substantially. Recognition coverage did not improve, and the selected profile misses the 95% all-accepted test precision target. It remains optional research functionality. Suppression only and stricter identity gating are reported separately. RPC and detector research restrictions continue to apply; no operational alert validation is claimed.

Actual executable example:

```powershell
python -m shelf_audit.image_pipeline --image runs/image-pipeline/artifacts/examples/test_hard.jpg --checkpoint runs/resolution-comparison/artifacts/detector_research.pth --metadata runs/resolution-comparison/artifacts/checkpoint.json --bundle runs/sku-adaptation/artifacts/encoder --gallery runs/sku-adaptation/artifacts/gallery_open --threshold 0.2 --postprocess runs/image-postprocess/selection.json --output runs/image-postprocess-local/standalone
```
