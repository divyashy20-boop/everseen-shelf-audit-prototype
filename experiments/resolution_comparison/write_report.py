"""Write a measured results report only after validation selection and local test complete."""
import json
from pathlib import Path

root=Path(__file__).resolve().parents[2]
artifacts=root/'runs/resolution-comparison/artifacts'
load=lambda path: json.loads(path.read_text())
selection=load(artifacts/'selection.json')
manifest=load(artifacts/'data_manifest.json')
test=load(root/'runs/resolution-selected-test/results.json')
baseline=load(root/'runs/detector-evaluation-original/results.json')
check=load(root/'runs/resolution-comparison/frozen-target-check.json')
benchmark=load(root/'runs/resolution-selected-image/observations.json')['benchmark']
counts=load(root/'runs/resolution-selected-test/count_errors.json')
examples={c['image']:c for c in counts if c['image'] in ('test_440.jpg','test_64.jpg')}
verified={s:sum(r['source_archive_hash_verified'] for r in v['records']) for s,v in manifest['splits'].items()}
experiments=[load(artifacts/f'experiment_{r}.json') for r in (384,640)]
if len({e['gpu'] for e in experiments})!=1:
    raise ValueError('The paired runs used different GPU hardware')
if selection['status']!='completed' or selection['test_used_for_selection'] or not check['original_boxes_match']:
    raise ValueError('Selection or frozen-target audit is incomplete')
winner=next(m for m in selection['results'] if m['resolution']==selection['selected_resolution'])
if test['evaluated_checkpoint_sha256']!=winner['checkpoint_sha256']:
    raise ValueError('Local test used a different checkpoint')
rows=[]
for m in selection['results']:
    rows.append(f"| {m['resolution']} | {100*m['AP_50_95_maxDets_100']:.2f}% | {100*m['AP_50_95_maxDets_300']:.2f}% | {100*m['AP_50_maxDets_300']:.2f}% | {m['count_mae_at_0.3']:.2f} | {m['training_seconds']/60:.2f} min | {m['training_peak_allocated_mib']:.0f} MiB | {m['inference_p50_ms']:.2f} ms |")
exclusions={s:sum(e['split']==s for e in manifest['exclusions']) for s in ('train','val','test')}
text=f'''# Resolution comparison — measured 1 October 2026

RF-DETR Nano at **{winner['resolution']} pixels** won the predeclared validation selection. Both settings used the same 512 training photos, 64 validation photos and ten-epoch budget. The exported selected checkpoint was then evaluated locally on the same 24 original photos and 3,470 original boxes used for the earlier baseline.

Training accelerator: **{experiments[0]['gpu']}**, one device used; Torch {experiments[0]['torch']}, torchvision {experiments[0]['torchvision']}. Local evaluation used Torch {test['torch']} on {test['gpu']}.

## Controlled validation comparison

| Resolution | AP50:95, max100 | AP50:95, max300 | AP50, max300 | Count MAE at .3 | Training time | Peak training allocation | Kaggle validation median |
|---|---|---|---|---|---|---|---|
{chr(10).join(rows)}

Counts are errors relative to supplied annotations. Timings include preprocessing and prediction, exclude JPEG decoding/model loading, and omit the first image. These are single-stream unoptimized measurements. Package epoch selection used validation mAP at maxDets300; its COCO loader clamps validation corners to image bounds. Final resolution selection independently used untouched original validation targets with pycocotools.

## Frozen test and local execution

| Result on identical original test | Earlier 128-photo / 2-epoch / 384px baseline | Selected 512-photo / 10-epoch / {winner['resolution']}px model |
|---|---|---|
| AP50:95, maxDets300 | {100*baseline['AP_50_95_maxDets_300']:.2f}% | {100*test['AP_50_95_maxDets_300']:.2f}% |
| AP50, maxDets300 | {100*baseline['AP_50_maxDets_300']:.2f}% | {100*test['AP_50_maxDets_300']:.2f}% |
| AR, maxDets300 | {100*baseline['AR_maxDets_300']:.2f}% | {100*test['AR_maxDets_300']:.2f}% |
| Count MAE at .3 | {baseline['count_mae_at_0.3']:.2f} | {test['count_mae_at_0.3']:.2f} |
| Local test median prediction | {baseline['inference_p50_ms']:.2f} ms | {test['inference_p50_ms']:.2f} ms |

Local GPU: {test['gpu']}. Selected-model peak inference allocation: {test['peak_allocated_mib']:.0f} MiB. On the fixed first test photo, five warmups followed by 20 repeats measured **{benchmark['p50_ms']:.2f} ms median**, {benchmark['p95_ms']:.2f} ms p95, {benchmark['min_ms']:.2f}–{benchmark['max_ms']:.2f} ms range. This is model prediction at batch one, not full camera-to-alert latency. Kaggle validation and local test use different image sets, so their medians are not a direct hardware comparison.

The improvement from the earlier baseline combines more training data, more epochs, target-policy changes and potentially resolution. The paired validation rows isolate the resolution setting within this experiment; one seed and small samples do not establish generalization or statistical significance. The frozen test has already been inspected for annotation lineage. No thresholds were selected from test, and no further model adjustment followed this result.

Qualitative checks: the inspected `test_440.jpg` preview has {examples['test_440.jpg']['predicted_at_0.3']} detections versus {examples['test_440.jpg']['ground_truth']} supplied labels. The previously audited annotation-gap example `test_64.jpg` has {examples['test_64.jpg']['predicted_at_0.3']} versus {examples['test_64.jpg']['ground_truth']}. These discrepancies cannot all be interpreted as physical inventory errors: false detections, misses and incomplete supplied annotations require separate adjudication. No manual relabeling was applied to this benchmark.

## Provenance and reproducibility

- Dataset: original-format `lordrovks/sku110k-fixed`; all three CSVs match the author-linked archive byte for byte. Previously audited image hashes were checked where available; new subset photos have mirror provenance and recorded hashes, without an independent per-photo archive check.
- Independent archive image-byte verification covers {verified['train']}/512 training, {verified['val']}/64 validation and {verified['test']}/24 test photos; the remaining train/validation photos have original-format mirror provenance.
- Training objects: {manifest['splits']['train']['objects']:,}; validation objects: {manifest['splits']['val']['objects']:,}; test objects: {manifest['splits']['test']['objects']:,}.
- Training boundary corrections recorded: {manifest['training_corrections']:,}; excluded candidates by split: {exclusions}. Entire images with <90% retained box area, unreadable images, dimension mismatches or duplicates require review. Replacements stay within the original split. Evaluation coordinates were untouched.
- RF-DETR 1.11.1, one GPU, batch 4 / accumulation 1, FP16 mixed training, seed 42, learning rates 1e-4 / encoder 1e-5, step drop at epoch 8, no EMA/multi-scale/early stopping. The shared pretrained COCO position grid was adapted to the requested resolution. Dependencies and actual configurations are saved in `artifacts/`.
- The pinned package's shared Nano initialization has expected MD5 `fb6504cce7fbdc783f7a46991f07639f`. Logs record SciPy CPU assignment fallback and an initial AMP optimizer/scheduler warning. Training times include that CPU work and package behavior.
- Selected checkpoint SHA256: `{winner['checkpoint_sha256']}`.
- Both test exports have identical names, dimensions and original boxes, independently checked in `runs/resolution-comparison/frozen-target-check.json`.
- Validation selection/results: `runs/resolution-comparison/artifacts/selection.json`; local test: `runs/resolution-selected-test/results.json`; repeat timings: `runs/resolution-selected-image/observations.json`.
- Reproduction: `experiments/resolution_comparison/README.md` and the archived submitted notebook. [Private Kaggle run](https://www.kaggle.com/code/divyashkigf/ps1-resolution-comparison-20261001).

Current parameter choices were checked against [RF-DETR documentation](https://rfdetr.roboflow.com/latest/learn/train/training-parameters/) and installed package source. Dataset origin and research-only terms come from the [SKU110K authors](https://github.com/eg4000/SKU110K_CVPR19).

This is a generic product detector, not SKU recognition, hidden-stock counting, a full public benchmark or a validated store deployment. The current Nano output selects at most 300 detections per image; exceptionally dense shelves may require tiling or more queries. Keep the detector in the research pipeline while developing real crop retrieval and a separately validated temporal camera pilot.
'''
(root/'docs/RESOLUTION_COMPARISON.md').write_text(text,encoding='utf-8')
print('Report written:', root/'docs/RESOLUTION_COMPARISON.md')
