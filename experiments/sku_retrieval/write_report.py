"""Recompute downloaded decisions/calibration and render the measured research report."""
import json
from pathlib import Path

import numpy as np

from shelf_audit.sku_retrieval import SKUGallery, calibrate_rejection, retrieval_metrics, file_sha


def main():
    root=Path(__file__).resolve().parents[2]; artifacts=root/'runs/sku-retrieval/artifacts'
    read=lambda name:json.loads((artifacts/name).read_text())
    result=read('results.json'); manifest=read('data_manifest.json'); calibration=read('calibration.json')
    encoder=read('encoder/encoder.json')
    gallery,_=SKUGallery.load(artifacts/'gallery_open',encoder['encoder_id'])
    closed,_=SKUGallery.load(artifacts/'gallery_closed',encoder['encoder_id'])
    with np.load(artifacts/'embeddings.npz',allow_pickle=False) as data:
        val_rank=gallery.rank(data['validation']); test_rank=gallery.rank(data['test'])
        labels=[r['sku'] for r in manifest['validation']]
        repeated=calibrate_rejection(val_rank,labels,manifest['known'])
        if repeated['policy']!=calibration['policy']: raise ValueError('Downloaded calibration cannot be reproduced')
        checks={'calibration_policy_reproduced':True}
        for split,key in [('validation','validation'),('test','test')]:
            labels=[r['sku'] for r in manifest[key]]
            actual=retrieval_metrics(gallery.rank(data[split]),labels,gallery.classes,calibration['policy'])
            expected=result[f'open_{split}']
            for metric,value in actual.items():
                if value is None:
                    if expected[metric] is not None: raise ValueError('Metric mismatch')
                elif abs(value-expected[metric])>1e-6: raise ValueError(f'{split} {metric} mismatch')
            checks[f'{split}_open_metrics_reproduced']=True
            actual_closed=retrieval_metrics(closed.rank(data[split]),labels,closed.classes)
            if any(abs(value-result[f'closed_{split}'][metric])>1e-6 for metric,value in actual_closed.items()):
                raise ValueError(f'{split} closed metrics mismatch')
            checks[f'{split}_closed_metrics_reproduced']=True
    (root/'runs/sku-retrieval/recomputed.json').write_text(json.dumps(checks,indent=2))
    audited=[{**record,'true_sku':record['sku'],**SKUGallery.decide(rank,calibration['policy'])}
             for record,rank in zip(manifest['test'],test_rank)]
    original=read('test_decisions.json')
    if len(original)!=len(audited) or any((a['sku'],a['reason'])!=(b['sku'],b['reason']) for a,b in zip(audited,original)):
        raise ValueError('Saved test decisions disagree with recomputed decisions')
    (root/'runs/sku-retrieval/decisions_checked.json').write_text(json.dumps(audited,indent=2))
    accepted_known=sum(d['true_sku'] in gallery.classes and d['sku'] is not None for d in audited)
    correct=sum(d['sku']==d['true_sku'] for d in audited)
    accepted_unknown=sum(d['true_sku'] not in gallery.classes and d['sku'] is not None for d in audited)
    accepted=accepted_known+accepted_unknown
    local=json.loads((root/'runs/sku-runtime-local/runtime.json').read_text())
    cloud=json.loads((root/'runs/sku-runtime-kaggle/runtime.json').read_text())
    pct=lambda value:'undefined (no accepted queries)' if value is None else f'{100*value:.2f}%'
    cval=result['closed_validation']; ctest=result['closed_test']; oval=result['open_validation']; otest=result['open_test']
    rows=[]
    for level,metrics in result['test_by_level'].items():
        rows.append(f"| {level} | {metrics['known_queries']} / {metrics['unknown_queries']} | {pct(metrics['top1'])} | {pct(metrics['known_coverage'])} | {pct(metrics['accepted_known_precision'])} | {pct(metrics['unknown_false_accept'])} |")
    timing=[]
    for count in ('1','32'):
        a=local['benchmarks'][count]; b=cloud['benchmarks'][count]
        timing.append(f"| {count} | {a['p50_ms']:.2f} / {a['p95_ms']:.2f} ms | {b['p50_ms']:.2f} / {b['p95_ms']:.2f} ms | {b['p50_ms']/a['p50_ms']:.2f}x | {a['peak_allocated_mib']:.1f} / {b['peak_allocated_mib']:.1f} MiB |")
    text=f'''# Real SKU retrieval baseline — 1 October 2026

Frozen DINOv2 ViT-S/14 crop recognition is executable on Kaggle and the local GPU. On this bounded RPC test cohort, closed-catalog top-1 retrieval is **{pct(ctest['top1'])}** and top-5 is **{pct(ctest['top5'])}**. Under the validation-frozen unknown-rejection policy, **{pct(otest['known_coverage'])}** of known products receive a SKU; accepted known-product precision is **{pct(otest['accepted_known_precision'])}** and held-out unknown false acceptance is **{pct(otest['unknown_false_accept'])}**. These are oracle-crop checkout results, not measured end-to-end shelf accuracy.

## Data and fixed protocol

The [RPC author project](https://rpc-dataset.github.io/) links the [mounted public dataset](https://www.kaggle.com/datasets/diyer22/retail-product-checkout-dataset). The official dataset provides 200 product classes, single-product training exemplars and separate cluttered validation/test scenes. RPC terms are CC BY-NC-SA 4.0; the gallery and crops here are research artifacts. Numbered `rpc:<id>` labels represent RPC products, not Everseen brand identities.

Five deterministic training-reference crops per SKU give 1,000 references for closed retrieval. Open retrieval removes 40 entire SKU classes: 160 known classes / 800 references, 20 validation-unknown classes, and 20 disjoint test-unknown classes. Seed 42 fixes membership. Each query split selects 60 scenes per easy/medium/hard level (180 scenes); queries belonging to the other split's unknown pool are omitted: {manifest['validation_omitted_other_unknown_queries']} validation and {manifest['test_omitted_other_unknown_queries']} test crops. Closed evaluation uses these same bounded query cohorts, not all official RPC images or crops.

The frozen [official DINOv2 encoder](https://github.com/facebookresearch/dinov2) uses 384-dimensional embeddings from ViT-S/14, FP32 inference, white letterboxing to 224, bicubic resize and ImageNet normalization. No SKU fine-tuning or OCR is used. Reference and query crops use supplied ground-truth boxes with outward integer rounding and image-bound clipping. Cosine scores are aggregated by maximum over a SKU's references, then the margin compares the best two distinct SKUs. Scores are similarities, not probabilities.

Calibration uses validation only: the predeclared threshold/margin grid maximizes correctly accepted known-product coverage subject to accepted-known precision >=95% and unknown false acceptance <=5%. These are engineering operating targets, not agreed store costs. The selected policy is `{json.dumps(calibration['policy'],sort_keys=True)}`; it is written before any test encoding. Test results do not change the model, references, preprocessing or rule. Calibration status: {calibration['status']}.

## Measured retrieval

| Metric | Validation | Test |
|---|---:|---:|
| Closed queries | {cval['queries']} | {ctest['queries']} |
| Closed top-1 / top-5 | {pct(cval['top1'])} / {pct(cval['top5'])} | {pct(ctest['top1'])} / {pct(ctest['top5'])} |
| Closed mean reciprocal rank | {cval['mrr']:.4f} | {ctest['mrr']:.4f} |
| Open known / unknown queries | {oval['known_queries']} / {oval['unknown_queries']} | {otest['known_queries']} / {otest['unknown_queries']} |
| Open known top-1 before rejection | {pct(oval['top1'])} | {pct(otest['top1'])} |
| Known coverage | {pct(oval['known_coverage'])} | {pct(otest['known_coverage'])} |
| Accepted-known precision | {pct(oval['accepted_known_precision'])} | {pct(otest['accepted_known_precision'])} |
| Overall accepted precision (includes unknown false accepts) | {pct(oval['accepted_overall_precision'])} | {pct(otest['accepted_overall_precision'])} |
| Unknown false acceptance | {pct(oval['unknown_false_accept'])} | {pct(otest['unknown_false_accept'])} |
| Known false rejection | {pct(oval['known_false_reject'])} | {pct(otest['known_false_reject'])} |

Unknown classes are absent from the open catalog and do not enter its top-1/top-5 denominator. Known false rejection means a known product receives no identity; it does not include accepted wrong identities. Overall accepted precision counts false acceptance of unknowns in its denominator. Rejection/coverage tradeoffs must be read alongside accuracy.

On test, {accepted_known} of {otest['known_queries']:,} known queries were accepted: {correct} correct and {accepted_known-correct} wrong; {accepted_unknown} of {otest['unknown_queries']} unknown queries were falsely accepted. Overall, {correct} of {accepted} accepted identities were correct. The 95% accepted-known precision target met on validation did not transfer to test. Low validation coverage already motivates recognition improvements; no test-driven threshold change is made.

| Test clutter | Known / unknown crops | Open known top-1 | Known coverage | Accepted-known precision | Unknown false acceptance |
|---|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

## Same-workload GPU comparison

Both devices use the same verified saved crops, weights, gallery and policy, five warmups and twenty measurements. Batch 1 repeats the first saved crop; batch 32 cycles the saved examples to fill the batch. Times include PIL preprocessing, encoder, device transfer, exact retrieval and rejection; they exclude disk decode, initial crop construction, model loading, detection and scheduling. These are warm latency observations, not a camera-capacity guarantee.

| Crop batch | Local RTX 5050 p50 / p95 | Kaggle T4 p50 / p95 | T4 / local median | Local / T4 peak allocation |
|---|---:|---:|---:|---:|
{chr(10).join(timing)}

Local runtime: torch {local['torch']}; cloud runtime: torch {cloud['torch']}. Hardware and runtime differ, so the comparison describes these actual environments rather than an isolated GPU-chip claim. Local/cloud parity checks passed for {local['parity_examples']} exported qualitative crops; maximum local versus saved-cloud similarity difference was {local['max_similarity_difference']:.8f}. The full validation/test metrics and selected policy also reproduced from the downloaded embeddings without tuning.

## Provenance and reproducibility

- Private baseline: [Kaggle run](https://www.kaggle.com/code/divyashkigf/ps1-real-sku-retrieval-20261001), version 1; submitted notebook archived in `runs/sku-retrieval/submitted.ipynb`.
- Runtime comparison: [T4 timing run](https://www.kaggle.com/code/divyashkigf/ps1-sku-runtime-20261001).
- Encoder code commit: `{encoder['commit']}`.
- Official weight SHA-256: `{encoder['weights_sha256']}`.
- Source archive SHA-256: `{encoder['source_sha256']}`.
- Encoder/preprocessing fingerprint: `{encoder['encoder_id']}`.
- Training / validation / test annotation SHA-256: `{manifest['annotation_sha256']['train']}` / `{manifest['annotation_sha256']['val']}` / `{manifest['annotation_sha256']['test']}`.
- Gallery and queried original-image hashes, scene membership, crop boxes, omissions, category IDs, validation calibration, embeddings, per-test decisions and qualitative crop hashes are saved under `runs/sku-retrieval/artifacts/`.
- Version 1's decision rows retain predicted `sku`; true labels are in the matching manifest rows. `runs/sku-retrieval/decisions_checked.json` joins explicit `true_sku` labels to independently recomputed predictions and verifies agreement with the original decisions. The current builder writes both label fields directly, uses bounded dataset discovery and download timeouts, and pins all three annotation splits; the actual submitted version 1 is preserved separately.
- Builders and same-workload verification are in `experiments/sku_retrieval/`. `shelf_audit/sku_recognize.py` runs standalone crops or saved detector observations offline. It rejects wrong-image observations and altered/mismatched encoder/gallery artifacts. It preserves detector confidence separately from SKU similarity and produces no operational alerts.

## Remaining limits and next gate

This is a bounded, oracle-box retrieval baseline. RPC checkout scenes and catalog products differ from Everseen shelf scenes/products. A detector's missed or partial boxes, camera motion, blur, occlusion, packaging variants and temporal identity caching are not measured by these retrieval numbers. Near-duplicate/perceptual leakage and overlap with encoder pretraining data have not been audited. Aggregate unknown rejection on 20 held-out classes is not assurance for all future products; validation targets do not automatically transfer to test or a new store.

The executable detector-to-crop interface is available, but its output on SKU110K photos with an RPC catalog is a plumbing check, not identity accuracy. The synthetic shelf alert core remains separate until live-video quality gating, tracking/cache invalidation and a matching shelf catalog are validated. M1 remains open for comparative detector/encoder and end-to-end evaluation; M2 is the continuous-camera pilot.

The actual local detector-observation command processed 142 boxes from the original `test_440.jpg` and accepted zero identities against the unrelated RPC catalog; no alerts were generated. A matching saved RPC crop was accepted by the standalone command. Display examples were selected after evaluation for qualitative inspection only; each exported reference photo is the first gallery example for the nearest SKU, not necessarily the individual view with maximum similarity.
'''
    (root/'docs/SKU_RETRIEVAL.md').write_text(text,encoding='utf-8')
    print(json.dumps(checks,indent=2))


if __name__=='__main__': main()
