"""Evidence report for the completed frozen full-photo benchmark."""
import json
from pathlib import Path


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def pct(value): return 'n/a' if value is None else f'{100*value:.2f}%'


def run():
    root=Path('runs/image-pipeline'); art=root/'artifacts'
    result=read(art/'results.json'); verification=read(root/'verification.json')
    local=read('runs/image-pipeline-local/runtime.json'); rows=read(art/'validation_comparison.json')
    if not verification['passed'] or not local['functional_parity_passed']:
        raise ValueError('Report requires source/metric verification and actual local functional parity')
    test=result['test']; counts=test['counts']; metrics=test['metrics']
    lines=['# Frozen detector-to-SKU image benchmark — 1 October 2026','',
        f'The combined pipeline is executable offline. On 180 unchanged RPC test photos containing {counts["truth"]} annotated products, generic detection recall is **{pct(metrics["detection_recall"])}** at IoU 0.5. Correctly localized and identified known-product recall is **{pct(metrics["correct_known_identity_recall"])}**, and precision across **all accepted identity outputs is {pct(metrics["accepted_identity_precision"])}**. Accepted identities matched to known objects alone have {pct(metrics["accepted_matched_known_precision"])} precision; that narrower denominator excludes duplicate/unmatched and unknown errors. These are public checkout-image results, not live shelf or operational alert accuracy.','',
        '## Fixed models, source data and selection','',
        'Use the already selected RF-DETR Nano 640 checkpoint, trained on 512 SKU110K research images, and the frozen DINOv2 ViT-S/14 plus epoch-10 128-dimensional projection with the 160-SKU RPC open gallery. No fitting, model-family comparison or SKU-policy recalibration occurs. The SKU policy remains similarity 0.85 / distinct-SKU margin 0.05. Detector confidence is independently selected from 0.1–0.8 by maximum generic validation detection F1 at IoU 0.5; exact ties prefer higher confidence. Selection was saved before cached oracle test features were accessed or test inference ran. The selected detector threshold is **0.2**. Detection F1 is a benchmark operating rule, not a business-risk optimum or COCO AP.','',
        'The [RPC author dataset](https://rpc-dataset.github.io/) provides original single-product exemplars and cluttered checkout scenes. The original 180 validation and 180 test photos, 60 per easy/medium/hard, are unchanged. Every annotated object is retained: validation has 2,247 products (1,775 known, 225 prior validation-unknown and 247 other-pool unknown); test has 2,165 (1,706 known, 252 test-focus unknown and 207 other-pool unknown). Both unknown pools remain outside the open gallery and head fitting. The other pool is a distractor rather than ignored background. Generic confidence selection uses all objects without class-conditioned matching; the SKU calibration policy still comes from its original disjoint unknown-SKU calibration.','',
        'All 360 original photo hashes matched the prior verified cohort. Every original scene annotation, including both unknown pools, was independently checked against the author-source ZIP archives and pinned annotation hashes. All eight validation operating points, full split/clutter metrics, original query labels/boxes, cached oracle decisions and selected model checksums reproduced locally.','',
        '## Validation operating points','',
        '| Detector confidence | Detection precision | Detection recall | Detection F1 | Correct-known identity recall | All-accepted identity precision |',
        '|---|---:|---:|---:|---:|---:|']
    for row in rows:
        m=row['result']['metrics']
        lines.append(f'| {row["threshold"]} | {pct(m["detection_precision"])} | {pct(m["detection_recall"])} | {pct(m["detection_f1"])} | {pct(m["correct_known_identity_recall"])} | {pct(m["accepted_identity_precision"])} |')
    lines+=['','## Selected operating point','',
        '| Metric | Validation | Test |','|---|---:|---:|']
    for key,title in [('detection_precision','Generic detection precision'),('detection_recall','Generic detection recall'),
        ('detection_f1','Generic detection F1'),('known_detector_recall','Known-product detector recall'),
        ('known_identity_coverage','Known objects receiving an identity'),('correct_known_identity_recall','Correct-known end-to-end identity recall'),
        ('accepted_matched_known_precision','Accepted matched-known precision'),('accepted_identity_precision','All-accepted identity precision'),
        ('matched_known_rejection_rate','Rejection among detected known objects'),
        ('matched_known_nearest_accuracy','Matched-known nearest SKU before rejection'),
        ('focus_unknown_false_accept_per_gt','Focus-unknown acceptance / all focus-unknown GT'),
        ('matched_focus_unknown_false_accept','Focus-unknown acceptance / detected focus-unknown GT'),
        ('matched_all_unknown_false_accept','All-unknown acceptance / detected unknown GT')]:
        lines.append(f'| {title} | {pct(result["validation"]["metrics"][key])} | {pct(metrics[key])} |')
    lines+=['','Matching is confidence-ordered, one-to-one and based only on IoU. SKU labels never choose the geometric match. Every accepted prediction enters overall identity precision; only a correct known SKU with an IoU≥0.5 ground-truth match enters its numerator. Duplicate boxes cannot inflate recall. Unknown acceptance is reported both per all unknown GT and per detected unknown GT so detector misses do not appear to improve rejection.','',
        '## Where known products are lost','',
        '| Test known-product outcome | Count | Fraction of 1,706 known products |',
        '|---|---:|---:|']
    for key,title in [('known_missed','No detector match'),('known_rejected','Matched crop, identity rejected'),
                      ('known_wrong','Matched crop, accepted wrong identity'),('known_correct','Localized and identified correctly')]:
        lines.append(f'| {title} | {counts[key]} | {pct(counts[key]/counts["known_truth"])} |')
    lines+=['',f'Of {counts["accepted"]} accepted test identities, {counts["known_correct"]} were correct, {counts["known_wrong"]} were wrong on matched known objects, {counts["unknown_accepted"]} were assigned to unknown objects, and {counts["unmatched_accepted"]} had no remaining IoU≥0.5 match. Of the last group, post-evaluation geometric diagnosis found {verification["unmatched_accept_diagnosis"]["test"]["duplicate_like"]} duplicate-like boxes (overlap with an already matched GT≥0.5), {verification["unmatched_accept_diagnosis"]["test"]["localization_below_iou_0_5"]} boxes with maximum IoU between 0.1 and 0.5, and {verification["unmatched_accept_diagnosis"]["test"]["background_like"]} with maximum IoU<0.1. These are geometric descriptions, not separately labelled background classes; they do not change the operating point.', '',
        'Validation already exposes the same two bottlenecks: 957 matched known crops were rejected, and 64 unmatched boxes received identities; the latter include 39 duplicate-like and 25 poor-localization boxes. Rejection limits coverage, while duplicate/partial boxes dominate false identity outputs. Use validation evidence for any next suppression/quality-gating comparison, retaining test outside selection.','',
        '## Oracle crops versus detector crops','',
        f'The prior oracle-box model correctly accepted {counts["oracle_known_correct"]}/{counts["known_truth"]} known test products ({pct(metrics["oracle_correct_known_coverage"])}); the actual detector-crop pipeline correctly accepted {counts["known_correct"]}/{counts["known_truth"]} ({pct(metrics["correct_known_identity_recall"])}). On the same {counts["known_matched"]} geometrically matched known objects, oracle crops correctly accepted {counts["matched_oracle_known_correct"]} ({pct(metrics["matched_oracle_correct_known_coverage"])}), versus {counts["known_correct"]} ({pct(metrics["matched_detected_crop_correct_known_coverage"])}). There were {counts["crop_lost_oracle_correct"]} oracle-correct cases lost and {counts["crop_gained_correct"]} gained from detector crops. Changed crop framing can help or hurt; these observations do not establish why context changes the score.', '',
        'The old overall accepted precision and the new overall precision do not share identical error denominators: the full-photo benchmark includes both unknown pools and unmatched/duplicate boxes. Read the raw counts and same-object crop comparison rather than treating those overall numbers as an isolated encoder regression.','',
        '| Test clutter | GT products | Detection recall | Correct-known identity recall | All-accepted identity precision |',
        '|---|---:|---:|---:|---:|']
    for level,row in result['by_level']['test'].items():
        m=row['metrics']
        lines.append(f'| {level} | {row["counts"]["truth"]} | {pct(m["detection_recall"])} | {pct(m["correct_known_identity_recall"])} | {pct(m["accepted_identity_precision"])} |')
    local_b=local['benchmark']; cloud=result['runtime']['selected_test']
    lines+=['','## Actual runtime and precision checks','',
        f'T4 selected-test latency across 180 photos: median {cloud["pipeline_ms"]["p50"]:.2f} ms / p95 {cloud["pipeline_ms"]["p95"]:.2f} ms, with median {cloud["crop_count"]["p50"]:.0f} crops per photo. The local RTX 5050 warm repeated **{local_b["source"]}** benchmark ({local_b["products"]} detections, five warmups / twenty repeats) measured {local_b["p50_ms"]:.2f} ms median / {local_b["p95_ms"]:.2f} ms p95, {local_b["peak_allocated_mib"]:.1f} MiB peak allocation. Different photo workloads, precision settings and torch versions mean these are not a matched hardware ranking.','',
        'Timing includes detector preprocessing/forward/output conversion, original-coordinate outward crop creation, SKU preprocessing/encoder/projection, transfer/retrieval/rejection. JPEG decode, model loading, camera scheduling and alert lifecycle are excluded. Validation timing processes all confidence-floor 0.1 crops; selected test timing processes confidence≥0.2.','',
        f'All {local["matched_predictions"]} sampled boxes on three original test photos matched at IoU≥0.999 and produced identical SKU/rejection decisions locally. **Strict numerical parity is incomplete**: one detector confidence differs by {local["max_confidence_difference"]:.8f}, exceeding the predeclared 0.0001 tolerance, while its box/crop and decision agree. Tolerances were not widened; `parity_passed` remains false and `functional_parity_passed` is true. Only these three photos were checked for local/cloud perception parity.','',
        'Installed RF-DETR sets the process-wide float32 matmul precision to `high` on import. The initial local run showed larger score/box drift, even affecting the shared SKU encoder. The executable combined pipeline now explicitly sets `highest` and disables CUDA matmul/cuDNN TF32. [PyTorch documents](https://docs.pytorch.org/docs/main/generated/torch.set_float32_matmul_precision.html) the distinction between output float32 dtype and internal matmul precision. The failed initial comparison is retained in `runs/image-pipeline-local/runtime-default-precision.json`; the full-FP32 runtime is recorded separately. Model weights, image processing and decision thresholds are unchanged. Cloud version 1 used RF-DETR’s default precision setting on T4; it was not rerun after this local precision fix, and the residual score discrepancy remains documented.','',
        'The actual standalone image command completed on both original examples: easy, six detections and zero accepted identities; hard, 16 detections and four accepted identities. Neither run emitted operational alerts. Green/orange preview boxes mean accepted/rejected hypotheses, not ground-truth correctness. At this benchmark snapshot the regression suite had 59 passing tests covering one-to-one matching, duplicate penalties, unknown distractors, original-coordinate crops, empty detections, model/gallery mismatch, separate misses/rejections/wrong identities and validation-only threshold selection.','',
        '## Provenance, terms and next gate','',
        'Private [Kaggle run](https://www.kaggle.com/code/divyashkigf/ps1-image-pipeline-20261001), version 1; actual submitted notebook in `runs/image-pipeline/submitted-v1.ipynb`. Results, predictions, complete scene truth, source hashes and operating-point table are in `runs/image-pipeline/artifacts/`; independent checks in `verification.json`; actual local predictions/parity/timing in `runs/image-pipeline-local/`. The notebook builder now includes explicit precision handling and excludes the standalone CLI entry point; the completed version-1 snapshot remains unchanged.','',
        f'Detector SHA-256: `{result["detector_sha256"]}`. SKU encoder fingerprint: `{result["sku_encoder_id"]}`. Open gallery SHA-256: `{result["gallery_sha256"]}`. Kaggle torch {result["torch"]}; local torch {local["torch"]}; RF-DETR {result["rfdetr"]}. Annotation and encoder source/weight pins remain those in the prior reports. The [RF-DETR inference reference](https://rfdetr.roboflow.com/latest/reference/rfdetr/) was checked alongside installed 1.11.1 source; RGB and original-image coordinate contracts are explicit.','',
        'RPC/derived research data use CC BY-NC-SA 4.0; the SKU110K-trained detector retains academic/non-commercial research restrictions. This is a repeated, previously inspected public cohort and checkout-domain transfer diagnostic, not a new blind shelf test or full official benchmark. Supplied annotations are verified for lineage, not independently proven complete. A numeric RPC gallery does not identify arbitrary Everseen shelf products.','',
        'Next gate: validation-driven duplicate/partial-box handling and identity-quality gating, while reporting recall/coverage and all-accepted precision together. Resolve cross-runtime numerical tolerances and boundary behavior on more cases. Continuous video still needs quality/occlusion gating, tracking/cache invalidation, camera movement/health and event precision/recall. No real stockout, phantom-inventory or operational alert accuracy is established by these image results.']
    Path('docs/IMAGE_PIPELINE.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__': run()
