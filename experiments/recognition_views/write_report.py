"""Measured comparison and coverage/quality/runtime limits for selected views."""
import json
from pathlib import Path


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def percent(number): return f'{100*number:.2f}%'


def run():
    root=Path('runs/recognition-views'); art=root/'artifacts'
    result=read(art/'results.json'); selection=read(art/'selection.json')
    details=read(art/'validation_comparison.json'); verified=read(root/'verification.json')
    local=read('runs/recognition-views-local/runtime.json'); old=read('runs/image-postprocess/results.json')
    original=read('runs/image-pipeline/artifacts/results.json')
    if not verified['passed'] or not local['functional_parity_passed']: raise ValueError('Independent/local verification missing')
    candidate=selection['candidate']; identity=selection['identity']; test=result['test']; val=result['validation']
    gain=test['metrics']['correct_known_identity_recall']-old['selected']['test']['metrics']['correct_known_identity_recall']
    target_met=test['metrics']['accepted_identity_precision']>=.95 and test['metrics']['matched_all_unknown_false_accept']<=.05
    rows=['# Recognition representations and crop views — measured RPC experiment','',
        'Date: 2 October 2026. Eight validation candidates; one selected test evaluation. The same original 180 validation / 180 test RPC checkout scenes, cached RF-DETR boxes, fixed score floor0.2 and hard NMS IoU>0.4 are used. No new model fitting, detector inference or test-based candidate tuning. This is a repeated public transfer diagnostic, not new blind shelf accuracy.','',
        f'Selected: **{selection["selected"]}**. Compared with the prior strict quality profile, test correct-known identity recall changes by **{gain*100:+.2f} percentage points**. The selected test precision/unknown operating targets are **{"met" if target_met else "not both met"}**. Report coverage and all-accepted quality together.','',
        '## Controlled comparison','',
        'Representations: existing frozen DINOv2 ViT-S/14,384D; or the existing epoch-10,128D trained projection. Both use the same 32 official known-class training exemplars per SKU and four quarter-turn reference variants (20,480 rows /160 SKUs). Held-out unknown training references and validation/test references are excluded. Raw gallery photos are hash-checked against the previous source history; projecting the regenerated raw references must reproduce the unchanged adapted catalog.','',
        'Queries: tight crop; context10 adds10% of box width/height **per side**, clipped to the original image; rotations4 uses tight crop at0/90/180/270 degrees; scales3 uses tight/context10/5%-per-side trim. Normalize each final-representation feature, average views then normalize. Projection is applied to each view before averaging. Detector box geometry and crop evidence remain distinct from recognition-view geometry.','',
        'Each candidate calibrates the same144 identity gates on complete validation scenes. Maximize correct-known recall at all-accepted precision≥95% and acceptance among detected unknowns≤5%; ties precision, fewer encoded views, declared candidate order. Accepted unknown and unmatched outputs remain precision errors. Both unknown pools stay in scene matching. These engineering targets do not establish store business tolerances.','',
        'Whole-scene validation includes products from both held-out20-SKU pools. Neither pool enters gallery/head fitting, but their presence in full-scene validation means the test unknown cohort is not guaranteed to contain SKU classes unseen during threshold calibration. The disjoint oracle-query pools from the earlier retrieval benchmark do not establish unseen-category calibration for this full-image experiment.','',
        '| Validation candidate | Views/product | Best correct-known recall | All-accepted precision | Detected-unknown acceptance |',
        '|---|---:|---:|---:|---:|']
    for name,row in details.items():
        winner=row['calibration']['winner']
        if winner:
            summary=winner['summary']; rows.append(f'| {name} | {row["view_count"]} | {percent(summary["correct_known_identity_recall"])} | {percent(summary["accepted_identity_precision"])} | {percent(summary["matched_all_unknown_false_accept"])} |')
        else: rows.append(f'| {name} | {row["view_count"]} | no feasible gate | — | — |')
    rows+=['',
        f'Selected identity thresholds: detector≥{identity["min_detector_confidence"]}, similarity≥{identity["sku_policy"]["threshold"]}, distinct-SKU margin≥{identity["sku_policy"]["margin"]}. Selection serialized at `{selection["selected_at_utc"]}` before any new test-photo feature extraction; SHA-256 `{result["selection_sha256"]}`. Previously published test summaries were already known.','',
        '## Selected test result','',
        '| Metric | Original full-image baseline | Prior strict quality profile | Selected recognition |',
        '|---|---:|---:|---:|']
    variants=[original['test'],old['selected']['test'],test]
    for key,label in [('detection_recall','Detection recall'),('correct_known_identity_recall','Correct localized known identity recall'),
        ('known_identity_coverage','Known identity acceptance coverage'),('accepted_identity_precision','All-accepted identity precision'),
        ('accepted_matched_known_precision','Accepted matched-known precision (narrow scope)'),
        ('matched_all_unknown_false_accept','Acceptance among detected unknowns'),('all_unknown_false_accept_per_gt','Unknown acceptance per unknown ground truth')]:
        rows.append('| '+label+' | '+' | '.join(percent(v['metrics'][key]) for v in variants)+' |')
    counts=test['counts']
    rows+=['',f'Of {counts["accepted"]} selected accepted outputs, {counts["known_correct"]} are correctly localized known identities, {counts["known_wrong"]} are wrong matched-known identities, {counts["unknown_accepted"]} are accepted unknown objects, and {counts["unmatched_accepted"]} are unmatched outputs. Known ground truth is{counts["known_truth"]}; unknown ground truth is{counts["unknown_truth"]}. Known outcomes: {counts["known_missed"]} missed, {counts["known_rejected"]} detected/rejected, {counts["known_wrong"]} wrong accepted, {counts["known_correct"]} correct.','',
        '## Independent source and local verification','',
        f'All eight validation candidates and their gates reproduce from saved raw feature views with independent CPU projection. Every selected test metric/decision and clutter-level result reproduces. Ranking replay uses predeclared absolute score tolerance1e-5 with exact SKU/rejection and top-five candidate ordering; observed maxima validation{verified["validation_ranking_max_abs_difference"]:.2g}, test{verified["test_ranking_max_abs_difference"]:.2g}. All{verified["scene_photos_verified"]} scene truths, geometry and photo hashes remain the frozen original cohort; every recognition view pixel rectangle/rotation is checked. Original annotation completeness is not established by lineage verification.','',
        f'Actual local GPU verification covers three original photos and {sum(r["exact_crop_identity_decisions_verified"] for r in local["photos"])} selected crop decisions, then full detector→view→SKU inference. Crop-view pixels and SKU/rejection decisions agree with cloud examples. The old detector confidence numerical discrepancy remains unresolved; functional recognition parity does not imply strict whole-model numeric parity. Current regression suite:75 passing tests.','',
        '| Paired hard photo, local GPU | Prior quality profile | Selected recognition |',
        '|---|---:|---:|']
    timing=local['paired_hard_photo']
    for key,label in [('crop_count','Products encoded'),('encoder_view_count','Encoder views'),('median_pipeline_ms','Warm median ms'),('p95_pipeline_ms','Warm p95 ms')]:
        rows.append('| '+label+' | '+' | '.join(str(timing[name][key]) if key.endswith('count') else f'{timing[name][key]:.2f}' for name in ('prior_quality','selected_recognition'))+' |')
    costs=read('runs/recognition-views-local/validation-view-cost.json')
    rows+=['',
        'Same original photo, explicit FP32/highest matmul/TF32 disabled; five warmups and20 alternating-order repeats per profile. Includes detector, suppression, crop/view encoding and SKU retrieval; excludes disk/model load/camera scheduling. More views can increase compute. This timing is not a camera capacity guarantee or matched T4 ranking. Cloud whole-phase encoding seconds include source-photo verification/I/O and are not inference-only latency.','',
        'Separate compute-only profiling uses one original **validation** photo and the existing adapted representation/gallery:14 fixed products, three warmups/10 repeats per method. It measures encoder preprocessing, encoding/projection and retrieval, excluding detector/view image generation. No unselected test candidate accuracy was evaluated.','',
        '| Validation view strategy | Encoder views | Median ms | p95 ms |','|---|---:|---:|---:|']
    for name,row in costs['rows'].items():
        rows.append(f'| {name} | {row["encoder_views"]} | {row["median_ms"]:.2f} | {row["p95_ms"]:.2f} |')
    rows+=['',
        '## Executable selected policy and next gate','',
        f'Use bundle `{local["bundle"]}`, gallery `{local["gallery"]}`, and `--postprocess runs/recognition-views/artifacts/selection.json` with detector threshold0.2. The policy pins detector/encoder/gallery and explicit query method. It generates per-view coordinate evidence and separate detector/SKU confidence, and emits no operational alerts. Baseline and prior quality profiles remain preserved.','',
        'Require a fresh reserved cohort and matching shelf/store/camera data before treating a repeated-cohort gain as deployment readiness. Product visibility, localization failures, near-duplicate leakage/pretraining overlap, calibrated numeric boundary behavior and video tracking/cache still need validation. If coverage is insufficient, compare a second encoder or controlled detector-crop training rather than accepting more uncertain identities.','',
        'The [official DINOv2 repository](https://github.com/facebookresearch/dinov2) describes reusable image features. [Test-time augmentation research](https://arxiv.org/abs/2002.01642) motivates transformed-view aggregation; our fixed view candidates do not reproduce its learned augmentation policy or inherit its reported benchmark gains. RPC-derived artifacts retain CC BY-NC-SA4.0, and the detector retains academic/non-commercial research restrictions.','',
        'Private cloud run: [PS1 recognition views](https://www.kaggle.com/code/divyashkigf/ps1-recognition-views-20261002). Actual submitted snapshot:`runs/recognition-views/submitted-v1.ipynb`; raw feature/candidate/selected output provenance:`runs/recognition-views/artifacts/`; independent checks:`runs/recognition-views/verification.json`; real local outputs/timing:`runs/recognition-views-local/`.','']
    text='\n'.join(rows)
    # Readable prose spacing; leave model/query identifiers and hash strings intact.
    for before,after in [('floor0.2','floor 0.2'),('ViT-S/14,384D','ViT-S/14, 384D'),
        ('epoch-10,128D','epoch-10, 128D'),('rows /160','rows / 160'),('adds10%','adds 10%'),
        ('at0/90','at 0/90'),('same144','same 144'),('held-out20-SKU','held-out 20-SKU'),
        ('tolerance1e-5','tolerance 1e-5'),('and20','and 20'),('and10','and 10'),
        ('validation0.','validation 0.'),('test0.','test 0.'),('All360','All 360'),
        ('truth is1,706','truth is 1,706'),('truth is459','truth is 459'),
        ('threshold0.2','threshold 0.2'),('SA4.0','SA 4.0')]:
        text=text.replace(before,after)
    Path('docs/RECOGNITION_VIEWS.md').write_text(text,encoding='utf-8')


if __name__=='__main__': run()
