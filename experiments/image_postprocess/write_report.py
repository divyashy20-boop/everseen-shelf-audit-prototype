"""Write the measured duplicate/coverage trade-off without claiming improvement everywhere."""
import json
from pathlib import Path


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def percent(value): return f'{100*value:.2f}%'


def run():
    root=Path('runs/image-postprocess'); result=read(root/'results.json')
    selection=read(root/'selection.json'); verification=read(root/'verification.json')
    local=read('runs/image-postprocess-local/runtime.json')
    if not verification['passed'] or not local['same_runtime_functional_parity_passed']:
        raise ValueError('Verification not complete')
    rows=['# Duplicate suppression and identity quality — measured RPC comparison','',
        'Date: 1 October 2026. Frozen RF-DETR Nano 640, selected DINOv2 epoch-10 projection, the same 160-known-class gallery, 180 validation / 180 test original RPC scenes. No new training or image/annotation changes. This previously inspected checkout cohort is a transfer diagnostic, not blind shelf accuracy.','',
        '**Result: duplicate errors reduce substantially; recognition coverage does not improve.** The conservative identity profile passed its validation targets but missed the 95% all-accepted precision target on test. It remains optional research functionality, not a production policy.','',
        '## Selection fixed before full test replay','',
        'Detector score floor stays 0.2; matching stays class-independent, score-ordered, one-to-one IoU≥0.5 with every annotated product retained, including both unknown pools. Geometry candidates: no suppression, hard NMS and linear Soft-NMS, seven overlap thresholds 0.3–0.9 each (15 total). Select the highest validation detection F1 with detection recall no more than one percentage point below the frozen baseline; ties use recall, fewer removals, then declared candidate order.','',
        'Selected geometry: **hard NMS, IoU>0.4**. Score-ordered boxes alone determine suppression; SKU guesses and ground-truth labels cannot influence it. Linear Soft-NMS decays by (1−IoU), reorders and removes scores below 0.2. Hard 0.3 and soft 0.3 violate the validation recall-loss limit. Hard/soft 0.4 tie on this cohort; the declared order chooses hard.','',
        'Recognition grid: detector identity gates 0.2/0.3/0.4/0.5 × similarity thresholds 0.70/0.75/0.80/0.85/0.90/0.95 × margins 0/0.02/0.05/0.08/0.10/0.15 (144 total). Maximize validation correct-known recall subject to all-accepted identity precision≥95% and detected-unknown false acceptance≤5%; ties precision then declared order. These are engineering targets, not established store requirements.','',
        'Selected identity rule: **detector confidence≥0.3, SKU similarity≥0.85, distinct-SKU margin≥0.05**. Geometry still retains detections between 0.2 and 0.3, but their identities are rejected. This is a detector-confidence quality proxy; it is not an automatic proof of complete/visible product crops.','',
        f'Validation selected at `{selection["selected_at_utc"]}` and serialized before reading full test scenes. Protocol and comparison tables are hash-pinned in `selection.json`; selection SHA-256 `{result["selection_sha256"]}`. Previously published test summaries were already known, so this is not a fresh blind evaluation.','',
        '## Test comparison','',
        '| Metric | Frozen baseline | Suppression only | Selected quality profile |',
        '|---|---:|---:|---:|']
    metric_labels={'detection_precision':'Detection precision','detection_recall':'Detection recall',
        'detection_f1':'Detection F1','correct_known_identity_recall':'Correct-known identity recall',
        'known_identity_coverage':'Known identity acceptance coverage','accepted_identity_precision':'All-accepted identity precision',
        'accepted_matched_known_precision':'Matched-known accepted precision (narrow scope)',
        'matched_all_unknown_false_accept':'False acceptance among detected unknowns'}
    variants=[result['baseline']['test'],result['geometry_only']['test'],result['selected']['test']]
    for key,label in metric_labels.items(): rows.append('| '+label+' | '+' | '.join(percent(v['metrics'][key]) for v in variants)+' |')
    for key,label in [('predictions','Kept detections'),('known_correct','Correct localized known identities'),
        ('known_missed','Missed known objects'),('known_wrong','Accepted wrong known identities'),
        ('unknown_accepted','Accepted unknown objects'),('unmatched_accepted','Accepted unmatched outputs')]:
        rows.append('| '+label+' | '+' | '.join(str(v['counts'][key]) for v in variants)+' |')
    rows+=['',
        'The full 2,165 test ground-truth objects include 1,706 known and 459 unknown products. Suppression removes 195 score-floor detections; 177 were unmatched under prior baseline matching, while 13 matched known and five matched unknown objects are also removed. Thus suppression has measurable recall cost. Subsequent rematching can change assignments; these counts are attribution, not independent duplicate labels.','',
        'For the selected profile, 573 accepted identities comprise 542 correctly localized known identities, three wrong matched-known identities, 16 accepted unknowns and 12 unmatched outputs. Counting all of them gives 94.59%, not the narrower 99.45% matched-known precision. The 95% validation target is **not met on test**. The detected-unknown rate is 16/375=4.27%, while per-ground-truth unknown acceptance is 16/459=3.49%; missed unknowns do not improve the conditional rate.','',
        'Unmatched accepted geometric diagnosis changes from baseline 48 duplicate-like / 25 localization-like / one background-like to **zero / 11 / one** in the selected profile. Duplicate-like means max IoU with any annotation≥0.5; localization-like means 0.1≤IoU<0.5. These are overlap descriptions, not separately labelled duplicate/background truth.','',
        '## Coverage finding and next model work','',
        'No tested identity gate on the selected geometry increases validation correct-known recall over the frozen baseline while keeping detected-unknown acceptance≤5%, even when the all-accepted precision constraint is relaxed to 85%. The highest such validation recall is 34.42% (suppression only), versus baseline 34.65%. At the declared 95% precision target it falls to 32.39%. Test correct-known recall falls from 34.82% to 31.77% with the selected quality gate. **Do not describe this as a coverage improvement.** This bounded grid does not prove that every possible policy must fail.','',
        'Relaxing acceptance cannot create better feature separation. Next recognition work should change the representation/catalog or crop treatment using train/validation data: compare the existing unprojected rotation-augmented reference baseline, detector-crop augmentation or a second encoder, then freeze a new policy and evaluate a reserved shelf/store/time holdout when available. Repeated reuse of this cohort limits claims of generalization. Partial-box errors require explicit crop/visibility evidence; lowering SKU thresholds alone was insufficient under the chosen unknown-risk constraint.','',
        '## Executable integration and verification','',
        'The optional `--postprocess runs/image-postprocess/selection.json` profile pins detector SHA, encoder fingerprint, gallery SHA and detector floor. Different models/catalogs/floor are rejected. Suppression happens before crop encoding, original pixel coordinates are retained, detector confidence and SKU similarity remain separate, and removed outputs keep source-index/overlap audit records. Without the argument the baseline behavior remains available. No operational alerts are generated.','',
        f'All 70 regression tests pass. Independent verification reproduced every geometry candidate, every identity candidate with full matching/accounting, and every selected split/clutter result. Selected hard suppression agrees with independent torchvision NMS on all {verification["independent_torchvision_nms_scenes"]} original scenes. Source prediction/selection hashes and unchanged scene ground truth verify against the prior original-source audit.','',
        'Three actual local GPU photos agree with postprocessing replay on kept boxes, original pixel crops and SKU/rejection decisions. Kept counts are easy 4/6, medium 10/11, hard 14/16. Hard-photo acceptance changes from four to two; green preview boxes signify accepted hypotheses, not ground-truth correctness. This same-runtime check does not resolve the earlier cloud/local detector confidence discrepancy.','',
        '| Paired original hard photo, local RTX 5050 | Baseline | Selected profile |',
        '|---|---:|---:|']
    timing=local['paired_hard_photo']
    for key,label in [('crop_count','Encoded crops'),('median_pipeline_ms','Warm median ms'),('p95_pipeline_ms','Warm p95 ms'),
                      ('median_geometry_substage_ms','Geometry substage median ms')]:
        rows.append('| '+label+' | '+' | '.join(f'{timing[name][key]:.3f}' if key!='crop_count' else str(timing[name][key]) for name in ('baseline','selected'))+' |')
    rows+=['',
        'Five warmups per profile, 20 interleaved repeats per profile with alternating order, same photo/models/FP32 precision. Suppression reduces encoded crops, but this noisy run has a worse selected p95; do not claim a proven latency improvement. Timing includes detector/geometry/crops/retrieval, excludes disk/model load and camera scheduling. A complete camera-capacity estimate is still unavailable.','',
        '## Research sources and artifacts','',
        'The [torchvision NMS reference](https://docs.pytorch.org/vision/stable/generated/torchvision.ops.nms.html) defines score-ordered IoU suppression and notes backend differences for exact score ties. Our reference implementation breaks ties by original input index. The [Soft-NMS paper](https://arxiv.org/abs/1704.04503) motivates overlap-dependent score decay; its reported gains on other detectors do not establish gains here.','',
        'Protocol/code: `experiments/image_postprocess/`; immutable selected calibration and scene replay: `runs/image-postprocess/`; actual local GPU outputs/timing: `runs/image-postprocess-local/`. The old benchmark, model bundles and submitted cloud notebook remain preserved. RPC-derived data retain CC BY-NC-SA 4.0; the SKU110K-trained detector retains academic/non-commercial restrictions. No Everseen shelf data or real stockout/phantom-inventory alert accuracy has been established.','']
    Path('docs/IMAGE_POSTPROCESS.md').write_text('\n'.join(rows),encoding='utf-8')


if __name__=='__main__': run()
