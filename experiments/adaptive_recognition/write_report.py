"""Write the completed fresh-data report only after independent/local verification."""
import json
from pathlib import Path
root=Path('runs/fresh-adaptive/artifacts')
def read(p): return json.loads(Path(p).read_text())
r=read(root/'results.json'); selection=read(root/'selection.json'); verification=read(root.parent/'verification.json'); local=read('runs/fresh-adaptive-local/runtime.json'); audit=read(root/'leakage_audit.json')
if not verification['functional_verification_passed'] or not local['functional_parity_passed']: raise ValueError('Functional verification must finish before reporting completion')
def pct(v): return 'undefined' if v is None else f'{100*v:.2f}%'
lines=['# Fresh RPC validation and adaptive recognition','', 'Completed 2 October 2026. Frozen RF-DETR Nano640, DINOv2 ViT-S/14 and epoch-10 projection/catalog; no new model fitting.', '',
 '360 unused original photos were frozen before inference: 180 validation and180 test,60 per easy/medium/hard level. Previous scene and gallery-reference filenames are excluded. All original scene annotations remain, including both held-out SKU pools. This is fresh-photo evidence within the same RPC catalog/domain, not unseen-SKU/store or shelf-video evidence.', '',
 '## What changed','',
 'Each kept detector box first receives one tight-crop embedding. The router reads only detector confidence, tight similarity and top-two margin. Confident crops and very weak crops skip extra views; ambiguous crops get90/180/270-degree views. Their already computed tight vector is reused, then four normalized vectors are averaged in the existing128-D space. The final identity gate is independent of the route. Low-score routing skips extra work; final identity rejection is still governed by the selected gate.', '',
 'Validation compared18 routers x144 identity gates. Mandatory targets: at least95% precision across all accepted predictions, at most5% acceptance among matched unknown products, and at most2.5 mean encoder views per kept product. Maximize correct-known recall, then precision, fewer views and declared order. Selection was serialized before test recognition. Only the selected policy and two predeclared frozen controls are evaluated on the fresh test.', '',
 f"Selection: `{selection['selected']}`; status: {selection['status']}.", '',
 f"Router: `{json.dumps(selection['router'])}`.", f"Final identity gate: `{json.dumps(selection['identity'])}`.", '',
 '## Fresh results','',
 '| Split / policy | Correct known identities / all known products | Precision across all accepts | Matched unknown acceptance |',
 '|---|---:|---:|---:|']
for split in ('validation','test'):
 for policy in ('frozen_tight','frozen_rotations4','adaptive'):
  x=r['results'][split][policy]; c=x['counts']; m=x['metrics']
  lines.append(f"| {split} / {policy} | {c['known_correct']}/{c['known_truth']} ({pct(m['correct_known_identity_recall'])}) | {c['known_correct']}/{c['accepted']} ({pct(m['accepted_identity_precision'])}) | {c['unknown_accepted']}/{c['unknown_matched']} ({pct(m['matched_all_unknown_false_accept'])}) |")
x=r['results']['test']['adaptive']; c=x['counts']; m=x['metrics']
pass_precision=m['accepted_identity_precision'] is not None and m['accepted_identity_precision']>=.95
pass_unknown=m['matched_all_unknown_false_accept']<=.05
lines += ['',f"Fresh-test point targets: precision {'PASS' if pass_precision else 'FAIL'}; unknown acceptance {'PASS' if pass_unknown else 'FAIL'}. These sample estimates do not guarantee future-store quality.",
 'Decision: retain the existing one-view quality profile for the MVP. It already passes fresh validation quality targets with28.96% correct-known recall versus26.02% adaptive, while using one rather than2.426 views per product. The fresh test confirms31.16% one-view recall versus29.26% adaptive. Adaptive increases precision slightly and reduces work versus always-four views, but it does not improve coverage or cost versus the simpler one-view reference. The selected conditional router remains an optional research profile; the experiment did not include the tight-only reference in its18-router optimization grid. No selection or threshold was changed after test results.',
 f"Test accepted predictions: {c['known_correct']} correct known +{c['known_wrong']} wrong known +{c['unknown_accepted']} unknown +{c['unmatched_accepted']} unmatched ={c['accepted']}. Unknown acceptance per all GT unknowns is {pct(m['all_unknown_false_accept_per_gt'])}; the engineering5% target uses matched unknowns, not that smaller rate.",
 f"Generic detection recall remains {pct(m['detection_recall'])} with {c['matched']}/{c['truth']} products matched atIoU>=0.5. Geometry uses fixed hardNMS IoU>0.4 and confidence floor0.2; labels never influence matching.", '',
 '## Encoder work and actual local time','',
 '| Split | Routed products | Mean encoded views / product | Work reduction versus always four views |',
 '|---|---:|---:|---:|']
for split in ('validation','test'):
 x=r['results'][split]; lines.append(f"| {split} | {x['routed_products']} | {x['mean_encoder_views_per_product']:.3f} | {pct(x['encoder_work_reduction_vs_four_views'])} |")
lines += ['', 'The GPU feature-collection job encodes all four views so every validation router and both declared controls can be audited. Its collection times are not adaptive wall-clock timings. Cached benchmark metadata describes all four collected views; actual runtime metadata and counters describe only scheduled views.', '',
 '| Local matched fresh hard photo | Products | Encoder views | Warm median | Warm p95 |','|---|---:|---:|---:|---:|']
for name,row in local['paired_hard_photo'].items(): lines.append(f"| {name} | {row['crop_count']} | {row['encoder_view_count']} | {row['median_pipeline_ms']:.2f}ms | {row['p95_pipeline_ms']:.2f}ms |")
lines += ['', 'Same original hard photo, same detector/encoder/gallery, FP32 highest matmul precision with TF32 disabled; five warmups and20 alternating repeats per policy. Timing includes actual detection, crop/view creation, embedding, projection, retrieval and gates. It excludes model load, JPEG decode and camera scheduling. CPU/GPU background-load tails are retained; this is not cameras-per-GPU evidence.', '',
 '## Verification and provenance','',
 f"Independent original annotation archives verify all360 scene truths and {verification['query_geometries_verified']} kept-box/view geometries. All18x144 validation grid counts, winning gate/router, selected test identity/route outputs and declared-control metrics reproduce. CPU replay maximum score drift on shared candidates and top-one/margin is {verification['ranking_max_abs_difference']:.8g}, below the unchanged1e-5 limit. SKU/rejection/route decisions remain exact. Strict top-five parity is {verification['strict_top5_ordering_passed']}: {len(verification['top5_order_discrepancies'])} discrepancy is preserved, without claiming the original ordering requirement passed. One rejected test crop has rpc:118 versus rpc:189 at the fifth boundary, with scores approximately0.6668523; its top-one, rejection and route agree. Functional verification passes, strict ranking verification does not.",
 f"Actual local GPU execution matches {sum(p['boxes_and_decisions'] for p in local['photos'])} exact-crop and full detector decisions across three fresh original photos. Route decisions, scheduled view counts and crop pixels agree. Similarity/margin tolerance0.001 and detectorIoU>=0.999 were fixed before comparison; these are functional checks, not a claim that the older strict detector-score discrepancy was solved.",
 f"Photo audit: {len(audit['exact_byte_overlap'])} exact-byte overlaps and {len(audit['exact_pixel_overlap'])} decoded-pixel overlaps; {len(audit['near_dhash_pairs'])} dHash<=4 pairs against old scenes. dHash is a bounded heuristic; any recorded candidates remain unresolved similarities, not verified duplicates. It does not establish absence of semantic or encoder-pretraining leakage. Full training-set perceptual deduplication and cross-store separation remain untested.", '',
 f"Selection SHA256: `{r['selection_sha256']}`. Frozen manifest SHA256: `{selection['manifest_sha256']}`. Detector/encoder/gallery fingerprints are embedded in the selected profile and checked on load. The original v1 submission is retained; later local input-validation guards do not alter routing/inference semantics.", '',
 '80 regression tests cover the existing pipeline plus score-only routing, original vector reuse, actual1+3*routed batching, low-confidence/low-similarity skipping, empty/malformed encoder outputs, frozen cohort reconstruction, full annotation preservation and pinned-policy rejection.', '',
 '## Run the selected research profile','',
 '```powershell',
 '.\\.venv-gpu\\Scripts\\python.exe -m shelf_audit.image_pipeline --image runs/fresh-adaptive/artifacts/examples/test_hard.jpg --checkpoint runs/resolution-comparison/artifacts/detector_research.pth --metadata runs/resolution-comparison/artifacts/checkpoint.json --bundle runs/sku-adaptation/artifacts/encoder --gallery runs/sku-adaptation/artifacts/gallery_open --threshold 0.2 --postprocess runs/fresh-adaptive/artifacts/selection.json --output runs/fresh-adaptive-local/standalone',
 '```', '',
 'The default baseline is preserved. The selected profile is optional research inference and emits hypotheses only; no operational alerts, camera-capacity or production-release claim.', '',
 '## Research basis and next gate','',
 'The author-linked [RPC dataset](https://rpc-dataset.github.io/) provides controlled single-product training exemplars and multi-product checkout validation/test photos withCCBY-NC-SA4.0 terms. This project uses a bounded stratified cohort, not the official full RPC leaderboard evaluation.',
 'The general idea of assigning more computation to difficult examples is supported by [Adaptive Neural Networks for Efficient Inference](https://arxiv.org/abs/1702.07811). Our router is a validation-selected score heuristic over crop views; it does not reproduce that paper’s learned early-exit/network-selection method or inherit its speedup claims.', '',
 'Oracle crops were not newly encoded/evaluated in this phase. Zero-valued oracle comparison fields inherited from the common evaluator are placeholders and are not measured oracle accuracy.', '',
 'Next gate: consented shelf-camera video replay with visibility/occlusion gating, stable latest-frame scheduling, changed-product tracking and cache invalidation. Use reserved store/camera/time splits and truly isolated unknown-SKU calibration when suitable data is available. Current RPC results cannot validate stockout or phantom-inventory alerts.']
Path('docs/FRESH_ADAPTIVE.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('Wrote docs/FRESH_ADAPTIVE.md')
