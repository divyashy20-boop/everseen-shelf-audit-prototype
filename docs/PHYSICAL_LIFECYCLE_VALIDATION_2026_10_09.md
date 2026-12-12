# Physical removal, stockout task and return: executed validation

Client date: 9 October 2026. Final run: `runs/physical-lifecycle-public-full-v6`.

**One physical recorded-video case passed with supplied camera calibration and visibility.** Actual product detection and visual SKU retrieval opened a left-slot stockout research task at **22.726911s** and resolved that same task at **62.807256s** after physical bottle return. The original video, neural outputs, temporal windows, SQLite receipts and event outbox were checked independently by a separate accounting program. This establishes the bounded inventory-task path; it does not establish automatic visibility, live retail accuracy or completion of every PS1 feature.

Machine-readable verdict: `runs/physical-lifecycle-public-full-v6/verification-v2/verification.json`, status `PASS_WITH_SUPPLIED_CALIBRATION_AND_VISIBILITY`. The run's original `result.json` deliberately retains its pre-verification `PENDING_INDEPENDENT_ACCOUNTING` field. The separate verdict supersedes that pending field without rewriting executed evidence.

## What actually ran

The source is an uninterrupted physical demonstration of bottles and packets arranged on steps, with real removal, replacement, hand interactions and camera movement. It is a useful physical inventory scenario, not footage from a deployed grocery shelf.

| Stage | Original frame | Original source time | Actual result |
|---|---:|---:|---|
| Initial left bottle | 0 | 0.000s | Trusted expected visual SKU count 1 |
| Stable shortage begins confirming | 501 | 16.724889s | Trusted expected count 0 |
| Second stable shortage observation | 591 | 19.725911s | Trusted expected count 0 |
| Stockout task opens | 681 | 22.726911s | Third zero observation; 6.002022s stable confirmation |
| First bottle return observed | 819 | 27.328511s | Trusted expected count 1; recovery begins but subsequent holds reset it |
| Final stable presence | 1793 | 59.806078s | Two confident contained bottles prove positive lower bound 2; full zone remains held |
| Same task resolves | 1883 | 62.807256s | Second stable positive observation; 3.001178s recovery confirmation |

The task key is `left_slot:SHELF_STOCKOUT:mart:cola_next`, priority 30. Both events have the same store, camera, source timeline, planogram and context. There are no other inventory events, no active task at the end and no external deliveries. A bottle remains on the right during the left-slot shortage; this is a **configured left-facing shortage**, not an entire-store or whole-SKU stockout claim.

| Measured execution/accounting | Result |
|---|---:|
| Original frames decoded and independently RGB/PTS checked | 1,899 |
| Original final presentation timestamp | 63.307444s |
| Actual worker neural calls | 113 |
| Additional original-image warm-up call | 1 |
| Enrollment encoder batches | 1 |
| Scheduled inference decisions / consumed requests | 165 / 113 |
| Selected product boxes / encoded crop views | 751 / 755 |
| Detector boxes including suppressed boxes | 862 |
| Post-suppression predictions with identity/mapping checked | 755 |
| Confident known non-target boundary boxes excluded from count subaudit | 4 |
| Durable committed audit receipts | 10 |
| Complete expected-SKU count observations matching supplied labels | 7 / 7 |
| Held receipts with correct positive lower-bound proof | 3 / 3 |
| Worker errors / stale-before-model skips | 0 / 0 |
| Invalid geometry frames / supplied blocked frames | 437 / 585 |
| Actual person-mask calls / identity-cache hits | 0 / 0 |
| Source replay wall time, after model initialization | 63.312s |
| Capture-to-result median / p95 | 116.42ms / 176.52ms |
| Full software regression on identical runtime sources | 303 passed |

The geometry and visibility hold counts can overlap; do not add them as disjoint categories. Seven matching observations in one consumed recording are not an accuracy estimate. The timing measurements are from this laptop's paced recording, not a deployment throughput guarantee. Actual worker calls average approximately 1.79/s; the supplied per-frame checks, enrollment, warm-up and initialization are additional work.

## Source and model provenance

Public original: [camera-inventory-system, author repository](https://github.com/mzeshanqaisar/camera-inventory-system), `test.mp4` at commit `5ab71b66cbc09b32460f46e353fec8c81c4f36d8`.

- Original local recording: `runs/physical-lifecycle-sources-v1/mart/original.mp4`.
- Dimensions: 478 × 850; size: 10,731,204 bytes.
- Git blob SHA-1: `410fdf98b35e28b9be387ac1fc28fc923fcf77fb`.
- Original SHA-256: `901b61b3be8edd5f19cb331b8b0ed003bb4788c91509c1a783849f2718360da5`.
- Acquisition metadata and all original timestamps are retained beside the recording. No author repository code or model was executed. No commercial permission is inferred from public availability; acquisition returned no license metadata.

The pinned local detector remains RF-DETR Nano at 640 inference resolution, with the existing SKU-110K research checkpoint. SHA-256: `d43f7270ef31b1aad130e2e72561f3b7c83d66db7bfa4f070d575e0f57610dd9`.

The encoder remains the selected base DINOv2 profile, encoder ID `51e7592f8d4dee7a45496ba8aa4a57ead15eff8a13073d8f9899b806bda73c8d`. Eight manually selected crops from original frame 0 enroll five visual product types. `mart:cola_next` is an enrolled visual class, not a barcode or manufacturer catalog identity. The verifier checks that every enrollment crop is exactly its stated original-image rectangle.

Operating values were retained: detector floor 0.2; class-independent hard suppression IoU 0.4; identity detector confidence 0.3; cosine similarity 0.75 and margin 0.05; audit confidence 0.5; temporal confirmation 6s/three observations; recovery 3s/two observations; maximum audit gap 5s; motion pixel delta 20 and fraction 0.04; settling 2s. Neither model was retrained, no threshold was lowered to make the lifecycle pass, and no product detections or counts were supplied to the neural pipeline.

## What changed and why

The executed path is:

`Original video → continuous cheap checks → adaptive inference → actual detection → DINO retrieval → source-bound zone mapping → expected-SKU facing audit → temporal validation → durable prioritised task → positive recovery`.

Only quality/motion checks use registered images. Product detection and retrieval use **untouched original frames**. Output box coordinates are mapped into a reference coordinate system. There is no temporal splicing, repeated frame, erased product or inserted product. The verifier decoded all 1,899 originals again and matched their RGB hashes and presentation timestamps to the worker and registration records.

Camera movement required three explicitly supplied reference stations: original frames 0, 1020 (34.030756s) and 1680 (56.038278s). Static scene features provide bounded 2D matching between those manually calibrated stations. Unsupported transformations hold the audit. The final registration supported 1,462 frames and held 437. This is offline, source-specific registration, not automatic live camera calibration or independently verified 3D shelf geometry. The last frozen geometry folder contains a legacy filename `reference-station-1.png` for frame 1680 and older wording mentioning frame 1020; actual `registration.json.reference_stations` records both later stations. A companion clarification preserves the old artifact and makes the naming explicit.

Motion preprocessing uses Gaussian smoothing, median additive brightness compensation and a causal grayscale median over the last three frames. The motion thresholds and temporal periods remain unchanged. Neural images and original-image quality checks remain unsmoothed. The source was consumed to diagnose motion/registration; this preprocessing is an engineering correction, not a fresh motion benchmark. Standard filtering and feature mapping references: [OpenCV filtering documentation](https://docs.opencv.org/4.11.0/d4/d13/tutorial_py_filtering.html), [OpenCV feature homography documentation](https://docs.opencv.org/4.x/d1/de0/tutorial_py_feature_homography.html).

An experiment wrapper makes the scope explicitly an **expected-SKU count subaudit**. It excludes only confident, enrolled, allowed, non-expected products that cross the artificial zone boundary. Unknown, weak, expected-SKU and capture-boundary-uncertain boxes remain. All original mapped predictions and all four exclusions are logged and verified. The resulting occupied-width/total-facings fields must not be treated as complete-zone occupancy or disorder measurements.

The runtime fix is in `shelf_audit/engine.py` and `shelf_audit/audit_session.py`: confident, deduplicated, unambiguously assigned, fully contained expected products can establish a positive lower bound even while other objects keep the full zone uncertain. This evidence can close only existing stockout/low-facing tasks, after the existing recovery period. It cannot open absence tasks, certify a complete count, clear placement/disorder tasks or bypass capture/visibility/freshness/geometry holds.

For example, two clearly identified cola bottles can prove that the configured minimum of one is satisfied even if a neighboring packet is unknown. The complete zone stays held. Final saved full count still comes from 27.328511s and must be shown as stale; the later lower-bound proof does not replace it.

Eight meaningful regression tests in `tests/test_presence_recovery.py` cover unknown-only evidence, positive recovery with a held full count, visibility reset, weak/clipped evidence, duplicate suppression, non-count task preservation, restart/idempotence and a target box crossing the zone boundary. All 303 tests passed in 7.825s. The v6 verifier confirms the tested v5 runtime and test source hashes match v6 exactly. The suite was not needlessly rerun after changing only supplied labels; the preserved log is `runs/physical-lifecycle-public-full-v5/regression.log`.

## Timing and supplied-label limitations

Supplied left-zone visibility becomes clear with absence at 5.5s. The task opens at 22.726911s: **17.226911s later**. Intervening interactions reset earlier confirmation attempts. The successful three-observation window spans 16.724889–22.726911s and has the same capture epoch throughout.

First return becomes clear at 25.3s and is observed at 27.328511s. The task does not immediately close: subsequent blocked views, unsupported geometry and uncertain objects interrupt the required recovery. Final return becomes clear at 57.8s; two positive observations at 59.806078 and 62.807256s close it, **5.007256s after that final clear interval begins**. The full task remained open for 40.080344s. Recovery is correct in this bounded case but substantially delayed from the first return; do not advertise a universal three-second closure latency.

Visibility/count annotations were made by the assistant/developer from original frames, not by independent human annotators or the video publisher. The first prefix was inspected before model output. Later camera/motion controls consumed the source, and a post-v5 original-image review corrected an additional bottle-placement interval at 56.2–57.8s to blocked/unknown, followed by two visible left bottles. Corrected v4 labels were frozen before the final v6 run. An inherited provenance string in the label file describes the initial prefix; it does not mean every later label was blind. The separate clarification and this report make that distinction explicit. This is engineering verification on a consumed source, not a held-out accuracy benchmark.

The left target region can be clear while a hand operates on lower/right products. “Clear” refers to the configured target zone; it does not mean no hand appears anywhere in the image. No automatic person/hand visibility model certified these intervals.

## Independent accounting and preserved attempts

The accounting program is `experiments/physical_lifecycle/verify.py`. It does not call the GPU pipeline, generate observations or modify the physical-run database. Its checks include every original RGB/PTS binding, enrollment crops, model and runtime pins, candidate scores/thresholds, output-coordinate arithmetic, duplicate suppression, exact receipt fingerprints, count/bound comparisons, source-clock continuity, SQLite integrity, event IDs/outbox and final task state. This is separate code accounting against supplied annotations, not an independent annotation source or a second model inference benchmark.

Failed and provisional attempts remain intact:

| Evidence directory | Outcome |
|---|---|
| `physical-lifecycle-public-v1` | Preparation-only interface error caught before neural execution |
| `physical-lifecycle-public-v2` | First 990 frames; 106 worker calls; three full audits, zero events; motion continuity failed |
| `physical-lifecycle-inspection-*` | Earlier feature/geometry availability controls, including failed single-reference full-video mapping |
| `physical-lifecycle-motion-v1` and `-v2` | Original-source cheap-motion controls; no GPU observations injected |
| `physical-lifecycle-public-full-v5` | Full physical task cycle observed, but final supplied visibility labels missed an additional return; preserved as provisional |
| `physical-lifecycle-public-full-v6` | Full corrected-label run; OPEN 22.726911s, RESOLVED 62.807256s; final bounded acceptance passed |
| v6 `verification` | First accounting program reached an outbox representation error: SQL stores event ID separately; original verifier and failure retained |
| v6 `verification-v2` | Corrected accounting reconstructs ID and verifies its digest; all acceptance checks pass |

The verifier error did not alter the completed run. Current and prior runtime snapshots are retained in their respective `runtime-at-execution` folders. Source hash indexes cover permanent evidence; transient SQLite `-shm`/`-wal` sidecars and Python caches are excluded. Earlier frozen project reports and parent `sources/` are preserved.

## Review and continuation

Start with `runs/physical-lifecycle-public-full-v6/verification-v2/review.html`. It shows five untouched original stages by default. A toggle displays actual original-coordinate model boxes and the supplied projected zone. It lists every committed database audit. The montage and separate original PNGs are alongside it.

Other evidence entry points:

- v6 `plan.json`, `execution-start.json`, `config.json`, `postprocess.json` and `gallery/` bind inputs and model policies.
- v6 `worker/frames.jsonl` and `worker/hypotheses.jsonl` retain every-frame safety decisions and all actual neural requests.
- v6 `audit.sqlite`, `events.json` and `final-state.json` retain durable results.
- `verification-v2/audit-comparison.json`, `verification.json` and `plan.json` retain the separate accounting result and frozen inputs.
- v6 `evidence-index.json` and `evidence-index-check.json` are the permanent evidence manifest and its integrity result.

To view the saved evidence locally from `ps1`:

```powershell
.venv-gpu/Scripts/python.exe -m http.server 8797 --bind 127.0.0.1 --directory runs
```

Open `http://127.0.0.1:8797/physical-lifecycle-public-full-v6/verification-v2/review.html`.

The run and verifier deliberately refuse occupied destinations. For another physical run, create a new protocol/output version, preserve the current runtime/model pins, and freeze inputs before executing `prepare` then `run`. Do not run an old geometry-generation script over its frozen destination. The local `tools/registration-runtime` supplies the pinned OpenCV dependency after neural initialization; experiment-only geometry/count/motion wrappers are not enabled as default live CLI behavior.

The next product work is to integrate this verified bounded example into the submission demo and require independently labelled fixed-camera retail footage for broader claims. Automatic clear-view/hand handling, independent retail generalization, barcode-backed SKU identity, complete spatial/order/disorder video validation, POS-backed phantom inventory and live RTSP/deployment operation remain separate unresolved requirements. Keep the six-second/three-second safety policy, distinguish stale full counts from current positive bounds, and preserve evidence rather than starting unrelated model sweeps.
