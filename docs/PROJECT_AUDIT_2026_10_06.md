# PS1 direction, claims and evidence audit

6 October 2026 · Asia/Calcutta

## Verdict

**Kaam real aur relevant hai, lekin execution priorities drift hui hain.** The project has actual source code, trained model artifacts, recorded inference results, explicit failed experiments and substantial software safeguards. The checked evidence does not support calling this fabricated work. It also does not support calling PS1 operationally solved, all 32 concerns complete, or the project production-ready.

The central gap remains the same: **matching shelf imagery → reliable SKU and zone state → planogram/quantity decision → automatically confirmed actionable task**, demonstrated on real temporal events. We built much of the machinery around that flow, but repeatedly improved isolated perception benchmarks while the complete real-data flow remained unvalidated.

The most serious audit finding is a planning/context error: a user-supplied exact PS1 brief already existed in an earlier chat, yet subsequent handoffs treated it as unavailable. We then interpreted the user's reference to the 18th as a submission deadline without recovering the published timeline. I should have recovered that context and enforced a concrete milestone sooner; repeated “go ahead” messages did not remove that responsibility.

## 1. Recovered requirement and deadline

The relevant earlier chat is **Hackathon Search Results**, conversation `6abbe0ab-91f8-83e9-8198-505a758b3f22`, user turn `2832e0d1-3366-4f01-9d23-7bd3be3f1d0f`. It contains the website text and exact PS1 statement, rather than only an assistant recollection.

The [official public website](https://www.ecell.in/computervisionaihackathon/) was checked again on 6 October. Its linked public application asset confirms the same PS1 and timeline. This was a read of first-party public HTML/JavaScript, not a signed-in portal check. The structured verification record, asset URL and SHA256 are in `audit/2026-10-06/official_site_check.json`.

Published schedule: registration 4 October; proposal submission **10 October**; shortlist 14 October; finale **18–20 October**; awards 28 October. Initial selection emphasizes concept, architecture and retail usefulness; shortlisted teams build a prototype during the finale. Public application text also refers to a presentation link and an optional repository. Exact cutoff time, timezone, signed-in submission fields and any account-specific updates remain unverified.

PS1's core is camera imagery compared with a digital planogram, yielding actionable replenishment or displacement alerts when quantities fall below thresholds or placement is wrong. Our 32-item checklist is an expanded engineering scope. Forecasting, phantom inventory, broad disorder understanding and multi-store infrastructure should not displace that core.

**Planning correction:** retain the user's 8–9 October internal target, prepare for the published 10 October proposal date, and stop treating 10–17 October as guaranteed pre-submission time. This corrects the interpretation in `DEMO_TARGET_2026_10_09.md` and related handoffs; it does not alter those historical records.

## 2. What this audit actually covered

The accessible conversation export contains:

| Conversation | Retrieved turns | User/assistant messages |
|---|---:|---:|
| Build shelf auditing MVP | 59 | 409 |
| Build PS1 Solo Pipeline | 5 | 10 |
| Hackathon Search Results | 5 | 10 |

Pagination reached the oldest available turn for these retrieved histories. The main-thread export is the historical retrieval snapshot taken during this audit; subsequent audit messages are not included. One original research response is truncated by the retrieval tool at its character limit. The export preserves the returned truncation marker. It excludes internal reasoning and tool-output transcripts.

I reviewed the original requirement, expanded checklist, user corrections, milestone decisions, reported outcomes and the implementation paths underlying the principal claims. Fresh filesystem work inventoried and hashed **331 selected source/configuration/document files**, including 48 documentation files, 39 test files and 174 experiment files. That selected inventory includes JSON and frontend assets, so its line count is not a Python-code count. Parent `sources/` contained zero files in this scan and was not modified.

**This is not a claim that every word of every file, binary weight, dependency, browser cache, historic tool output or truncated message was semantically reviewed.** Code review was targeted at the main pipeline and disputed claims; inventory and indexed-byte checks were broader. No new visual annotation or external human adjudication was performed. The concrete coverage and limits are saved so another agent does not turn an audit summary into an unsupported exhaustive-review claim.

## 3. Fresh verification

| Check performed in this audit | Result | What it establishes |
|---|---|---|
| Existing full unittest suite | **283 passed**, 14.956 seconds | The current software checks execute successfully |
| Root saved evidence indexes | **13 indexes, 1,988 unique files, all matched** | Indexed file sizes and SHA256 values remain consistent |
| Latest crop-quality trial verifier, saved outputs only | **PASS**, 24 photo variants / 40 recorded model calls | Geometry, filtering, matching, aggregate scores and declared gate reproduce |
| Source inventory and Python parsing | 331 selected files inventoried | Paths, sizes, hashes, line/function metadata; not behavioral correctness |

The crop-quality check did not run 40 new model calls: it verified the outputs of those previously recorded calls. No new detector training, benchmark cohort or threshold experiment was launched by this audit. The existing software suite includes small test fixtures; its success is not field validation.

Evidence: `audit/2026-10-06/evidence_integrity.json`, `source_inventory.json`, `inventory_summary.json`, `crop_quality_recheck.json` and `verification_notes.md`.

Hashes cannot prove labels are complete, test photos are independent stores, or a model prediction is correct. The project's “independent verification” generally means a separately implemented arithmetic/source replay by the same development workflow. It is useful, but it is not an independent human review or third-party certification.

## 4. What genuinely works

### Real perception and measured compute

There is an executable generic-product detector, trained RF-DETR Nano 640 weights, crop extraction, a DINOv2 encoder plus learned projection, a matching RPC reference gallery and calibrated rejection logic. `vision.py` verifies checkpoint metadata and bytes; `image_pipeline.py` performs detection, suppression, recognition and timing. These are actual model paths, not UI placeholders.

The GPU comparison and later real-model timings justify using the laptop for the measured local workloads, with Kaggle useful when training memory/budget warrants it. They do not establish sustained cameras per GPU or cost per store.

The original combined RPC image benchmark measured 86.93% generic recall, 34.82% correct-known identity recall and 85.84% precision across accepted identities. A later fresh-cohort one-view profile reported 31.16% correct-known identity recall and 96.37% accepted precision. These are different cohorts/profiles: do not combine them into one accuracy claim or infer a universal improvement. High accepted precision still leaves many known products without an accepted identity.

### Recorded-video coordination

`scheduler.py`, `video_monitor.py` and `video_runner.py` implement cheap every-frame checks, idle/burst/settle scheduling, a bounded latest-frame queue, stale-result rejection and invalidation when relevant evidence changes. The earlier 40-second MERL replay processed 1,200 frames with 16 actual model calls. This is meaningful engineering evidence for adaptive recorded-video processing.

Identity caching is conservative and executable. Its controlled repeated-photo comparison saved 12.5% of encoder work with matching decisions. Overall latency improvement and real shelf tracking accuracy were not established.

### Geometry, rules and persistence

`camera_geometry.py` maps manually configured rectangular shelf crops back to original coordinates. `planogram.py` supports configured SKU groups, ordering tolerance and timed promotions. `engine.py` implements shortage, misplacement, unknown-SKU and supplied-angle disorder rules with temporal confirmation.

`audit_session.py` supports catalog-bound research observations, per-zone holds, persisted active state, idempotent observation receipts and an atomic SQLite outbox. Rule changes can cancel a task separately from physical recovery resolving it. These are valuable correctness safeguards.

### Dashboard and data handling

`demo_dashboard.py` builds a local evidence dashboard combining real saved photo/video results with explicitly controlled decision-core scenarios. Public-data importers preserve source provenance and expose malformed/sparse annotations. GP180 path and extension normalization recovered legitimate references without silently changing labels. That work prevented misleading model conclusions.

## 5. What remains unsolved, confirmed in code

| Critical boundary | Code/evidence | Consequence |
|---|---|---|
| Automatic clear-view evidence | `ZoneVisibility.evaluate` returns clear only from supplied clear evidence with no veto; otherwise no-clear-evidence stays unknown | A person disappearing from the mask cannot automatically reopen auditing |
| Matching real-video identities | RPC recognition and MERL/RetailAction video evidence do not constitute a validated shared product catalog | Recognizer guesses cannot establish the products on those shelves |
| Real temporal task correctness | Controlled lifecycle works; documented public video audits remain held | No measured real stockout/restock/displacement event precision or recovery latency |
| Detector misses | Geometry and confidence guards cannot reveal a product that was never detected | An empty prediction list is not sufficient field proof of an empty shelf |
| Whole-zone unknown hold | `DurableAuditSession.process` holds a zone for unknown/weak/ambiguous detections | Conservative recognition may cause substantial abstention; actionable coverage must be measured |
| Inventory/POS | Durable bridge calls `audit` with empty inventory; outputs explicitly say no inventory/POS join | Phantom inventory is not implemented as a validated real-data capability |
| Disorder | `engine.py` requires supplied `angle`; generic detector does not estimate orientation | The demo proves an orientation rule, not automatic mess detection |
| Live deployment | Video runner explicitly supports recorded files, without RTSP/reconnection; no remote outbox sender | Live-camera operation and staff delivery are still deployment work |
| Immediate response | Default confirmation requires three observations and six elapsed seconds, plus scheduling/settling | Do not promise zero-delay or measured two-second alerts |
| Latest tiling | Quality wrapper is an optional component, not wired into the normal image/video entrypoints | Its benchmark pass did not improve the operational/demo default |

The model can run, the rules can run, and a controlled bridge can connect them. **The real operating chain is not yet validated.** This distinction is more useful than another completion percentage.

## 6. Were the experiments random?

They generally had concrete reasons. Initial detection and retrieval experiments were necessary. The original-label audit addressed genuine data ambiguity. Geometry/visibility work revealed that lower shelf interactions were outside the initial crop; the user's labels then exposed missed hand obstructions. GP180 revealed a tall-carton failure. HITL fine-tuning, tiling, density routing and crop filtering investigated observed detection limits.

Failed candidates were not silently promoted. HITL adaptation lost precision and failed its gate. Fixed tiling hurt sparse shelves. Conditional tiling still exceeded its dense precision-loss limit. The latest filter passed its small declared research gate, while the default stayed unchanged. That is evidence against an indiscriminate “every experiment succeeds” narrative.

**The problem was priority and stopping rules.** A technically motivated experiment can still be the wrong next task near a deadline. The 2 October handoff explicitly warned against endless benchmark/annotation detours. The 4 October demo plan said the interface and controlled integration were ready and called for packaging, a walkthrough and presentation; it explicitly said no new detector/encoder sweep was needed for that target. Later accuracy investigations had merit, especially after the user asked whether all concerns were solved, but we did not visibly reconcile that expanding work with the deadline or lock the minimum PS1 deliverable.

The latest quality result illustrates the distinction:

- Four dense photos: recall 54.19% → 74.36%, annotation-relative precision 71.61% → 67.19%.
- One dense photo still falls to 49.88% precision, with a 9.51-point loss despite the aggregate gate passing.
- Dense median perception time rises from 99.39 ms to 588.12 ms; these timings exclude SKU recognition and task creation.
- The candidate adds product boxes; it does not solve carton SKU identity, visibility recovery or alert correctness.

The five-point precision-loss allowance was a declared research rule, not a retail business acceptance threshold. Reusing earlier evaluated cohorts as development data was disclosed, and fresh filenames were isolated, but repeated adaptation on related public samples still does not establish independent-store generalization. The exact untouched dense sampling pool was exhausted; quietly recycling it would be invalid.

## 7. Claims and documentation that need correction

1. **“Official brief missing.”** It was missing from the active handoff context, not from all accessible project history. The earlier user message and current first-party page now establish the core brief.
2. **“18 October submission.”** This was an incorrect interpretation. Current public source says 10 October proposal and 18–20 October finale.
3. **“60% complete” / “30–35% production.”** Previous messages did label these estimates, but there was no weighted acceptance model behind them. Do not reuse them as measured progress or compare them across differently defined targets.
4. **Large test counts as progress headlines.** Tests are useful regression evidence. They should accompany a concrete capability/outcome, not stand in for solved retail problems.
5. **“Independent” checks.** Specify source/metric replay versus human annotation adjudication or external validation.
6. **Architecture diagram as implementation.** Conditional OCR, automatic drift handling, perspective geometry and cloud delivery appear in architecture/backlog text but are not established runtime capabilities.
7. **Stale architecture paragraphs.** `ARCHITECTURE.md` still contains older descriptions of in-memory temporal state and global holds, while newer durable/per-zone code exists. It should be read as an accumulated historical document until consolidated.
8. **Presentation boundaries.** Dashboard scenario events are controlled, while real photo/video evidence is saved inference. Neither should be narrated as an automatically working live shelf task stream.

These are material context, planning and communication defects. The checked results themselves do not show fabrication. This audit does not certify every historic claim or rule out bugs outside the reviewed paths.

## 8. Corrected next steps and completion gates

### First: submission story and reproducible evidence, internal target 8–9 October

Prepare a concise PS1 proposal/presentation: retail problem, exact camera-to-planogram-to-action flow, adaptive inference rationale, model/data choices, evidence with denominators, limitations, deployment approach and a focused finale plan. Present the real inference demo and controlled task demo with clear provenance. Recover the signed-in submission format/cutoff without assuming the 18th. Do not publish or submit automatically.

Package the existing demo with a fresh launch path, explicit dependencies/assets and a short walkthrough. There is already a build/serve component; remaining work is verifying that a reviewer can reproduce it without depending on an old running process or undocumented local paths. Do not rewrite the dashboard or add another benchmark merely to create activity.

**Done means:** reviewable proposal/deck; every claimed metric linked to its actual cohort; a fresh launch tested; a walkthrough showing both required alert types in their honestly labelled controlled scope; remaining real-data gates stated clearly.

### Second: one narrow real-data PS1 chain

Choose a small product set with matching reference images, a declared shelf map and genuine temporal footage/annotations. Prefer the already acquired public sources if they actually provide these links. A dataset with only dense generic boxes cannot by itself validate SKU-specific removal/restock events. A video with no matching SKU catalog cannot fill that gap by borrowing RPC identities.

Freeze the scenario and evaluation before tuning: stocked shelf, low/empty target, wrong product, obstruction, return/restock and recovery. Declare event matching, false tasks, missed tasks, abstained time, per-zone auditable coverage and capture-to-task latency. Any supplied clear labels remain explicitly external; passing such a replay does not solve automatic visibility.

**Done means:** every emitted task traces to the correct real product, zone and timestamp, with errors/holds counted. If matching temporal data cannot be obtained within the bounded effort, deliver the honest proposal/demo and document the exact dependency rather than running unrelated perception sweeps.

### Third: targeted model or deployment changes only when that chain identifies a bottleneck

Keep Nano 640 and the one-view SKU profile pinned. Retain the crop-quality component as optional research. Add OCR, a new encoder, training or tiling only when a predeclared failure case shows it is likely to improve the chosen chain. An RF-DETR-versus-YOLO comparison was discussed but remains uncompleted; it is not a reason to delay this proposal.

Forecasting/POS, trained disorder, automatic geometry, live reconnection, remote delivery, privacy retention and store-scale capacity remain later gates. They remain on the 32-item roadmap; they are not silently declared solved or mandatory for the initial proposal.

For the next packaging/proposal phase, the previously recommended **GPT-6.1 Sol / High** remains a reasonable task-based choice: importance critical, complexity medium-to-high. This is a recommendation, not a runtime switch or an empirically measured model comparison. The current audit was recommended for **GPT-6 Astra / High** because it spans history, requirements and evidence.

## 9. Preventing another detour

Before any experiment, write the PS1 failure it addresses, the artifact it will change, the data it requires, its maximum scope and its pass/fail rule. After it finishes, record whether it changes the deliverable. Three useful words for every capability are **implemented**, **measured**, and **unvalidated**; do not compress them into “done.”

Keep one current entry point: `START_HERE.md`. Preserve historical indexed reports instead of repeatedly appending conflicting “latest” paragraphs. Every next-agent handoff should lead with the current deliverable and blocker, not the longest list of successful checks.

## Audit execution limitation

After the substantive reads and fresh verification completed, one additional documentation-read command was rejected because automatic approval review hit its usage limit. The action was not executed; the reviewer did not determine that the read was unsafe. It was not bypassed. This report uses the successful reads, recovered messages and verified outputs already available. Browser automation also failed at sandbox startup; first-party public HTML/JavaScript retrieval supplied the timeline evidence instead.
