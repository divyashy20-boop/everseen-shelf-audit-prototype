# Product order and promotion dashboard — 4 October 2026

The refreshed local dashboard adds a fifth view, **Product order & offers**, covering all four preserved planogram scenarios. Open [the new dashboard](http://127.0.0.1:8800/) while its local server runs. The older bundle/server at8795 remains unchanged.

The new view has a scenario selector, observation-time slider, previous/next controls, controlled shelf diagram, open priority tasks, current rule, last trusted shelf observation and time-local event history. Current offer permission can change while physical shelf evidence stays held. Policy cancellation is labelled **Cancelled · rule changed** with an explanation that shelf recovery was not confirmed; physical recovery is **Resolved · shelf confirmed**. Held task areas use amber styling, and a blocked diagram fully obscures product positions. Seeking backward excludes future events and tasks.

## Verified evidence

| Check | Executed result |
|---|---|
| Full local regression suite | **220/220 PASS**, no skips; eight new meaningful display-contract tests |
| New planogram display accounting | **24 injected observations / 8 events** verified against saved inputs/receipts |
| Existing simulation accounting | **482 controlled observations / 12 events** verified |
| Real image evidence | All18 saved predictions, six accepted catalogue hypotheses preserved; no new neural inference |
| Recorded source evidence | 21 original MERL frames re-decoded and preview checked; max JPEG/source mean error1.616 <3 |
| Actual browser checks | **50 checks on each of7 captures**, all pass; no script/CSP errors or horizontal page overflow |
| Browser viewports | Desktop planogram1410×1705; narrow492×2205; photo/video1410×1105 CSS pixels |

Screenshots for promotion cancellation, post-expiry task and narrow layout were visually inspected. Mobile navigation intentionally scrolls horizontally; the page itself has no horizontal overflow. These checks do not establish live camera operation, automatic clear accuracy or real-store event correctness.

Browser-control initialization failed twice with a local runtime exit. The existing headless Edge QA workflow provided actual browser rendering and programmatic interactions in a separate bundle/profile. No user browser profile was used. Same-origin nonce callbacks are log-only and deliberately receive404; they do not create labels, edit saved tasks or send external alerts.

The first QA attempt had one failing check: it assumed the permission list's product order, although permission membership is unordered. That check was corrected. Visual review also prompted an opaque blocked overlay and amber held empty-state styling. Initial dashboard/QA artifacts are retained as v1 diagnostics; v2 is the final verified bundle.

## Files and contracts

- `shelf_audit/demo_dashboard.py`: validates indexed planogram artifacts before building; reconstructs lifecycle and independent per-zone trusted state; checks receipt/task consistency, timestamps and cancellation evidence; stores time-local current rule separately. New source snapshots include `planogram.py` and `audit_session.py`.
- `shelf_audit/dashboard/planogram.js`: fifth-view controls, diagram, rule/evidence cards and explicit cancellation wording. Existing asset packaging already includes all dashboard JS.
- `tests/test_planogram_dashboard.py`: stale evidence during policy change, backward seeking, post-expiry confirmation, alias isolation, impossible clear/current state, malformed cancellation/task state, source misalignment and index tampering/path escape.
- `experiments/demo_dashboard/verify.py`: extends independent source/media/display checks to the24 new observations/8 events; refuses overwriting a saved verification.
- `experiments/demo_dashboard/{ui_smoke.js,run_planogram_ui.py,capture_ui_smoke.py}`: browser interactions, fresh-profile captures and nonce-bound50-check reports. The runner waits for actual screenshot creation because Edge's Windows launcher can exit before its rendering worker.

Final user-facing bundle: `runs/demo-dashboard-planogram-v2`, source/media/display report `verification.json`; server metadata `runs/demo-dashboard-planogram-v2.server.json` and adjacent logs. Browser QA: `runs/demo-dashboard-planogram-qa-v2/ui-verification.json`, `capture-records.json`, seven PNGs and logs. Full test log: `runs/planogram-dashboard-tests-final.log`. Final module/test/QA source copies are in `runs/planogram-dashboard-source-snapshot`; checksums are in `runs/planogram-dashboard-evidence-index.json`. The main bundle manifest is15ff3750f16ac6c48ac62f94b3b0fcb6179a207bdb75d480652b15628c48f646.

Source references remain the frozen `runs/planogram-controlled-v1` scenarios. A new live rule is reconstructed for display from explicit recording origin + source time; it is never substituted for last trusted physical counts. Event cancellation is replayed from recorded evidence, not invented in the browser. The old immutable dashboard bundle continues showing its older four-view data.

## Reproduce

Run from `ps1`; preserve existing bundles and choose fresh paths for rebuilds.

```powershell
.\.venv-gpu\Scripts\python.exe -m shelf_audit.demo_dashboard serve --bundle runs/demo-dashboard-planogram-v2 --port 8800
.\.venv-gpu\Scripts\python.exe -m shelf_audit.demo_dashboard build --output runs/demo-dashboard-planogram-repeat
.\.venv-gpu\Scripts\python.exe experiments/demo_dashboard/verify.py --bundle runs/demo-dashboard-planogram-repeat
.\.venv-gpu\Scripts\python.exe experiments/demo_dashboard/prepare_ui_smoke.py --source runs/demo-dashboard-planogram-repeat --output runs/demo-dashboard-planogram-qa-repeat
.\.venv-gpu\Scripts\python.exe -m shelf_audit.demo_dashboard serve --bundle runs/demo-dashboard-planogram-qa-repeat --port 8801
```

While that QA server runs, use another terminal:

```powershell
.\.venv-gpu\Scripts\python.exe experiments/demo_dashboard/run_planogram_ui.py --bundle runs/demo-dashboard-planogram-qa-repeat --url http://127.0.0.1:8801/
.\.venv-gpu\Scripts\python.exe experiments/demo_dashboard/capture_ui_smoke.py --bundle runs/demo-dashboard-planogram-qa-repeat --log PATH-TO-QA-SERVER-STDERR-LOG
```

The server binds only127.0.0.1 and serves an explicit static/data/media allowlist. SQLite files, source snapshots and arbitrary workspace files are not served. Startup verifies bundle hashes. Do not terminate a port's process without checking its exact module/bundle identity. At completion the temporary QA and superseded v1 servers created during this phase are stopped; final8800 remains running. The old8795 server is preserved.

## Remaining work

This milestone makes order/promotions reviewable in the demo. It does not complete all32 requirements. Matching public shelf/catalogue/layout truth, automatic clear validation, physical removal/restock labels, inventory/POS data, real priority calibration and production service deployment remain open. The next data gate is an author-labelled shelf/layout benchmark with matching references and a separately frozen evaluation. Continue public-source research; do not treat checkout labels or controlled diagrams as physical shelf truth.
