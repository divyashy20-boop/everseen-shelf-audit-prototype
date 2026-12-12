# Local shelf operations demo — 4 October 2026

The executable dashboard is available at **http://127.0.0.1:8795/** while its local server runs. It connects actual decision-core replay to time-local tasks and separately displays real photo/video predictions. Automatic store deployment remains unvalidated.

## Four views

| View | Source | Demonstrated behavior |
|---|---|---|
| Store simulation | Explicit simulated observations and inventory; actual decision core | Stockout, inventory review, restock/resolution, planogram misplacement, orientation disorder, legitimate bucket stock |
| Real photo | Fresh selected one-view inference on an existing RPC photo | 18 boxes, six accepted catalog hypotheses, 12 unknown/rejected products, selectable evidence |
| Recorded video | Original MERL frames and saved GPU results | 21 inference snapshots from 1,620 frames / 54 seconds, adaptive scheduling, five zones, all audits held |
| Validation | Frozen human review and timing analysis | Eight of eleven blockages detected, zero automatic clear, five incomplete/reblocked episodes, unknown recovery latency |

Photo matches are predictions, not a new accuracy measurement. RPC IDs are catalog IDs, not invented brand names. MERL lacks a matching catalog: its unrelated RPC guesses are hidden as store identities. The photo has no validated shelf geometry or stockout decision. Video rectangles/assignments use the existing manual research calibration; displaying them does not validate geometry accuracy.

## Controlled scenarios and walkthrough

Each of the two scenarios executes existing `replay` over 241 quarter-second observations / 60 seconds, emits six lifecycle events and finishes with two open tasks. The UI consumes emitted events rather than implementing another alert engine. SQLite outboxes stay local. Baseline source fixtures are unchanged. The separate guarded simulation adds invalid views at 18–21 / 27–32 seconds and an unknown drinks product at 21–27 seconds.

1. At the initial 18-second position, inspect priority 60 stockout and priority 50 inventory-review tasks. Inventory evidence says to check the backroom, not that phantom inventory is proven.
2. Select **Normal**: no task; promotional bucket stock is legitimate. Select **Interaction**: absence cannot be judged.
3. Select **Restocked**: shortage tasks resolve after the existing temporal rule. Select **Disorder**: misplacement and straighten-shelf tasks open. Orientation is supplied synthetically, not learned by a new model.
4. Choose the guarded scenario and **Unknown view**: both existing tasks remain open and trusted counts stay old. Move to 30 seconds for a blocked view. **Restocked** eventually resolves the old tasks.
5. Open **Real photo**, select a product and toggle boxes. Unknowns and rejection reasons remain visible; cosine similarity is not a probability.
6. Browse **Recorded video** snapshots and held reasons, then **Validation** for measured limits.

Seeking backward excludes future tasks/history. Invalid/unknown observations preserve active tasks and clearly mark last-trusted counts as stale. No browser action delivers external alerts or mutates a live store.

## Launch and reproduce

From `ps1`, serve the preserved bundle:

```powershell
.\.venv-gpu\Scripts\python.exe -m shelf_audit.demo_dashboard serve --bundle runs/demo-dashboard --port 8795
```

Current hidden-server metadata and logs are `runs/demo-dashboard.server.json` and its adjacent stdout/stderr files. Check listener identity if the port is occupied; preserve unrelated processes. Startup verifies bundle fingerprints, binds only to 127.0.0.1 and serves only page/static assets/dashboard data. Source snapshots, SQLite, directory listings and other workspace files are excluded.

Fresh rebuild and audit:

```powershell
.\.venv-gpu\Scripts\python.exe -m shelf_audit.demo_dashboard build --output runs/demo-dashboard-repeat
.\.venv-gpu\Scripts\python.exe experiments/demo_dashboard/verify.py --bundle runs/demo-dashboard-repeat
.\.venv-gpu\Scripts\python.exe -m shelf_audit.demo_dashboard serve --bundle runs/demo-dashboard-repeat --port 8798
```

Build requires the existing PyAV/Pillow environment; serve/core replay use standard Python. HTML/CSS/JS are included as package data. Build refuses populated outputs, records source hashes, snapshots six modules, saves two actual replays and decodes exact original video sequences/PTS. It does not retrain or choose thresholds.

The fresh photo output is `runs/demo-photo-one-view`: Nano 640, selected adapted DINOv2/gallery and unchanged one-view gate (similarity .85, margin .05). One cold image took about 1,164 ms, not a warm throughput benchmark. The photo command itself permits overwrite, so use a fresh output for any repeat.

## Verification and preserved evidence

- **163/163 tests pass**, including four new scenarios for time-local history, invalid-view preservation, bad source/lifecycle rejection and modified/escaped bundle rejection.
- `runs/demo-dashboard/verification.json`: 482 controlled frames / 12 events, all task/history/count accounting, 18 real-photo predictions and 21 freshly decoded video previews verified. Maximum JPEG/source mean absolute error 1.616, below tolerance 3.
- `runs/demo-dashboard-qa-v2/ui-verification-final.json`: **29 browser checks per capture**, passing for four desktop views and a narrow capture requested at 500 pixels (reported CSS viewport 504 pixels). Playback, seeking, priority, guarded holds, product selection, overlay toggle, video bounds, source media, overflow and script/CSP errors are checked. Exact browser-reported dimensions are retained per capture.
- Desktop and narrow screenshots were inspected. The initial requested 390-pixel screenshot clipped Edge's minimum-width page and is retained only as diagnostic history. Final `narrow.png` shows the complete responsive layout. Sub-500 phone rendering is not separately validated.
- Browser QA uses an isolated bundle. Nonce callbacks are log-only and intentionally return 404; no labels or actual tasks are created. User-facing bundle bytes are preserved.

Source/accounting checks do not establish independent neural or operational-event accuracy. Dataset research terms remain applicable.

## Next work

The interface and controlled task flow are complete ahead of the 8–9 October target. Next: clean launch/package and concise presentation aligned with the official PS1 brief when received. Dense human labels, automatic clear, matching store catalog, inventory/camera integration and Everseen data remain open.

This camera view exposes model outputs on nearby MERL frames overlapping pending dense-review scenes. A viewer cannot automatically claim prediction-blind review for those scenes afterward. Preserve prior frozen labels; use an unexposed independent reviewer or a fresh cohort for subsequent blinded validation, with truthful provenance.
Latest update4October: use `runs/demo-dashboard-planogram-v2` at [localhost8800](http://127.0.0.1:8800/) for the new fifth view, Product order & offers.220/220 tests and50 checks across each ofseven browser captures PASS; source/media/display audit PASS. The previous frozen four-view bundle below remains historical and unchanged. See [new report](PLANOGRAM_DASHBOARD.md) for cancellation semantics, fresh bundle/QA commands and final artifacts.

