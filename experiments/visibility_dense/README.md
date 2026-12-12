# Dense source-only recovery review

From `ps1/`, use `.venv-gpu`. Preparation is already complete and measured artifacts must be preserved. The setup and preparation commands refuse existing protocol/manifest output. UI generation rewrites its target HTML; do not rebuild frozen review pages without intentionally versioning them.

```powershell
# Completed source preparation; do not overwrite these paths.
.\.venv-gpu\Scripts\python.exe experiments/visibility_dense/setup_protocol.py
.\.venv-gpu\Scripts\python.exe experiments/visibility_eval/prepare.py --protocol experiments/visibility_dense/protocol.json --output runs/visibility-dense-review
.\.venv-gpu\Scripts\python.exe experiments/visibility_eval/build_review_ui.py --review runs/visibility-dense-review

# Safe source/default/unlabeled recovery audit regeneration.
.\.venv-gpu\Scripts\python.exe experiments/visibility_dense/verify.py
.\.venv-gpu\Scripts\python.exe experiments/visibility_dense/capture_ui_smoke.py
.\.venv-gpu\Scripts\python.exe -m unittest discover -s tests
```

Page: `http://127.0.0.1:8794/review.html`. The local-only server PID/logs are recorded in the output. Restart only if the recorded server has stopped and port 8794 is available:

```powershell
.\.venv-gpu\Scripts\python.exe -m http.server 8794 --bind 127.0.0.1 --directory runs/visibility-dense-review
```

Frames 1–33 / 34–66 / 67–99 / 100–132 cover four original eight-second windows. The sequence selector and frame-number input support direct navigation. Each frame has five zones, all initially unknown. Twenty source frames overlap the previous review; no labels are transferred. A reviewer exposed to corresponding prior model outputs cannot truthfully assert blinding. All windows are one camera/subject and diagnostic, not independent validation. Human review remains pending.

Actual human labels exported from the page can be imported and evaluated using a fresh output:

```powershell
.\.venv-gpu\Scripts\python.exe experiments/visibility_eval/import_review.py --review runs/visibility-dense-review --labels-file 'C:\actual\download\labels_human.json' --name labels_human.json
.\.venv-gpu\Scripts\python.exe experiments/visibility_eval/run_local.py --review runs/visibility-dense-review --labels labels_human.json --output runs/visibility-dense-human-eval
.\.venv-gpu\Scripts\python.exe experiments/visibility_eval/verify.py --run runs/visibility-dense-human-eval
```

These commands have not run because actual dense human labels are unavailable. Never import synthetic `review_smoke.html` test data as human labels. The smoke page suppresses file download and removes its isolated browser draft; only a nonce-bound navigation/export check result is recorded. All model outputs remain absent until real labels are recorded. Model-only inference never receives labels; external-clear recovery replay is separate and is not automatic accuracy.

No new person-mask threshold, automatic clear classifier, operational alert, cache commit or camera-capacity claim is introduced. For safeguards, source verification results, screenshot references and remaining timing gates, see `docs/DENSE_VISIBILITY_REVIEW.md`.
