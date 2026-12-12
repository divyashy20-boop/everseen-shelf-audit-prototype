# Visibility labels, metrics and external-clear recovery

Version-2 direct user observations have been recorded without additional assistant image judgments, imported as `labels_user_20261002.json`, and evaluated in `runs/visibility-v2-user-eval`. Preserve these artifacts. Safe audit commands are `python experiments/visibility_eval/verify_user_review.py` and `python experiments/visibility_eval/verify.py --run runs/visibility-v2-user-eval`. Original chat wording, confirmed blinding, one-based page mapping and no-adjudication provenance are in `reviews/merl_v2_user_20261002.json`; `record_user_review.py` records only such explicitly supplied ranges and explicit clear remainder, not automatic labels for new footage. See `docs/VISIBILITY_USER_REVIEW.md` for the 8/11 recall result, missed page frames 2/3/16 and remaining validation gates.

From `ps1`, use `.venv-gpu`. Preserve existing frozen labels, manifests and measured outputs. Prepared/evaluated output cannot be overwritten. The public source, camera configuration and pinned person weights from the previous camera-zone phase are required.

```powershell
.\.venv-gpu\Scripts\python.exe experiments/visibility_eval/prepare.py
.\.venv-gpu\Scripts\python.exe experiments/visibility_eval/prepare_reaches.py
.\.venv-gpu\Scripts\python.exe experiments/visibility_eval/build_review_ui.py
```

Preparation runs no model. The fixed protocol chooses 30 samples independently of predictions. The separate reach supplement chooses 16 samples from action intervals after fixed-cohort coverage review; it is diagnostic. Before predicting, inspect model-free source images and freeze labels. `freeze_review.py` records the assistant's actual source-only review from this session, with provisional provenance; it is **not** an automatic labeler or suitable substitute for a human annotator on new footage.

Start/restart the local review page, if no preview already occupies port 8792:

```powershell
.\.venv-gpu\Scripts\python.exe -m http.server 8792 --bind 127.0.0.1 --directory runs/visibility-review
```

Open `http://127.0.0.1:8792/review.html`. It shows no predictions/assistant labels, starts unknown and exports `labels_human.json`. A reviewer who has seen model predictions must not mark the blinded-review declaration. Per-zone clear labels do not certify uncalibrated rows. Unknown labels require an explanatory note. Drafts stay in that browser; exports do not automatically update the workspace.

Import an actual human export (replace the path with the saved export's exact path):

```powershell
.\.venv-gpu\Scripts\python.exe experiments/visibility_eval/import_review.py `
  --labels-file 'C:\path\to\labels_human.json' --name labels_human.json
```

The importer validates schema, manifest checksum, explicit reviewer provenance, distinct sample IDs and complete consistent labels; it refuses existing labels and creates a checksum freeze. Independent adjudication is separate from a single human review. Never change the frozen assistant labels to suggest human review occurred.

Run frozen research evaluations:

```powershell
.\.venv-gpu\Scripts\python.exe experiments/visibility_eval/run_local.py
.\.venv-gpu\Scripts\python.exe experiments/visibility_eval/run_local.py `
  --review runs/visibility-reach-review --output runs/visibility-reach-eval
.\.venv-gpu\Scripts\python.exe experiments/visibility_eval/verify.py
.\.venv-gpu\Scripts\python.exe experiments/visibility_eval/verify.py --run runs/visibility-reach-eval
.\.venv-gpu\Scripts\python.exe -m unittest discover -s tests
```

For imported human labels, choose a new output:

```powershell
.\.venv-gpu\Scripts\python.exe experiments/visibility_eval/run_local.py `
  --labels labels_human.json --output runs/visibility-human-eval
.\.venv-gpu\Scripts\python.exe experiments/visibility_eval/verify.py --run runs/visibility-human-eval
```

Model-only metrics never receive review labels. External-clear recovery replay deliberately receives them as a separate explicit signal and is not an automatic accuracy metric. Undefined blocked recall/precision remain null when the class is absent. New footage needs a separately versioned protocol and camera/source binding, not altered frozen labels or thresholds tuned on heldout samples.

`visibility_recovery.py` is a standalone tested component; this phase does not enable automatic clear classification, live recovery, operational alerts or cache commits. See `docs/VISIBILITY_EVALUATION.md` for actual results and the lower-shelf coverage gap.
