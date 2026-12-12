# Fresh RPC + adaptive recognition

This experiment freezes 180 unused official validation photos and 180 unused test photos (60 per clutter level), excluding every previous scene and catalog-reference filename. Catalog classes and models remain frozen. `fresh_manifest.json` includes all scene annotations, including both unknown pools.

Declared grid: 18 score-only routers x 144 identity gates; validation precision >=95%, matched unknown acceptance <=5%, mean encoder views <=2.5. Choose maximum correct-known recall, then precision, fewer views and declared order. No feasible router means a reject-all research fallback. Save selection before test recognition; frozen tight/four-view controls are declared before the run.

Routing encodes a tight view for every kept box. Confident tight matches, weak detector boxes and very low similarity crops skip extra views. Other crops receive 90/180/270-degree views, reusing the first vector. Average normalized vectors in the existing 128-D adapted space, then retrieve and apply the final calibrated gate. Labels never enter routing.

The GPU research job collects all four feature views to audit the full validation grid and the two frozen controls. Those collection times are not adaptive runtime timings. Runtime code activates only scheduled views. Saved benchmark query-view metadata describes the four-view feature cache; local runtime metadata describes scheduled views.

Private run: https://www.kaggle.com/code/divyashkigf/ps1-fresh-adaptive-20261002

```powershell
.\.venv-gpu\Scripts\python.exe experiments/adaptive_recognition/build_notebook.py
.\.venv-kaggle\Scripts\kaggle.exe kernels push -p experiments/adaptive_recognition --accelerator NvidiaTeslaT4 --timeout 3600
.\.venv-kaggle\Scripts\kaggle.exe kernels output divyashkigf/ps1-fresh-adaptive-20261002 -p runs/fresh-adaptive --file-pattern '^artifacts/'
.\.venv-gpu\Scripts\python.exe -m experiments.adaptive_recognition.verify
.\.venv-gpu\Scripts\python.exe -m experiments.adaptive_recognition.verify_local
```

`submitted-v1.ipynb` preserves the actual submission. Do not overwrite it when rebuilding tooling. Later local input-validation additions preserve inference semantics; those guards are not claimed to be present in the v1 GPU snapshot.

This is a fresh-photo test in the same public RPC domain/catalog. It is not a fresh-SKU or new-store test, and it is not a shelf-video or operational-alert evaluation. Pixel/dHash audit scope and unresolved heuristic similarities are reported separately. Academic/noncommercial research terms still apply.
