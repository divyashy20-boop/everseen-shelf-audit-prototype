# Frozen RPC crop retrieval

Run builders from the `ps1` root. This is a bounded research benchmark using oracle RPC crops, not an end-to-end checkout or shelf metric. Public data terms are CC BY-NC-SA 4.0.

`build_notebook.py` embeds the committed gallery, encoder and membership code plus locally pinned author-linked annotation hashes. It creates a private Kaggle GPU notebook with the RPC dataset mounted. The frozen DINOv2 code commit and official weights are downloaded once in the notebook, fingerprinted, and packaged for offline local use.

Five reference crops per SKU come only from official training exemplars. Closed retrieval uses all 200 classes. Open retrieval uses 160; 20 entire classes are held out for validation unknowns, and another 20 for test unknowns. Query cohorts sample 60 scenes per easy/medium/hard level from each official validation/test split. Queries belonging to the other split's unknown class pool are omitted and counted. Score/margin calibration is saved before test encoding. Test output never changes the gallery, encoder or policy.

After completion, download reports, galleries, examples and encoder source/weights into `runs/sku-retrieval/artifacts`. Keep `encoder/.source-cache` out of downloads; it is recreated and verified locally. `verify_runtime.py` checks saved cloud/local decisions and scores, then measures identical batch-1 and batch-32 preprocessing/encoding/retrieval workloads with five warmups and twenty measurements. `build_runtime_notebook.py` packages the same procedure for a separate private T4 run mounting the completed benchmark's output. It performs no accuracy tuning.

```powershell
.\.venv-gpu\Scripts\python.exe experiments\sku_retrieval\build_notebook.py
.\.venv-kaggle\Scripts\kaggle.exe kernels push -p experiments\sku_retrieval --accelerator NvidiaTeslaT4 --timeout 3600
.\.venv-gpu\Scripts\python.exe -m experiments.sku_retrieval.verify_runtime --artifacts runs/sku-retrieval/artifacts --output runs/sku-runtime-local/runtime.json
.\.venv-gpu\Scripts\python.exe experiments\sku_retrieval\build_runtime_notebook.py
.\.venv-kaggle\Scripts\kaggle.exe kernels push -p experiments\sku_runtime --accelerator NvidiaTeslaT4 --timeout 1800
```

Use `python -m shelf_audit.sku_recognize --help` for standalone offline inference. The RPC gallery contains numbered RPC products; it does not supply identities for arbitrary SKU110K/Everseen shelf products. Local bundle checks refuse altered code, weights, embeddings or encoder/preprocessing mismatches. Example decisions are qualitative parity checks; the full held-out cohort defines reported accuracy.
