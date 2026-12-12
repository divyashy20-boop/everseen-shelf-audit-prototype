# Gallery expansion and metric adaptation

The private notebook mounts the author-linked RPC dataset and the completed frozen DINOv2 baseline output. Internet is disabled. It reuses fingerprinted source/weights and cached query features, preserving exact original gallery/query membership and image hashes.

Candidates are declared before encoding: original 5-reference gallery; 32 references; 32 references with 0/90/180/270-degree rotations; and a 384→256→128 GELU metric projection at epochs 5/10/20. The MLP is fitted only on official training exemplars from the 160 known classes; the 40 validation/test unknown classes never enter the fitting set. Loss combines a cosine classifier cross entropy with 0.5 supervised contrastive loss, balanced batches of 16 classes × 8 examples, AdamW 1e-3/1e-4, temperature .07, seed 42. DINOv2 stays frozen.

All candidates use the original validation queries and the predeclared score/margin grid. Select correctly accepted known coverage under >=95% accepted-known precision and <=5% unknown false acceptance; ties prefer precision, a smaller gallery and no projection. Save validation comparison and `selection.json` before loading cached test features. Only the selected candidate receives test scores. This is iterative public-data research on the previously used test cohort, not a fresh blind or full RPC benchmark.

The selected encoder/gallery are exported for offline inference. `shelf_audit.sku_projection.load_sku_encoder` supports the original bundle and an adapted bundle containing a fingerprinted `adapter.json`, `projection.pth` and `base/` encoder. Fingerprints prevent mixing galleries across different heads. Preserve the original five-reference baseline.

```powershell
.\.venv-gpu\Scripts\python.exe experiments\sku_adaptation\build_notebook.py
.\.venv-kaggle\Scripts\kaggle.exe kernels push -p experiments\sku_adaptation --accelerator NvidiaTeslaT4 --timeout 3600
```

All data-derived artifacts remain RPC research artifacts under CC BY-NC-SA 4.0. Actual performance is recorded after completion; more references or a learned head are not assumed to improve accuracy.

Version 1 completed; the submitted notebook is preserved separately. `docs/SKU_ADAPTATION.md` reports validation-only selection, measured test results and actual local runtime. Verify downloaded outputs without fitting or tuning:

```powershell
.\.venv-gpu\Scripts\python.exe -m experiments.sku_adaptation.verify_results
.\.venv-gpu\Scripts\python.exe -m experiments.sku_retrieval.verify_runtime --artifacts runs/sku-adaptation/artifacts --output runs/sku-adaptation-local/runtime.json
.\.venv-gpu\Scripts\python.exe -m experiments.sku_adaptation.write_report
```
