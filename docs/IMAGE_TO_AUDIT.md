# Image-to-audit integration

`python -m shelf_audit.image_to_audit` connects a single image inference to the
existing research `DurableAuditSession`. It requires an explicit, image-bound
audit config; it never infers a catalog mapping, shelf geometry or visibility.

The config must contain:

- `source.sha256`, `source.width`, `source.height`: exact input image identity.
- `catalog_namespace`, `catalog_evidence`, and `sku_mapping`: explicit mapping
  from loaded gallery IDs (for example `rpc:44`) to the chosen planogram IDs.
  Every mapping target must be unique; every planogram SKU must be mapped.
- `zones`: reviewed normalized zones and the existing planogram fields accepted
  by `shelf_audit.domain.Zone`.
- `visibility_evidence`: exact source image hash, a stated review method, and
  one `true`/`false`/`null` value per zone.
- `store_id`, `camera_id`, and `planogram_version`.

Example shape only; placeholder values are deliberately not valid project data:

```json
{
  "store_id": "REVIEWED_STORE_ID",
  "camera_id": "REVIEWED_CAMERA_ID",
  "planogram_version": "REVIEWED_VERSION",
  "catalog_namespace": "REVIEWED_NAMESPACE",
  "catalog_evidence": "Describe the independently reviewed catalog crosswalk",
  "source": {"sha256": "<64 lowercase hex chars>", "width": 100, "height": 100},
  "sku_mapping": {"rpc:44": "REVIEWED_NAMESPACE:PRODUCT_ID"},
  "visibility_evidence": {
    "source_image_sha256": "<same 64 lowercase hex chars>",
    "method": "Describe who/how the view was reviewed",
    "zones": {"REVIEWED_ZONE": null}
  },
  "zones": [{
    "id": "REVIEWED_ZONE", "bbox": [0.1, 0.1, 0.9, 0.9],
    "expected": {"REVIEWED_NAMESPACE:PRODUCT_ID": 1}
  }]
}
```

Run from the repository root with `.venv-gpu`. Choose a new output directory
under `runs/final_demo_recovery/` for each run. A still image is one observation;
it may record an issue as pending, but cannot by itself satisfy the existing
three-observation / six-second alert confirmation rule. The generated
`dashboard.html` is an image-only review artifact. It is not merged into the
existing controlled-scenario dashboard bundle.

The repository currently has no reviewed `rpc:*` to shelf-catalog crosswalk,
no source-bound planogram geometry for the saved RPC photo, and no matching
per-zone visibility evidence. Therefore a real-image shelf audit must remain
blocked until those exact inputs are supplied. The integration does not create
defaults for them.
