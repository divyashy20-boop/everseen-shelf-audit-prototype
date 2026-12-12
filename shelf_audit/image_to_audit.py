"""Explicit, uncertainty-aware bridge from one real image to a research shelf audit.

The audit config is source-image-bound and must provide reviewed zones, a one-to-one
SKU mapping, and per-zone visibility evidence. A single image is one observation;
it cannot satisfy the temporal alert confirmation window by itself.
"""
import argparse
import hashlib
import html
import json
from pathlib import Path

from .audit_session import DurableAuditSession
from .domain import Detection, Zone
from .image_pipeline import ImagePipeline
from .image_postprocess import load_postprocess_policy
from .sku_projection import load_sku_encoder
from .sku_retrieval import SKUGallery, file_sha
from .vision import RFDETRDetector


def validate_mapping(mapping, gallery_skus, namespace, planogram_skus):
    """Validate explicit source-gallery -> planogram IDs; never infer names."""
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("An explicit non-empty sku_mapping object is required")
    if not isinstance(namespace, str) or not namespace:
        raise ValueError("Explicit target catalog_namespace is required")
    if any(not isinstance(k, str) or not k or not isinstance(v, str) or not v for k, v in mapping.items()):
        raise ValueError("SKU mappings require non-empty string IDs")
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Conflicting SKU mapping: target IDs must be unique")
    if any(not value.startswith(namespace + ":") for value in mapping.values()):
        raise ValueError("Mapped target SKU is outside catalog_namespace")
    unknown_sources = set(mapping) - set(gallery_skus)
    if unknown_sources:
        raise ValueError("Mapping contains source SKU absent from loaded gallery: " + ", ".join(sorted(unknown_sources)))
    missing_targets = set(planogram_skus) - set(mapping.values())
    if missing_targets:
        raise ValueError("Planogram SKU lacks an explicit gallery mapping: " + ", ".join(sorted(missing_targets)))
    return dict(sorted(mapping.items()))


def validate_audit_spec(spec, image_sha256, width, height, gallery_skus):
    """Validate audit inputs against this exact image and the loaded gallery."""
    if not isinstance(spec, dict):
        raise ValueError("Audit config must be a JSON object")
    source = spec.get("source")
    if not isinstance(source, dict) or source.get("sha256") != image_sha256:
        raise ValueError("Audit config source SHA-256 must match the input image")
    if (source.get("width"), source.get("height")) != (width, height):
        raise ValueError("Audit config source dimensions must match the input image")
    zones_data = spec.get("zones")
    if not isinstance(zones_data, list) or not zones_data:
        raise ValueError("Explicit calibrated zones are required")
    zones = [Zone(**row) for row in zones_data]
    if len({z.id for z in zones}) != len(zones):
        raise ValueError("Duplicate zone IDs")
    planogram_skus = set()
    for zone in zones:
        planogram_skus.update(zone.expected)
        planogram_skus.update(zone.allowed)
        planogram_skus.update(zone.sequence)
        for promotion in zone.promotions:
            planogram_skus.update(promotion.get("expected", {}))
            planogram_skus.update(promotion.get("allowed", []))
            planogram_skus.update(promotion.get("sequence", []))
    mapping = validate_mapping(spec.get("sku_mapping"), gallery_skus,
                               spec.get("catalog_namespace"), planogram_skus)
    visibility = spec.get("visibility_evidence")
    if not isinstance(visibility, dict) or visibility.get("source_image_sha256") != image_sha256:
        raise ValueError("Visibility evidence must be bound to this exact image SHA-256")
    if not isinstance(visibility.get("method"), str) or not visibility["method"].strip():
        raise ValueError("Visibility evidence method/source must be stated")
    zone_visibility = visibility.get("zones")
    if not isinstance(zone_visibility, dict) or set(zone_visibility) != {z.id for z in zones}:
        raise ValueError("Visibility evidence must cover exactly the configured zones")
    if any(value is not None and type(value) is not bool for value in zone_visibility.values()):
        raise ValueError("Zone visibility must be true, false, or null (unknown)")
    for key in ("store_id", "camera_id", "planogram_version", "catalog_evidence"):
        if not isinstance(spec.get(key), str) or not spec[key].strip():
            raise ValueError(f"Explicit {key} is required")
    return zones, mapping, dict(zone_visibility)


def adapt_predictions(predictions, mapping, zones):
    """Map pipeline hypotheses to domain Detection objects, preserving rejects."""
    if not isinstance(predictions, list):
        raise ValueError("Image pipeline predictions must be a list")
    detections, audit_predictions, invalid_assignment_zones = [], [], set()
    for index, prediction in enumerate(predictions):
        if not isinstance(prediction, dict) or "bbox" not in prediction or "confidence" not in prediction:
            raise ValueError(f"Malformed pipeline prediction at index {index}")
        source_sku = prediction.get("sku")
        mapped_sku = mapping.get(source_sku) if source_sku is not None else None
        detection = Detection(tuple(prediction["bbox"]), float(prediction["confidence"]), mapped_sku,
                              prediction.get("angle"))
        overlaps = [z for z in zones if min(detection.bbox[2], z.bbox[2]) > max(detection.bbox[0], z.bbox[0])
                    and min(detection.bbox[3], z.bbox[3]) > max(detection.bbox[1], z.bbox[1])]
        contained = [z for z in overlaps if detection.bbox[0] >= z.bbox[0]
                     and detection.bbox[1] >= z.bbox[1] and detection.bbox[2] <= z.bbox[2]
                     and detection.bbox[3] <= z.bbox[3]]
        valid_zone = len(overlaps) == 1 and len(contained) == 1
        if not valid_zone:
            # An unassigned product makes absence evidence unsafe. If it touches
            # no configured zone, hold all zones because the calibration may be incomplete.
            invalid_assignment_zones.update(z.id for z in overlaps)
            if not overlaps:
                invalid_assignment_zones.update(z.id for z in zones)
        row = dict(prediction)
        row["source_sku"] = source_sku
        row["sku"] = mapped_sku
        row["mapping_status"] = ("mapped" if mapped_sku is not None else
                                 "unmapped" if source_sku is not None else "rejected_or_unknown")
        row["assigned_zone"] = contained[0].id if valid_zone else None
        if source_sku is not None and mapped_sku is None:
            row["mapping_reason"] = "no explicit mapping; identity retained as unknown"
        if not valid_zone:
            row["zone_reason"] = "ambiguous_or_outside_calibrated_zones"
        detections.append(detection)
        audit_predictions.append(row)
    return detections, audit_predictions, invalid_assignment_zones


def process_observation(session, pipeline_result, mapping, zones, visibility, timestamp, observation_id):
    detections, predictions, invalid_zones = adapt_predictions(pipeline_result.get("predictions"), mapping, zones)
    effective_visibility = {name: (None if name in invalid_zones else value)
                            for name, value in visibility.items()}
    receipt = session.process(observation_id, timestamp, [
        {"bbox": list(d.bbox), "confidence": d.confidence, "sku": d.sku,
         **({"angle": d.angle} if d.angle is not None else {}),
         **({"inference_geometry": row.get("inference_geometry", {})} if row.get("inference_geometry") else {})}
        for d, row in zip(detections, predictions)
    ], effective_visibility, session.runtime_pins)
    return predictions, effective_visibility, receipt


def write_dashboard(output, evidence):
    """Write a self-contained, actual-image-only review page and integrity manifest."""
    output = Path(output)
    payload = json.dumps(evidence, ensure_ascii=False, allow_nan=False).replace("</", "<\\/")
    html_text = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Image shelf audit evidence</title>
<style>body{font:16px system-ui;margin:2rem auto;max-width:1200px;padding:0 1rem;color:#18332c}h1,h2{margin:.5rem 0}small,.muted{color:#52655f}.badge{display:inline-block;padding:.3rem .7rem;border-radius:1rem;background:#edf2ee;margin:.2rem}img{max-width:100%;max-height:78vh;object-fit:contain;background:#eef2ef;border:1px solid #ccd8d1}.grid{display:grid;grid-template-columns:minmax(0,2fr) minmax(280px,1fr);gap:1rem}.card{border:1px solid #d4ded8;border-radius:12px;padding:1rem;margin:.7rem 0}.unknown{color:#9b5d00}.known{color:#08775b}pre{white-space:pre-wrap;overflow-wrap:anywhere}@media(max-width:800px){.grid{grid-template-columns:1fr}}</style>
<h1>Image-derived shelf audit evidence</h1><p class="badge">Research output · no operational alerts</p><p class="muted">This page contains one actual image inference and its separately configured audit result. It does not contain controlled/synthetic scenarios.</p>
<div class="grid"><section class="card"><img src="annotated.jpg" alt="Input image with detected product boxes"></section><aside><div class="card"><h2>Audit state</h2><div id="status"></div></div><div class="card"><h2>Zone results</h2><div id="zones"></div></div></aside></div>
<section class="card"><h2>Product hypotheses</h2><pre id="products"></pre></section><section class="card"><h2>Provenance</h2><pre id="provenance"></pre></section>
<script type="application/json" id="evidence">""" + payload + """</script><script>const e=JSON.parse(document.querySelector('#evidence').textContent);document.querySelector('#status').textContent=e.audit.scope+' · '+e.audit.events.length+' confirmed temporal events';document.querySelector('#zones').textContent=Object.entries(e.audit.zones).map(([n,z])=>`${n}: ${z.status}; ${z.held_reasons.join(', ')||'no hold reason'}; active tasks ${z.active_tasks.length}`).join('\\n');document.querySelector('#products').textContent=e.predictions.map((p,i)=>`${i+1}. ${p.sku||'Unknown / rejected'} · detector ${Number(p.confidence).toFixed(3)} · ${p.mapping_status}${p.reason?` · ${p.reason}`:''}${p.assigned_zone?` · zone ${p.assigned_zone}`:' · unassigned zone'}`).join('\\n')||'No products detected.';document.querySelector('#provenance').textContent=JSON.stringify({source:e.source,models:e.models,mapping_sha256:e.mapping_sha256,visibility_evidence:e.visibility_evidence},null,2);</script></html>"""
    (output / "dashboard.html").write_text(html_text, encoding="utf-8")
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
             for p in output.iterdir() if p.is_file() and p.name != "manifest.json"}
    manifest = {"schema_version": 1, "files_sha256": files, "operational_alerts": False,
                "scope": "One image-derived audit only; no controlled scenarios"}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def verify_dashboard(output):
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or manifest.get("operational_alerts") is not False:
        raise ValueError("Invalid image audit dashboard manifest")
    for name, sha in manifest.get("files_sha256", {}).items():
        path = output / name
        if path.parent != output or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError("Image audit dashboard provenance mismatch: " + name)
    if not {"dashboard.html", "annotated.jpg", "evidence.json"}.issubset(manifest["files_sha256"]):
        raise ValueError("Image audit dashboard is incomplete")
    evidence = json.loads((output / "evidence.json").read_text(encoding="utf-8"))
    if evidence.get("audit", {}).get("operational_alert") is not False:
        raise ValueError("Research-only audit evidence must not claim operational alerts")
    if evidence.get("controlled_scenarios") != []:
        raise ValueError("Synthetic scenarios cannot be merged into image audit evidence")
    return manifest


def _load_spec(path):
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key: " + key)
            result[key] = value
        return result
    return json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=unique_pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("image", "audit-config", "checkpoint", "metadata", "bundle", "gallery", "postprocess", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--threshold", type=float, default=0.2)
    parser.add_argument("--timestamp", type=float, default=0.0,
                        help="Source-time seconds for this single observation; one image cannot confirm an alert")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    from PIL import Image, ImageDraw
    root = Path(__file__).resolve().parent.parent
    output = Path(args.output).resolve()
    allowed_root = (root / "runs" / "final_demo_recovery").resolve()
    if not output.is_relative_to(allowed_root) or output == allowed_root:
        parser.error("--output must be a new child directory of runs/final_demo_recovery")
    if output.exists():
        parser.error("Output already exists; choose a fresh unique directory")
    image_path = Path(args.image).resolve()
    try:
        with Image.open(image_path) as handle:
            image = handle.convert("RGB")
        image_sha = file_sha(image_path)
        config = _load_spec(args.audit_config)
        gallery_root = Path(args.gallery)
        gallery_manifest = json.loads((gallery_root / "gallery.json").read_text(encoding="utf-8-sig"))
        zones, mapping, visibility = validate_audit_spec(config, image_sha, image.width, image.height,
                                                         gallery_manifest.get("classes", []))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error("Audit prerequisites failed before model loading: " + str(error))
    encoder = load_sku_encoder(args.bundle, args.device)
    if gallery_manifest.get("encoder_id") != encoder.encoder_id:
        parser.error("Loaded gallery metadata does not match the selected encoder")
    gallery, gallery_meta = SKUGallery.load(args.gallery, encoder.encoder_id)
    checkpoint_sha = file_sha(args.checkpoint)
    policy = load_postprocess_policy(args.postprocess, checkpoint_sha, encoder.encoder_id,
                                     gallery_meta["sha256"], args.threshold)
    detector = RFDETRDetector(args.checkpoint, args.metadata, args.threshold, args.device)
    pipeline = ImagePipeline(detector, encoder, gallery, gallery_meta["policy"], device=args.device,
                             postprocess=policy)
    result = pipeline.predict(image)
    mapping_sha = hashlib.sha256(json.dumps(mapping, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    runtime_pins = {"checkpoint_sha256": checkpoint_sha, "metadata_sha256": file_sha(args.metadata),
                    "encoder_id": encoder.encoder_id, "gallery_sha256": gallery_meta["sha256"],
                    "postprocess_sha256": file_sha(args.postprocess), "sku_mapping_sha256": mapping_sha,
                    "source_image_sha256": image_sha}
    audit_config = {"scope": "research", "store_id": config["store_id"], "camera_id": config["camera_id"],
                    "planogram_version": config["planogram_version"], "timeline_id": "image:" + image_sha,
                    "catalog_binding": {"runtime_pins": runtime_pins, "namespace": config["catalog_namespace"],
                                        "gallery_skus": sorted(set(mapping.values())),
                                        "evidence": config["catalog_evidence"] + "; explicit one-to-one mapping"},
                    "zones": config["zones"]}
    output.mkdir(parents=True, exist_ok=False)
    session = DurableAuditSession(output / "audit.sqlite", audit_config, runtime_pins)
    try:
        predictions, effective_visibility, receipt = process_observation(
            session, result, mapping, zones, visibility, args.timestamp, image_sha)
        pending = session.pending_events()
    finally:
        session.close()
    evidence = {"source": {"path": str(image_path), "sha256": image_sha, "width": image.width, "height": image.height},
                "models": runtime_pins, "mapping_sha256": mapping_sha, "mapping": mapping,
                "visibility_evidence": {"method": config["visibility_evidence"]["method"],
                                        "source_image_sha256": image_sha, "zones": effective_visibility},
                "predictions": predictions, "audit": receipt, "pending_sqlite_events": pending,
                "controlled_scenarios": [], "operational_alert": False,
                "scope": "Single source image; tasks require temporal confirmation across valid observations."}
    (output / "pipeline.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (output / "evidence.json").write_text(json.dumps(evidence, indent=2, allow_nan=False), encoding="utf-8")
    annotated = image.copy()
    annotated.thumbnail((1400, 1400))
    draw = ImageDraw.Draw(annotated)
    for row in predictions:
        x1, y1, x2, y2 = row["bbox"]
        color = "lime" if row["sku"] else "orange"
        rect = (x1 * annotated.width, y1 * annotated.height, x2 * annotated.width, y2 * annotated.height)
        draw.rectangle(rect, outline=color, width=3)
        label = (row["sku"] or "UNKNOWN") + f" {row['confidence']:.2f}"
        draw.text((rect[0], rect[1]), label, fill=color)
    annotated.save(output / "annotated.jpg")
    write_dashboard(output, evidence)
    verify_dashboard(output)
    print(json.dumps({"output": str(output), "detections": len(predictions),
                      "mapped_identities": sum(p["sku"] is not None for p in predictions),
                      "held_zones": sum(z["status"] == "held" for z in receipt["zones"].values()),
                      "events": len(receipt["events"]), "dashboard_verified": True,
                      "operational_alert": False}, indent=2))


if __name__ == "__main__":
    main()
