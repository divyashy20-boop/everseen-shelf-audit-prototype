import json
import tempfile
import unittest
from pathlib import Path

from shelf_audit.audit_session import DurableAuditSession
from shelf_audit.domain import Zone
from shelf_audit.image_to_audit import (
    _load_spec, adapt_predictions, process_observation, validate_audit_spec,
    validate_mapping, verify_dashboard, write_dashboard,
)


class ImageToAuditTests(unittest.TestCase):
    def setUp(self):
        self.gallery = {"rpc:44", "rpc:58"}
        self.mapping = {"rpc:44": "catalog:cola"}
        self.zone = Zone("shelf", (0, 0, 1, 1), expected={"catalog:cola": 1},
                         allowed=["catalog:cola"], ordered=False)
        self.pins = {"test_model": "fixed"}
        self.config = {
            "scope": "research", "store_id": "test", "camera_id": "camera",
            "planogram_version": "v1", "timeline_id": "test-image",
            "catalog_binding": {"runtime_pins": self.pins, "namespace": "catalog",
                                "gallery_skus": ["catalog:cola"], "evidence": "explicit test mapping"},
            "zones": [{"id": "shelf", "bbox": [0, 0, 1, 1],
                       "expected": {"catalog:cola": 1}, "allowed": ["catalog:cola"], "ordered": False}],
        }

    def _session(self, path):
        return DurableAuditSession(path, self.config, self.pins)

    def test_explicit_mapping_preserves_geometry_confidence_and_identity(self):
        raw = [{"bbox": [.1, .2, .3, .4], "confidence": .91, "sku": "rpc:44",
                "similarity": .9, "margin": .08}]
        detections, rows, invalid = adapt_predictions(raw, self.mapping, [self.zone])
        self.assertEqual(detections[0].bbox, tuple(raw[0]["bbox"]))
        self.assertEqual(detections[0].confidence, .91)
        self.assertEqual(detections[0].sku, "catalog:cola")
        self.assertEqual(rows[0]["source_sku"], "rpc:44")
        self.assertEqual(rows[0]["sku"], "catalog:cola")
        self.assertEqual(rows[0]["assigned_zone"], "shelf")
        self.assertEqual(invalid, set())

    def test_unknown_and_unmapped_ids_remain_unknown(self):
        raw = [
            {"bbox": [.1, .1, .2, .2], "confidence": .9, "sku": None, "reason": "low_similarity"},
            {"bbox": [.3, .1, .4, .2], "confidence": .9, "sku": "rpc:58"},
        ]
        detections, rows, _ = adapt_predictions(raw, self.mapping, [self.zone])
        self.assertEqual([d.sku for d in detections], [None, None])
        self.assertEqual(rows[0]["mapping_status"], "rejected_or_unknown")
        self.assertEqual(rows[1]["mapping_status"], "unmapped")
        self.assertEqual(rows[1]["source_sku"], "rpc:58")
        self.assertIn("no explicit mapping", rows[1]["mapping_reason"])

    def test_duplicate_target_mapping_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "target IDs must be unique"):
            validate_mapping({"rpc:44": "catalog:cola", "rpc:58": "catalog:cola"},
                             self.gallery, "catalog", {"catalog:cola"})

    def test_unknown_source_and_wrong_namespace_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "absent from loaded gallery"):
            validate_mapping({"rpc:999": "catalog:cola"}, self.gallery, "catalog", {"catalog:cola"})
        with self.assertRaisesRegex(ValueError, "outside catalog_namespace"):
            validate_mapping({"rpc:44": "other:cola"}, self.gallery, "catalog", {"other:cola"})

    def test_invalid_zone_assignment_holds_all_zones(self):
        raw = [{"bbox": [.1, .1, .2, .2], "confidence": .9, "sku": "rpc:44"},
               {"bbox": [.8, .8, 1.1, .9], "confidence": .9, "sku": "rpc:44"}]
        # The malformed normalized box is rejected by Detection validation.
        with self.assertRaises(ValueError):
            adapt_predictions(raw, self.mapping, [self.zone])
        narrow = Zone("shelf", (0, 0, .8, 1), expected={"catalog:cola": 1}, ordered=False)
        outside = [{"bbox": [.1, .1, .2, .2], "confidence": .9, "sku": "rpc:44"},
                   {"bbox": [.9, .1, .99, .2], "confidence": .9, "sku": "rpc:44"}]
        _, rows, invalid = adapt_predictions(outside, self.mapping, [narrow])
        self.assertIsNone(rows[1]["assigned_zone"])
        self.assertEqual(invalid, {"shelf"})

    def test_unknown_identity_holds_stockout_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            session = self._session(Path(temp) / "audit.sqlite")
            try:
                _, visibility, receipt = process_observation(
                    session, {"predictions": [{"bbox": [.2, .2, .4, .5], "confidence": .9,
                                                "sku": None, "reason": "ambiguous_skus"}]},
                    self.mapping, [self.zone], {"shelf": True}, 0, "frame-0")
                self.assertEqual(visibility["shelf"], True)
                self.assertEqual(receipt["zones"]["shelf"]["status"], "held")
                self.assertIn("unknown_or_weak_product", receipt["zones"]["shelf"]["held_reasons"])
                self.assertFalse(any(e["kind"] == "SHELF_STOCKOUT" for e in receipt["events"]))
            finally:
                session.close()

    def test_low_confidence_holds_zone_and_does_not_emit_stockout(self):
        with tempfile.TemporaryDirectory() as temp:
            session = self._session(Path(temp) / "audit.sqlite")
            try:
                _, _, receipt = process_observation(
                    session, {"predictions": [{"bbox": [.2, .2, .4, .5], "confidence": .4,
                                                "sku": "rpc:44"}]},
                    self.mapping, [self.zone], {"shelf": True}, 0, "frame-0")
                self.assertEqual(receipt["zones"]["shelf"]["status"], "held")
                self.assertFalse(receipt["events"])
            finally:
                session.close()

    def test_temporal_confirmation_and_sqlite_outbox(self):
        with tempfile.TemporaryDirectory() as temp:
            db = Path(temp) / "audit.sqlite"
            session = self._session(db)
            try:
                receipts = [session.process(f"f{t}", t, [], {"shelf": True}, self.pins)
                            for t in (0, 3, 6)]
                self.assertFalse(receipts[0]["events"])
                self.assertFalse(receipts[1]["events"])
                self.assertEqual(receipts[2]["events"][0]["status"], "OPEN")
                self.assertEqual(receipts[2]["events"][0]["kind"], "SHELF_STOCKOUT")
                self.assertEqual(len(session.pending_events()), 1)
            finally:
                session.close()
            restarted = self._session(db)
            try:
                self.assertEqual(len(restarted.pending_events()), 1)
            finally:
                restarted.close()

    def test_config_must_bind_image_visibility_and_all_planogram_skus(self):
        spec = {"store_id": "s", "camera_id": "c", "planogram_version": "p",
                "catalog_evidence": "reviewed mapping", "catalog_namespace": "catalog",
                "source": {"sha256": "a" * 64, "width": 100, "height": 100},
                "sku_mapping": self.mapping,
                "visibility_evidence": {"source_image_sha256": "a" * 64, "method": "human review",
                                         "zones": {"shelf": True}},
                "zones": [{"id": "shelf", "bbox": [0, 0, 1, 1],
                           "expected": {"catalog:cola": 1}}]}
        zones, mapping, visibility = validate_audit_spec(spec, "a" * 64, 100, 100, self.gallery)
        self.assertEqual(mapping, self.mapping)
        self.assertEqual(visibility, {"shelf": True})
        self.assertEqual(zones[0].id, "shelf")
        with self.assertRaisesRegex(ValueError, "source SHA-256"):
            validate_audit_spec(spec, "b" * 64, 100, 100, self.gallery)
        spec["visibility_evidence"]["zones"] = {"other": True}
        with self.assertRaisesRegex(ValueError, "exactly the configured zones"):
            validate_audit_spec(spec, "a" * 64, 100, 100, self.gallery)

    def test_duplicate_json_keys_fail(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "config.json"
            path.write_text('{"sku_mapping":{"rpc:44":"catalog:a","rpc:44":"catalog:b"}}')
            with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
                _load_spec(path)

    def test_dashboard_provenance_and_synthetic_separation(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            (out / "annotated.jpg").write_bytes(b"test-image")
            evidence = {"source": {"sha256": "a" * 64}, "models": {}, "mapping_sha256": "b" * 64,
                        "visibility_evidence": {}, "predictions": [],
                        "audit": {"scope": "Research tasks", "events": [], "zones": {},
                                  "operational_alert": False},
                        "controlled_scenarios": [], "operational_alert": False}
            (out / "evidence.json").write_text(json.dumps(evidence))
            write_dashboard(out, evidence)
            self.assertTrue(verify_dashboard(out)["files_sha256"])
            (out / "evidence.json").write_text(json.dumps({**evidence, "controlled_scenarios": ["fake"]}))
            with self.assertRaisesRegex(ValueError, "provenance mismatch"):
                verify_dashboard(out)


if __name__ == "__main__":
    unittest.main()
