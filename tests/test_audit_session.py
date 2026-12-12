import copy
import json
from pathlib import Path
import tempfile
import unittest
from shelf_audit.audit_session import DurableAuditSession
from shelf_audit.video_monitor import VideoCoordinator, VideoFrame

PINS = {'checkpoint_sha256': 'fixed-detector', 'gallery_sha256': 'fixed-gallery'}
CONFIG = {'scope': 'research', 'store_id': 'public', 'camera_id': 'camera',
          'planogram_version': 'v1', 'timeline_id': 'source-video',
          'catalog_binding': {'runtime_pins': PINS, 'namespace': 'rpc',
                              'gallery_skus': ['rpc:1', 'rpc:2'],
                              'evidence': 'Matching public RPC catalog reference manifest'},
          'zones': [{'id': 'left', 'bbox': [0, 0, .45, 1], 'expected': {'rpc:1': 1}},
                    {'id': 'right', 'bbox': [.55, 0, 1, 1], 'expected': {'rpc:2': 1}}]}
VISIBLE = {'left': True, 'right': True}


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / 'audit.sqlite'
        self.session = DurableAuditSession(self.path, CONFIG, PINS)
    def tearDown(self):
        self.session.close(); self.temp.cleanup()
    def step(self, t, predictions=None, visible=None, ident=None):
        return self.session.process(ident or str(t), t, predictions or [], visible or VISIBLE, PINS)
    def open_tasks(self):
        for t in (0, 3, 6): result = self.step(t)
        return result
    def test_empty_success_needs_three_timed_observations(self):
        self.assertFalse(self.step(0)['events'])
        self.assertFalse(self.step(3)['events'])
        self.assertEqual([e['status'] for e in self.step(6)['events']], ['OPEN', 'OPEN'])
    def test_unknown_or_low_confidence_blocks_absence_before_engine_drops_it(self):
        for confidence, sku in ((.2, 'rpc:1'), (.8, None)):
            p = {'bbox': [.1, .1, .2, .2], 'confidence': confidence, 'sku': sku}
            result = self.step(confidence, [p])
            self.assertEqual(result['zones']['left']['status'], 'held')
            self.assertEqual(result['zones']['right']['status'], 'audited')
    def test_ambiguous_boundary_holds_both_zones(self):
        result = self.step(0, [{'bbox': [.4, .1, .6, .2], 'confidence': .9, 'sku': 'rpc:1'}])
        self.assertTrue(all(z['status'] == 'held' for z in result['zones'].values()))
    def test_unclear_zone_preserves_active_while_other_zone_can_resolve(self):
        self.open_tasks()
        p = {'bbox': [.7, .1, .8, .2], 'confidence': .9, 'sku': 'rpc:2'}
        self.step(9, [p], {'left': None, 'right': True})
        result = self.step(12, [p], {'left': False, 'right': True})
        self.assertEqual([e['zone'] for e in result['events']], ['right'])
        self.assertEqual(len(result['zones']['left']['active_tasks']), 1)
    def test_restart_retains_tasks_but_requires_fresh_clear_window(self):
        self.open_tasks()
        p = [{'bbox': [.1, .1, .2, .2], 'confidence': .9, 'sku': 'rpc:1'},
             {'bbox': [.7, .1, .8, .2], 'confidence': .9, 'sku': 'rpc:2'}]
        self.step(9, p)
        self.session.close()
        self.session = DurableAuditSession(self.path, CONFIG, PINS)
        self.assertFalse(self.step(12, p)['events'])
        self.assertEqual(len(self.step(15, p)['events']), 2)
    def test_restart_does_not_finish_pre_restart_confirmation(self):
        self.step(0); self.step(3)
        self.session.close()
        self.session = DurableAuditSession(self.path, CONFIG, PINS)
        self.assertFalse(self.step(6)['events'])
        self.assertFalse(self.step(9)['events'])
        self.assertEqual(len(self.step(12)['events']), 2)
    def test_retry_is_idempotent_and_conflicting_evidence_rejected(self):
        result = self.open_tasks()
        self.assertEqual(result, self.step(6))
        self.assertEqual(len(self.session.pending_events()), 2)
        with self.assertRaisesRegex(ValueError, 'changed evidence'):
            self.step(6, [{'bbox': [.1, .1, .2, .2], 'confidence': .8, 'sku': 'rpc:1'}])
    def test_transaction_failure_rolls_back_state_receipt_and_events(self):
        self.step(0); self.step(3)
        original = self.session._save
        def fail(state): raise RuntimeError('disk failure')
        self.session._save = fail
        with self.assertRaisesRegex(RuntimeError, 'disk failure'): self.step(6)
        self.assertFalse(self.session.pending_events())
        self.session._save = original
        self.assertEqual(len(self.step(6)['events']), 2)
    def test_invalidation_discards_pending_and_preserves_active(self):
        self.open_tasks(); self.session.invalidate(7)
        result = self.step(9, visible={'left': None, 'right': None})
        self.assertTrue(all(len(z['active_tasks']) == 1 for z in result['zones'].values()))
    def test_model_catalog_and_namespace_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError, 'outside matching'):
            self.step(0, [{'bbox': [.1, .1, .2, .2], 'confidence': .8, 'sku': 'other:1'}])
        with self.assertRaisesRegex(ValueError, 'pins changed'):
            self.session.process('x', 0, [], VISIBLE, {'checkpoint': 'other'})
        config = copy.deepcopy(CONFIG); config['zones'][0]['expected'] = {'rpc:999': 1}
        with self.assertRaisesRegex(ValueError, 'absent'):
            DurableAuditSession(self.path, config, PINS)
    def test_new_planogram_context_is_isolated_and_ack_survives_restart(self):
        self.open_tasks()
        first = self.session.pending_events()[0]['id']
        self.session.acknowledge(first)
        config = copy.deepcopy(CONFIG); config['planogram_version'] = 'v2'
        other = DurableAuditSession(self.path, config, PINS)
        try:
            self.assertFalse(other.pending_events())
            self.assertFalse(other.process('0', 0, [], VISIBLE, PINS)['events'])
        finally: other.close()
        self.assertEqual(len(self.session.pending_events()), 1)
    def test_coordinator_audits_before_cache_and_rejects_stale_result(self):
        class Gate:
            def measure(self, image):
                return {'motion': 0., 'basic_valid': True, 'reasons': []}
        coordinator = VideoCoordinator(gate=Gate())
        frame = VideoFrame(0, 0, 100, None)
        _, request = coordinator.observe(frame, True)
        calls = []
        def broken_audit(*args): calls.append('audit'); raise RuntimeError('audit failure')
        with self.assertRaises(RuntimeError):
            coordinator.complete(request, [], 100.1, on_audit=broken_audit,
                                 on_valid_result=lambda *a: calls.append('cache'))
        self.assertEqual(calls, ['audit'])
        coordinator = VideoCoordinator(gate=Gate())
        _, request = coordinator.observe(frame, True)
        result = coordinator.complete(request, [], 102, on_audit=lambda *a: calls.append('stale'))
        self.assertFalse(result['audit_committed'])
        self.assertEqual(calls, ['audit'])

    def test_actual_video_worker_writes_durable_audit_and_refuses_overwrite(self):
        import time
        from unittest.mock import patch
        import numpy as np
        from PIL import Image
        from shelf_audit.video_runner import monitor_video, VisibilityTimeline
        pattern = (np.indices((90, 160)).sum(axis=0) % 2 * 80 + 80).astype('uint8')
        image = Image.fromarray(pattern).convert('RGB')
        class Pipeline:
            def predict(self, image):
                return {'predictions': [], 'timing': {'pipeline_ms': 0}}
        def one_frame(*args, **kwargs):
            yield VideoFrame(0, 0, time.monotonic(), image)
        source = Path(self.temp.name) / 'source'; source.write_bytes(b'controlled-source')
        output = Path(self.temp.name) / 'worker'
        with patch('shelf_audit.video_runner.read_video', one_frame):
            result = monitor_video(source, output, Pipeline(),
                                   visibility=VisibilityTimeline([{'start': 0, 'end': 1, 'visible': True}]),
                                   audit_session=self.session, audit_runtime_pins=PINS)
        self.assertEqual(result['counts']['research_audit_commits'], 1)
        logged = json.loads((output / 'hypotheses.jsonl').read_text())
        self.assertTrue(logged['completion']['audit_committed'])
        self.assertEqual(logged['completion']['audit_result']['zones']['left']['status'], 'audited')
        self.assertFalse(self.session.pending_events())
        with self.assertRaisesRegex(ValueError, 'fresh video output'):
            monitor_video(source, output)

    def test_actual_video_worker_unknown_visibility_never_calls_audit(self):
        import time
        from unittest.mock import patch
        import numpy as np
        from PIL import Image
        from shelf_audit.video_runner import monitor_video
        image = Image.fromarray((np.indices((90, 160)).sum(axis=0) % 2 * 80 + 80).astype('uint8')).convert('RGB')
        class Pipeline:
            def predict(self, image): return {'predictions': []}
        def one_frame(*args, **kwargs): yield VideoFrame(0, 0, time.monotonic(), image)
        source = Path(self.temp.name) / 'source'; source.write_bytes(b'controlled-source')
        with patch('shelf_audit.video_runner.read_video', one_frame):
            result = monitor_video(source, Path(self.temp.name) / 'unknown', Pipeline(),
                                   audit_session=self.session, audit_runtime_pins=PINS)
        self.assertEqual(result['counts']['research_audit_commits'], 0)
        self.assertEqual(self.session.db.execute('SELECT count(*) FROM audit_receipts').fetchone()[0], 0)


if __name__ == '__main__': unittest.main()
