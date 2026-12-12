import json
import tempfile
import unittest
from pathlib import Path
from shelf_audit.camera_review import CameraReviewSession

CONFIG = {'scope': 'research', 'store_id': 'test', 'camera_id': 'fixed',
          'timeline_id': 'source', 'pose_guard': {'reference': 'fixture'}}


def row(sequence, timestamp, status='unknown'):
    return {'sequence': sequence, 'timestamp': timestamp,
            'quality': {'camera_pose': {'status': status, 'valid': status == 'stable',
                                      'reason': None if status == 'stable' else 'camera_moved_recalibrate' if status == 'moved' else 'insufficient_registration_support'}}}


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = Path(self.folder.name) / 'review.sqlite'
        self.session = CameraReviewSession(self.path, CONFIG)

    def tearDown(self):
        self.session.close()
        self.folder.cleanup()

    def test_persistent_unknown_opens_one_review_then_movement_escalates_once(self):
        for i in range(7):
            self.session.observe(row(i, i))
        event = self.session.pending_events()
        self.assertEqual([e['kind'] for e in event], ['OPEN'])
        self.assertEqual(event[0]['task']['opened_at'], 6)
        self.assertEqual(event[0]['task']['priority'], 70)
        for i in (7, 8, 9):
            self.session.observe(row(i, i, 'moved'))
        events = self.session.pending_events()
        self.assertEqual([e['kind'] for e in events], ['OPEN', 'ESCALATED'])
        self.assertEqual(events[0]['task']['id'], events[1]['task']['id'])
        self.assertEqual(self.session.snapshot()['state']['active']['priority'], 100)
        self.assertNotIn('sku', events[0]['task'])

    def test_known_pose_recovery_requires_continuous_time_and_never_clears_inventory(self):
        for i in range(7):
            self.session.observe(row(i, i, 'moved'))
        self.session.observe(row(7, 7, 'stable'))
        self.session.observe(row(8, 8, 'unknown'))
        for i in (9, 10, 11):
            self.session.observe(row(i, i, 'stable'))
        self.assertIsNotNone(self.session.snapshot()['state']['active'])
        result = self.session.observe(row(12, 12, 'stable'))
        self.assertEqual(result['events'][0]['kind'], 'RESOLVED')
        self.assertIsNone(self.session.snapshot()['state']['active'])
        self.assertIn('does not establish product visibility', result['events'][0]['task']['resolution'])

    def test_gap_and_restart_reset_pending_and_clear_windows_but_keep_active(self):
        for i in range(6):
            self.session.observe(row(i, i))
        self.session.observe(row(6, 10))
        self.assertFalse(self.session.pending_events())
        self.session.close()
        self.session = CameraReviewSession(self.path, CONFIG)
        for i in range(11, 18):
            self.session.observe(row(i, i))
        self.assertIsNotNone(self.session.snapshot()['state']['active'])
        self.session.observe(row(18, 18, 'stable'))
        self.session.observe(row(19, 19, 'stable'))
        self.session.close()
        self.session = CameraReviewSession(self.path, CONFIG)
        self.session.observe(row(20, 20, 'stable'))
        self.assertIsNotNone(self.session.snapshot()['state']['active'])

    def test_retry_is_idempotent_conflicts_and_bad_inputs_roll_back(self):
        first = row(0, 0)
        self.session.observe(first)
        self.assertTrue(self.session.observe(first)['duplicate'])
        before = self.session.snapshot()['state']
        with self.assertRaises(ValueError):
            self.session.observe(row(0, 0, 'moved'))
        with self.assertRaises(ValueError):
            self.session.observe(row(1, float('nan')))
        with self.assertRaises(ValueError):
            self.session.observe({'sequence': 1, 'timestamp': 1, 'quality': {'camera_pose': {'valid': True, 'status': 'unknown'}}})
        self.assertEqual(self.session.snapshot()['state'], before)

    def test_source_binding_context_isolation_and_delivery_ack(self):
        with self.assertRaises(ValueError):
            self.session.validate_binding('other', CONFIG['pose_guard'])
        for i in range(7):
            self.session.observe(row(i, i, 'moved'))
        event = self.session.pending_events()[0]
        self.session.acknowledge(event['id'])
        self.assertFalse(self.session.pending_events())
        self.assertIsNotNone(self.session.snapshot()['state']['active'])
        other = CameraReviewSession(self.path, dict(CONFIG, camera_id='other'))
        try:
            self.assertIsNone(other.snapshot()['state']['active'])
        finally:
            other.close()

    def test_camera_review_does_not_silently_enable_without_pose_guard(self):
        from shelf_audit.video_runner import monitor_video
        with self.assertRaises(ValueError):
            monitor_video('unused.mp4', Path(self.folder.name) / 'worker', review_session=self.session)


if __name__ == '__main__':
    unittest.main()
