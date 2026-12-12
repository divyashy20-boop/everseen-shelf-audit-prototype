import copy
import json
import tempfile
import unittest
from pathlib import Path
from shelf_audit.__main__ import replay
from shelf_audit.demo_dashboard import scenario_view, sha, verify_bundle, write


class DashboardTests(unittest.TestCase):
    def fixture(self):
        config = {'store': 'sim', 'camera': 'camera', 'version': 'v1',
                  'zones': [{'id': 'shelf', 'bbox': [0, 0, 1, 1], 'expected': {'COLA': 1}, 'priority': 2}]}
        known = {'bbox': [.2, .2, .3, .5], 'confidence': .95, 'sku': 'COLA'}
        unknown = dict(known, sku=None)
        frames = [{'timestamp': t, 'motion': 0, 'valid': True, 'detections': [], 'inventory': {}} for t in (0, 3, 6, 9, 12, 15, 18)]
        frames[3].update(valid=False, detections=[known])
        frames[4]['detections'] = [unknown]
        for frame in frames[5:]: frame['detections'] = [known]
        return config, frames

    def view(self):
        config, frames = self.fixture()
        with tempfile.TemporaryDirectory() as directory:
            replay(config, frames, directory)
            trace = json.loads((Path(directory)/'trace.json').read_text())
        return scenario_view(config, frames, trace), config, frames, trace

    def test_task_history_is_time_local_and_restoring_an_earlier_snapshot_works(self):
        view, *_ = self.view()
        snapshots = view['snapshots']
        self.assertEqual(snapshots[0]['tasks'], [])
        self.assertEqual(snapshots[2]['tasks'][0]['status'], 'OPEN')
        self.assertEqual(len(snapshots[2]['events']), 1)
        self.assertEqual(snapshots[-1]['tasks'], [])
        self.assertEqual([e['status'] for e in snapshots[-1]['events']], ['OPEN', 'RESOLVED'])
        self.assertEqual(len(snapshots[2]['events']), 1)  # Later events cannot mutate prior history.

    def test_blocked_and_unknown_views_keep_task_and_mark_counts_stale(self):
        view, *_ = self.view()
        snapshots = view['snapshots']
        for index, status in ((3, 'blocked'), (4, 'unknown')):
            self.assertEqual(snapshots[index]['view_status'], status)
            self.assertFalse(snapshots[index]['zone_state_current'])
            self.assertEqual(snapshots[index]['last_trusted_audit'], 6)
            self.assertEqual(snapshots[index]['zones'], snapshots[2]['zones'])
            self.assertEqual(len(snapshots[index]['tasks']), 1)

    def test_source_alignment_and_invalid_event_lifecycle_rejected(self):
        _, config, frames, trace = self.view()
        with self.assertRaises(ValueError): scenario_view(config, frames[:-1], trace)
        altered = copy.deepcopy(trace)
        altered[0]['timestamp'] = 1
        with self.assertRaises(ValueError): scenario_view(config, frames, altered)
        altered = copy.deepcopy(trace)
        altered[2]['events'][0]['status'] = 'RESOLVED'
        with self.assertRaises(ValueError): scenario_view(config, frames, altered)

    def test_modified_bundle_and_path_escape_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('index.html', 'style.css', 'app.js', 'data.json'):
                (root/name).write_text('test')
            manifest = {'schema_version': 1, 'operational_alerts': False,
                        'files_sha256': {p.name: sha(p) for p in root.iterdir()}}
            write(root/'manifest.json', manifest)
            self.assertEqual(verify_bundle(root), manifest)
            (root/'app.js').write_text('altered')
            with self.assertRaises(ValueError): verify_bundle(root)
            manifest['files_sha256']['app.js'] = sha(root/'app.js')
            manifest['files_sha256']['../outside'] = 'invalid'
            write(root/'manifest.json', manifest)
            with self.assertRaises(ValueError): verify_bundle(root)
