"""Durable research review tasks for persistent unverified camera geometry.

This queue has no product identities, stock counts or inventory decisions.
Restored pose can resolve a camera task, but never supplies shelf visibility.
"""
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import threading


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


class CameraReviewSession:
    def __init__(self, path, config, confirm_seconds=6., clear_seconds=3.,
                 min_observations=3, max_gap=2.):
        if config.get('scope') != 'research':
            raise ValueError('Research camera-review scope required')
        for key in ('store_id', 'camera_id', 'timeline_id'):
            if not isinstance(config.get(key), str) or not config[key]:
                raise ValueError('Camera review context required')
        if not config.get('pose_guard'):
            raise ValueError('Pinned pose-guard manifest required')
        for value in (confirm_seconds, clear_seconds, max_gap):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError('Positive finite review timing required')
        if isinstance(min_observations, bool) or not isinstance(min_observations, int) or min_observations < 2:
            raise ValueError('Repeated observations required')
        self.config = json.loads(canonical(config))
        self.policy = {'confirm_seconds': confirm_seconds, 'clear_seconds': clear_seconds,
                       'min_observations': min_observations, 'max_gap': max_gap}
        self.context_id = fingerprint({'config': self.config, 'policy': self.policy})
        self.lock = threading.RLock()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS camera_review_states(context TEXT PRIMARY KEY, payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS camera_review_receipts(context TEXT, observation TEXT, fingerprint TEXT,
                PRIMARY KEY(context, observation));
            CREATE TABLE IF NOT EXISTS camera_review_outbox(id TEXT PRIMARY KEY, context TEXT, payload TEXT NOT NULL,
                delivered INTEGER NOT NULL DEFAULT 0);
        ''')
        with self.lock, self.db:
            self.db.execute('BEGIN IMMEDIATE')
            state = self._load()
            # A restart does not complete a partly observed confirmation/recovery.
            state['pending'] = state['clearing'] = None
            self._save(state)

    def validate_binding(self, timeline_id, pose_guard):
        if timeline_id != self.config['timeline_id'] or pose_guard != self.config['pose_guard']:
            raise ValueError('Camera review source/pose context mismatch')

    def _load(self):
        row = self.db.execute('SELECT payload FROM camera_review_states WHERE context=?', (self.context_id,)).fetchone()
        return json.loads(row[0]) if row else {'last': None, 'pending': None, 'clearing': None,
                                              'active': None, 'generation': 0, 'last_resolved': None}

    def _save(self, state):
        self.db.execute('INSERT OR REPLACE INTO camera_review_states VALUES (?,?)',
                        (self.context_id, canonical(state)))

    def _event(self, kind, task, timestamp):
        value = {'schema_version': 1, 'kind': kind, 'timestamp': timestamp, 'task': dict(task),
                 'scope': 'Research camera-geometry review only; no inventory or operational delivery.'}
        value['id'] = fingerprint({'context': self.context_id, 'task': task['id'], 'kind': kind})
        self.db.execute('INSERT INTO camera_review_outbox(id,context,payload) VALUES (?,?,?)',
                        (value['id'], self.context_id, canonical(value)))
        return value

    def observe(self, row):
        sequence = row.get('sequence')
        timestamp = row.get('timestamp')
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
            raise ValueError('Nonnegative source sequence required')
        if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError('Finite source timestamp required')
        pose = row.get('quality', {}).get('camera_pose')
        if not isinstance(pose, dict):
            pose = {'valid': False, 'status': 'unknown', 'reason': 'pose_evidence_missing'}
        if type(pose.get('valid')) is not bool or pose.get('status') not in ('stable', 'unknown', 'moved'):
            raise ValueError('Explicit stable/unknown/moved pose evidence required')
        if pose['valid'] != (pose['status'] == 'stable'):
            raise ValueError('Contradictory pose evidence')
        reason = pose.get('reason') or 'pose_not_verified'
        if not isinstance(reason, str) or not reason or len(reason) > 250:
            raise ValueError('Bounded pose reason required')
        safe = pose['valid'] is True
        evidence_id = str(sequence)
        evidence_sha = fingerprint({'sequence': sequence, 'timestamp': timestamp, 'pose': pose})
        with self.lock, self.db:
            self.db.execute('BEGIN IMMEDIATE')
            previous = self.db.execute('SELECT fingerprint FROM camera_review_receipts WHERE context=? AND observation=?',
                                       (self.context_id, evidence_id)).fetchone()
            if previous:
                if previous[0] != evidence_sha:
                    raise ValueError('Repeated source observation has different pose evidence')
                return {'events': [], 'duplicate': True, 'active': self._load()['active']}
            state = self._load()
            if state['last'] is not None and timestamp <= state['last']:
                raise ValueError('Increasing source timestamp required')
            if state['last'] is not None and timestamp-state['last'] > self.policy['max_gap']:
                state['pending'] = state['clearing'] = None
            events = []
            if safe:
                state['pending'] = None
                if state['active']:
                    if state['clearing'] is None:
                        state['clearing'] = {'start': timestamp, 'observations': 0}
                    state['clearing']['observations'] += 1
                    if (timestamp-state['clearing']['start'] >= self.policy['clear_seconds']
                            and state['clearing']['observations'] >= self.policy['min_observations']):
                        resolved = dict(state['active'], status='RESOLVED', resolved_at=timestamp,
                                        resolution='Pose agrees with pinned reference for the configured clear window. This does not establish product visibility.')
                        events.append(self._event('RESOLVED', resolved, timestamp))
                        state['last_resolved'] = resolved
                        state['active'] = state['clearing'] = None
            else:
                state['clearing'] = None
                if state['active'] is None:
                    if state['pending'] is None:
                        state['pending'] = {'start': timestamp, 'first_sequence': sequence,
                                            'observations': 0, 'moved_seen': False, 'reasons': {}}
                    pending = state['pending']
                    pending['observations'] += 1
                    pending['moved_seen'] = pending['moved_seen'] or pose['status'] == 'moved'
                    pending['reasons'][reason] = pending['reasons'].get(reason, 0)+1
                    if (timestamp-pending['start'] >= self.policy['confirm_seconds']
                            and pending['observations'] >= self.policy['min_observations']):
                        state['generation'] += 1
                        task = {'id': fingerprint({'context': self.context_id, 'generation': state['generation']}),
                            'kind': 'CAMERA_GEOMETRY_REVIEW', 'status': 'OPEN',
                            'store_id': self.config['store_id'], 'camera_id': self.config['camera_id'],
                            'timeline_id': self.config['timeline_id'], 'context_id': self.context_id,
                            'first_seen_at': pending['start'], 'opened_at': timestamp,
                            'first_sequence': pending['first_sequence'], 'last_sequence': sequence,
                            'last_seen_at': timestamp, 'observations': pending['observations'],
                            'moved_seen': pending['moved_seen'], 'reason_counts': dict(pending['reasons']),
                            'priority': 100 if pending['moved_seen'] else 70,
                            'action': 'Check the camera mount and static landmarks; recalibrate shelf zones if the camera moved.',
                            'inventory_interpretation': 'Unavailable geometry. This task does not indicate an empty shelf or stockout.'}
                        state['active'] = task
                        state['pending'] = None
                        events.append(self._event('OPEN', task, timestamp))
                else:
                    task = state['active']
                    task.update(last_sequence=sequence, last_seen_at=timestamp, observations=task['observations']+1)
                    task['reason_counts'][reason] = task['reason_counts'].get(reason, 0)+1
                    if pose['status'] == 'moved' and not task['moved_seen']:
                        task.update(moved_seen=True, priority=100)
                        events.append(self._event('ESCALATED', task, timestamp))
            state['last'] = timestamp
            self._save(state)
            self.db.execute('INSERT INTO camera_review_receipts VALUES (?,?,?)',
                            (self.context_id, evidence_id, evidence_sha))
            return {'events': events, 'duplicate': False, 'active': state['active']}

    def snapshot(self):
        with self.lock:
            return {'context_id': self.context_id, 'config': self.config, 'policy': self.policy,
                    'state': self._load(), 'operational_alerts': False,
                    'scope': 'Durable local research camera review; no product/visibility decision.'}

    def pending_events(self):
        with self.lock:
            return [json.loads(row[0]) for row in self.db.execute(
                'SELECT payload FROM camera_review_outbox WHERE context=? AND delivered=0 ORDER BY rowid',
                (self.context_id,)).fetchall()]

    def acknowledge(self, event_id):
        with self.lock, self.db:
            self.db.execute('UPDATE camera_review_outbox SET delivered=1 WHERE context=? AND id=?',
                            (self.context_id, event_id))

    def close(self):
        self.db.close()
