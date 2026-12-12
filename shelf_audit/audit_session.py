"""Research audit bridge: catalog-bound observations, per-zone holds and atomic persistence."""
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import threading
from .domain import Detection, Zone, box, deduplicate, assign
from .engine import audit, TemporalValidator
from .planogram import configured_skus, effective_rule, utc_seconds
from .occupancy import occupancy_evidence


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


class DurableAuditSession:
    """Single research timeline. Frame timestamps are source seconds, never POS wall time.

    A restart retains active tasks but discards unfinished confirmation/clear windows.
    The config binds store/camera/planogram, media timeline, model pins and catalogue.
    A different config has isolated state; it does not resolve previous-context tasks.
    """
    def __init__(self, path, config, runtime_pins):
        self.config = json.loads(canonical(config))
        config = self.config
        for key in ('store_id', 'camera_id', 'planogram_version', 'timeline_id'):
            if not isinstance(config.get(key), str) or not config[key]:
                raise ValueError('Store/camera/planogram/timeline identity required')
        if config.get('scope') != 'research':
            raise ValueError('Only research audit sessions are supported')
        binding = config.get('catalog_binding', {})
        if binding.get('runtime_pins') != runtime_pins or not runtime_pins:
            raise ValueError('Catalogue/model binding mismatch')
        if not binding.get('evidence') or not binding.get('namespace'):
            raise ValueError('Matching catalogue source evidence is required')
        self.skus = set(binding.get('gallery_skus', []))
        if not self.skus or any(not isinstance(s, str) or not s.startswith(binding['namespace'] + ':') for s in self.skus):
            raise ValueError('Catalogue membership/namespace mismatch')
        self.zones = [Zone(**z) for z in config.get('zones', [])]
        if not self.zones or len({z.id for z in self.zones}) != len(self.zones):
            raise ValueError('Unique audit zones required')
        for z in self.zones:
            if not configured_skus(z) <= self.skus:
                raise ValueError('Planogram SKU absent from matching catalogue')
        self.time_origin = utc_seconds(config['time_origin_utc']) if 'time_origin_utc' in config else None
        if any(z.promotions for z in self.zones) and self.time_origin is None:
            raise ValueError('Scheduled promotions require explicit time_origin_utc for this source timeline')
        self.context_id = digest(config)
        self.runtime_pins = json.loads(canonical(runtime_pins))
        self.lock = threading.RLock()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS audit_states(context TEXT PRIMARY KEY, payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS audit_receipts(context TEXT, observation TEXT, fingerprint TEXT,
                result TEXT, PRIMARY KEY(context, observation));
            CREATE TABLE IF NOT EXISTS audit_outbox(id TEXT PRIMARY KEY, context TEXT,
                payload TEXT NOT NULL, delivered INTEGER NOT NULL DEFAULT 0);
        """)
        with self.lock, self.db:
            self.db.execute('BEGIN IMMEDIATE')
            state = self._load()
            for item in state['zones'].values():
                item['pending'] = {}; item['clearing'] = {}
            self._save(state)

    def _load(self):
        row = self.db.execute('SELECT payload FROM audit_states WHERE context=?', (self.context_id,)).fetchone()
        if row:
            return json.loads(row[0])
        return {'last': None, 'zones': {z.id: {'last': None, 'pending': {}, 'active': {},
                                             'clearing': {}, 'trusted_state': None} for z in self.zones}}

    def _save(self, state):
        self.db.execute('INSERT OR REPLACE INTO audit_states VALUES (?,?)',
                        (self.context_id, canonical(state)))

    def invalidate(self, timestamp, zones=None):
        if isinstance(timestamp, bool) or not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError('Invalid source timestamp')
        with self.lock, self.db:
            self.db.execute('BEGIN IMMEDIATE')
            state = self._load()
            selected=set(state['zones']) if zones is None else set(zones)
            if not selected<=set(state['zones']): raise ValueError('Unknown invalidated zone')
            if zones is None:
                state['last'] = max(timestamp, state['last'] if state['last'] is not None else timestamp)
            for name in selected:
                item=state['zones'][name]
                item['pending'] = {}; item['clearing'] = {}
                item['last'] = max(timestamp,item['last'] if item['last'] is not None else timestamp)
            self._save(state)

    def process(self, observation_id, timestamp, predictions, visibility, runtime_pins):
        if not isinstance(observation_id, str) or not observation_id:
            raise ValueError('Observation identity required')
        if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError('Invalid source timestamp')
        if runtime_pins != self.runtime_pins:
            raise ValueError('Inference pins changed')
        if not isinstance(predictions, list):
            raise ValueError('Explicit successful model predictions required')
        if not isinstance(visibility, dict) or set(visibility) != {z.id for z in self.zones}:
            raise ValueError('Visibility must cover exact configured zones')
        if any(v is not None and type(v) is not bool for v in visibility.values()):
            raise ValueError('Visibility must be true/false/unknown')
        fingerprint = digest({'timestamp': timestamp, 'predictions': predictions, 'visibility': visibility})
        buckets = {z.id: [] for z in self.zones}
        held = {z.id: ([] if visibility[z.id] is True else ['visibility_not_clear']) for z in self.zones}
        for p in predictions:
            d = Detection(box(p['bbox']), p['confidence'], p.get('sku'), p.get('angle'))
            if d.sku is not None and d.sku not in self.skus:
                raise ValueError('Inference SKU outside matching catalogue')
            overlaps = [z for z in self.zones if min(d.bbox[2], z.bbox[2]) > max(d.bbox[0], z.bbox[0])
                        and min(d.bbox[3], z.bbox[3]) > max(d.bbox[1], z.bbox[1])]
            contained = [z for z in overlaps if d.bbox[0] >= z.bbox[0] and d.bbox[1] >= z.bbox[1]
                         and d.bbox[2] <= z.bbox[2] and d.bbox[3] <= z.bbox[3]]
            if len(overlaps) != 1 or len(contained) != 1:
                for z in overlaps:
                    held[z.id].append('ambiguous_product_geometry')
                continue
            z = contained[0]
            # The older engine ignores <.5 detections. Such objects cannot prove absence.
            if (d.sku is None or d.confidence < .5 or
                    p.get('inference_geometry', {}).get('boundary_uncertain')):
                held[z.id].append('unknown_or_weak_product')
            else:
                buckets[z.id].append(d)
        with self.lock, self.db:
            self.db.execute('BEGIN IMMEDIATE')
            receipt = self.db.execute('SELECT fingerprint,result FROM audit_receipts WHERE context=? AND observation=?',
                                      (self.context_id, observation_id)).fetchone()
            if receipt:
                if receipt[0] != fingerprint:
                    raise ValueError('Repeated observation has changed evidence')
                return json.loads(receipt[1])
            state = self._load()
            if state['last'] is not None and timestamp <= state['last']:
                raise ValueError('Audit source timestamps must increase')
            events, results = [], {}
            wall_time = None if self.time_origin is None else self.time_origin + timestamp
            for z in self.zones:
                saved = state['zones'][z.id]
                rule = effective_rule(z, wall_time)
                generated = []
                if z.sequence or z.promotions:
                    previous = saved.get('rule_id')
                    if previous is not None and previous != rule['rule_id']:
                        # Administrative policy changes are not evidence of physical recovery.
                        for key, issue in list(saved['active'].items()):
                            if issue['kind'] in ('SHELF_STOCKOUT', 'LOW_FACINGS', 'MISPLACEMENT',
                                                 'PLANOGRAM_ORDER', 'INVENTORY_MISMATCH_REVIEW'):
                                generated.append(dict(issue, key=key, status='CANCELLED', timestamp=timestamp,
                                                      reason='planogram_rule_changed', previous_rule_id=previous,
                                                      rule_id=rule['rule_id']))
                                del saved['active'][key]
                        saved['pending'] = {}; saved['clearing'] = {}
                    saved['rule_id'] = rule['rule_id']
                temporal = TemporalValidator()
                for key in ('pending', 'active', 'clearing', 'last'):
                    setattr(temporal, key, saved[key])
                issues, states = ({}, []) if held[z.id] else audit([z], buckets[z.id], {}, timestamp, wall_time)
                if states and states[0]['uncertain']:
                    held[z.id].append('engine_assignment_uncertain')
                # Confident, fully contained expected products establish a
                # lower bound even when other products prevent an absence or
                # complete-count conclusion. Visibility still must be clear.
                presence = {}
                if held[z.id] and visibility[z.id] is True and rule['status'] == 'known':
                    counted = [d for d in deduplicate(buckets[z.id]) if assign(d,self.zones) == z.id]
                    for sku,minimum in rule.get('expected',z.expected).items():
                        n = sum(d.sku == sku for d in counted)
                        if n >= minimum:
                            presence[sku] = {'visible_facings_lower_bound':n,'minimum':minimum,
                                             'observed_at':timestamp}
                # A producer may already have invalidated another zone at a later
                # source time while this still-current zone inference was running.
                if held[z.id] and temporal.last is not None and timestamp<=temporal.last:
                    temporal.pending.clear(); temporal.clearing.clear()
                else:
                    generated.extend(temporal.update_presence(timestamp,presence) if presence
                                     else temporal.update(timestamp, None if held[z.id] else issues))
                if not held[z.id]:
                    saved['trusted_state'] = {'observed_at': timestamp, **states[0]}
                for key in ('pending', 'active', 'clearing', 'last'):
                    saved[key] = getattr(temporal, key)
                results[z.id] = {'status': 'held' if held[z.id] else 'audited',
                                 'held_reasons': sorted(set(held[z.id])),
                                 'current_occupancy': occupancy_evidence(z, predictions, visibility[z.id]),
                                 'expected_skus': sorted(rule.get('expected', z.expected)),
                                 'last_trusted_state': saved['trusted_state'],
                                 'active_tasks': list(temporal.active.values())}
                if presence:
                    results[z.id]['presence_lower_bounds'] = presence
                    results[z.id]['presence_scope'] = 'Positive count-task recovery only; full zone count and absence remain held.'
                for event in generated:
                    event.update(context_id=self.context_id, store_id=self.config['store_id'],
                                 camera_id=self.config['camera_id'], planogram_version=self.config['planogram_version'],
                                 timeline_id=self.config['timeline_id'], operational_alert=False)
                    ident = digest(event)
                    self.db.execute('INSERT OR IGNORE INTO audit_outbox(id,context,payload) VALUES (?,?,?)',
                                    (ident, self.context_id, canonical(event)))
                    events.append({'id': ident, **event})
            state['last'] = timestamp
            result = {'context_id': self.context_id, 'observation_id': observation_id, 'timestamp': timestamp,
                      'zones': results, 'events': events, 'scope': 'Research tasks; inventory/POS not joined'}
            self._save(state)
            self.db.execute('INSERT INTO audit_receipts VALUES (?,?,?,?)',
                            (self.context_id, observation_id, fingerprint, canonical(result)))
            return result

    def pending_events(self):
        with self.lock:
            return [{'id': i, **json.loads(p)} for i, p in self.db.execute(
                'SELECT id,payload FROM audit_outbox WHERE context=? AND delivered=0 ORDER BY rowid',
                (self.context_id,))]

    def acknowledge(self, ident):
        with self.lock, self.db:
            self.db.execute('UPDATE audit_outbox SET delivered=1 WHERE context=? AND id=?', (self.context_id, ident))

    def close(self):
        with self.lock:
            self.db.close()
