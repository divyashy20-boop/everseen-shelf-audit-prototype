import copy
from itertools import product
from pathlib import Path
import tempfile
import unittest
from shelf_audit.domain import Zone, Detection
from shelf_audit.engine import audit
from shelf_audit.planogram import align_groups, effective_rule, order_evidence, utc_seconds
from shelf_audit.audit_session import DurableAuditSession

SKUS = ['demo:cola', 'demo:juice', 'demo:water', 'demo:offer']
PINS = {'model': 'CONTROLLED-NO-NEURAL-MODEL'}
ORIGIN = '2026-10-04T00:00:00Z'


def configuration(promotion=False):
    z = {'id': 'shelf', 'bbox': [0, 0, 1, 1], 'expected': {s: 1 for s in SKUS[:3]},
         'sequence': SKUS[:3], 'allowed': SKUS[:3]}
    if promotion:
        z['promotions'] = [{'id': 'offer', 'start': '2026-10-04T00:00:09Z',
                            'end': '2026-10-04T00:00:18Z', 'allowed': [SKUS[3]]}]
    return {'scope': 'research', 'store_id': 'controlled', 'camera_id': 'controlled',
            'planogram_version': 'ordered-v1', 'timeline_id': 'controlled-seconds',
            'time_origin_utc': ORIGIN,
            'catalog_binding': {'runtime_pins': PINS, 'namespace': 'demo', 'gallery_skus': SKUS,
                                'evidence': 'Injected software scenarios, not store measurements'},
            'zones': [z]}


def predictions(skus):
    return [{'bbox': [.06+i*.21, .4, .18+i*.21, .6], 'confidence': .9, 'sku': sku}
            for i, sku in enumerate(skus)]


class OrderTests(unittest.TestCase):
    def check(self, skus, **kwargs):
        z = Zone(**{**configuration()['zones'][0], **kwargs})
        return audit([z], [Detection(**p) for p in predictions(skus)], {}, 0)

    def test_same_counts_different_order(self):
        self.assertFalse(self.check(SKUS[:3])[0])
        issues, states = self.check([SKUS[1], SKUS[0], SKUS[2]])
        self.assertEqual([i['kind'] for i in issues.values()], ['PLANOGRAM_ORDER'])
        self.assertEqual(states[0]['order_evidence']['minimum_groups_to_remove'], 1)

    def test_missing_group_is_absence_not_wrong_order(self):
        issues, states = self.check([SKUS[0], SKUS[2]])
        self.assertEqual([i['kind'] for i in issues.values()], ['SHELF_STOCKOUT'])
        self.assertEqual(states[0]['order_evidence']['status'], 'compliant')

    def test_facings_collapse_and_repeated_reference_group(self):
        self.assertFalse(self.check([SKUS[0], SKUS[0], SKUS[1], SKUS[2]])[0])
        self.assertFalse(self.check([SKUS[0], SKUS[1], SKUS[0]], sequence=[SKUS[0], SKUS[1], SKUS[0]],
                                    expected={SKUS[0]: 2, SKUS[1]: 1})[0])
        self.assertTrue(self.check([SKUS[0], SKUS[1], SKUS[0], SKUS[2]])[0])

    def test_reverse_direction_and_permitted_extra(self):
        self.assertFalse(self.check(list(reversed(SKUS[:3])), order_direction='right_to_left')[0])
        self.assertFalse(self.check([SKUS[0], SKUS[3], SKUS[1], SKUS[2]], allowed=SKUS)[0])

    def test_sequence_does_not_imply_minimum_facings(self):
        self.assertFalse(self.check([], expected={})[0])

    def test_unknown_and_weak_boxes_cannot_prove_absence_or_order(self):
        z = Zone(**configuration()['zones'][0])
        for p in ({'bbox': [.1,.4,.2,.6], 'confidence': .3, 'sku': SKUS[0]},
                  {'bbox': [.1,.4,.2,.6], 'confidence': .9, 'sku': None}):
            issues, states = audit([z], [Detection(**p)], {}, 0)
            self.assertTrue(states[0]['uncertain'])
            self.assertFalse(any(i['kind'] in ('SHELF_STOCKOUT', 'PLANOGRAM_ORDER') for i in issues.values()))

    def test_multiple_rows_and_close_centers_are_unknown(self):
        z = Zone(**configuration()['zones'][0])
        for boxes in ([ [.1,.1,.2,.2], [.4,.8,.5,.9] ],
                      [ [.1,.4,.2,.6], [.115,.4,.215,.6] ]):
            ds = [Detection(b, .9, s) for b, s in zip(boxes, SKUS)]
            self.assertEqual(order_evidence(z, ds, effective_rule(z))['status'], 'unknown')

    def test_resource_bound(self):
        z = Zone(**configuration()['zones'][0])
        ds = [Detection((.1,.4,.2,.6), .9, SKUS[0])]*513
        self.assertEqual(order_evidence(z, ds, effective_rule(z))['reason'], 'order_resource_bound')

    def test_alignment_matches_independent_exhaustive_subsequence_oracle(self):
        # Enumerate all observed subsequences instead of using the implementation's DP.
        for n in range(5):
            for observed in product('ab', repeat=n):
                for expected in ([], ['a'], ['a','b'], ['a','b','a']):
                    longest = 0
                    for mask in range(1<<n):
                        subseq = [observed[i] for i in range(n) if mask & (1<<i)]
                        it = iter(expected)
                        if all(any(v == item for v in it) for item in subseq):
                            longest = max(longest, len(subseq))
                    self.assertEqual(align_groups(observed, expected)['minimum_groups_to_remove'], n-longest)


class PromotionTests(unittest.TestCase):
    def test_timezone_and_start_inclusive_end_exclusive(self):
        self.assertEqual(utc_seconds(ORIGIN), utc_seconds('2026-10-04T05:30:00+05:30'))
        z = Zone(**configuration(True)['zones'][0]); origin = utc_seconds(ORIGIN)
        self.assertNotIn(SKUS[3], effective_rule(z, origin+8)['allowed'])
        self.assertIn(SKUS[3], effective_rule(z, origin+9)['allowed'])
        self.assertNotIn(SKUS[3], effective_rule(z, origin+18)['allowed'])

    def test_missing_clock_holds_engine(self):
        z = Zone(**configuration(True)['zones'][0])
        issues, states = audit([z], [], {}, 0)
        self.assertFalse(issues); self.assertTrue(states[0]['uncertain'])

    def test_zero_override_removes_minimum_and_can_replace_order(self):
        config = configuration(True); z = config['zones'][0]
        z['promotions'][0].update(expected_overrides={SKUS[0]: 0}, sequence=[SKUS[1],SKUS[2]])
        rule = effective_rule(Zone(**z), utc_seconds(ORIGIN)+9)
        self.assertNotIn(SKUS[0], rule['expected']); self.assertIn(SKUS[0], rule['allowed'])
        self.assertEqual(rule['sequence'], SKUS[1:3])

    def test_invalid_promotion_configs_rejected(self):
        mutations = [{'start': '2026-10-04T00:00:09'}, {'end': '2026-10-04T00:00:08Z'},
                     {'expected_overrides': {SKUS[0]: True}}, {'expected_overrides': {SKUS[0]: -1}},
                     {'allowed': 'bad'}, {'unexpected': 1}, {'sequence': [SKUS[0],SKUS[0]]}]
        for change in mutations:
            z = copy.deepcopy(configuration(True)['zones'][0]); z['promotions'][0].update(change)
            with self.assertRaises(ValueError): Zone(**z)
        z = configuration(True)['zones'][0]; z['promotions'].append({**z['promotions'][0], 'id': 'overlap'})
        with self.assertRaisesRegex(ValueError, 'Overlapping'): Zone(**z)
        z = configuration(True)['zones'][0]; del z['promotions'][0]['start']
        with self.assertRaisesRegex(ValueError, 'start and end'): Zone(**z)

    def test_invalid_order_configs_rejected(self):
        for change in ({'ordered': False}, {'order_direction': 'vertical'}, {'order_x_tolerance': float('nan')},
                       {'order_row_tolerance': True}, {'sequence': SKUS*17}):
            with self.assertRaises(ValueError): Zone(**{**configuration()['zones'][0], **change})


class DurablePlanogramTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.path = Path(self.temp.name)/'state.sqlite'
        self.config = configuration(True); self.session = DurableAuditSession(self.path, self.config, PINS)
    def tearDown(self):
        self.session.close(); self.temp.cleanup()
    def step(self, t, skus=SKUS, visible=True):
        return self.session.process(str(t), t, predictions(skus), {'shelf': visible}, PINS)
    def test_cancel_during_occlusion_then_fresh_reopen_after_expiry(self):
        for t in (0,3,6): result = self.step(t)
        self.assertEqual([(e['kind'],e['status']) for e in result['events']], [('MISPLACEMENT','OPEN')])
        result = self.step(9, visible=False)
        self.assertEqual([e['status'] for e in result['events']], ['CANCELLED'])
        self.assertEqual(result['zones']['shelf']['status'], 'held')
        self.assertEqual(result['zones']['shelf']['last_trusted_state']['observed_at'], 6)
        self.assertEqual(result, self.step(9, visible=False))
        self.step(12); self.step(15)
        self.assertFalse(self.step(18)['events']); self.assertFalse(self.step(21)['events'])
        self.assertEqual([e['status'] for e in self.step(24)['events']], ['OPEN'])
        self.assertEqual(len(self.session.pending_events()), 3)

    def test_boundary_resets_unfinished_confirmation(self):
        self.step(3, []); self.step(6, [])
        self.assertFalse(self.step(9, [])['events']); self.assertFalse(self.step(12, [])['events'])
        self.assertEqual(len(self.step(15, [])['events']), 3)

    def test_semantically_unchanged_promotion_preserves_active(self):
        self.session.close(); self.config['zones'][0]['promotions'][0]['allowed'] = [SKUS[0]]
        self.session = DurableAuditSession(self.path, self.config, PINS)
        for t in (0,3,6): self.step(t)
        self.assertFalse(self.step(9)['events'])
        self.assertEqual(len(self.step(12)['zones']['shelf']['active_tasks']), 1)

    def test_catalogue_and_clock_validated_before_creating_database(self):
        for mutation in ('clock', 'sequence', 'promotion'):
            config = configuration(True); new = Path(self.temp.name)/(mutation+'.sqlite')
            if mutation == 'clock': del config['time_origin_utc']
            if mutation == 'sequence': config['zones'][0]['sequence'] = ['demo:absent']
            if mutation == 'promotion': config['zones'][0]['promotions'][0]['allowed'] = ['demo:absent']
            with self.assertRaises(ValueError): DurableAuditSession(new, config, PINS)
            self.assertFalse(new.exists())

    def test_policy_cancellation_transaction_rolls_back(self):
        for t in (0,3,6): self.step(t)
        original = self.session._save
        def fail(state): raise RuntimeError('disk failure')
        self.session._save = fail
        with self.assertRaises(RuntimeError): self.step(9)
        self.assertEqual(len(self.session.pending_events()), 1)
        self.session._save = original
        self.assertEqual([e['status'] for e in self.step(9)['events']], ['CANCELLED'])

    def test_restart_retains_rule_history_and_receipt(self):
        for t in (0,3,6): self.step(t)
        result = self.step(9)
        self.session.close(); self.session = DurableAuditSession(self.path, self.config, PINS)
        self.assertEqual(result, self.step(9))
        self.assertFalse(self.step(12)['events'])
        self.assertEqual(len(self.session.pending_events()), 2)

    def test_order_ambiguity_never_resolves_active_order(self):
        self.session.close(); config = configuration()
        self.session = DurableAuditSession(self.path, config, PINS)
        wrong = [SKUS[1],SKUS[0],SKUS[2]]
        for t in (0,3,6): self.step(t, wrong)
        p = predictions(SKUS[:3]); p[0]['bbox'] = [.06,.05,.18,.15]
        for t in (9,12): result = self.session.process(str(t),t,p,{'shelf':True},PINS)
        self.assertFalse(result['events']); self.assertEqual(result['zones']['shelf']['status'],'held')
        self.assertEqual(result['zones']['shelf']['active_tasks'][0]['kind'],'PLANOGRAM_ORDER')

    def test_classic_replay_rejects_scheduled_policy_before_writing(self):
        from shelf_audit.__main__ import replay
        output = Path(self.temp.name)/'legacy'
        with self.assertRaisesRegex(ValueError, 'DurableAuditSession'): replay(self.config, [], output)
        self.assertFalse(output.exists())
