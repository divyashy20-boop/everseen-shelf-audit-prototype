import copy
import unittest
from shelf_audit.recovery_timing import analyze_recovery


class TimingTests(unittest.TestCase):
    def rows(self, truth, evidence=None, times=None):
        return [{'sequence': i, 'timestamp': t, 'group': 'g', 'context_id': 'camera',
                 'truth': {'z': v}, 'evidence': {'z': e}}
                for i, (t, v, e) in enumerate(zip(times if times is not None else [i*.5 for i in range(len(truth))],
                                                  truth, evidence if evidence is not None else truth))]

    def run_rows(self, rows):
        return analyze_recovery(rows, ['z'])

    def test_observed_transition_and_physical_time_bounds(self):
        result = self.run_rows(self.rows([False, True, True, True, True, True]))
        e = result['episodes'][0]
        self.assertEqual(e['status'], 'confirmed')
        self.assertEqual(e['observed_clear_delay_seconds'], 2)
        self.assertEqual(e['physical_clear_delay_bounds_seconds'], {'lower_inclusive': 2, 'upper_exclusive': 2.5})
        self.assertEqual(result['summary']['unanchored_zone_clear_confirmations'], 0)

    def test_veto_and_unknown_delay_are_retained(self):
        truth = [False]+[True]*8
        result = self.run_rows(self.rows(truth, [False, True, False, None, True, True, True, True, True]))
        e = result['episodes'][0]
        self.assertEqual(e['observed_clear_delay_seconds'], 3.5)
        self.assertEqual(e['first_eligible_clear'], .5)
        self.assertEqual(e['final_settling_since'], 2)
        self.assertEqual((e['clear_model_veto_observations'], e['clear_unknown_evidence_observations']), (1, 1))

    def test_reblocking_is_not_success_and_starts_new_attempt(self):
        result = self.run_rows(self.rows([False, True, True, False, True, True]))
        self.assertEqual([e['status'] for e in result['episodes']], ['reblocked', 'censored'])
        self.assertEqual(result['episodes'][0]['end_timestamp'], 1.5)
        self.assertFalse(result['episodes'][1]['onset_censored'])
        self.assertIsNone(result['summary']['observed_clear_delay_seconds']['median'])

    def test_all_boundaries_censor_and_do_not_bridge_history(self):
        for boundary in ('group', 'context_id', 'gap'):
            rows = self.rows([False, True, True, True, True, True])
            if boundary == 'gap':
                for row in rows[3:]: row['timestamp'] += 2
            else:
                for row in rows[3:]: row[boundary] = 'other'
            result = self.run_rows(rows)
            self.assertEqual(result['summary']['segments'], 2)
            self.assertEqual(result['summary']['confirmed_post_obstruction'], 0)
            self.assertEqual(result['episodes'][0]['end_timestamp'], 1)

    def test_unknown_truth_ends_scoring_before_unobserved_interval(self):
        result = self.run_rows(self.rows([False, True, None, True, True, True, True]))
        self.assertEqual(result['episodes'][0]['end_reason'], 'unknown_truth')
        self.assertEqual(result['episodes'][0]['end_timestamp'], .5)
        self.assertEqual(result['summary']['confirmed_post_obstruction'], 0)

    def test_initial_clear_and_unknowns_do_not_create_obstructions(self):
        for truth, expected in (([True]*7, 1), ([None]*7, 0), ([], 0)):
            result = self.run_rows(self.rows(truth))
            self.assertEqual(result['episodes'], [])
            self.assertEqual(result['summary']['unanchored_zone_clear_confirmations'], expected)
            self.assertEqual(result['summary']['observed_clear_delay_seconds']['samples'], 0)

    def test_bad_clear_evidence_flags_unsafe_and_unknown_truth(self):
        result = self.run_rows(self.rows([False]*5+[None], [True]*6))
        self.assertEqual(result['summary']['unsafe_clear_snapshots'], 1)
        self.assertEqual(result['summary']['clear_with_unknown_truth_snapshots'], 1)
        self.assertEqual(result['summary']['confirmed_post_obstruction'], 0)

    def test_invalid_input_rejected_before_replay(self):
        good = self.rows([False, True])
        for key, value in (('timestamp', True), ('timestamp', float('nan')), ('sequence', 0),
                           ('group', ''), ('context_id', None), ('truth', {}), ('evidence', {'z': 1})):
            rows = copy.deepcopy(good)
            rows[1][key] = value
            with self.assertRaises(ValueError): self.run_rows(rows)

    def test_zones_are_scored_independently(self):
        rows = self.rows([False]+[True]*5)
        for row in rows:
            row['truth']['other'] = False
            row['evidence']['other'] = False
        result = analyze_recovery(rows, ['z', 'other'])
        self.assertEqual(result['summary']['confirmed_post_obstruction'], 1)
        self.assertEqual(result['summary']['censored_before_first_clear'], 1)
        self.assertEqual(result['summary']['global_clear_snapshots'], 0)
