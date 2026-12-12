"""Offline observed obstruction episodes, with explicit incomplete follow-up.

Human truth scores the replay; it does not create an automatic clear classifier.
An observed transition only brackets when the obstruction physically disappeared.
"""
import math
import statistics
from collections import Counter
from .visibility_recovery import VisibilityRecovery


def analyze_recovery(rows, zones, clear_seconds=2., min_clear_observations=3, max_gap=.75):
    recovery = VisibilityRecovery(zones, clear_seconds, min_clear_observations, max_gap)
    if not isinstance(rows, list):
        raise ValueError('Observation list required')
    previous = None
    for row in rows:
        if not isinstance(row, dict) or type(row.get('sequence')) is not int or row['sequence'] < 0:
            raise ValueError('Nonnegative integer source frame required')
        t = row.get('timestamp')
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or t < 0:
            raise ValueError('Finite nonnegative timestamp required')
        if previous and (row['sequence'] <= previous['sequence'] or t <= previous['timestamp']):
            raise ValueError('Distinct increasing frames and timestamps required')
        for key in ('group', 'context_id'):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError('Explicit group and camera context required')
        for key in ('truth', 'evidence'):
            values = row.get(key)
            if not isinstance(values, dict) or set(values) != set(zones) or any(v is not None and type(v) is not bool for v in values.values()):
                raise ValueError('Complete boolean/unknown truth and evidence required')
        previous = row

    episodes, replay, unsafe, unscored, unanchored = [], [], [], [], []
    active = {}
    prior_truth, prior_visible = {}, {}
    previous = None
    segment = 0

    def finish(zone, status, end, reason):
        episode = active.pop(zone)
        episode.update(status=status, end_sequence=end['sequence'], end_timestamp=end['timestamp'], end_reason=reason)
        episode['followup_after_first_clear_seconds'] = (
            None if episode['first_observed_clear'] is None else end['timestamp'] - episode['first_observed_clear'])
        episodes.append(episode)

    for row in rows:
        boundary = None
        if previous:
            boundary = ('context_changed' if row['context_id'] != previous['context_id'] else
                        'group_changed' if row['group'] != previous['group'] else
                        'observation_gap' if row['timestamp'] - previous['timestamp'] > max_gap else None)
        if previous is None or boundary:
            if boundary:
                for zone in list(active):
                    finish(zone, 'censored', previous, boundary)
            segment += 1
            recovery = VisibilityRecovery(zones, clear_seconds, min_clear_observations, max_gap)
            prior_truth, prior_visible = {}, {}
        recovered = recovery.update(row['timestamp'], row['evidence'], row['context_id'])
        replay.append({'sequence': row['sequence'], 'timestamp': row['timestamp'], 'group': row['group'],
                       'segment': segment, 'boundary': boundary, 'recovery': recovered})
        for zone in zones:
            truth, evidence = row['truth'][zone], row['evidence'][zone]
            visible = recovered['zones'][zone]['visible']
            if visible is True and truth is not True:
                (unsafe if truth is False else unscored).append({'sequence': row['sequence'], 'timestamp': row['timestamp'], 'zone': zone})
            if truth is None:
                if zone in active:
                    finish(zone, 'censored', previous, 'unknown_truth')
            elif truth is False:
                if zone in active and active[zone]['first_observed_clear'] is not None:
                    finish(zone, 'reblocked', row, 'observed_obstruction_returned')
                if zone not in active:
                    active[zone] = {'zone': zone, 'group': row['group'], 'context_id': row['context_id'], 'segment': segment,
                                    'start_sequence': row['sequence'], 'first_observed_blocked': row['timestamp'],
                                    'onset_censored': prior_truth.get(zone) is not True,
                                    'last_observed_blocked': row['timestamp'], 'last_blocked_sequence': row['sequence'],
                                    'first_observed_clear': None, 'first_clear_sequence': None,
                                    'first_eligible_clear': None, 'clear_model_veto_observations': 0,
                                    'clear_unknown_evidence_observations': 0,
                                    'confirmation_timestamp': None, 'observed_clear_delay_seconds': None,
                                    'physical_clear_delay_bounds_seconds': None, 'final_settling_since': None}
                active[zone].update(last_observed_blocked=row['timestamp'], last_blocked_sequence=row['sequence'])
            elif zone in active:
                episode = active[zone]
                if episode['first_observed_clear'] is None:
                    episode.update(first_observed_clear=row['timestamp'], first_clear_sequence=row['sequence'])
                if evidence is True and episode['first_eligible_clear'] is None:
                    episode['first_eligible_clear'] = row['timestamp']
                if evidence is False:
                    episode['clear_model_veto_observations'] += 1
                elif evidence is None:
                    episode['clear_unknown_evidence_observations'] += 1
                if visible is True:
                    episode.update(confirmation_timestamp=row['timestamp'],
                                   observed_clear_delay_seconds=row['timestamp'] - episode['first_observed_clear'],
                                   physical_clear_delay_bounds_seconds={
                                       'lower_inclusive': row['timestamp'] - episode['first_observed_clear'],
                                       'upper_exclusive': row['timestamp'] - episode['last_observed_blocked']},
                                   final_settling_since=recovered['zones'][zone]['clear_since'])
                    finish(zone, 'confirmed', row, 'clear_confirmed')
            elif visible is True and prior_visible.get(zone) is not True:
                unanchored.append({'sequence': row['sequence'], 'timestamp': row['timestamp'], 'zone': zone, 'segment': segment})
            prior_truth[zone], prior_visible[zone] = truth, visible
        previous = row
    if previous:
        for zone in list(active):
            finish(zone, 'censored', previous, 'sequence_end')
    episodes.sort(key=lambda e: (e['start_sequence'], e['zone']))
    delays = [e['observed_clear_delay_seconds'] for e in episodes if e['status'] == 'confirmed']
    counts = Counter(e['status'] for e in episodes)
    summary = {'observations': len(rows), 'zone_snapshots': len(rows)*len(zones), 'segments': segment,
               'observed_obstruction_episodes': len(episodes),
               'confirmed_post_obstruction': counts['confirmed'], 'reblocked_before_confirmation': counts['reblocked'],
               'censored_episodes': counts['censored'],
               'censored_before_first_clear': sum(e['status'] == 'censored' and e['first_observed_clear'] is None for e in episodes),
               'censored_after_first_clear': sum(e['status'] == 'censored' and e['first_observed_clear'] is not None for e in episodes),
               'unanchored_zone_clear_confirmations': len(unanchored),
               'global_clear_snapshots': sum(r['recovery']['global_visibility'] is True for r in replay),
               'unsafe_clear_snapshots': len(unsafe), 'clear_with_unknown_truth_snapshots': len(unscored),
               'observed_clear_delay_seconds': {'samples': len(delays), 'median': statistics.median(delays) if delays else None,
                                                'min': min(delays) if delays else None, 'max': max(delays) if delays else None},
               'policy': {'clear_seconds': clear_seconds, 'min_clear_observations': min_clear_observations, 'max_gap': max_gap},
               'automatic_clear_or_deployment_gate_passed': False,
               'scope': 'Offline external-clear replay. Initial clear windows are not recoveries. Censored episodes are not zero-delay successes; sampling brackets physical transitions.'}
    return {'summary': summary, 'episodes': episodes, 'replay': replay,
            'unsafe_clear': unsafe, 'clear_with_unknown_truth': unscored, 'unanchored_confirmations': unanchored}
