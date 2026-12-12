"""Independent interval/count audit; does not import the analyzer or recovery runtime."""
import argparse
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(run):
    result = json.loads((run/'analysis.json').read_text())
    data = json.loads((run/'input.json').read_text())
    provenance = result['provenance']
    source = Path(provenance['source_run'])
    assert sha(run/'input.json') == provenance['input_sha256'], 'Input fingerprint'
    for name, pin in provenance['source_artifact_sha256'].items():
        assert sha(source/name) == pin, 'Source fingerprint: '+name
    for name, pin in provenance['analysis_source_sha256'].items():
        assert sha(run/'source_snapshot'/name) == pin, 'Analysis snapshot: '+name
    original = json.loads((source/'summary.json').read_text())
    checked = json.loads((source/'verification.json').read_text())
    assert checked['passed'] is True and checked['independent_metric_and_recovery_replay'] is True
    for name, pin in checked['artifact_pins'].items():
        assert sha(source/name) == pin, 'Original verification binding'
    manifest = json.loads((source/'source_snapshot/manifest.json').read_text())
    labels_path = source/'source_snapshot'/original['labels_file']
    labels = json.loads(labels_path.read_text())
    assert sha(labels_path) == original['labels_sha256']
    assert sha(source/'source_snapshot/manifest.json') == original['manifest_sha256'] == labels['manifest_sha256']
    assert sha(source/'trace.json') == original['trace_sha256']
    saved_trace = json.loads((source/'trace.json').read_text())
    zones = [z['id'] for z in manifest['calibration']['zones']]
    assert data['zones'] == zones and data['policy'] == manifest['protocol']['recovery']
    assert len(saved_trace) == len(labels['rows']) == len(manifest['rows']) == len(data['rows']) == original['samples']
    for raw, saved, human, sample in zip(data['rows'], saved_trace, labels['rows'], manifest['rows']):
        assert raw == {'sequence': sample['sequence'], 'timestamp': sample['timestamp'], 'group': sample['group'],
                       'context_id': saved['external_clear_recovery']['context_id'],
                       'truth': {z: human['zones'][z]['visible'] for z in zones},
                       'evidence': {z: saved['external_clear_with_model_veto']['zones'][z]['visible'] for z in zones}}
        assert all(saved[k] == sample[k] for k in ('sequence', 'timestamp', 'group'))
    assert provenance['reviewer'] == original['reviewer']
    assert provenance['source_recovery_values_match'] is True
    assert provenance['new_labels_or_neural_inference'] is False
    assert provenance['reused_historical_frames'] is True
    rows, policy = data['rows'], data['policy']
    # Partition by explicit boundaries before inspecting each zone independently.
    starts, boundary = [0] if rows else [], {}
    for i in range(1, len(rows)):
        before, after = rows[i-1], rows[i]
        reason = ('context_changed' if after['context_id'] != before['context_id'] else
                  'group_changed' if after['group'] != before['group'] else
                  'observation_gap' if after['timestamp'] - before['timestamp'] > policy['max_gap'] else None)
        if reason:
            starts.append(i)
            boundary[i] = reason
    ranges = list(zip(starts, starts[1:]+[len(rows)]))
    assert len(result['replay']) == len(rows)
    ready, unanchored, unsafe, unscored, episodes = {}, [], [], [], []
    globals_clear = 0
    for segment, (start, stop) in enumerate(ranges, 1):
        for i in range(start, stop):
            entry = result['replay'][i]
            assert (entry['sequence'], entry['timestamp'], entry['group'], entry['segment'], entry['boundary']) == (
                rows[i]['sequence'], rows[i]['timestamp'], rows[i]['group'], segment, boundary.get(i))
            values = []
            for zone in zones:
                raw = rows[i]['evidence'][zone]
                # Closed-form consecutive suffix, deliberately no production state object.
                first = i
                if raw is True:
                    while first > start and rows[first-1]['evidence'][zone] is True:
                        first -= 1
                    count = i-first+1
                    since = rows[first]['timestamp']
                    value = True if count >= policy['min_clear_observations'] and rows[i]['timestamp']-since >= policy['clear_seconds'] else None
                    reason = 'clear_confirmed' if value is True else 'clear_settling'
                else:
                    value, reason, count, since = raw, 'blocked' if raw is False else 'unknown', 0, None
                ready[i, zone] = value
                values.append(value)
                expected = {'visible': value, 'raw_visibility': raw, 'reason': reason,
                            'clear_observations': count, 'clear_since': since, 'reset': None}
                assert entry['recovery']['zones'][zone] == expected, 'Replay zone mismatch'
                for key in ('visible', 'raw_visibility', 'clear_observations', 'clear_since'):
                    assert saved_trace[i]['external_clear_recovery']['zones'][zone][key] == expected[key], 'Prior replay mismatch'
                if value is True and rows[i]['truth'][zone] is not True:
                    target = unsafe if rows[i]['truth'][zone] is False else unscored
                    target.append({'sequence': rows[i]['sequence'], 'timestamp': rows[i]['timestamp'], 'zone': zone})
            global_value = False if any(v is False for v in values) else True if all(v is True for v in values) else None
            assert entry['recovery']['global_visibility'] is global_value
            assert saved_trace[i]['external_clear_recovery']['global_visibility'] is global_value
            assert entry['recovery']['context_id'] == rows[i]['context_id'] and entry['recovery']['policy'] == policy
            globals_clear += global_value is True

        for zone in zones:
            # Find maximal observed blocked runs and their contiguous clear tails.
            i = start
            confirmed_intervals = []
            while i < stop:
                if rows[i]['truth'][zone] is not False:
                    i += 1
                    continue
                begin = i
                while i+1 < stop and rows[i+1]['truth'][zone] is False:
                    i += 1
                blocked_end = i
                clear_begin = i+1 if i+1 < stop and rows[i+1]['truth'][zone] is True else None
                next_change = i+1
                while next_change < stop and rows[next_change]['truth'][zone] is True:
                    next_change += 1
                confirmations = [j for j in range(blocked_end+1, next_change) if ready[j, zone] is True]
                confirmation = confirmations[0] if confirmations else None
                if confirmation is not None:
                    end, status, reason = confirmation, 'confirmed', 'clear_confirmed'
                    confirmed_intervals.append((begin, end))
                elif next_change < stop and rows[next_change]['truth'][zone] is False:
                    end, status, reason = next_change, 'reblocked', 'observed_obstruction_returned'
                else:
                    end, status = next_change-1, 'censored'
                    reason = 'unknown_truth' if next_change < stop else boundary.get(stop, 'sequence_end')
                clear_rows = list(range(blocked_end+1, min(end+1, next_change)))
                eligible = [j for j in clear_rows if rows[j]['evidence'][zone] is True]
                first_clear = None if clear_begin is None else rows[clear_begin]['timestamp']
                delay = None if confirmation is None else rows[confirmation]['timestamp']-first_clear
                e = {'zone': zone, 'group': rows[begin]['group'], 'context_id': rows[begin]['context_id'], 'segment': segment,
                     'start_sequence': rows[begin]['sequence'], 'first_observed_blocked': rows[begin]['timestamp'],
                     'onset_censored': begin == start or rows[begin-1]['truth'][zone] is not True,
                     'last_observed_blocked': rows[blocked_end]['timestamp'], 'last_blocked_sequence': rows[blocked_end]['sequence'],
                     'first_observed_clear': first_clear, 'first_clear_sequence': None if clear_begin is None else rows[clear_begin]['sequence'],
                     'first_eligible_clear': None if not eligible else rows[eligible[0]]['timestamp'],
                     'clear_model_veto_observations': sum(rows[j]['evidence'][zone] is False for j in clear_rows),
                     'clear_unknown_evidence_observations': sum(rows[j]['evidence'][zone] is None for j in clear_rows),
                     'confirmation_timestamp': None if confirmation is None else rows[confirmation]['timestamp'],
                     'observed_clear_delay_seconds': delay,
                     'physical_clear_delay_bounds_seconds': None if confirmation is None else {
                         'lower_inclusive': delay, 'upper_exclusive': rows[confirmation]['timestamp']-rows[blocked_end]['timestamp']},
                     'final_settling_since': None if confirmation is None else result['replay'][confirmation]['recovery']['zones'][zone]['clear_since'],
                     'status': status, 'end_sequence': rows[end]['sequence'], 'end_timestamp': rows[end]['timestamp'], 'end_reason': reason,
                     'followup_after_first_clear_seconds': None if first_clear is None else rows[end]['timestamp']-first_clear}
                episodes.append(e)
                i = end+1 if confirmation is not None else next_change
            for j in range(start, stop):
                if rows[j]['truth'][zone] is True and ready[j, zone] is True and (j == start or ready[j-1, zone] is not True):
                    if not any(a <= j <= b for a, b in confirmed_intervals):
                        unanchored.append({'sequence': rows[j]['sequence'], 'timestamp': rows[j]['timestamp'], 'zone': zone, 'segment': segment})
    episodes.sort(key=lambda e: (e['start_sequence'], e['zone']))
    assert result['episodes'] == episodes, 'Episode interval/timing mismatch'
    assert result['unsafe_clear'] == unsafe and result['clear_with_unknown_truth'] == unscored
    assert sorted(result['unanchored_confirmations'], key=lambda r: (r['sequence'], r['zone'])) == sorted(unanchored, key=lambda r: (r['sequence'], r['zone']))
    counts = Counter(e['status'] for e in episodes)
    delays = [e['observed_clear_delay_seconds'] for e in episodes if e['status'] == 'confirmed']
    expected_summary = {'observations': len(rows), 'zone_snapshots': len(rows)*len(zones), 'segments': len(ranges),
                        'observed_obstruction_episodes': len(episodes), 'confirmed_post_obstruction': counts['confirmed'],
                        'reblocked_before_confirmation': counts['reblocked'], 'censored_episodes': counts['censored'],
                        'censored_before_first_clear': sum(e['status'] == 'censored' and e['first_observed_clear'] is None for e in episodes),
                        'censored_after_first_clear': sum(e['status'] == 'censored' and e['first_observed_clear'] is not None for e in episodes),
                        'unanchored_zone_clear_confirmations': len(unanchored), 'global_clear_snapshots': globals_clear,
                        'unsafe_clear_snapshots': len(unsafe), 'clear_with_unknown_truth_snapshots': len(unscored),
                        'observed_clear_delay_seconds': {'samples': len(delays), 'median': statistics.median(delays) if delays else None,
                                                         'min': min(delays) if delays else None, 'max': max(delays) if delays else None},
                        'policy': policy, 'automatic_clear_or_deployment_gate_passed': False}
    assert all(result['summary'][k] == v for k, v in expected_summary.items()), 'Summary mismatch'
    return {'passed': True, 'checked_observations': len(rows), 'checked_zone_snapshots': len(rows)*len(zones),
            'checked_obstruction_episodes': len(episodes), 'confirmed_post_obstruction': counts['confirmed'],
            'independent_interval_and_suffix_arithmetic': True, 'deployment_gate_passed': False,
            'artifact_pins': {name: sha(run/name) for name in ('input.json', 'analysis.json')},
            'verification_source_sha256': sha(Path(__file__)),
            'scope': 'Saved-source and software timing verification, not new human adjudication or automatic recovery accuracy.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('runs/recovery-timing-v2-user'))
    args = parser.parse_args()
    output = verify(args.run)
    (args.run/'verification.json').write_text(json.dumps(output, indent=2), encoding='utf-8')
    print(json.dumps(output, indent=2))
