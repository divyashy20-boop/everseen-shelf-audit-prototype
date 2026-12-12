"""Analyze a hash-bound, previously verified visibility evaluation without neural inference."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from shelf_audit.recovery_timing import analyze_recovery
from shelf_audit.visibility_labels import validate_labels


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_inputs(run):
    summary = json.loads((run/'summary.json').read_text())
    verification = json.loads((run/'verification.json').read_text())
    if verification.get('passed') is not True or verification.get('independent_metric_and_recovery_replay') is not True:
        raise ValueError('Prior independent visibility verification required')
    for name in ('summary.json', 'trace.json'):
        if sha(run/name) != verification['artifact_pins'][name]:
            raise ValueError('Previously verified artifact changed: '+name)
    if sha(run/'trace.json') != summary['trace_sha256']:
        raise ValueError('Trace/summary binding changed')
    snap = run/'source_snapshot'
    label_name = summary['labels_file']
    if Path(label_name).name != label_name:
        raise ValueError('Local snapshot label filename required')
    if sha(snap/'manifest.json') != summary['manifest_sha256'] or sha(snap/label_name) != summary['labels_sha256']:
        raise ValueError('Frozen source manifest or labels changed')
    if sha(ROOT/'shelf_audit/visibility_recovery.py') != summary['source_code_sha256']['visibility_recovery']:
        raise ValueError('Recovery runtime changed since saved evaluation')
    manifest = json.loads((snap/'manifest.json').read_text())
    labels = validate_labels(json.loads((snap/label_name).read_text()), manifest, summary['manifest_sha256'])
    trace = json.loads((run/'trace.json').read_text())
    if len(trace) != len(manifest['rows']) or len(trace) != summary['samples']:
        raise ValueError('Incomplete trace')
    zones = [z['id'] for z in manifest['calibration']['zones']]
    normalized = []
    for row, sample, truth in zip(trace, manifest['rows'], labels['rows']):
        if any(row[k] != sample[k] for k in ('sequence', 'timestamp', 'group')):
            raise ValueError('Trace does not match source sample')
        normalized.append({'sequence': row['sequence'], 'timestamp': row['timestamp'], 'group': row['group'],
                           'context_id': row['external_clear_recovery']['context_id'],
                           'truth': {z: truth['zones'][z]['visible'] for z in zones},
                           'evidence': {z: row['external_clear_with_model_veto']['zones'][z]['visible'] for z in zones}})
    pins = {name: sha(run/name) for name in ('summary.json', 'trace.json', 'verification.json')}
    pins.update({'source_snapshot/manifest.json': sha(snap/'manifest.json'),
                 'source_snapshot/'+label_name: sha(snap/label_name)})
    return normalized, zones, manifest['protocol']['recovery'], trace, pins, summary


def main(run, output):
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use a new output directory; preserve existing analysis')
    rows, zones, policy, trace, pins, original = load_inputs(run)
    result = analyze_recovery(rows, zones, **policy)
    # Explicit group resets may alter reset reasons; values/counts must match this cohort.
    for fresh, saved in zip(result['replay'], trace):
        a, b = fresh['recovery'], saved['external_clear_recovery']
        if a['global_visibility'] is not b['global_visibility'] or any(
                any(a['zones'][z][k] != b['zones'][z][k] for k in ('visible', 'raw_visibility', 'clear_since', 'clear_observations')) for z in zones):
            raise ValueError('New timing replay differs from verified saved recovery')
    result['provenance'] = {'source_run': str(run.resolve()), 'source_artifact_sha256': pins,
                            'reviewer': original['reviewer'], 'source_recovery_values_match': True,
                            'reused_historical_frames': True, 'new_labels_or_neural_inference': False}
    output.mkdir(parents=True, exist_ok=True)
    (output/'input.json').write_text(json.dumps({'rows': rows, 'zones': zones, 'policy': policy}, indent=2), encoding='utf-8')
    snapshot = output/'source_snapshot'
    snapshot.mkdir()
    code = {}
    for path in (Path(__file__), ROOT/'shelf_audit/recovery_timing.py', ROOT/'shelf_audit/visibility_recovery.py'):
        (snapshot/path.name).write_bytes(path.read_bytes())
        code[path.name] = sha(path)
    result['provenance'].update(input_sha256=sha(output/'input.json'), analysis_source_sha256=code)
    (output/'analysis.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result['summary'], indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('runs/visibility-v2-user-eval'))
    parser.add_argument('--output', type=Path, default=Path('runs/recovery-timing-v2-user'))
    args = parser.parse_args()
    main(args.run, args.output)
