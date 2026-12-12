"""Explicitly controlled lifecycle demo for crash-safe state, separate from real video."""
import json
from pathlib import Path
from shelf_audit.audit_session import DurableAuditSession
from shelf_audit.sku_retrieval import file_sha


def main():
    output = Path('runs/durable-audit-lifecycle')
    if output.exists(): raise ValueError('Use a fresh lifecycle output')
    output.mkdir(parents=True)
    pins = {'checkpoint': 'CONTROLLED-NO-NEURAL-MODEL', 'gallery': 'CONTROLLED-TWO-SKUS'}
    config = {'scope': 'research', 'store_id': 'controlled', 'camera_id': 'controlled',
              'planogram_version': 'v1', 'timeline_id': 'explicit-simulation',
              'catalog_binding': {'runtime_pins': pins, 'namespace': 'demo',
                                  'gallery_skus': ['demo:cola', 'demo:water'],
                                  'evidence': 'Explicit injected observations; no real-store identity claim'},
              'zones': [{'id': 'left', 'bbox': [0, 0, .45, 1], 'expected': {'demo:cola': 1}},
                        {'id': 'right', 'bbox': [.55, 0, 1, 1], 'expected': {'demo:water': 1}}]}
    right = {'bbox': [.7, .1, .8, .2], 'confidence': .9, 'sku': 'demo:water'}
    left = {'bbox': [.1, .1, .2, .2], 'confidence': .9, 'sku': 'demo:cola'}
    inputs = [{'t': t, 'predictions': [], 'visibility': {'left': True, 'right': True}} for t in (0, 3, 6)]
    inputs += [{'t': t, 'predictions': [right], 'visibility': {'left': False, 'right': True}} for t in (9, 12)]
    inputs += [{'t': t, 'predictions': [left, right], 'visibility': {'left': True, 'right': True}} for t in (15, 18)]
    session = DurableAuditSession(output / 'audit.sqlite', config, pins)
    results = []
    for item in inputs:
        if item['t'] == 15:
            session.close()
            session = DurableAuditSession(output / 'audit.sqlite', config, pins)
        results.append(session.process(str(item['t']), item['t'], item['predictions'], item['visibility'], pins))
    before = len(session.pending_events())
    duplicate = session.process('18', 18, [left, right], {'left': True, 'right': True}, pins)
    assert duplicate == results[-1] and len(session.pending_events()) == before == 4
    events = session.pending_events()
    assert [(e['status'], e['zone']) for e in events] == [('OPEN', 'left'), ('OPEN', 'right'),
                                                       ('RESOLVED', 'right'), ('RESOLVED', 'left')]
    assert len(results[4]['zones']['left']['active_tasks']) == 1
    session.acknowledge(events[0]['id'])
    session.close()
    session = DurableAuditSession(output / 'audit.sqlite', config, pins)
    assert len(session.pending_events()) == 3
    session.close()
    (output / 'config.json').write_text(json.dumps(config, indent=2))
    (output / 'inputs.json').write_text(json.dumps(inputs, indent=2))
    (output / 'results.json').write_text(json.dumps(results, indent=2))
    summary = {'status': 'PASS', 'observations': 7, 'lifecycle_events': 4,
               'duplicate_created_events': 0, 'pending_after_ack_and_restart': 3,
               'blocked_zone_active_task_preserved': True, 'restart_exercised': True,
               'scope': 'Explicit synthetic observations. Proves software persistence, not real removal/restock detection.',
               'source_code_sha256': file_sha(__file__)}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__': main()
