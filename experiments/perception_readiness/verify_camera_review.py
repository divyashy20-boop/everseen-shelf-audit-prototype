"""Independent source/time/SQLite and saved-detector accounting for this phase."""
from collections import Counter
import hashlib
import html
import json
import re
import shutil
import sqlite3
from pathlib import Path
from experiments.end_to_end.photo_video import ROOT, read, save, file_sha
from .camera_review_trial import OUT, PRIOR


def save_or_verify(path, value):
    """Retain identical partial evidence from an explicitly recorded attempt."""
    if path.exists():
        assert read(path) == value, f'Existing evidence differs: {path}'
    else:
        save(path, value)


def overlap(a, b):
    intersection = max(0., min(a[2], b[2])-max(a[0], b[0])) * max(0., min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection/union


def independent_matches(predictions, truth, confidence):
    available = set(range(len(truth)))
    successful = []
    for i in sorted(range(len(predictions)), key=lambda j: (-predictions[j]['confidence'], j)):
        if predictions[i]['confidence'] < confidence:
            continue
        choices = [(overlap(predictions[i]['bbox'], truth[j]['bbox']), -j, j) for j in available]
        if choices:
            best, _, j = max(choices)
            if best >= .5:
                successful.append(j)
                available.remove(j)
    return set(successful), available


def immutable_database(path):
    # Completed writers are already closed and checkpointed. Immutable read
    # neither creates transient reader sidecars nor changes source evidence.
    return sqlite3.connect(path.resolve().as_uri()+'?mode=ro&immutable=1', uri=True)


def verify():
    import av
    from shelf_audit.camera_review import CameraReviewSession
    repair_plan = read(OUT / 'verification-repair-plan.json')
    assert file_sha(Path(__file__)) == repair_plan['corrected_verifier_sha256']
    for path, pin in repair_plan['inputs'].items():
        assert file_sha(ROOT / path) == pin, path
    plan = read(OUT / 'plan.json')
    assert file_sha(OUT / 'plan.json') == read(OUT / 'execution-start.json')['plan_sha256']
    for path, pin in plan['frozen_pins'].items():
        assert file_sha(ROOT / path) == pin, path
    assert file_sha(plan['source_video']) == plan['source_sha256']
    assert file_sha(plan['reference']) == plan['reference_sha256']
    result = read(OUT / 'result.json')
    summary = result['worker_summary']
    assert summary['errors'] == [] and summary['status'] == 'completed'
    assert result['physical_inventory_acceptance'] == 'NOT_PASSED'
    frames = [json.loads(line) for line in (OUT / 'worker/frames.jsonl').read_text().splitlines()]
    hypotheses = [json.loads(line) for line in (OUT / 'worker/hypotheses.jsonl').read_text().splitlines()]
    assert len(frames) == summary['counts']['decoded_frames'] == 725
    assert len(hypotheses) == summary['counts']['model_calls'] == 1
    assert result['additional_warmup_calls'] == 1
    assert all(not h['completion']['audit_committed'] and h['completion']['audit_result'] is None for h in hypotheses)
    assert read(OUT / 'inventory-events.json') == []
    events = read(OUT / 'camera-review-events.json')
    final = read(OUT / 'camera-review-final.json')
    active = final['state']['active']
    assert [e['kind'] for e in events] == ['OPEN']
    assert summary['counts']['camera_review_events'] == 1
    assert active['id'] == events[0]['task']['id']
    assert active['status'] == 'OPEN' and active['priority'] == 100 and active['moved_seen'] is True
    invalid = [row for row in frames if not row['quality']['camera_pose']['valid']]
    assert len(invalid) == 724
    assert abs(active['first_seen_at']-invalid[0]['timestamp']) < 1e-9
    assert active['first_sequence'] == invalid[0]['sequence'] == 1
    assert active['opened_at']-active['first_seen_at'] >= 6
    assert active['opened_at']-active['first_seen_at'] < 6.2
    assert active['observations'] == len(invalid)
    assert active['reason_counts'] == dict(Counter(row['quality']['camera_pose']['reason'] for row in invalid))
    assert 'sku' not in active and 'stockout' in active['inventory_interpretation']
    opened_sequence = events[0]['task']['last_sequence']
    opened_frame = None
    with av.open(plan['source_video']) as source:
        decoded = 0
        for i, frame in enumerate(source.decode(video=0)):
            decoded += 1
            assert frames[i]['sequence'] == i
            assert abs(float(frame.pts*frame.time_base)-frames[i]['timestamp']) < 1e-8
            if i == opened_sequence:
                assert abs(float(frame.pts*frame.time_base)-active['opened_at']) < 1e-8
                opened_frame = frame.to_image().convert('RGB')
    assert decoded == 725 and opened_frame is not None
    image_path = OUT / 'task-opening-original.png'
    if image_path.exists():
        from PIL import Image
        with Image.open(image_path) as retained:
            assert retained.size == opened_frame.size
            assert retained.convert('RGB').tobytes() == opened_frame.tobytes()
    else:
        opened_frame.save(image_path)
    save_or_verify(OUT / 'task-opening-frame.json', {'source_sha256': plan['source_sha256'],
        'sequence': opened_sequence, 'timestamp': active['opened_at'],
        'rgb_sha256': hashlib.sha256(opened_frame.tobytes()).hexdigest(),
        'scope': 'Untouched original source pixels at camera-review confirmation, not product absence ground truth.'})
    with immutable_database(OUT / 'inventory.sqlite') as db:
        assert db.execute('SELECT COUNT(*) FROM audit_receipts').fetchone()[0] == 0
        assert db.execute('SELECT COUNT(*) FROM audit_outbox').fetchone()[0] == 0
        state = json.loads(db.execute('SELECT payload FROM audit_states').fetchone()[0])
        assert state['zones']['target']['trusted_state'] is None and state['zones']['target']['active'] == {}
    db.close()
    with immutable_database(OUT / 'camera-review.sqlite') as db:
        assert db.execute('SELECT COUNT(*) FROM camera_review_receipts').fetchone()[0] == 725
        assert db.execute('SELECT COUNT(*) FROM camera_review_outbox').fetchone()[0] == 1
        state = json.loads(db.execute('SELECT payload FROM camera_review_states').fetchone()[0])
        assert state == final['state']
    db.close()
    # Exercise actual restart on this run's DB before freezing it.
    restarted = CameraReviewSession(OUT / 'camera-review.sqlite', final['config'], **plan['camera_review_policy'])
    try:
        restart_snapshot = restarted.snapshot()
        assert restart_snapshot['state']['active'] == active
        assert restarted.pending_events() == events
        assert restart_snapshot['state']['pending'] is None and restart_snapshot['state']['clearing'] is None
        save_or_verify(OUT / 'restart-verification.json', {'retains_same_active_task': True,
            'task_id': active['id'], 'pending_review_events': len(restarted.pending_events()),
            'uncompleted_windows_reset': True, 'inventory_not_resolved': True})
    finally:
        restarted.close()
    fixed = read(OUT / 'fixed-control.json')
    assert fixed['observations'] == 131 and fixed['events'] == []
    assert fixed['snapshot']['state']['active'] is None
    with immutable_database(OUT / 'fixed-control.sqlite') as db:
        assert db.execute('SELECT COUNT(*) FROM camera_review_receipts').fetchone()[0] == 131
        assert db.execute('SELECT COUNT(*) FROM camera_review_outbox').fetchone()[0] == 0
    db.close()
    coverage_dir = ROOT / 'runs/perception-readiness-20261009'
    coverage_plan = read(coverage_dir / 'plan.json')
    coverage = read(coverage_dir / 'coverage.json')
    for path, pin in coverage_plan['inputs'].items():
        assert file_sha(ROOT / path) == pin
    assert file_sha(ROOT / 'experiments/perception_readiness/coverage.py') == coverage_plan['harness_sha256']
    corrected_categories = {'hitl': Counter(), 'gp180': Counter()}
    additional_source_pins = {}
    for scene in coverage['scenes']:
        family, name = scene['name'].split(':', 1)
        if family == 'hitl':
            path = ROOT / 'runs/hitl-detector-trial-v2/scoring-v2/scores/evaluation/baseline' / (name+'.json')
            raw = read(path)
            predictions, truth = raw['predictions'], raw['truth']
        else:
            path = ROOT / 'runs/gp180-neural-v1' / name / 'pipeline.json'
            predictions = read(path)['predictions']
            truth = read(path.with_name('report.json'))['truth']
            additional_source_pins[path.relative_to(ROOT).as_posix()] = file_sha(path)
        at_floor, missed_floor = independent_matches(predictions, truth, .2)
        at_audit, missed_audit = independent_matches(predictions, truth, .5)
        assert len(at_floor) == scene['matched_at_detection_floor']
        assert len(at_audit) == scene['matched_at_audit_floor']
        assert at_audit <= at_floor
        assert set(m['truth_index'] for m in scene['missed_rows']) == missed_audit
        for missed in scene['missed_rows']:
            i = missed['truth_index']
            best = max((overlap(p['bbox'], truth[i]['bbox']) for p in predictions), default=0)
            assert abs(best-missed['best_iou']) < 1e-8
            category = missed['reason']
            if category != 'lost_at_existing_audit_confidence_floor' and best >= .5:
                assert any(p['confidence'] >= .2 and overlap(p['bbox'], truth[i]['bbox']) >= .5
                           for p in predictions), 'Conflict must exist at the original detector floor'
                category = 'one_to_one_matching_conflict'
            corrected_categories[family][category] += 1
    # GP pipeline files were also pinned by the older real-photo evidence index.
    old_gp = read(ROOT / 'runs/gp180-real-photo-evidence-index.json')
    old_gp_files = old_gp['files']
    assert isinstance(old_gp_files, list)
    old_gp_pins = {entry['path']: entry['sha256'] for entry in old_gp_files}
    assert len(old_gp_pins) == len(old_gp_files), 'Duplicate paths in prior GP index'
    for path, pin in additional_source_pins.items():
        assert old_gp_pins[path] == pin
    assert sum(counts['one_to_one_matching_conflict'] for counts in corrected_categories.values()) == 13
    save(coverage_dir / 'coverage-accounting-clarification.json', {
        'source_pins_supplement': additional_source_pins,
        'matched_prior_GP_evidence': True,
        'corrected_miss_categories': {k: dict(v) for k, v in corrected_categories.items()},
        'note': 'Thirteen previously grouped overlap misses have best IoU >=.5 but lose one-to-one assignment. Reclassify them as matching conflicts, not evidence of bad localization. Original report, thresholds, match totals and raw truth remain unchanged.'})
    audit = read(OUT / 'previous-evidence-audit.json')
    assert file_sha(PRIOR / 'evidence-index.json') == audit['original_index_sha256']
    history = read(PRIOR / 'evidence-index.json')['files']
    transients = set(plan['previous_indexed_transient_sidecars'])
    permanent = {path: pin for path, pin in history.items() if path not in transients}
    assert len(permanent) == 297 and all(file_sha(ROOT / path) == pin for path, pin in permanent.items())
    old_runtime = PRIOR / 'runtime-at-execution/video_runner.py'
    assert file_sha(old_runtime) == read(PRIOR / 'plan.json')['preparation_pins']['shelf_audit/video_runner.py']
    log = (OUT / 'regression.log').read_text(encoding='utf-8', errors='strict')
    assert re.search(r'Ran 295 tests in [\d.]+s', log) and log.rstrip().endswith('OK')
    verification = {'status': 'PASS', 'scope': plan['scope'], 'original_frames': 725,
        'verification_repair_plan_sha256': file_sha(OUT / 'verification-repair-plan.json'),
        'camera_task_opens': 1, 'camera_task_opened_at': active['opened_at'],
        'camera_task_priority': active['priority'], 'restart_retains_task': True,
        'fixed_source_replayed_observations': 131, 'fixed_source_review_tasks': 0,
        'trusted_inventory_audits': 0, 'inventory_tasks': 0,
        'worker_neural_calls': 1, 'additional_warmup_calls': 1,
        'software_tests': 295, 'old_permanent_files_matched': 297,
        'old_transient_index_entries_explicitly_recorded': sorted(transients),
        'physical_inventory_acceptance': 'NOT_PASSED',
        'field_camera_review_precision': 'Not measured; one moving source and one saved fixed-source control.'}
    save(OUT / 'verification.json', verification)
    # Human-readable review card built only from persisted task and verified facts.
    page = '<!doctype html><html lang="en"><meta charset="utf-8"><title>PS1 camera review</title><style>body{font:18px/1.55 system-ui;max-width:1100px;margin:36px auto;padding:0 24px;color:#19364a;background:#f3f7fa}.card{background:white;border:1px solid #dae3ea;border-left:6px solid #d46c12;border-radius:12px;padding:24px}h1{font-size:30px}small{color:#536575}.tag{background:#ffe7ca;border-radius:6px;padding:4px 10px;font-weight:650}img{max-width:100%;height:auto;border-radius:8px}table{border-collapse:collapse;width:100%;background:white}th,td{padding:10px;border-bottom:1px solid #dde5ea;text-align:left}</style><h1>Camera attention needed</h1><p>Local research review queue · actual public footage · inventory stays untrusted.</p><article class="card"><span class="tag">OPEN · High priority</span><h2>Check camera position and shelf calibration</h2><p>'+html.escape(active['action'])+'</p><p>Confirmed at <strong>'+f'{active["opened_at"]:.2f}s'+'</strong> after 6 seconds of continuous unverified pose. One task covers the persistent issue; 725 frames did not create repeated tasks.</p><p><small>Camera: '+html.escape(active['camera_id'])+' · source: '+html.escape(active['timeline_id'][:16])+'…</small></p><img src="task-opening-original.png" alt="Original frame when the camera review opened"><p><small>The image is an untouched original frame. The task requests review; it is not proof of a broken camera, an empty shelf, or a stockout.</small></p></article><h2>Measured checks</h2><table><tr><th>Check</th><th>Result</th></tr><tr><td>Original moving-source frames</td><td>725</td></tr><tr><td>Camera review tasks</td><td>1 OPEN at 6.07s</td></tr><tr><td>Stockout/inventory tasks</td><td>0; unsafe geometry held</td></tr><tr><td>Fixed-source saved pose control</td><td>131 observations; 0 review tasks</td></tr><tr><td>Actual restart</td><td>Same active task retained</td></tr><tr><td>Software regression</td><td>295 passed</td></tr></table><h2>Detector coverage is still incomplete</h2><p>Seven previously evaluated HITL photos contain 1,590 author-labelled products. Saved outputs match 1,073 at the detector floor and 815 at the stricter audit floor. This is consumed, annotation-relative box evidence; it is not a new field-accuracy result.</p><p><strong>Physical removal → inventory alert → restock → resolved inventory task remains NOT PASSED.</strong> Camera review is a separate workflow. No external notification was sent.</p></html>'
    (OUT / 'review.html').write_text(page, encoding='utf-8')
    snapshot = OUT / 'runtime-at-execution'
    snapshot.mkdir()
    for path in sorted((ROOT / 'shelf_audit').glob('*.py')):
        shutil.copyfile(path, snapshot / path.name)
    save(snapshot / 'index.json', {p.name: file_sha(p) for p in sorted(snapshot.glob('*.py'))})
    paths = [p for base in (OUT, coverage_dir) for p in base.rglob('*') if p.is_file()
             and '__pycache__' not in p.parts and not p.name.endswith(('-wal', '-shm'))]
    paths += [ROOT / 'experiments/perception_readiness' / name for name in
              ('coverage.py', 'camera_review_trial.py', 'verify_camera_review.py')]
    paths += [ROOT / 'tests/test_camera_review.py', ROOT / 'docs/CAMERA_REVIEW_AND_COVERAGE_2026_10_09.md']
    pins = {p.relative_to(ROOT).as_posix(): file_sha(p) for p in sorted(set(paths))}
    save(OUT / 'evidence-index.json', {'schema_version': 1, 'files': pins,
        'physical_inventory_acceptance': 'NOT_PASSED', 'camera_review_scope': 'research',
        'excluded_transients': 'SQLite -wal/-shm after writer closure; primary databases are included.'})
    assert all(file_sha(ROOT / path) == pin for path, pin in pins.items())
    print(json.dumps(verification, indent=2))
    print('Corrected descriptive miss categories:', {k: dict(v) for k, v in corrected_categories.items()})
    print('Frozen permanent files:', len(pins))


if __name__ == '__main__':
    verify()
