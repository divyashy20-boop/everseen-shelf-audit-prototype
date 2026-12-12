"""Independently verify original-source and durable-state accounting.

A consistency PASS never promotes physical acceptance or a failed crop.
"""
import hashlib
import html
import json
import shutil
import sqlite3
from collections import Counter
from pathlib import Path
from .photo_video import ROOT, read, save, file_sha
from .combined_validation import OUT, verify_plan, original_frames

FIXED = ROOT / 'runs/combined-fixed-pose-v2'


def verify():
    import av
    from PIL import Image
    plan = verify_plan()
    execution = read(OUT / 'execution-plan.json')
    result = read(OUT / 'result.json')
    assert file_sha(OUT / 'execution-plan.json') == read(OUT / 'execution-start.json')['execution_plan_sha256']
    for key, path in (
        ('plan_sha256', OUT / 'plan.json'),
        ('recognition_calibration_sha256', OUT / 'recognition-calibration.json'),
        ('gallery_sha256', OUT / 'gallery/gallery.npz'),
        ('gallery_metadata_sha256', OUT / 'gallery/gallery.json'),
        ('postprocess_sha256', OUT / 'postprocess.json'),
        ('harness_sha256', ROOT / 'experiments/end_to_end/combined_run.py')):
        assert file_sha(path) == execution[key], key
    assert result['predictions_injected'] is False
    assert result['physical_end_to_end_acceptance'] == 'NOT_PASSED'
    assert result['events'] == read(OUT / 'events.json') == []
    frames = [json.loads(line) for line in (OUT / 'worker/frames.jsonl').read_text().splitlines()]
    hypotheses = [json.loads(line) for line in (OUT / 'worker/hypotheses.jsonl').read_text().splitlines()]
    counts = result['worker_summary']['counts']
    assert len(frames) == counts['decoded_frames'] == 725
    assert len(hypotheses) == counts['consumed_requests'] == counts['model_calls'] == 1
    assert result['worker_summary']['buffer']['published'] == 1
    assert result['worker_summary']['errors'] == []
    with av.open(plan['source_video']) as container:
        originals = list(container.decode(video=0))
    assert len(originals) == 725
    for index, (frame, trace) in enumerate(zip(originals, frames)):
        assert trace['sequence'] == index
        assert abs(trace['timestamp'] - float(frame.pts * frame.time_base)) < 1e-8
        assert abs(trace['timestamp'] - index / 15) < 1e-8
        pose = trace['quality']['camera_pose']
        if not pose['valid']:
            assert trace['quality']['basic_valid'] is False
            assert trace['audit_eligible_at_capture'] is False
    pose_counts = Counter(f['quality']['camera_pose']['status'] for f in frames)
    assert pose_counts['stable'] == 1
    assert counts['basic_invalid_frames'] == 724
    assert all(h['completion']['audit_result'] is None and not h['completion']['audit_committed'] for h in hypotheses)
    assert all(not h['completion']['audit_eligible'] for h in hypotheses)
    assert counts.get('trusted_zone_audits', 0) == counts.get('held_zone_receipts', 0) == 0
    with sqlite3.connect(OUT / 'audit.sqlite') as db:
        assert db.execute('SELECT COUNT(*) FROM audit_receipts').fetchone()[0] == 0
        assert db.execute('SELECT COUNT(*) FROM audit_outbox').fetchone()[0] == 0
        state = json.loads(db.execute('SELECT payload FROM audit_states').fetchone()[0])
        assert state['zones']['target']['trusted_state'] is None
        assert state['zones']['target']['active'] == {}
        assert state['zones']['target']['pending'] == state['zones']['target']['clearing'] == {}
    for snapshot in plan['snapshots']:
        image = originals[snapshot['sequence']].to_image().convert('RGB')
        assert abs(float(originals[snapshot['sequence']].pts * originals[snapshot['sequence']].time_base)-snapshot['timestamp']) < 1e-8
        assert hashlib.sha256(image.tobytes()).hexdigest() == snapshot['rgb_sha256']
        assert Image.open(OUT / snapshot['file']).convert('RGB').tobytes() == image.tobytes()
    validation_source = ROOT / 'runs/physical-restock-source-v1/episode-001.mp4'
    assert file_sha(validation_source) == plan['validation_source_sha256']
    validation_first = original_frames(validation_source, (0,))[0][0]
    for record in plan['records']:
        image = (originals[record['source_sequence']].to_image().convert('RGB')
                 if record['episode'] == 0 else validation_first)
        crop = Image.open(OUT / record['file']).convert('RGB')
        assert crop.tobytes() == image.crop(record['pixel_xyxy']).tobytes()
    calibration = read(OUT / 'recognition-calibration.json')
    assert calibration['test_queries_used'] is False
    assert len(calibration['validation_rankings']) == 8
    policy = calibration['calibration']['policy']
    assert read(OUT / 'postprocess.json')['identity']['sku_policy'] == policy
    assert policy == {'threshold': .75, 'margin': .05, 'reject_all': False}
    assert calibration['calibration']['validation']['known_queries'] == 4
    assert calibration['calibration']['validation']['unknown_queries'] == 4
    assert calibration['calibration']['validation']['known_coverage'] == .75
    assert calibration['calibration']['validation']['unknown_false_accept'] == 0
    queries = read(OUT / 'query-results.json')
    assert len(queries) == 6
    assert [q['snapshot'] for q in queries] == execution['queries']
    assert [q['snapshot']['timestamp'] for q in queries] == [9, 13, 18, 35, 40, 45]
    candidate_counts = {}
    for variant in ('full', 'crop'):
        candidate_counts[variant] = []
        for row in queries:
            predicates = row['variants'][variant]['predictions']
            eligible = [p for p in predicates if p['sku'] == 'rwrl:blue_lays_bag' and p['confidence'] >= .5
                        and p['zone_id'] == 'target' and not p.get('inference_geometry', {}).get('boundary_uncertain')]
            assert len(eligible) == row['variants'][variant]['diagnostic_trusted_blue_count']
            candidate_counts[variant].append(len(eligible))
    assert candidate_counts == {'full': [0, 1, 0, 0, 0, 0], 'crop': [0, 0, 0, 0, 0, 0]}
    assert all(q['pose']['valid'] is False for q in queries)
    fixed_plan = read(FIXED / 'plan.json')
    assert file_sha(fixed_plan['reference']) == fixed_plan['reference_sha256']
    assert file_sha(ROOT / 'shelf_audit/camera_pose.py') == fixed_plan['pose_code_sha256']
    assert file_sha(ROOT / 'experiments/end_to_end/fixed_pose_validation.py') == fixed_plan['harness_sha256']
    fixed = read(FIXED / 'result.json')
    assert len(fixed['records']) == 131
    assert fixed['status_counts'] == {'unknown': 1, 'stable': 130}
    assert [r['timestamp'] for r in fixed['records'] if r['pose']['status'] != 'stable'] == [0]
    assert fixed['controlled_translations'][0]['pose']['valid'] is True
    assert fixed['controlled_translations'][1]['pose']['valid'] is False
    regression = read(OUT / 'software-regression.json')
    assert regression['tests'] == 289 and regression['failures'] == regression['errors'] == 0
    verification = {
        'evidence_accounting': 'PASS', 'physical_end_to_end_acceptance': 'NOT_PASSED',
        'original_frames': 725, 'original_pixels_and_timestamps_verified': True,
        'worker_neural_calls': 1, 'paired_snapshot_neural_calls': 12, 'warmup_neural_calls': 1,
        'enrollment_validation_encoder_batches': 2,
        'camera_pose_frame_counts': dict(pose_counts), 'trusted_zone_audits': 0,
        'held_database_receipts': 0, 'task_events': 0,
        'camera_hold_prevents_commit': True, 'candidate_counts': candidate_counts,
        'crop_candidate_adoption': 'REJECTED: no reliable target-count improvement on the six prescribed snapshots.',
        'tiny_validation': calibration['calibration']['validation'],
        'fixed_camera_sampled_pose_counts': fixed['status_counts'],
        'controlled_12px_shift_rejected': True, 'software_tests': 289,
        'scope': 'Source/persistence safety consistency only. Original query frames remain unsafe for inventory. Tiny crop calibration and snapshot accepts are not operating accuracy.'}
    save(OUT / 'verification.json', verification)
    summary = '<tr><th>Original time</th><th>Full-image candidates</th><th>Cropped candidates</th><th>Pose</th></tr>'
    figures = ''
    for row in queries:
        t = row['snapshot']['timestamp']
        summary += f'<tr><td>{t:.1f}s</td><td>{row["variants"]["full"]["diagnostic_trusted_blue_count"]}</td><td>{row["variants"]["crop"]["diagnostic_trusted_blue_count"]}</td><td>{html.escape(row["pose"]["status"])}</td></tr>'
        if t == 13:
            figures = f'<figure><img src="query-previews/{t:07.3f}-full.jpg"><figcaption>13s, full image: one confidence-qualified blue candidate, still unsafe for inventory.</figcaption></figure><figure><img src="query-previews/{t:07.3f}-crop.jpg"><figcaption>13s, crop: accepted identity remains below the audit confidence threshold.</figcaption></figure>'
    page = '<!doctype html><html lang="en"><meta charset="utf-8"><title>PS1 combined public video validation</title><style>body{font:18px/1.6 system-ui;max-width:1080px;margin:40px auto;padding:0 24px;color:#183044;background:#f6f8fa}h1{font-size:32px}.verdict{padding:16px;background:#ffecdd;border-left:5px solid #ae4810}table{border-collapse:collapse;background:white;width:100%}td,th{padding:10px;text-align:left;border-bottom:1px solid #dde5ea}img{width:100%;height:auto}figure{margin:26px 0}figcaption{font-size:15px}</style><h1>Combined public video validation</h1><p class="verdict"><strong>Physical lifecycle: NOT PASSED.</strong><br>Camera safety verified; cropped detector candidate rejected.</p><p>725 untouched original frames; 1 guarded worker model call; 0 trusted zone audits; 0 database receipts; 0 task events. The first model result was invalidated when the camera changed during inference.</p><p>Separate fixed-camera geometry control: 130/131 original sampled frames stable. A controlled 12-pixel camera shift was rejected. The first overexposed frame stayed unknown.</p><p>New visual catalog: validation-only calibration accepted 3/4 known crops and rejected 4/4 unknown crops. Eight samples do not establish real-store SKU accuracy.</p><h2>Predeclared neural snapshots</h2><p>These are confidence-qualified candidates inside the original configured rectangle. Every query failed pose validation; none is a trusted inventory count. The crop did not improve this diagnostic and was not promoted.</p><table>'+summary+'</table>'+figures+'<p>Software regression: 289 tests passed. No independently verified positive removal → alert → clear restock → resolve cycle was obtained from the inspected public sources.</p></html>'
    (OUT / 'review.html').write_text(page, encoding='utf-8')
    runtime = OUT / 'runtime-at-execution'
    runtime.mkdir()
    for path in sorted((ROOT / 'shelf_audit').glob('*.py')):
        shutil.copyfile(path, runtime / path.name)
    save(runtime / 'index.json', {p.name: file_sha(p) for p in sorted(runtime.glob('*.py'))})
    evidence = [p for base in (OUT, FIXED) for p in base.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    evidence += [ROOT / 'experiments/end_to_end' / n for n in ('combined_validation.py', 'combined_run.py', 'fixed_pose_validation.py', 'verify_combined.py')]
    evidence += [ROOT / 'docs/COMBINED_PUBLIC_VALIDATION_2026_10_08.md']
    pins = {p.relative_to(ROOT).as_posix(): file_sha(p) for p in sorted(set(evidence))}
    save(OUT / 'evidence-index.json', {'schema_version': 1, 'files': pins,
        'physical_end_to_end_acceptance': 'NOT_PASSED',
        'source_pins': {plan['source_video']: plan['source_sha256'], str(validation_source): plan['validation_source_sha256']}})
    assert all(file_sha(ROOT / path) == pin for path, pin in pins.items())
    print(json.dumps(verification, indent=2))
    print('Frozen local evidence files:', len(pins))


if __name__ == '__main__':
    verify()
