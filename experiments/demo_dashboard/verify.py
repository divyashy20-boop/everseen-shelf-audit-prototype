"""Audit source media and dashboard accounting; no model or event-accuracy claim."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shelf_audit.demo_dashboard import ROOT, read, sha, verify_bundle, write


def verify(bundle):
    manifest = verify_bundle(bundle)
    data = read(bundle/'data.json')
    assert data['source_sha256'] == manifest['source_sha256']
    for name, pin in manifest['source_sha256'].items():
        path = (ROOT/name).resolve()
        assert path.is_relative_to(ROOT) and sha(path) == pin, 'Source changed: '+name
    assert data['operational_alerts'] is False
    planogram_frames = planogram_events = 0
    if 'planogram' in data:
        source = (ROOT/data['planogram']['source_root']).resolve()
        assert source.is_relative_to(ROOT)
        for scenario in data['planogram']['scenarios']:
            cfg, inputs, results = [read(source/scenario['id']/(f+'.json')) for f in ('config','inputs','results')]
            assert cfg == scenario['config'] and len(inputs) == len(results) == len(scenario['snapshots'])
            active, history = {}, []
            for item, result, displayed in zip(inputs,results,scenario['snapshots']):
                assert item['t'] == result['timestamp'] == displayed['timestamp']
                assert displayed['observations'] == item['predictions'] and displayed['visibility'] == item['visibility']
                for event in result['events']:
                    assert event['timestamp'] == item['t'] and event['operational_alert'] is False
                    if event['status'] == 'OPEN':
                        assert event['key'] not in active;active[event['key']] = event
                    else:
                        assert event['status'] in ('RESOLVED','CANCELLED') and event['key'] in active
                        if event['status'] == 'CANCELLED':assert event['reason'] == 'planogram_rule_changed'
                        del active[event['key']]
                    history.append(event);planogram_events += 1
                assert displayed['events'] == history and displayed['tasks'] == sorted(active.values(),key=lambda e:(-e['priority'],e['key']))
                for zone in displayed['zones']:
                    original=result['zones'][zone['id']]
                    assert zone['trusted_state'] == original['last_trusted_state']
                    assert zone['state_current'] == (original['status']=='audited')
                    assert zone['status'] == original['status'] and zone['held_reasons'] == original['held_reasons']
                planogram_frames += 1
        promotion=next(s for s in data['planogram']['scenarios'] if s['id']=='promotion')
        held=next(r for r in promotion['snapshots'] if r['timestamp']==9)['zones'][0]
        assert held['status']=='held' and held['trusted_state']['observed_at']==6
        assert 'demo:offer' in held['current_rule']['allowed'] and 'demo:offer' not in held['trusted_state']['planogram_rule']['allowed']
        expired=next(r for r in promotion['snapshots'] if r['timestamp']==18)['zones'][0]
        assert 'demo:offer' not in expired['current_rule']['allowed']
        assert planogram_frames==24 and planogram_events==8
    photo_source = read(ROOT/'runs/demo-photo-one-view/pipeline.json')
    assert data['photo']['pipeline'] == photo_source
    assert sha(bundle/data['photo']['image']) == photo_source['source_image_sha256']
    assert len(photo_source['predictions']) == photo_source['timing']['encoder_view_count'] == 18
    assert sum(p['sku'] is not None for p in photo_source['predictions']) == 6
    checked_frames = checked_events = 0
    scenarios = []
    for scenario in data['scenarios']:
        run = bundle/'scenarios'/scenario['id']
        inputs, trace, config, events = read(run/'input.json'), read(run/'trace.json'), read(run/'config.json'), read(run/'events.json')
        assert scenario['config'] == config and scenario['summary'] == read(run/'summary.json')
        assert len(inputs) == len(trace) == len(scenario['snapshots']) == 241
        active, history, trusted, trusted_time, calls = {}, [], [], None, 0
        for frame, raw, snapshot in zip(inputs, trace, scenario['snapshots']):
            assert frame['timestamp'] == raw['timestamp'] == snapshot['timestamp']
            assert snapshot['observations'] == frame['detections']
            calls += raw['infer']
            valid_audit = bool(frame['valid'] and raw['audit'] and raw['zones'])
            current = valid_audit and not any(z['uncertain'] for z in raw['zones'])
            if current:
                trusted, trusted_time = raw['zones'], raw['timestamp']
            assert snapshot['zone_state_current'] == current
            assert snapshot['zones'] == trusted and snapshot['last_trusted_audit'] == trusted_time
            for event in raw['events']:
                assert event['timestamp'] == raw['timestamp'] and event['store'] == config['store']
                if event['status'] == 'OPEN':
                    assert event['key'] not in active
                    active[event['key']] = event
                else:
                    assert event['status'] == 'RESOLVED' and event['key'] in active
                    del active[event['key']]
                history.append(event)
            assert snapshot['tasks'] == sorted(active.values(), key=lambda e: (-e['priority'], e['key']))
            assert snapshot['events'] == history and snapshot['scheduled_calls_so_far'] == calls
            if not frame['valid']:
                assert snapshot['view_status'] == 'blocked' and not raw['events']
            if any(d['sku'] is None for d in frame['detections']) and frame['valid']:
                assert snapshot['view_status'] == 'unknown' and not raw['events']
            checked_frames += 1
        assert history == events
        assert len(history) == scenario['summary']['events'] == 6
        assert len(active) == scenario['summary']['open_alerts'] == 2
        assert calls == scenario['summary']['scheduled_detector_calls'] == 49
        checked_events += len(events)
        scenarios.append({'id':scenario['id'],'frames':len(inputs),'events':len(events),'final_open_tasks':len(active)})
    assert len(data['scenarios']) == 2
    guarded = next(s for s in data['scenarios'] if s['id'] == 'guarded')
    for t in (24, 30):
        row = next(r for r in guarded['snapshots'] if r['timestamp'] == t)
        assert len(row['tasks']) == 2 and row['zone_state_current'] is False
    human = read(ROOT/'runs/visibility-v2-user-eval/summary.json')
    timing = read(ROOT/'runs/recovery-timing-v2-user/analysis.json')
    assert sha(ROOT/'runs/visibility-v2-user-eval/summary.json') == timing['provenance']['source_artifact_sha256']['summary.json']
    assert data['validation']['human_review'] == human['model_only_metrics']['all']
    assert data['validation']['timing'] == timing['summary'] and data['validation']['episodes'] == timing['episodes']
    video_run = ROOT/'runs/camera-coverage-v2-video'
    assert data['video']['summary'] == read(video_run/'summary.json')
    originals = [json.loads(line) for line in (video_run/'hypotheses.jsonl').read_text().splitlines()]
    captures = {r['sequence']:r for r in [json.loads(line) for line in (video_run/'frames.jsonl').read_text().splitlines()]}
    snapshots = data['video']['snapshots']
    assert len(snapshots) == len(originals) == 21
    for source, snapshot in zip(originals, snapshots):
        assert all(snapshot[k] == value for k, value in source.items())
        assert snapshot['capture'] == captures[snapshot['completion']['sequence']]
        assert snapshot['completion']['audit_committed'] is False
    import av
    import numpy as np
    from PIL import Image
    targets = {row['completion']['sequence']:row for row in snapshots}
    decoded, maximum_jpeg_error = 0, 0.
    with av.open(data['video']['summary']['source_video']) as container:
        start = None
        for index, frame in enumerate(container.decode(container.streams.video[0])):
            pts = float(frame.pts*frame.time_base)
            if start is None: start = pts
            if index in targets:
                row = targets[index]
                image = frame.to_image().convert('RGB')
                assert abs(pts-start-row['completion']['timestamp']) < 1e-6
                assert hashlib.sha256(image.tobytes()).hexdigest() == row['original_rgb_sha256']
                with Image.open(bundle/row['image']) as preview:
                    assert preview.size == image.size
                    error = float(np.abs(np.asarray(preview.convert('RGB'),dtype=np.int16)-np.asarray(image,dtype=np.int16)).mean())
                    assert error < 3, 'JPEG preview/source mismatch'
                    maximum_jpeg_error = max(maximum_jpeg_error, error)
                decoded += 1
            if index >= max(targets): break
    assert decoded == 21
    return {'passed':True,'checked_controlled_frames':checked_frames,'checked_controlled_events':checked_events,
            'checked_planogram_observations':planogram_frames,'checked_planogram_events':planogram_events,
            'scenarios':scenarios,'checked_real_photo_products':18,'photo_accepted_hypotheses':6,
            'checked_original_video_snapshots':decoded,'max_jpeg_mean_absolute_error':maximum_jpeg_error,
            'manifest_sha256':sha(bundle/'manifest.json'),'verification_source_sha256':sha(Path(__file__)),
            'scope':'Source/media and time-local display accounting; no neural rerun, independent human annotation, live deployment or event-accuracy validation.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path,default=Path('runs/demo-dashboard'))
    args = parser.parse_args()
    if (args.bundle/'verification.json').exists():raise ValueError('Preserve earlier dashboard verification')
    result = verify(args.bundle)
    write(args.bundle/'verification.json',result)
    print(json.dumps(result,indent=2))
