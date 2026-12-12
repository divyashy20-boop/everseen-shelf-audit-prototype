"""Build a local research dashboard from real evidence and controlled core replay.

No browser-side inference, automatic clear, external delivery or live camera claim.
"""
import argparse
import copy
import hashlib
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from .__main__ import replay
from .domain import Zone
from .planogram import effective_rule, utc_seconds

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent/'dashboard'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def apply_events(active, history, events, timestamp):
    """Display the recorded lifecycle without reinterpreting cancellation as recovery."""
    for event in events:
        if event['timestamp'] != timestamp:
            raise ValueError('Event timestamp mismatch')
        key = event['key']
        if event['status'] == 'OPEN':
            if key in active:
                raise ValueError('Duplicate open task')
            active[key] = copy.deepcopy(event)
        elif event['status'] in ('RESOLVED', 'CANCELLED'):
            if key not in active:
                raise ValueError('Closure without an observed open event')
            if event['status'] == 'CANCELLED' and (event.get('reason') != 'planogram_rule_changed'
                    or not event.get('previous_rule_id') or not event.get('rule_id')
                    or event['previous_rule_id'] == event['rule_id']):
                raise ValueError('Cancellation requires changed policy evidence')
            del active[key]
        else:
            raise ValueError('Unsupported event lifecycle')
        history.append(copy.deepcopy(event))


def durable_scenario_view(config, inputs, results):
    """Separate time-local policy from retained physical observations for every zone."""
    if not inputs or len(inputs) != len(results) or config.get('scope') != 'research':
        raise ValueError('Complete research observation/receipt alignment required')
    zones = [Zone(**z) for z in config['zones']]
    origin = utc_seconds(config['time_origin_utc'])
    active, history, snapshots, trusted = {}, [], [], {z.id: None for z in zones}
    last = None
    for item, result in zip(inputs, results):
        t = item['t']
        if result['timestamp'] != t or (last is not None and t <= last):
            raise ValueError('Ordered receipt/source timestamps required')
        if set(result['zones']) != set(trusted) or set(item['visibility']) != set(trusted):
            raise ValueError('Exact configured zone evidence required')
        last = t
        apply_events(active, history, result['events'], t)
        displayed = []
        for zone in zones:
            state = result['zones'][zone.id]
            observed = state['last_trusted_state']
            if state['status'] == 'audited':
                if item['visibility'][zone.id] is not True or observed is None or observed['observed_at'] != t:
                    raise ValueError('Audited zone needs a current clear source observation')
                trusted[zone.id] = copy.deepcopy(observed)
            elif state['status'] != 'held' or observed != trusted[zone.id]:
                raise ValueError('Held zone cannot replace last trusted shelf state')
            tasks = [e for e in active.values() if e['zone'] == zone.id]
            fields = ('zone', 'kind', 'sku', 'priority', 'detail')
            expected = sorted(json.dumps({k:e[k] for k in fields}, sort_keys=True) for e in tasks)
            actual = sorted(json.dumps(e, sort_keys=True) for e in state['active_tasks'])
            if actual != expected:
                raise ValueError('Recorded task state differs from event lifecycle')
            displayed.append({'id': zone.id, 'status': state['status'], 'held_reasons': state['held_reasons'],
                              'current_rule': effective_rule(zone, origin+t),
                              'trusted_state': copy.deepcopy(observed),
                              'state_current': state['status'] == 'audited'})
        snapshots.append({'timestamp': t, 'observations': copy.deepcopy(item['predictions']),
                          'visibility': copy.deepcopy(item['visibility']), 'zones': displayed,
                          'tasks': sorted(copy.deepcopy(list(active.values())), key=lambda e: (-e['priority'], e['key'])),
                          'events': copy.deepcopy(history)})
    return {'config': copy.deepcopy(config), 'snapshots': snapshots,
            'scope': 'Injected controlled observations; saved durable audit execution; no physical shelf accuracy claim'}


def load_planogram_evidence(run):
    run = Path(run).resolve()
    index = read(run/'evidence-index.json')
    for name, pin in index.items():
        path = (run/name).resolve()
        if not path.is_relative_to(run) or not path.is_file() or sha(path) != pin:
            raise ValueError('Planogram evidence changed or outside root: '+name)
    scenarios = []
    titles = {'order': 'Correct the product order', 'missing': 'Missing product, correct remaining order',
              'promotion': 'Offer starts and expires', 'ambiguous': 'Unclear rows preserve the task'}
    for name, title in titles.items():
        required = {f'{name}/{f}.json' for f in ('config', 'inputs', 'results', 'events')}
        if not required <= set(index):
            raise ValueError('Indexed planogram scenario files required')
        config, inputs, results = (read(run/name/(f+'.json')) for f in ('config', 'inputs', 'results'))
        view = durable_scenario_view(config, inputs, results)
        if [e for r in results for e in r['events']] != read(run/name/'events.json'):
            raise ValueError('Planogram event/receipt mismatch')
        view.update(id=name, title=title)
        scenarios.append(view)
    return {'scenarios': scenarios, 'indexed_files': len(index), 'source_root': str(run.relative_to(ROOT)),
            'scope': 'Controlled software scenarios, not real-store accuracy'}


def scenario_view(config, frames, trace):
    """Reconstruct time-local task state, never show future events or infer stale clear."""
    if len(frames) != len(trace):
        raise ValueError('Complete replay/source alignment required')
    active, history, last_zones, last_audit = {}, [], [], None
    snapshots = []
    for frame, row in zip(frames, trace):
        if frame['timestamp'] != row['timestamp']:
            raise ValueError('Replay timestamp mismatch')
        audited = bool(frame['valid'] and row['audit'] and row['zones'])
        uncertain = any(z['uncertain'] for z in row['zones'])
        if audited and not uncertain:
            last_zones, last_audit = row['zones'], row['timestamp']
        apply_events(active, history, row['events'], row['timestamp'])
        # Non-audit rows still show supplied scene observations, not certified shelf counts.
        input_unknown = any(d.get('sku') is None for d in frame['detections'])
        status = ('blocked' if not frame['valid'] else 'settling' if row['mode'] == 'BURST' and not row['audit'] else
                  'unknown' if input_unknown or uncertain else 'audited' if audited else 'waiting')
        snapshots.append({'timestamp': row['timestamp'], 'mode': row['mode'], 'infer': row['infer'],
                          'view_status': status, 'observations': frame['detections'],
                          'zones': row['zones'] if audited and not uncertain else last_zones, 'last_trusted_audit': last_audit,
                          'zone_state_current': audited and not uncertain,
                          'tasks': sorted(active.values(), key=lambda e: (-e['priority'], e['key'])),
                          'events': list(history), 'scheduled_calls_so_far': sum(r['infer'] for r in trace[:len(snapshots)+1])})
    return {'config': config, 'snapshots': snapshots, 'data_source': 'SIMULATED observations and inventory; actual decision-core execution'}


def verify_bundle(bundle):
    bundle = Path(bundle).resolve()
    manifest = read(bundle/'manifest.json')
    if manifest.get('schema_version') != 1 or manifest.get('operational_alerts') is not False:
        raise ValueError('Research bundle contract required')
    for name, pin in manifest['files_sha256'].items():
        path = (bundle/name).resolve()
        if not path.is_relative_to(bundle) or not path.is_file() or sha(path) != pin:
            raise ValueError('Bundle file missing, outside root or changed: '+name)
    required = {'index.html', 'app.js', 'style.css', 'data.json'}
    if not required.issubset(manifest['files_sha256']):
        raise ValueError('Dashboard assets missing')
    return manifest


def build(output, photo_run=ROOT/'runs/demo-photo-one-view', planogram_run=ROOT/'runs/planogram-controlled-v1'):
    output, photo_run = Path(output).resolve(), Path(photo_run).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('Preserve demo bundle; use a fresh output directory')
    planogram_run = Path(planogram_run).resolve()
    planogram = load_planogram_evidence(planogram_run)
    # Bind real evidence before generating any controlled outputs.
    photo = read(photo_run/'pipeline.json')
    image_path = Path(photo['source_image'])
    if sha(image_path) != photo['source_image_sha256']:
        raise ValueError('Real photo source changed')
    selection = ROOT/'runs/image-postprocess/selection.json'
    if photo.get('postprocessing_selection_sha256') != sha(selection) or photo['postprocessing'].get('query_method', 'tight') != 'tight':
        raise ValueError('Selected one-view photo output required')
    if photo['timing']['encoder_view_count'] != len(photo['predictions']):
        raise ValueError('One-view accounting mismatch')
    video_run = ROOT/'runs/camera-coverage-v2-video'
    video_summary, checked = read(video_run/'summary.json'), read(video_run/'verification.json')
    if checked.get('passed') is not True:
        raise ValueError('Verified recorded-video evidence required')
    if video_summary['operational_alerts'] is not False or video_summary['counts']['result_audit_eligible'] != 0:
        raise ValueError('Held-only research video expected')
    for name, pin in checked['audited_artifact_sha256'].items():
        if sha(video_run/name) != pin:
            raise ValueError('Verified video artifact changed: '+name)
    video_path = Path(video_summary['source_video'])
    if sha(video_path) != video_summary['source_video_sha256']:
        raise ValueError('Original video changed')
    timing_run = ROOT/'runs/recovery-timing-v2-user'
    timing, timing_check = read(timing_run/'analysis.json'), read(timing_run/'verification.json')
    if timing_check.get('passed') is not True:
        raise ValueError('Timing verification required')
    for name, pin in timing_check['artifact_pins'].items():
        if sha(timing_run/name) != pin:
            raise ValueError('Timing artifact changed')
    config_path, frames_path = ROOT/'configs/demo.json', ROOT/'data/demo.jsonl'
    config = read(config_path)
    frames = [json.loads(line) for line in frames_path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    guarded = copy.deepcopy(frames)
    for frame in guarded:
        t = frame['timestamp']
        if 18 <= t < 21 or 27 <= t < 32:
            frame['valid'] = False
        if 21 <= t < 27:
            frame['detections'].append({'bbox': [.1, .2, .2, .55], 'confidence': .95, 'sku': None})
    source_paths = [image_path, photo_run/'pipeline.json', selection, config_path, frames_path,
                    video_run/'summary.json', video_run/'verification.json', video_run/'hypotheses.jsonl',
                    video_run/'frames.jsonl', video_path, timing_run/'analysis.json', timing_run/'verification.json']
    pins = {str(p.relative_to(ROOT)): sha(p) for p in source_paths}
    for path in planogram_run.rglob('*'):
        if path.is_file():
            pins[str(path.relative_to(ROOT))] = sha(path)
    output.mkdir(parents=True, exist_ok=True)
    assets = output/'assets'
    assets.mkdir()
    (assets/'rpc-photo.jpg').write_bytes(image_path.read_bytes())
    (output/'source_snapshot').mkdir()
    for name in ('demo_dashboard.py', '__main__.py', 'engine.py', 'scheduler.py', 'domain.py', 'storage.py', 'planogram.py', 'audit_session.py'):
        (output/'source_snapshot'/name).write_bytes((ROOT/'shelf_audit'/name).read_bytes())
    scenarios = []
    for ident, title, source in (('baseline', 'Stockout → restock → disorder', frames),
                                  ('guarded', 'Blocked / unknown view preserves the task', guarded)):
        run = output/'scenarios'/ident
        replay(config, source, run)
        write(run/'input.json', source)
        write(run/'config.json', config)
        view = scenario_view(config, source, read(run/'trace.json'))
        view.update(id=ident, title=title, summary=read(run/'summary.json'))
        scenarios.append(view)
    hypotheses = [json.loads(line) for line in (video_run/'hypotheses.jsonl').read_text().splitlines()]
    if len(hypotheses) != video_summary['counts']['model_calls'] or any(r['completion']['audit_committed'] is not False for r in hypotheses):
        raise ValueError('Recorded snapshot/held accounting mismatch')
    captures = {r['sequence']: r for r in [json.loads(line) for line in (video_run/'frames.jsonl').read_text().splitlines()]}
    wanted = {row['completion']['sequence']: row for row in hypotheses}
    import av
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        start = None
        for index, frame in enumerate(container.decode(stream)):
            pts = float(frame.pts*frame.time_base)
            if start is None:
                start = pts
            if index in wanted:
                row = wanted[index]
                if abs(pts-start-row['completion']['timestamp']) > 1e-6:
                    raise ValueError('Video source PTS mismatch')
                image = frame.to_image().convert('RGB')
                if image.size != (row['hypotheses']['width'], row['hypotheses']['height']):
                    raise ValueError('Video image dimensions changed')
                row['image'] = f'assets/video-{index:04d}.jpg'
                row['original_rgb_sha256'] = hashlib.sha256(image.tobytes()).hexdigest()
                row['capture'] = captures[index]
                image.save(output/row['image'], quality=92)
            if index >= max(wanted):
                break
    if any('image' not in row for row in hypotheses):
        raise ValueError('Missing original video snapshots')
    data = {'schema_version': 1, 'title': 'PS1 Shelf Operations', 'scenarios': scenarios, 'planogram': planogram,
            'photo': {'image': 'assets/rpc-photo.jpg', 'pipeline': photo, 'scope': 'Real RPC photo; saved one-view model hypotheses; no operational stockout claims'},
            'video': {'summary': video_summary, 'snapshots': hypotheses,
                      'scope': 'Recorded MERL evidence, not live monitoring; unrelated catalog, identities unvalidated; all audits held'},
            'validation': {'timing': timing['summary'], 'episodes': timing['episodes'],
                           'human_review': read(ROOT/'runs/visibility-v2-user-eval/summary.json')['model_only_metrics']['all']},
            'source_sha256': pins, 'operational_alerts': False}
    # Include the human-review source in provenance as well.
    pins['runs/visibility-v2-user-eval/summary.json'] = sha(ROOT/'runs/visibility-v2-user-eval/summary.json')
    write(output/'data.json', data)
    for name in ('index.html', 'app.js', 'style.css', 'planogram.js'):
        (output/name).write_bytes((STATIC/name).read_bytes())
    files = {str(p.relative_to(output)).replace('\\', '/'): sha(p) for p in output.rglob('*') if p.is_file()}
    write(output/'manifest.json', {'schema_version': 1, 'files_sha256': files, 'source_sha256': pins,
                                   'operational_alerts': False, 'scope': 'Local research evidence dashboard; two simulated core replays plus real saved model evidence'})
    verify_bundle(output)
    print(json.dumps({'bundle': str(output), 'scenarios': len(scenarios), 'controlled_frames': sum(len(s['snapshots']) for s in scenarios),
                      'photo_boxes': len(photo['predictions']), 'photo_accepted': sum(p['sku'] is not None for p in photo['predictions']),
                      'video_snapshots': len(hypotheses), 'operational_alerts': False}, indent=2))


def serve(bundle, port):
    bundle = Path(bundle).resolve()
    manifest = verify_bundle(bundle)
    allowed = {name: bundle/name for name in manifest['files_sha256'] if name in ('index.html', 'app.js', 'style.css', 'planogram.js', 'data.json') or name.startswith('assets/')}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            name = unquote(urlsplit(self.path).path).lstrip('/') or 'index.html'
            if name not in allowed:
                self.send_error(404)
                return
            payload = allowed[name].read_bytes()
            self.send_response(200)
            self.send_header('Content-Type', mimetypes.guess_type(name)[0] or 'application/octet-stream')
            self.send_header('Content-Length', str(len(payload)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    print(f'Local research dashboard: http://127.0.0.1:{port}/', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    b = sub.add_parser('build')
    b.add_argument('--output', type=Path, default=ROOT/'runs/demo-dashboard')
    b.add_argument('--photo-run', type=Path, default=ROOT/'runs/demo-photo-one-view')
    b.add_argument('--planogram-run', type=Path, default=ROOT/'runs/planogram-controlled-v1')
    s = sub.add_parser('serve')
    s.add_argument('--bundle', type=Path, default=ROOT/'runs/demo-dashboard')
    s.add_argument('--port', type=int, default=8795)
    args = parser.parse_args()
    if args.command == 'build':
        build(args.output, args.photo_run, args.planogram_run)
    else:
        serve(args.bundle, args.port)
