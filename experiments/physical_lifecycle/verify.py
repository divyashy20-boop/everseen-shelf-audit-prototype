"""Post-run physical evidence accounting; never generates model/task observations.

This verifier decodes the original again and independently checks arithmetic,
source bindings, database receipts, count proofs and temporal continuity. The
visibility/count labels are consumed developer annotations, not independent
human truth. No GPU inference or production state mutation occurs here.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3

import av
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'runs/physical-lifecycle-public-full-v6'
OUT = RUN / 'verification-v2'
LABELS = ROOT / 'runs/physical-lifecycle-labels-v4/labels.json'
REGISTRATION = ROOT / 'runs/physical-lifecycle-inspection-multi-v5/registration.json'
REGRESSION = ROOT / 'runs/physical-lifecycle-public-full-v5/regression.log'
SKU = 'mart:cola_next'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def write(path, value):
    path = Path(path)
    if path.exists():
        raise ValueError('Preserve existing evidence: ' + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines()]


def at(segments, t, key):
    hits = [r[key] for r in segments if r['start'] <= t < r['end']]
    assert len(hits) == 1, ('Label coverage', t)
    return hits[0]


def overlap(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def contained(a, b):
    return a[0] >= b[0] and a[1] >= b[1] and a[2] <= b[2] and a[3] <= b[3]


def iou(a, b):
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    area = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection / area if area else 0.


def kept_expected(predictions, zone):
    # Independent arithmetic, without calling the production audit/validator.
    eligible = [p for p in predictions if contained(p['bbox'], zone)
                and p.get('sku') is not None and p['confidence'] >= .5
                and not p['inference_geometry']['boundary_uncertain']]
    kept = []
    for p in sorted(eligible, key=lambda p: -p['confidence']):
        if all(iou(p['bbox'], q['bbox']) < .8 for q in kept):
            kept.append(p)
    return [p for p in kept if p['sku'] == SKU]


def prepare():
    if OUT.exists():
        raise ValueError('Use a new verifier destination; preserve prior result')
    OUT.mkdir()
    plan = read(RUN / 'plan.json')
    assert sha(RUN / 'plan.json') == read(RUN / 'execution-start.json')['plan_sha256']
    snapshot = RUN / 'runtime-at-execution'
    snapshot.mkdir(exist_ok=True)
    index = {}
    for name, pin in plan['frozen_pins'].items():
        assert sha(ROOT / name) == pin, name
        if name.endswith('.py'):
            dest = snapshot / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                shutil.copyfile(ROOT / name, dest)
            assert sha(dest) == pin
            index[name] = {'file': name, 'sha256': pin}
    if (snapshot / 'index.json').exists():
        assert read(snapshot / 'index.json') == index
    else:
        write(snapshot / 'index.json', index)
    inputs = [p for p in RUN.rglob('*') if p.is_file() and OUT not in p.parents]
    inputs += [LABELS, REGISTRATION, REGRESSION, ROOT / 'runs/physical-lifecycle-sources-v1/mart/source.json',
               ROOT / 'runs/physical-lifecycle-sources-v1/mart/timestamps.json', Path(plan['source_video']),
               ROOT / 'runs/physical-lifecycle-public-full-v5/runtime-at-execution/index.json',
               ROOT / 'runs/physical-lifecycle-public-full-v5/annotation-correction.json']
    write(OUT / 'plan.json', {
        'verifier_sha256': sha(__file__), 'run': str(RUN),
        'input_pins': {p.relative_to(ROOT).as_posix(): sha(p) for p in inputs},
        'acceptance': ['All original frame RGB hashes and original PTS match the worker/registration records.',
                       'Neural boxes, identity thresholds, coordinate mapping and count exclusions remain source-bound.',
                       'Every committed receipt/fingerprint and both events match the immutable SQLite database.',
                       'Initial presence; one confirmed empty-zone OPEN; same task RESOLVED on stable positive presence.',
                       'Dense source continuity, supplied clear visibility and valid geometry throughout confirmation windows.',
                       'Full counts match supplied developer labels; partial positive bounds never exceed visible counts.',
                       'Held final full count remains stale; unknowns are never absence; no operational delivery.',
                       '303-test regression covers exactly the same runtime sources used by v6.'],
        'provenance': 'Post-output accounting protocol, frozen before executing this verifier. Source and labels were consumed during engineering; final labels include post-v5 raw-image corrections. This is not independent annotation or a fresh held-out accuracy benchmark.'})
    print('Read-only physical accounting protocol frozen.', flush=True)


def verify_predictions(h, frame, registration, allowed, zone):
    assert h['registration'] == registration
    assert registration['geometry']['valid'] is True
    assert h['inference_pixel_scope'].startswith('Untouched original frame')
    assert h['zone_visibility']['provider']['status'] == 'unconfigured'
    assert h['zone_visibility']['global_visibility'] is frame['visibility']
    all_p = h['all_registered_predictions']
    selected = h['predictions']
    excluded = h['known_nonexpected_boundary_exclusions']
    excluded_ids = set()
    for p in excluded:
        assert p['sku'] in allowed - {SKU} and p['confidence'] >= .5
        assert p['zone_reason'] in ('partial_zone_coverage', 'ambiguous_zone')
        assert not p['inference_geometry']['boundary_uncertain']
        original = {k:v for k,v in p.items() if k != 'exclusion_reason'}
        assert original in all_p
        excluded_ids.add(p['source_prediction_index'])
    assert selected == [p for p in all_p if p['source_prediction_index'] not in excluded_ids]
    matrix = np.asarray(registration['geometry']['original_to_reference'])
    raw_boxes = {}
    for p in all_p + h['outside_registered_view_predictions']:
        raw = p['original_bbox_normalized']
        raw_boxes[p['source_prediction_index']] = raw
        l,t,r,b = raw
        points = np.array([[l,t,1],[r,t,1],[r,b,1],[l,b,1]], dtype=float)
        points[:, :2] *= [478,850]
        projected = points @ matrix.T
        projected = projected[:,:2] / projected[:,2:] / [478,850]
        limits = np.r_[projected.min(axis=0), projected.max(axis=0)]
        clipped = np.clip(limits, 0, 1)
        if 'inference_geometry' in p:
            assert np.allclose(clipped, p['bbox'], atol=1e-10, rtol=0)
            g = p['inference_geometry']
            assert g['original_rgb_sha256'] == registration['rgb_sha256']
            assert g['registration_sequence'] == frame['sequence']
            assert g['calibration_id'] == h['calibration_id']
            assert g['boundary_uncertain'] == bool((limits != clipped).any())
        else:
            assert clipped[0] >= clipped[2] or clipped[1] >= clipped[3]
            assert np.allclose(limits, p['mapped_bbox_unclipped'], atol=1e-10, rtol=0)
        candidates = p['candidates']
        assert len(candidates) >= 2 and len({c[0] for c in candidates}) == len(candidates)
        assert all(c[0] in allowed and -1 <= c[1] <= 1 for c in candidates)
        assert all(candidates[i][1] >= candidates[i+1][1] for i in range(len(candidates)-1))
        score, margin = candidates[0][1], candidates[0][1]-candidates[1][1]
        assert abs(score-p['similarity']) < 1e-6 and abs(margin-p['margin']) < 1e-6
        accepted = p['confidence'] >= .3 and score >= .75 and margin >= .05
        assert p['sku'] == (candidates[0][0] if accepted else None)
        assert p['confidence'] == p['raw_detector_confidence'] and p['confidence'] >= .2
    suppressed = h['suppressed_predictions']
    for p in suppressed:
        assert p['suppression_reason'] == 'overlap'
        actual_iou = iou(p['bbox'], raw_boxes[p['suppressed_by']])
        assert actual_iou > .4 and abs(actual_iou-p['suppression_iou']) < 1e-8
    assert len(all_p)+len(h['outside_registered_view_predictions'])+len(suppressed) == h['raw_detector_count']
    # A complete audit may not ignore any overlapping weak/unknown/partial object.
    return kept_expected(selected, zone)


def run():
    protocol = read(OUT / 'plan.json')
    assert sha(__file__) == protocol['verifier_sha256']
    for name, pin in protocol['input_pins'].items():
        assert sha(ROOT / name) == pin, name
    plan, result, labels = read(RUN / 'plan.json'), read(RUN / 'result.json'), read(LABELS)
    registration = read(REGISTRATION)['frames']
    trace = rows(RUN / 'worker/frames.jsonl')
    hypotheses = rows(RUN / 'worker/hypotheses.jsonl')
    events = read(RUN / 'events.json')
    config = read(RUN / 'config.json')
    counts = result['worker_summary']['counts']
    assert result['worker_summary']['errors'] == [] and result['worker_summary']['status'] == 'completed'
    assert len(trace) == len(registration) == counts['decoded_frames'] == 1899
    assert len(hypotheses) == counts['model_calls'] == counts['consumed_requests'] == 113
    assert all(h['model_ran'] is True for h in hypotheses)
    assert result['additional_warmup_calls'] == result['gallery_encoder_batches'] == 1
    assert result['source_pixels_original'] and not result['predictions_or_counts_injected']
    assert result['events'] == events
    assert plan['visibility'] == labels['visibility_segments']
    assert sha(plan['source_video']) == plan['source_sha256'] == labels['source_sha256']
    assert digest(config) == read(RUN / 'final-state.json')['context_id']
    assert read(RUN / 'postprocess.json')['geometry'] == {'method':'hard','iou_threshold':.4,'score_floor':.2}
    assert read(RUN / 'postprocess.json')['identity'] == {'min_detector_confidence':.3,'sku_policy':{'threshold':.75,'margin':.05,'reject_all':False}}
    assert plan['temporal_policy'] == {'confirm_seconds':6,'clear_seconds':3,'max_gap':5}
    assert plan['audit_confidence_floor'] == .5 and plan['detector_threshold'] == .2
    stages = {0:'Initial presence', 681:'Stockout task OPEN', 819:'First return; closure pending',
              1793:'Final clear presence; recovery starts', 1883:'Same task RESOLVED'}
    originals = {}
    pts = read(ROOT / 'runs/physical-lifecycle-sources-v1/mart/timestamps.json')
    decoded = 0
    with av.open(plan['source_video']) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        stream.thread_type = 'SLICE'
        first_pts = None
        for i,f in enumerate(container.decode(stream)):
            t = float(f.pts*f.time_base)
            if first_pts is None: first_pts = t
            image = f.to_image().convert('RGB')
            rgb_sha = hashlib.sha256(image.tobytes()).hexdigest()
            assert image.size == (478,850)
            assert trace[i]['sequence'] == registration[i]['sequence'] == i
            assert abs(trace[i]['timestamp']-(t-first_pts)) < 1e-8
            assert abs(registration[i]['timestamp']-(t-first_pts)) < 1e-8
            assert abs(t-pts[i]) < 1e-8 and rgb_sha == registration[i]['rgb_sha256']
            assert trace[i]['visibility'] is at(labels['visibility_segments'],t-first_pts,'visible')
            if not registration[i]['geometry']['valid']:
                assert not trace[i]['quality']['basic_valid']
            if i in stages:
                originals[i] = image
                image.save(OUT / f'original-{i:04d}.png')
            decoded += 1
    assert decoded == len(trace) and len({r['rgb_sha256'] for r in registration}) == decoded
    gallery = read(RUN / 'gallery/gallery.json')
    assert gallery['sha256'] == sha(RUN / 'gallery/gallery.npz') == result['model_pins']['gallery_sha256']
    assert gallery['records'] == labels['enrollment']
    for record in gallery['records']:
        assert record['source_sequence'] == 0 and sha(record['file']) == record['file_sha256']
        with Image.open(record['file']) as crop:
            assert crop.convert('RGB').tobytes() == originals[0].crop(record['pixel_xyxy']).tobytes()
    allowed = set(gallery['classes'])
    zone = config['zones'][0]['bbox']
    audit_records = []
    hypothesis_by_sequence = {}
    checked_predictions = exclusions = raw_detector_boxes = 0
    for h in hypotheses:
        c, predictions = h['completion'], h['hypotheses']
        i = c['sequence']
        assert i not in hypothesis_by_sequence and abs(c['timestamp']-trace[i]['timestamp']) < 1e-8
        hypothesis_by_sequence[i] = h
        expected_boxes = verify_predictions(predictions, trace[i], registration[i], allowed, zone)
        checked_predictions += len(predictions['all_registered_predictions']) + len(predictions['outside_registered_view_predictions'])
        exclusions += len(predictions['known_nonexpected_boundary_exclusions'])
        raw_detector_boxes += predictions['raw_detector_count']
        if not c['audit_committed']:
            assert c['audit_result'] is None
            continue
        assert c['audit_eligible'] and not c['held_reasons'] and c['age_seconds'] <= 1
        assert trace[i]['audit_eligible_at_capture'] and trace[i]['visibility'] is True
        assert trace[i]['quality']['basic_valid']
        audit_result = c['audit_result']
        z = audit_result['zones']['left_slot']
        truth = at(labels['count_truth_segments'], c['timestamp'], 'visible_cola_facings')
        assert truth is not None
        measured = len(expected_boxes)
        if z['status'] == 'audited':
            assert z['last_trusted_state']['observed_at'] == c['timestamp']
            count = z['last_trusted_state']['known_counts'].get(SKU,0)
            assert count == measured == truth
            assert not z['held_reasons'] and not z['last_trusted_state']['uncertain']
            for p in predictions['predictions']:
                if overlap(p['bbox'], zone):
                    assert contained(p['bbox'],zone) and p['sku'] is not None and p['confidence'] >= .5
                    assert not p['inference_geometry']['boundary_uncertain']
            bound = None
        else:
            assert z['status'] == 'held' and z['held_reasons']
            bound = z['presence_lower_bounds'][SKU]['visible_facings_lower_bound']
            assert 1 <= bound == measured <= truth
            assert z['last_trusted_state']['observed_at'] < c['timestamp']
        fp = digest({'timestamp':c['timestamp'], 'predictions':predictions['predictions'],
                     'visibility':{'left_slot':predictions['zone_visibility']['zones']['left_slot']['visible']}})
        audit_records.append({'sequence':i,'timestamp':c['timestamp'],'status':z['status'],
                              'expected_sku_count':measured,'developer_visible_count':truth,
                              'positive_lower_bound':bound,'epoch':trace[i]['epoch'],
                              'fingerprint':fp,'result':audit_result,
                              'expected_original_boxes':[p['original_bbox_normalized'] for p in expected_boxes]})
    assert sum(len(h['hypotheses']['predictions']) for h in hypotheses) == counts['product_boxes']
    assert exclusions == 4 and len(audit_records) == counts['research_audit_commits'] == 10
    db_path = RUN / 'audit.sqlite'
    database_sha = sha(db_path)
    db = sqlite3.connect(db_path.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
    try:
        assert db.execute('PRAGMA integrity_check').fetchone() == ('ok',)
        receipts = db.execute('SELECT context,observation,fingerprint,result FROM audit_receipts ORDER BY rowid').fetchall()
        outbox = db.execute('SELECT id,context,payload,delivered FROM audit_outbox ORDER BY rowid').fetchall()
        state_rows = db.execute('SELECT context,payload FROM audit_states').fetchall()
    finally:
        db.close()
    assert sha(db_path) == database_sha
    context = digest(config)
    assert len(receipts) == len(audit_records)
    for receipt,a in zip(receipts,audit_records):
        assert receipt[:3] == (context,str(a['sequence']),a['fingerprint'])
        assert json.loads(receipt[3]) == a['result']
    assert [{'id':r[0], **json.loads(r[2])} for r in outbox] == events
    assert all(r[0] == digest(json.loads(r[2])) and r[1] == context and r[3] == 0 for r in outbox)
    assert len(events) == counts['research_task_events'] == 2
    opened, resolved = events
    assert [e['status'] for e in events] == ['OPEN','RESOLVED']
    for e in events:
        assert e['kind'] == 'SHELF_STOCKOUT' and e['sku'] == SKU and e['zone'] == 'left_slot'
        assert e['context_id'] == context and e['timeline_id'] == plan['source_sha256']
        assert e['key'] == 'left_slot:SHELF_STOCKOUT:mart:cola_next' and e['priority'] == 30
        assert e['operational_alert'] is False
    assert opened['key'] == resolved['key']
    assert audit_records[0]['sequence'] == 0 and audit_records[0]['expected_sku_count'] == 1
    opening = [a for a in audit_records if a['timestamp'] <= opened['timestamp']][-3:]
    recovery = [a for a in audit_records if a['sequence'] >= 1793]
    assert [a['sequence'] for a in opening] == [501,591,681]
    assert [a['sequence'] for a in recovery] == [1793,1883]
    for window,minimum_duration,number,kind in [(opening,6,3,'absence'),(recovery,3,2,'presence')]:
        assert len(window) >= number and window[-1]['timestamp']-window[0]['timestamp'] >= minimum_duration
        assert all(b['timestamp']-a['timestamp'] <= 5 for a,b in zip(window,window[1:]))
        epoch = window[0]['epoch']
        for frame in trace[window[0]['sequence']:window[-1]['sequence']+1]:
            assert frame['epoch'] == epoch and frame['quality']['basic_valid'] and frame['visibility'] is True
            assert frame['quality']['motion'] <= .04
        assert all(a['expected_sku_count'] == 0 for a in window) if kind == 'absence' else all(a['positive_lower_bound'] >= 1 for a in window)
    assert opening[-1]['timestamp'] == opened['timestamp'] and recovery[-1]['timestamp'] == resolved['timestamp']
    assert resolved['reason'] == 'confirmed_known_presence_lower_bound'
    assert resolved['presence_evidence'] == {'minimum':1,'observed_at':resolved['timestamp'],'visible_facings_lower_bound':2}
    final = read(RUN / 'final-state.json')
    assert state_rows == [(context,canonical(final['state']))]
    saved = final['state']['zones']['left_slot']
    assert not saved['active'] and not saved['pending'] and not saved['clearing']
    assert saved['trusted_state']['observed_at'] == 27.328511111111112
    assert saved['trusted_state']['known_counts'] == {SKU:1}
    regression = REGRESSION.read_text(encoding='utf-8')
    assert 'Ran 303 tests' in regression and regression.rstrip().endswith('OK')
    old_index = read(ROOT / 'runs/physical-lifecycle-public-full-v5/runtime-at-execution/index.json')
    for name,pin in plan['frozen_pins'].items():
        if name.startswith('shelf_audit/') or name == 'tests/test_presence_recovery.py':
            assert old_index[name]['sha256'] == pin
    write(OUT / 'audit-comparison.json', audit_records)
    verdict = {'status':'PASS_WITH_SUPPLIED_CALIBRATION_AND_VISIBILITY',
               'scope':plan['scope'], 'accounting_provenance':protocol['provenance'],
               'original_frames_rgb_and_pts_verified':decoded,'actual_worker_model_calls':len(hypotheses),
               'additional_model_warmup_calls':1,'enrollment_encoder_batches':1,
               'neural_predictions_geometry_identity_checked':checked_predictions,
               'raw_detector_boxes_including_suppressed':raw_detector_boxes,
               'known_nonexpected_boundary_exclusions':exclusions,
               'committed_receipts_verified':len(receipts),
               'full_expected_sku_count_matches':sum(a['status']=='audited' for a in audit_records),
               'partial_positive_bounds_verified':sum(a['status']=='held' for a in audit_records),
               'open':opened,'resolved':resolved,'final_active_tasks':0,'external_deliveries':0,
               'confirmation_seconds':opening[-1]['timestamp']-opening[0]['timestamp'],
               'recovery_confirmation_seconds':recovery[-1]['timestamp']-recovery[0]['timestamp'],
               'source_clear_absence_to_open_seconds':opened['timestamp']-5.5,
               'first_return_clear_to_resolution_seconds':resolved['timestamp']-25.3,
               'final_return_clear_to_resolution_seconds':resolved['timestamp']-57.8,
               'regression_tests_passed_on_identical_runtime':303,
               'regression_log':str(REGRESSION), 'database_sha256':database_sha,
               'final_full_trusted_count_is_stale':True,
               'limitations':['Developer supplied visibility and corrected consumed-source count annotations.',
                              'Three manually calibrated camera reference stations with offline RGB-bound registration.',
                              'Same-source visual product enrollment; no manufacturer/barcode SKU identity proof.',
                              'Public step/tabletop demonstration; no general retail accuracy or live camera claim.',
                              'Expected SKU count subaudit only; no full occupancy/disorder or POS/phantom inventory validation.']}
    write(OUT / 'verification.json',verdict)
    render_review(stages, originals, trace, hypothesis_by_sequence, audit_records, verdict)
    print(json.dumps({k:verdict[k] for k in ['status','original_frames_rgb_and_pts_verified','actual_worker_model_calls','committed_receipts_verified','confirmation_seconds','recovery_confirmation_seconds']},indent=2),flush=True)


def render_review(stages, originals, trace, hypotheses, audits, verdict):
    cards = []
    montage = Image.new('RGB',(len(stages)*288,580),'#101827')
    draw = ImageDraw.Draw(montage)
    for n,(i,title) in enumerate(stages.items()):
        image = originals[i]
        thumb = image.copy()
        thumb.thumbnail((282,510))
        montage.paste(thumb,(n*288+3,55))
        draw.text((n*288+6,8), title,fill='white')
        draw.text((n*288+6,29),f"Original frame {i} | {trace[i]['timestamp']:.3f}s",fill='#a9c6e8')
        h = hypotheses[i]['hypotheses']
        boxes = [{'bbox':p['original_bbox_normalized'],'sku':p['sku'],'confidence':p['confidence'],
                  'similarity':p['similarity'],'zone':p.get('zone_id')}
                 for p in h['all_registered_predictions']]
        cards.append({'sequence':i,'title':title,'timestamp':trace[i]['timestamp'],
                      'file':f'original-{i:04d}.png','boxes':boxes,
                      'zone_polygon':h['registration']['geometry']['zone_current_corners']})
    montage.save(OUT / 'original-stage-montage.png')
    write(OUT / 'review-stages.json',cards)
    rows_html = ''.join(f"<tr><td>{a['sequence']}</td><td>{a['timestamp']:.3f}s</td><td>{a['status']}</td><td>{a['expected_sku_count']}</td><td>{a['developer_visible_count']}</td><td>{a['positive_lower_bound'] if a['positive_lower_bound'] is not None else '-'}</td></tr>" for a in audits)
    markup = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PS1 · Physical task-cycle evidence</title><style>
body{{margin:0;background:#101827;color:#edf3fc;font:16px/1.55 system-ui}}main{{max-width:1420px;margin:auto;padding:28px}}
h1{{line-height:1.2}}.status{{color:#9ae6b4}}.note{{background:#202e45;padding:16px;border-radius:12px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(245px,1fr));gap:16px;margin:22px 0}}
.card{{background:#1b273b;padding:12px;border-radius:12px}}canvas{{width:100%;height:auto}}button{{padding:10px 16px;font:inherit;cursor:pointer}}
table{{border-collapse:collapse;width:100%;margin:20px 0}}td,th{{padding:9px;border-bottom:1px solid #36455c;text-align:left}}a{{color:#aad3ff}}
</style><main><h1>One physical removal → alert → return → resolution</h1>
<p class="status"><b>Passed with supplied camera calibration and visibility</b> · 1,899 original frames · 113 worker model calls + 1 warm-up</p>
<p>Left-zone task opened at <b>{verdict['open']['timestamp']:.3f}s</b> and the same task resolved at <b>{verdict['resolved']['timestamp']:.3f}s</b>. Priority 30. No external alerts delivered.</p>
<p class="note">This is a public tabletop/step recording, developer labelled and consumed during engineering. Visibility intervals, three camera reference stations and same-scene product enrollment were supplied. This establishes one bounded physical task cycle; it does not establish retail field accuracy or solve all PS1 requirements. Final closure uses positive presence; the complete-zone count remains held.</p>
<button id="toggle">Show model boxes and supplied zone</button><p id="mode">Untouched original frames. No model overlay.</p><div class="grid" id="cards"></div>
<h2>Every database audit receipt</h2><p>“Audited” certifies the expected visual SKU count only. “Held” retains the prior full count and can prove a positive lower bound for recovery.</p>
<table><thead><tr><th>Original frame</th><th>Source time</th><th>Status</th><th>Neural expected-SKU count</th><th>Developer visible count</th><th>Positive bound</th></tr></thead><tbody>{rows_html}</tbody></table>
<p>Confirmation: {verdict['confirmation_seconds']:.3f}s over three stable observations. Recovery: {verdict['recovery_confirmation_seconds']:.3f}s over two stable observations.</p>
<p>First clear return at 25.3s did not close the task immediately: subsequent hand/camera/uncertain-object holds reset recovery. Final clear return at 57.8s → resolution after {verdict['final_return_clear_to_resolution_seconds']:.3f}s.</p>
<p><a href="verification.json">Machine-readable verdict</a> · <a href="audit-comparison.json">Receipt comparison</a> · <a href="../events.json">Actual durable events</a> · <a href="../../physical-lifecycle-sources-v1/mart/original.mp4">Original public recording</a></p>
<script>const cards={json.dumps(cards)};let overlay=false;const root=document.querySelector('#cards');
for(const s of cards){{const c=document.createElement('section');c.className='card';const h=document.createElement('h3');h.textContent=s.title;c.append(h);const p=document.createElement('p');p.textContent=`${{s.timestamp.toFixed(3)}}s · original frame ${{s.sequence}}`;c.append(p);const canvas=document.createElement('canvas');canvas.width=478;canvas.height=850;c.append(canvas);root.append(c);s.canvas=canvas;s.image=new Image();s.image.onload=()=>paint(s);s.image.src=s.file;}}
function paint(s){{const ctx=s.canvas.getContext('2d');ctx.drawImage(s.image,0,0);if(!overlay)return;ctx.lineWidth=3;ctx.strokeStyle='#37bdf8';ctx.beginPath();s.zone_polygon.forEach((p,i)=>i?ctx.lineTo(...p):ctx.moveTo(...p));ctx.closePath();ctx.stroke();ctx.font='12px system-ui';for(const p of s.boxes){{const [l,t,r,b]=p.bbox;ctx.strokeStyle=p.zone==='left_slot'&&p.sku==='mart:cola_next'?'#32ff99':'#facc15';ctx.strokeRect(l*478,t*850,(r-l)*478,(b-t)*850);ctx.fillStyle='#101827';ctx.fillRect(l*478,t*850,Math.min(250,478-l*478),30);ctx.fillStyle='#fff';ctx.fillText(`${{p.sku||'unknown'}} · conf ${{p.confidence.toFixed(2)}}`,l*478+3,t*850+12);ctx.fillText(`cosine ${{p.similarity.toFixed(2)}} · ${{p.zone||'outside/partial'}}`,l*478+3,t*850+25);}}}}
document.querySelector('#toggle').onclick=()=>{{overlay=!overlay;cards.forEach(paint);document.querySelector('#toggle').textContent=overlay?'Hide model boxes and supplied zone':'Show model boxes and supplied zone';document.querySelector('#mode').textContent=overlay?'Overlay: actual raw-original model boxes; supplied projected zone in blue.':'Untouched original frames. No model overlay.';}};</script></main></html>'''
    (OUT / 'review.html').write_text(markup,encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command',choices=('prepare','run'))
    globals()[parser.parse_args().command]()
