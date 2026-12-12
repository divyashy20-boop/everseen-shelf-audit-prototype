"""Actual neural recorded-file-to-task diagnostic using an unchanged RPC photo.

This is a controlled still-image replay, NOT physical removal/restock footage.
No product detections or identities may be injected. Visibility and planogram
are explicitly configured test inputs. All destinations must be fresh.
"""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sqlite3

from shelf_audit.sku_retrieval import file_sha

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'runs/fresh-adaptive/artifacts/examples/test_hard.jpg'
MANIFEST = ROOT/'runs/fresh-adaptive/artifacts/examples.json'
MODEL_PATHS = {
    'checkpoint': ROOT/'runs/resolution-comparison/artifacts/detector_research.pth',
    'metadata': ROOT/'runs/resolution-comparison/artifacts/checkpoint.json',
    'encoder': ROOT/'runs/sku-adaptation/artifacts/encoder',
    'gallery': ROOT/'runs/sku-adaptation/artifacts/gallery_open',
    'postprocess': ROOT/'runs/image-postprocess/selection.json',
}
SCOPE = ('Controlled replay of one previously reviewed original RPC checkout photo; '
         'actual neural predictions, supplied visibility and configured test planogram. '
         'Not a shelf video, fresh accuracy benchmark, physical removal/restock, '
         'automatic-clear or live-delivery validation.')

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def save(path, value):
    path = Path(path)
    if path.exists(): raise ValueError('Preserve existing evidence: '+str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')

def runtime_sources():
    return [ROOT/'shelf_audit'/f'{n}.py' for n in (
        'audit_session','camera_geometry','domain','engine','image_pipeline',
        'image_postprocess','planogram','scheduler','sku_encoder','sku_projection',
        'sku_query','sku_retrieval','adaptive_recognition','video_monitor','video_runner',
        'vision','zone_visibility','model_labels')]

def artifact_pins():
    paths = [MODEL_PATHS[k] for k in ('checkpoint','metadata','postprocess')]
    paths += [MODEL_PATHS['gallery']/n for n in ('gallery.json','gallery.npz')]
    paths += [MODEL_PATHS['encoder']/n for n in ('adapter.json','projection.pth')]
    paths += [MODEL_PATHS['encoder']/'base'/n for n in ('encoder.json','dinov2-source.zip','dinov2.pth')]
    paths += runtime_sources()+[Path(__file__).resolve(), SOURCE, MANIFEST]
    return {p.relative_to(ROOT).as_posix():file_sha(p) for p in paths}

def prepare(output):
    import av
    import numpy as np
    from PIL import Image
    output = Path(output).resolve()
    if output.exists(): raise ValueError('Use a fresh destination')
    items = [i for i in read(MANIFEST) if i['file']=='test_hard.jpg' and i['scene']['split']=='test']
    if len(items)!=1 or file_sha(SOURCE)!=items[0]['sha256']:
        raise ValueError('Verified original test photo required')
    with Image.open(SOURCE) as handle: image=handle.convert('RGB')
    if image.size!=(1797,1797): raise ValueError('Fixed diagnostic dimensions changed')
    output.mkdir(parents=True)
    plan = {
        'schema_version':1,'scope':SCOPE,'source_image':SOURCE.relative_to(ROOT).as_posix(),
        'source_image_sha256':file_sha(SOURCE),
        'original_rgb_sha256':hashlib.sha256(image.tobytes()).hexdigest(),
        'source_truth':items[0]['scene']['truth'],
        'selection':'Previously reviewed test_hard photo and known bottom-right rpc:105 region; diagnostic selection, not held-out evaluation.',
        'zone_pixel_xyxy':[700,1524,1060,1797],
        'zone_definition':'Configured diagnostic rectangle, not inferred physical shelf geometry. Partial neighboring author boxes are preserved in source_truth.',
        'fps':4,'frames':96,'duration_seconds':24,
        'low_facings_visibility':[
            {'start':0,'end':7,'visible':True},
            {'start':7,'end':10,'visible':False},
            {'start':10,'end':13,'zones':{'target':None}},
            {'start':13,'end':24,'visible':True}],
        'misplacement_visibility':[{'start':0,'end':24,'visible':True}],
        'cases':{
            'low_facings':{'expected':{'rpc:105':2},'allowed':['rpc:105'],'max_seconds':24,
                           'expected_open_kinds':['LOW_FACINGS']},
            'misplacement':{'expected':{'rpc:55':1},'allowed':['rpc:55'],'max_seconds':9.75,
                            'expected_open_kinds':['SHELF_STOCKOUT','MISPLACEMENT']}},
        'visibility_provenance':'Controlled test input, not human-labelled obstruction or automatic clear.',
        'max_result_age_seconds':1.0,'identity_cache':False,'person_masks':False,
        'preparation_pins':artifact_pins(),
        'acceptance':{'actual_models':True,'no_injected_products':True,'source_pixels_unchanged':True,
                      'low_facings_opens':True,'misplacement_opens':True,
                      'unsafe_views_preserve_task':True,'no_physical_recovery_claim':True},
    }
    save(output/'plan.json',plan)
    # FFV1 preserves original RGB pixels. No products are cut/pasted/erased.
    with av.open(str(output/'source.mkv'),'w') as container:
        stream=container.add_stream('ffv1',rate=4)
        stream.width,stream.height=image.size;stream.pix_fmt='bgr0';stream.time_base=Fraction(1,4)
        rgb=np.asarray(image)
        for i in range(96):
            frame=av.VideoFrame.from_ndarray(rgb,format='rgb24');frame.pts=i;frame.time_base=Fraction(1,4)
            for packet in stream.encode(frame):container.mux(packet)
        for packet in stream.encode():container.mux(packet)
    if (output/'source.mkv').stat().st_size>512*1024*1024:
        raise ValueError('Prepared source exceeds disk budget; preserve failed preparation')
    save(output/'source.json',{'video_sha256':file_sha(output/'source.mkv'),
        'plan_sha256':file_sha(output/'plan.json'),'scope':SCOPE,'bytes':(output/'source.mkv').stat().st_size})
    print(json.dumps({'prepared':str(output),'source_bytes':(output/'source.mkv').stat().st_size,'scope':SCOPE},indent=2))

def run(output):
    from PIL import Image
    import torch
    import importlib.metadata
    from shelf_audit.audit_session import DurableAuditSession
    from shelf_audit.camera_geometry import CameraCalibration,CalibratedDetector
    from shelf_audit.image_pipeline import ImagePipeline
    from shelf_audit.image_postprocess import load_postprocess_policy
    from shelf_audit.sku_projection import load_sku_encoder
    from shelf_audit.sku_retrieval import SKUGallery
    from shelf_audit.video_runner import monitor_video,VisibilityTimeline
    from shelf_audit.vision import RFDETRDetector
    from shelf_audit.zone_visibility import CalibratedPipeline,ZoneVisibility
    output=Path(output).resolve();plan=read(output/'plan.json');source=read(output/'source.json')
    if (output/'execution-start.json').exists():raise ValueError('Preserve attempted execution; no implicit rerun')
    if file_sha(output/'plan.json')!=source['plan_sha256'] or file_sha(output/'source.mkv')!=source['video_sha256']:
        raise ValueError('Prepared inputs changed')
    for name,pin in plan['preparation_pins'].items():
        if file_sha(ROOT/name)!=pin:raise ValueError('Pinned source/model changed: '+name)
    save(output/'execution-start.json',{'plan_sha256':source['plan_sha256'],'source_sha256':source['video_sha256'],
                                      'script_sha256':file_sha(__file__),'scope':SCOPE})
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    encoder=load_sku_encoder(MODEL_PATHS['encoder'],'cuda')
    gallery,meta=SKUGallery.load(MODEL_PATHS['gallery'],encoder.encoder_id)
    post=load_postprocess_policy(MODEL_PATHS['postprocess'],file_sha(MODEL_PATHS['checkpoint']),
                                encoder.encoder_id,meta['sha256'],.2)
    calibration=CameraCalibration('rpc-photo-replay','v1',1797,1797,(0,0,1797,1797),
                                  (('target',tuple(plan['zone_pixel_xyxy'])),),source['video_sha256'])
    detector=CalibratedDetector(RFDETRDetector(MODEL_PATHS['checkpoint'],MODEL_PATHS['metadata'],.2,'cuda'),calibration)
    base=ImagePipeline(detector,encoder,gallery,meta['policy'],device='cuda',postprocess=post)
    pins={'checkpoint_sha256':file_sha(MODEL_PATHS['checkpoint']),'encoder_id':encoder.encoder_id,
          'gallery_sha256':meta['sha256'],'postprocess_sha256':file_sha(MODEL_PATHS['postprocess']),
          'detector_threshold':.2}
    # Explicit warmup removes cold model initialization from the paced worker.
    # This additional actual model call is reported separately, never scored as a frame.
    with Image.open(SOURCE) as handle:warmup=base.predict(handle.convert('RGB'))
    save(output/'warmup.json',warmup)
    summaries={}
    for name,case in plan['cases'].items():
        config={'scope':'research','store_id':'rpc-controlled-diagnostic','camera_id':calibration.camera_id,
                'planogram_version':name+'-v1','timeline_id':source['video_sha256'],
                'calibration_id':calibration.context_id,
                'catalog_binding':{'runtime_pins':pins,'namespace':'rpc','gallery_skus':gallery.classes,
                    'evidence':{'matching_dataset':'RPC','gallery_metadata_sha256':file_sha(MODEL_PATHS['gallery']/'gallery.json'),
                                'source_manifest_sha256':file_sha(MANIFEST),'scope':SCOPE}},
                'zones':[{'id':'target','kind':'MISC','ordered':False,
                          'bbox':list(calibration.normalized(plan['zone_pixel_xyxy'])),
                          'expected':case['expected'],'allowed':case['allowed']} ]}
        folder=output/name;save(folder/'config.json',config)
        segments=plan[name+'_visibility'];save(folder/'visibility.json',{'segments':segments,'provenance':plan['visibility_provenance']})
        session=DurableAuditSession(folder/'audit.sqlite',config,pins)
        try:
            pipeline=CalibratedPipeline(base,calibration,ZoneVisibility(calibration))
            summary=monitor_video(output/'source.mkv',folder/'worker',pipeline,realtime=True,
                max_seconds=case['max_seconds'],max_frames=96,roi=(0,0,1,1),
                visibility=VisibilityTimeline(segments,('target',)),max_result_age=plan['max_result_age_seconds'],
                audit_session=session,audit_runtime_pins=pins,zone_rois={'target':tuple(config['zones'][0]['bbox'])})
            events=session.pending_events();save(folder/'events.json',events)
            save(folder/'result.json',{'worker_summary':summary,'events':events,'runtime_model_pins':pins,'scope':SCOPE})
            summaries[name]={'model_calls':summary['counts'].get('model_calls',0),
                'decoded_frames':summary['counts']['decoded_frames'],'events':len(events),
                'open_kinds':sorted(e['kind'] for e in events if e['status']=='OPEN')}
            print(name,json.dumps(summaries[name]),flush=True)
        finally:session.close()
    save(output/'result.json',{'cases':summaries,'warmup_model_calls':1,
        'script_sha256':file_sha(__file__),'runtime':{'torch':torch.__version__,'rfdetr':importlib.metadata.version('rfdetr'),
            'gpu':torch.cuda.get_device_name(),'tf32':torch.backends.cuda.matmul.allow_tf32},
        'neural_predictions_injected':False,'physical_event_accuracy_measured':False,
        'operational_alerts':False,'scope':SCOPE})

def verify(output):
    """Read original pixels, stored hypotheses and SQLite; no GPU or model rerun."""
    import av
    from shelf_audit.domain import iou
    output=Path(output).resolve();plan=read(output/'plan.json');source=read(output/'source.json')
    assert file_sha(output/'plan.json')==source['plan_sha256']
    assert file_sha(output/'source.mkv')==source['video_sha256']
    for name,pin in plan['preparation_pins'].items():assert file_sha(ROOT/name)==pin,name
    decoded=0
    with av.open(str(output/'source.mkv')) as container:
        for i,frame in enumerate(container.decode(video=0)):
            assert abs(float(frame.pts*frame.time_base)-i/4)<1e-8
            assert hashlib.sha256(frame.to_image().convert('RGB').tobytes()).hexdigest()==plan['original_rgb_sha256']
            decoded+=1
    assert decoded==plan['frames']
    checks={};truth=plan['source_truth']
    for name,case in plan['cases'].items():
        folder=output/name;config=read(folder/'config.json');result=read(folder/'result.json')
        hypotheses=[json.loads(s) for s in (folder/'worker/hypotheses.jsonl').read_text().splitlines()]
        frames=[json.loads(s) for s in (folder/'worker/frames.jsonl').read_text().splitlines()]
        assert len(hypotheses)==result['worker_summary']['counts']['consumed_requests']
        assert len(frames)==result['worker_summary']['counts']['decoded_frames']
        for frame in frames:
            t=frame['timestamp']
            supplied=next((s.get('visible',s.get('zones',{}).get('target'))
                for s in plan[name+'_visibility'] if s['start']<=t<s['end']),None)
            assert frame['zones']['target']['visibility'] is supplied
            if supplied is not True:
                assert not frame['zones']['target']['audit_eligible_at_capture']
        events=[e for h in hypotheses if h['completion']['audit_result'] for e in h['completion']['audit_result']['events']]
        assert events==result['events']==read(folder/'events.json')
        assert sorted(e['kind'] for e in events if e['status']=='OPEN')==sorted(case['expected_open_kinds'])
        assert all(e['status']=='OPEN' and e['timestamp']>=6 and e['operational_alert'] is False for e in events)
        assert len({e['id'] for e in events})==len(events)
        target=tuple(config['zones'][0]['bbox']);audits=[];unknown_or_blocked=0;verified_target=0
        for h in hypotheses:
            assert h['model_ran'] and h['hypotheses'] is not None
            evidence=h['hypotheses']['zone_visibility']['zones']['target']
            t=h['completion']['timestamp']; supplied=next((s.get('visible',s.get('zones',{}).get('target'))
                        for s in plan[name+'_visibility'] if s['start']<=t<s['end']),None)
            assert evidence['supplied_visibility'] is supplied
            for p in h['hypotheses']['predictions']:
                b=p['bbox']
                if b[0]>=target[0] and b[1]>=target[1] and b[2]<=target[2] and b[3]<=target[3] and p['sku'] is not None:
                    pair=max(truth,key=lambda r:iou(b,r['bbox']))
                    assert iou(b,pair['bbox'])>=.5 and p['sku']==pair['sku']=='rpc:105'
                    verified_target+=1
            receipt=h['completion']['audit_result']
            if supplied is not True:
                unknown_or_blocked+=1;assert not h['completion']['audit_committed']
            if receipt:
                z=receipt['zones']['target'];assert z['status']=='audited'
                assert z['last_trusted_state']['known_counts'].get('rpc:105',0)==(1 if name=='low_facings' else 0)
                if name=='low_facings':assert z['last_trusted_state']['visible_facings']==1
                audits.append((t,z))
        assert verified_target>0 and len(audits)>=3
        if name=='low_facings':
            assert unknown_or_blocked>0
            resumed=[(t,z) for t,z in audits if t>=15]
            assert resumed and all(len(z['active_tasks'])==1 for t,z in resumed)
            assert sum(h['hypotheses']['zone_visibility']['zones']['target']['supplied_visibility'] is False for h in hypotheses)>0
            assert sum(h['hypotheses']['zone_visibility']['zones']['target']['supplied_visibility'] is None for h in hypotheses)>0
        with sqlite3.connect(folder/'audit.sqlite') as db:
            stored=[json.loads(p) for p, in db.execute('SELECT payload FROM audit_outbox ORDER BY rowid')]
            assert stored==[{k:v for k,v in e.items() if k!='id'} for e in events]
            state=json.loads(db.execute('SELECT payload FROM audit_states').fetchone()[0])
            assert len(state['zones']['target']['active'])==len(events)
            assert db.execute('SELECT COUNT(*) FROM audit_receipts').fetchone()[0]==len(audits)
        checks[name]={'audited_results':len(audits),'unsafe_results':unknown_or_blocked,
            'source_truth_matched_target_hypotheses':verified_target,'open_events':len(events),
            'first_open_source_seconds':min(e['timestamp'] for e in events),'physical_latency_measured':False,
            'blocked_capture_frames':sum(f['zones']['target']['visibility'] is False for f in frames),
            'unknown_capture_frames':sum(f['zones']['target']['visibility'] is None for f in frames)}
    report={'status':'PASS','unchanged_original_frames':decoded,'cases':checks,
            'physical_removal_or_restock_tested':False,'automatic_visibility_tested':False,
            'scope':SCOPE,'plan_sha256':file_sha(output/'plan.json'),
            'verifier':'Source-pixel, hypothesis, source-truth and SQLite accounting; same developer workflow, not external human adjudication.'}
    save(output/'verification.json',report);print(json.dumps(report,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','run','verify'));parser.add_argument('--output',required=True)
    args=parser.parse_args();globals()[args.stage](args.output)
