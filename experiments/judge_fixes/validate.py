"""Fresh neural lighting replays, occupancy dropout tests and measured mask veto.

Twelve transformed replays reuse ONE physical recording. They are not twelve
independent removal/return recordings. The quiet replay repeats a still frame.
Original source labels and camera matrices are supplied engineering inputs.
"""
import copy
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
import av
import numpy as np
from PIL import Image, ImageEnhance, ImageDraw
from experiments.end_to_end.photo_video import ROOT, MODEL_PATHS, read, save, file_sha
from shelf_audit.audit_session import DurableAuditSession
from shelf_audit.camera_geometry import CameraCalibration
from shelf_audit.operations import rank_tasks

OUT=ROOT/'runs/judge-fixes-v4'
OLD=ROOT/'runs/physical-lifecycle-public-full-v6'
SOURCE=ROOT/'runs/physical-lifecycle-sources-v1/mart/original.mp4'
REG=ROOT/'runs/physical-lifecycle-inspection-multi-v5/registration.json'
LABEL=ROOT/'runs/physical-lifecycle-labels-v4/labels.json'

def write_html(rows,summary):
    import html
    def table(items,keys):
        return '<table><thead><tr>'+''.join('<th>'+html.escape(k.replace('_',' '))+'</th>' for k in keys)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(r.get(k,'')))+'</td>' for k in keys)+'</tr>' for r in items)+'</tbody></table>'
    content='''<!doctype html><meta charset="utf-8"><title>ShelfOps evidence and POS demo</title><style>body{font:17px Arial;max-width:1200px;margin:40px auto;background:#f6f8fb;color:#1f3864}table{border-collapse:collapse;background:white;width:100%;margin:20px 0}th,td{padding:12px;border:1px solid #c7d8ef;text-align:left}h1{color:#0b3d91}img{max-width:45%;margin:1%}strong{color:#cc4e00}</style><h1>ShelfOps: review fixes and working demo</h1>'''
    content+='<p><strong>Research evidence. No operational alerts. One physical source; twelve lighting replays, not twelve independent recordings.</strong></p><h2>Lighting stress table</h2>'
    content+=table(rows,['case','brightness','contrast','stockout_opened','recovery_closed','open_delay_seconds','close_delay_seconds','false_stockout_openings'])
    content+='<h2>Unknown packet safety</h2><p>'+html.escape(json.dumps(summary['occupancy_safety']))+'</p>'
    content+='<h2>Measured foreground blocking</h2><p>'+html.escape(json.dumps(summary['mask_measurement']))+'</p><p>No automatic clear classifier: mask absence leaves the zone unknown.</p>'
    content+='<h2>POS and stock demo (synthetic data)</h2><p>Score = units sold per hour × hours missing × rupees margin per unit. Revenue at risk is an estimate, not proven lost sales.</p>'
    content+=table(summary['pos_demo'],['zone','sku','empty_minutes','revenue_at_risk_rupees','urgency_score','data_status','cause_checks'])
    content+='<h2>Original evidence and mask overlay</h2><img src="source-first.png"><img src="mask-example.png"><h2>Limits</h2><p>'+html.escape(summary['scope'])+'</p>'
    (OUT/'review.html').write_text(content,encoding='utf-8')

def main():
    if OUT.exists():raise ValueError('Preserve existing run; use a new version')
    OUT.mkdir()
    frames=[json.loads(x) for x in (OLD/'worker/frames.jsonl').read_text().splitlines()]
    hypotheses=[json.loads(x) for x in (OLD/'worker/hypotheses.jsonl').read_text().splitlines()]
    scheduled={r['completion']['sequence']:r for r in hypotheses if r.get('model_ran')}
    cases=[{'case':f'lighting-{i+1:02d}','brightness':b,'contrast':c}
           for i,(b,c) in enumerate((b,c) for b in (.55,.7,.85,1.,1.15,1.3) for c in (.85,1.15))]
    source_pins={str(p.relative_to(ROOT)):file_sha(p) for p in (SOURCE,REG,LABEL,OLD/'config.json',
                  OLD/'postprocess.json',OLD/'gallery/gallery.npz',OLD/'worker/frames.jsonl',OLD/'worker/hypotheses.jsonl')}
    code_pins={str(p.relative_to(ROOT)):file_sha(p) for p in list((ROOT/'shelf_audit').glob('*.py'))+[Path(__file__)]}
    save(OUT/'protocol.json',{'cases':cases,'source_pins':source_pins,'code_pins':code_pins,
         'schedule':'Reuse pinned capture decisions; fresh neural inference per scheduled source frame and lighting case; no real-time scheduler performance claim',
         'quiet_seconds':600,'quiet_step_seconds':3,
         'unknown_safety':'Withhold names from actual detector boxes at the original occupied first frame, then replay at 0/3/6/9 seconds; explicit recognition-dropout fault injection, not new unknown-SKU field footage',
         'mask':'Fresh model-only evaluation every 0.5 seconds; compare against prior supplied developer labels; no new independent human labels',
         'scope':__doc__})
    wanted=set(scheduled)|{0}
    originals={}; mask_frames=[]; next_mask=0
    with av.open(str(SOURCE)) as container:
        for seq,frame in enumerate(container.decode(video=0)):
            t=float(frame.pts*frame.time_base)
            if seq in wanted:originals[seq]=frame.to_image().convert('RGB')
            if t >= next_mask:
                mask_frames.append((seq,t,frame.to_image().convert('RGB'))); next_mask+=.5
    originals[0].save(OUT/'source-first.png')
    import torch
    from shelf_audit.sku_encoder import DINOEncoder
    from shelf_audit.sku_retrieval import SKUGallery
    from shelf_audit.image_pipeline import ImagePipeline
    from shelf_audit.vision import RFDETRDetector
    from experiments.physical_lifecycle.registered import RegistrationIndex
    from experiments.physical_lifecycle.count_scope import SKUScopedRegisteredPipeline
    torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    encoder=DINOEncoder(MODEL_PATHS['encoder']/'base','cuda')
    gallery,meta=SKUGallery.load(OLD/'gallery',encoder.encoder_id)
    detector=RFDETRDetector(MODEL_PATHS['checkpoint'],MODEL_PATHS['metadata'],.2,'cuda')
    base=ImagePipeline(detector,encoder,gallery,meta['policy'],postprocess=read(OLD/'postprocess.json'))
    config=read(OLD/'config.json');pins=config['catalog_binding']['runtime_pins']
    labels=read(LABEL)
    calibration=CameraCalibration('public-mart-physical','registered-left-slot-v1',478,850,(0,0,478,850),
                  (('left_slot',tuple(labels['zone_reference_xyxy'])),),file_sha(SOURCE))
    sys.path.insert(0,str(ROOT/'tools/registration-runtime'))
    registry=RegistrationIndex(REG,calibration)
    results=[]; unknown_false=0; unknown_trials=0; quiet_events=[]; latencies=[]
    for case in cases:
        folder=OUT/case['case'];folder.mkdir()
        class LitPipeline:
            def predict(self,image):
                lit=ImageEnhance.Contrast(ImageEnhance.Brightness(image).enhance(case['brightness'])).enhance(case['contrast'])
                return base.predict(lit,expected_skus=labels['expected'])
        pipeline=SKUScopedRegisteredPipeline(LitPipeline(),registry,labels['expected'],gallery.classes)
        session_config=copy.deepcopy(config);session_config['timeline_id']=config['timeline_id']+':'+case['case']
        session=DurableAuditSession(folder/'audit.sqlite',session_config,pins)
        trace=[]; epoch=None; first_predictions=None
        try:
            for capture in frames:
                seq,t=capture['sequence'],capture['timestamp']
                if epoch is not None and capture['epoch']!=epoch:session.invalidate(t)
                epoch=capture['epoch']
                if seq not in scheduled:continue
                old=scheduled[seq]
                request=SimpleNamespace(frame=SimpleNamespace(sequence=seq,timestamp=t,image=originals[seq]),visibility=capture['visibility'])
                prediction=pipeline.predict_request(request)
                latencies.append(prediction['timing']['pipeline_ms'])
                if seq==0:first_predictions=copy.deepcopy(prediction['predictions'])
                decision=None
                if old['completion'].get('audit_eligible'):
                    visibility={'left_slot':prediction['zone_visibility']['zones']['left_slot']['visible']}
                    decision=session.process(str(seq),t,prediction['predictions'],visibility,pins)
                else:
                    session.invalidate(t)
                trace.append({'sequence':seq,'timestamp':t,'fresh_predictions':prediction['predictions'],
                              'excluded':prediction['known_nonexpected_boundary_exclusions'],'audit_result':decision,
                              'source_rgb_sha256':registry.lookup(originals[seq])['rgb_sha256']})
            events=session.pending_events()
            opens=[e for e in events if e['kind']=='SHELF_STOCKOUT' and e['status']=='OPEN']
            closes=[e for e in events if e['kind']=='SHELF_STOCKOUT' and e['status']=='RESOLVED']
            false=sum(not (5.5 <= e['timestamp'] < 23) for e in opens)
            result=dict(case,stockout_opened=bool(opens),recovery_closed=bool(closes),
                open_delay_seconds=round(opens[0]['timestamp']-5.5,6) if opens else None,
                close_delay_seconds=round(closes[-1]['timestamp']-57.8,6) if closes else None,
                false_stockout_openings=false,events=events)
            save(folder/'trace.json',trace);save(folder/'result.json',result);results.append(result)
            print(json.dumps({k:v for k,v in result.items() if k!='events'}),flush=True)
        finally:session.close()
        # Unknown identity safety retains all actual product geometry, including
        # boundary records previously excluded as named non-target products.
        unknown_preds=[dict(p,sku=None,reason='controlled_identity_dropout') for p in first_predictions]
        fault_config=copy.deepcopy(session_config);fault_config['timeline_id']+=':identity-dropout'
        fault=DurableAuditSession(folder/'dropout.sqlite',fault_config,pins)
        fault_receipts=[]
        try:
            for t in (0,3,6,9):fault_receipts.append(fault.process(str(t),t,unknown_preds,{'left_slot':True},pins))
            unknown_trials+=1
            unknown_false+=sum(e['kind']=='SHELF_STOCKOUT' and e['status']=='OPEN' for e in fault.pending_events())
            save(folder/'unknown-receipts.json',fault_receipts)
        finally:fault.close()
        if case['brightness']==1. and case['contrast']==.85:
            quiet_config=copy.deepcopy(session_config);quiet_config['timeline_id']+=':quiet-still'
            quiet=DurableAuditSession(folder/'quiet.sqlite',quiet_config,pins)
            try:
                for t in range(0,601,3):quiet.process(str(t),t,first_predictions,{'left_slot':True},pins)
                quiet_events=quiet.pending_events();save(folder/'quiet-events.json',quiet_events)
            finally:quiet.close()
    # Release product model memory before Mask R-CNN.
    del detector,base,pipeline,encoder;torch.cuda.empty_cache()
    from shelf_audit.person_masks import PersonMaskModel
    from shelf_audit.zone_visibility import ZoneVisibility
    mask=PersonMaskModel(ROOT/'runs/person-mask-model/weights.pth',ROOT/'runs/person-mask-model/model.json')
    visibility=ZoneVisibility(calibration,mask,.02)
    measured=[];tp=fn=fp=clear_truth=unknown_clear=0;sample_overlay=None
    for seq,t,image in mask_frames:
        row=registry.data['frames'][seq]
        truth=next(s['visible'] for s in labels['visibility_segments'] if s['start']<=t<s['end'])
        if not row['geometry']['valid']:
            predicted=None;evidence={'reason':'registration_invalid'}
        else:
            aligned=registry.aligned(image,row)
            evidence=visibility.evaluate(aligned,None)
            predicted=evidence['zones']['left_slot']['visible']
            if truth is False and predicted is False and sample_overlay is None:
                # Overlay is actual mask model output and original aligned pixels.
                measured_mask=mask.predict(aligned)['person_mask']
                pixels=np.asarray(aligned).copy();pixels[measured_mask]=(pixels[measured_mask]*.4+np.array([255,100,0])*.6).astype(np.uint8)
                sample_overlay=Image.fromarray(pixels)
        if truth is False:tp+=predicted is False;fn+=predicted is not False
        elif truth is True:clear_truth+=1;fp+=predicted is False;unknown_clear+=predicted is None
        measured.append({'sequence':seq,'timestamp':t,'supplied_truth':truth,'model_only_visible':predicted,'evidence':evidence})
    if sample_overlay is None:sample_overlay=originals[mask_frames[0][0]]
    sample_overlay.save(OUT/'mask-example.png')
    save(OUT/'mask-trace.json',measured)
    now=7200
    tasks=[{'zone':z,'sku':s,'kind':'SHELF_STOCKOUT','priority':30,'absence_since_utc':now-minutes*60}
           for z,s,minutes in [('A2','demo:cola',30),('B4','demo:tea',60),('C1','demo:milk',20),('D3','demo:biscuits',15),('E1','demo:stale',50)]]
    records={'demo:cola':{'observed_at':now,'units_per_hour':20,'unit_price_rupees':100,'unit_margin_rupees':20,'on_hand':10,'backroom_units':10},
             'demo:tea':{'observed_at':now,'units_per_hour':2,'unit_price_rupees':200,'unit_margin_rupees':40,'on_hand':5,'visible_elsewhere':3},
             'demo:milk':{'observed_at':now,'units_per_hour':30,'unit_price_rupees':60,'unit_margin_rupees':6,'on_hand':10,'opening_units':25,'received_units':5,'sold_units':20},
             'demo:biscuits':{'observed_at':now,'units_per_hour':4,'unit_price_rupees':50,'unit_margin_rupees':10,'on_hand':0},
             'demo:stale':{'observed_at':0}}
    pos=rank_tasks(tasks,records,now,synthetic=True)
    save(OUT/'pos-inputs.json',{'tasks':tasks,'records':records,'now':now,'synthetic':True});save(OUT/'pos-ranked.json',pos)
    summary={'physical_recordings':1,'controlled_lighting_replays':len(results),
        'stockout_opened_cases':sum(r['stockout_opened'] for r in results),
        'recovery_closed_cases':sum(r['recovery_closed'] for r in results),
        'false_stockout_openings':sum(r['false_stockout_openings'] for r in results),
        'occupancy_safety':{'recognition_dropout_trials':unknown_trials,'false_stockout_openings':unknown_false,
              'false_stockout_trial_rate':unknown_false/unknown_trials,
              'scope':'Actual boxes, withheld identities. Does not measure undetected-product risk.'},
        'quiet_replay':{'seconds':600,'false_openings':sum(e['status']=='OPEN' for e in quiet_events),
            'observed_false_alerts_per_hour':sum(e['status']=='OPEN' for e in quiet_events)*6,
            'zero_event_poisson_95_upper_per_hour':-math.log(.05)*6,
            'scope':'Ten-minute repeated still-view/cached-neural task replay; not independent continuous footage or field rate.'},
        'mask_measurement':{'samples':len(measured),'developer_labeled_blocked':int(tp+fn),'blocked_detected':int(tp),
            'blocked_recall':tp/(tp+fn) if tp+fn else None,'clear_truth':clear_truth,'false_blocked':int(fp),
            'clear_left_unknown':int(unknown_clear),'automatic_clear_predictions':0,
            'scope':'Model-only mask veto on same consumed public source with prior developer labels and supplied source registration; no automatic clear accuracy claim.'},
        'pos_demo':pos,'fresh_product_model_calls':len(scheduled)*len(cases),
        'gpu':torch.cuda.get_device_name(),'neural_ms':{'median':float(np.median(latencies)),'p95':float(np.percentile(latencies,95))},
        'scope':'N=1 physical recording. Twelve brightness/contrast neural replays, supplied visibility/registration and pinned prior capture schedule. Not independent lighting recordings, automated end-to-end visibility, live timing or retail field accuracy. POS/stock data are synthetic. Ten independent physical cycles and long real quiet footage remain unvalidated.'}
    save(OUT/'summary.json',summary);write_html(results,summary)
    print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
