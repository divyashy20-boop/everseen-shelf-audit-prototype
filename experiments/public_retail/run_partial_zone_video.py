"""Actual recorded-file/thread/zone integration with explicitly controlled identities."""
import json
from pathlib import Path
from fractions import Fraction
import av
import numpy as np
from shelf_audit.audit_session import DurableAuditSession
from shelf_audit.camera_geometry import CameraCalibration
from shelf_audit.sku_retrieval import file_sha
from shelf_audit.video_runner import monitor_video, VisibilityTimeline
from shelf_audit.zone_visibility import CalibratedPipeline, ZoneVisibility


def run(output='runs/partial-zone-controlled-video'):
    root=Path(output)
    if root.exists():raise ValueError('Use fresh output')
    root.mkdir(parents=True)
    source=root/'controlled.mkv'
    with av.open(str(source),'w') as container:
        stream=container.add_stream('ffv1',rate=10)
        stream.width=320;stream.height=180;stream.pix_fmt='bgr0';stream.time_base=Fraction(1,10)
        grid=np.indices((180,320));pattern=(((grid[0]//4+grid[1]//4)%2)*80+80).astype('uint8')
        pixels=np.repeat(pattern[:,:,None],3,axis=2)
        for i in range(140):
            f=av.VideoFrame.from_ndarray(pixels,format='rgb24');f.pts=i;f.time_base=Fraction(1,10)
            for packet in stream.encode(f):container.mux(packet)
        for packet in stream.encode():container.mux(packet)
    calibration=CameraCalibration('controlled','v1',320,180,(0,0,320,180),
                                  (('left',(0,0,144,180)),('right',(176,0,320,180))),file_sha(source))
    pins={'models':'INJECTED-CONTROLLED-NO-NEURAL-INFERENCE'}
    config={'scope':'research','store_id':'controlled','camera_id':'controlled','planogram_version':'v1',
            'timeline_id':file_sha(source),'calibration_id':calibration.context_id,
            'catalog_binding':{'runtime_pins':pins,'namespace':'demo','gallery_skus':['demo:a','demo:b'],
                               'evidence':'Explicit controlled identities and clear/blocked intervals'},
            'zones':[{'id':n,'bbox':list(calibration.normalized(r)),'expected':{'demo:a' if n=='left' else 'demo:b':1}}
                     for n,r in calibration.zones]}
    class Injected:
        detector=type('Detector',(),{'context_id':calibration.context_id})()
        def synchronize(self):pass
        def predict_request(self,request):
            predictions=[] if request.frame.timestamp<9 else [
                {'bbox':[.65,.15,.75,.6],'confidence':.9,'sku':'demo:b'}]
            return {'predictions':predictions,'timing':{},'scope':'Injected identities; no neural model'}
        def commit_result(self,request,result):return True
        def discard_result(self):pass
    pipeline=CalibratedPipeline(Injected(),calibration,ZoneVisibility(calibration))
    segments=[{'start':0,'end':7,'visible':True},
              {'start':7,'end':14,'zones':{'left':False,'right':True}}]
    timeline=VisibilityTimeline(segments,('left','right'))
    (root/'config.json').write_text(json.dumps(config,indent=2))
    (root/'visibility.json').write_text(json.dumps({'source_video_sha256':file_sha(source),'segments':segments,
                                                  'scope':'CONTROLLED fixture annotations, not real-store labels'},indent=2))
    session=DurableAuditSession(root/'audit.sqlite',config,pins)
    try:
        summary=monitor_video(source,root/'run',pipeline,realtime=True,max_seconds=14.1,
                              visibility=timeline,audit_session=session,audit_runtime_pins=pins,
                              zone_rois={n:calibration.normalized(r) for n,r in calibration.zones})
        events=session.pending_events()
        assert [(e['status'],e['zone']) for e in events]==[('OPEN','left'),('OPEN','right'),('RESOLVED','right')],events
        rows=[json.loads(line) for line in (root/'run/hypotheses.jsonl').read_text().splitlines()]
        partial=[r for r in rows if r['completion']['partial_audit_committed']]
        assert partial and all(not r['completion']['hypothesis_state_committed'] for r in partial)
        last=partial[-1]['completion']['audit_result']
        assert len(last['zones']['left']['active_tasks'])==1
        assert last['zones']['left']['last_trusted_state']['observed_at']==6
        assert not last['zones']['right']['active_tasks']
        # Same decoded file, no explicit clear evidence: cannot audit despite empty person masks.
        unknown_session=DurableAuditSession(root/'unknown.sqlite',config,pins)
        try:
            unknown=monitor_video(source,root/'unknown-run',CalibratedPipeline(Injected(),calibration,ZoneVisibility(calibration)),
                                  max_seconds=1,audit_session=unknown_session,audit_runtime_pins=pins,
                                  zone_rois={n:calibration.normalized(r) for n,r in calibration.zones})
            assert unknown['counts']['research_audit_commits']==0 and not unknown_session.pending_events()
        finally:unknown_session.close()
        result={'status':'PASS','decoded_frames':summary['counts']['decoded_frames'],
                'partial_commits':len(partial),'events':events,'blocked_left_task_preserved':True,
                'right_resolved_while_left_blocked':True,'partial_cache_commits':0,
                'unknown_clear_audit_commits':unknown['counts']['research_audit_commits'],
                'source_code_sha256':file_sha(__file__),
                'runtime_pins':{n:file_sha(Path('shelf_audit')/n) for n in
                                ('video_monitor.py','video_runner.py','zone_visibility.py','audit_session.py','scheduler.py')},
                'scope':'Controlled FFV1 video, injected identities and annotations; validates integration, not real action/stockout accuracy'}
        (root/'verification.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result,indent=2))
    finally:session.close()


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',default='runs/partial-zone-controlled-video')
    run(parser.parse_args().output)
