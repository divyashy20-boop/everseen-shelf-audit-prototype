"""Recorded-video monitoring: every-frame cheap checks, optional frozen models, no alerts."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import threading
import time
from .video_monitor import BasicFrameGate,LatestSlot,VideoCoordinator,read_video
from .sku_retrieval import file_sha


class VisibilityTimeline:
    def __init__(self,segments=(),zone_names=()):
        self.zone_names=tuple(zone_names)
        if len(set(self.zone_names))!=len(self.zone_names) or any(not isinstance(n,str) or not n for n in self.zone_names):
            raise ValueError('Unique visibility zone names required')
        self.segments=sorted(json.loads(json.dumps(list(segments),allow_nan=False)),key=lambda s:s['start']); previous=-1.
        for segment in self.segments:
            start,end=segment['start'],segment['end']
            if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in (start,end)) or not 0<=start<end or start<previous:
                raise ValueError('Visibility intervals must be finite, nonoverlapping and ordered')
            if ('visible' in segment)==('zones' in segment):
                raise ValueError('Choose explicit visibility boolean or per-zone map')
            if 'visible' in segment and type(segment['visible']) is not bool:
                raise ValueError('Explicit visibility boolean required')
            if 'zones' in segment:
                zones=segment['zones']
                if (not isinstance(zones,dict) or not self.zone_names or set(zones)-set(self.zone_names)
                        or any(v is not None and type(v) is not bool for v in zones.values())):
                    raise ValueError('Invalid per-zone visibility interval')
            previous=end

    def at(self,timestamp):
        for segment in self.segments:
            if segment['start']<=timestamp<segment['end']:
                if 'visible' in segment: return segment['visible']
                values=[segment['zones'].get(name) for name in self.zone_names]
                return False if False in values else True if all(v is True for v in values) else None
        return None  # Absence of an annotation never means shelf visible.

    def zones_at(self,timestamp,names):
        if self.zone_names and set(names)!=set(self.zone_names): raise ValueError('Visibility/calibration zone mismatch')
        for segment in self.segments:
            if segment['start']<=timestamp<segment['end']:
                return {n:segment['zones'].get(n) for n in names} if 'zones' in segment else {n:segment['visible'] for n in names}
        return {n:None for n in names}


def monitor_video(video,output,pipeline=None,realtime=False,max_seconds=40.,max_frames=10000,
                  roi=(0,0,1,1),visibility=None,max_result_age=1.,audit_session=None,audit_runtime_pins=None,zone_rois=None,
                  frame_gate=None,review_session=None):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    if any((output/name).exists() for name in ('frames.jsonl','hypotheses.jsonl','summary.json')):
        raise ValueError('Use a fresh video output; preserve prior evidence')
    if audit_session is not None and (pipeline is None or audit_runtime_pins!=audit_session.runtime_pins):
        raise ValueError('Audit session requires matching model pipeline pins')
    if review_session is not None:
        if frame_gate is None or not hasattr(frame_gate,'guard'):
            raise ValueError('Camera review requires an explicit pinned pose guard')
        review_session.validate_binding(file_sha(video),frame_gate.guard.manifest())
    timeline=visibility or VisibilityTimeline(); slot=LatestSlot(); stop=threading.Event()
    zone_gates={name:BasicFrameGate(rect) for name,rect in (zone_rois or {}).items()}
    if audit_session is not None and zone_gates and set(zone_gates)!={z.id for z in audit_session.zones}:
        raise ValueError('Capture/audit zones must match')
    if audit_session is not None and zone_gates and {n:g.roi for n,g in zone_gates.items()}!={z.id:z.bbox for z in audit_session.zones}:
        raise ValueError('Capture/audit geometry must match')
    coordinator=VideoCoordinator(gate=frame_gate if frame_gate is not None else BasicFrameGate(roi),max_result_age=max_result_age,
                                 on_invalidate=audit_session.invalidate if audit_session else None,
                                 zone_gates=zone_gates,
                                 on_zone_invalidate=audit_session.invalidate if audit_session else None)
    counters=Counter(); held=Counter(); modes=Counter(); latency=[]; errors=[]
    started=time.monotonic()
    def produce():
        try:
            with (output/'frames.jsonl').open('w',encoding='utf-8') as trace:
                for frame in read_video(video,max_seconds,max_frames,realtime=realtime,stop=stop):
                    supplied=timeline.zones_at(frame.timestamp,zone_gates) if zone_gates else None
                    row,request=coordinator.observe(frame,timeline.at(frame.timestamp),supplied)
                    if review_session is not None:
                        review=review_session.observe(row)
                        counters['camera_review_events']+=len(review['events'])
                    counters['decoded_frames']+=1; modes[row['mode']]+=1
                    counters['scheduled_inference']+=int(row['infer'])
                    counters['basic_invalid_frames']+=int(not row['quality']['basic_valid'])
                    counters['visibility_unknown_frames']+=int(row['visibility'] is None)
                    counters['visibility_blocked_frames']+=int(row['visibility'] is False)
                    counters['capture_audit_eligible_frames']+=int(row['audit_eligible_at_capture'])
                    trace.write(json.dumps(row,allow_nan=False)+'\n')
                    if request is not None: slot.publish(request)
        except Exception as error:
            errors.append({'type':type(error).__name__,'message':str(error),'where':'producer'})
            coordinator.fail((coordinator.last_timestamp or 0)+1e-6); slot.close(error)
        finally: slot.close(slot.error)
    worker=threading.Thread(target=produce,name='ps1-video-decode',daemon=True); worker.start()
    try:
        with (output/'hypotheses.jsonl').open('w',encoding='utf-8') as log:
            while True:
                request=slot.take(timeout=1.)
                if request is None:
                    if slot.closed: break
                    continue
                counters['consumed_requests']+=1; result=None
                skipped_stale=time.monotonic()-request.frame.captured_at>max_result_age
                if pipeline is not None and not skipped_stale:
                    result=(pipeline.predict_request(request) if hasattr(pipeline,'predict_request') else pipeline.predict(request.frame.image)); counters['model_calls']+=1
                    counters['product_boxes']+=len(result['predictions'])
                    counters['sku_model_accepts_unvalidated']+=sum(p.get('sku') is not None for p in result['predictions'])
                    counters['encoded_crop_views']+=result.get('timing',{}).get('encoder_view_count',len(result['predictions']))
                    counters['identity_cache_hits']+=result.get('tracking',{}).get('cache_hits',0)
                    if 'zone_visibility' in result:
                        evidence=result['zone_visibility']; zones=evidence['zones']
                        counters['person_mask_calls']+=int(evidence['provider']['status']=='evaluated')
                        counters['person_mask_failures']+=int(evidence['provider']['status']=='failed')
                        counters['zone_blocked_hypotheses']+=sum(z['visible'] is False for z in zones.values())
                        counters['zone_unknown_hypotheses']+=sum(z['visible'] is None for z in zones.values())
                commit=(lambda frame,predictions:pipeline.commit_result(request,result)) if result is not None and hasattr(pipeline,'commit_result') else None
                audit_callback=None; zone_callback=None
                if result is not None and audit_session is not None:
                    if zone_gates:
                        def zone_callback(frame,predictions,visible):
                            return audit_session.process(str(frame.sequence),frame.timestamp,predictions,visible,audit_runtime_pins)
                    else:
                        def audit_callback(frame,predictions):
                            evidence=result.get('zone_visibility',{}).get('zones')
                            visible=({z:info['visible'] for z,info in evidence.items()} if evidence is not None
                                     else {z.id:request.visibility for z in audit_session.zones})
                            return audit_session.process(str(frame.sequence),frame.timestamp,predictions,visible,audit_runtime_pins)
                extra={'result_visibility':result['zone_visibility']['global_visibility']} if result is not None and 'zone_visibility' in result else {}
                if zone_gates and result is not None and 'zone_visibility' in result:
                    extra['result_zone_visibility']={n:v['visible'] for n,v in result['zone_visibility']['zones'].items()}
                completion=coordinator.complete(request,None if result is None else result['predictions'],on_valid_result=commit,
                                                on_audit=audit_callback,on_zone_audit=zone_callback,**extra)
                if audit_session is not None and not zone_gates and not completion['audit_eligible']:
                    audit_session.invalidate(request.frame.timestamp)
                if hasattr(pipeline,'discard_result') and not completion['hypothesis_state_committed']: pipeline.discard_result()
                counters['stale_before_model']+=int(skipped_stale)
                counters['result_audit_eligible']+=int(completion['audit_eligible'])
                counters['research_audit_commits']+=int(completion['audit_committed'])
                counters['partial_research_audit_commits']+=int(completion['partial_audit_committed'])
                counters['zone_audit_eligible_results']+=sum(completion['zone_audit_eligible'].values())
                if completion['audit_result']:
                    counters['research_task_events']+=len(completion['audit_result']['events'])
                    statuses=[z['status'] for z in completion['audit_result']['zones'].values()]
                    counters['trusted_zone_audits']+=statuses.count('audited')
                    counters['held_zone_receipts']+=statuses.count('held')
                counters['result_held']+=int(not completion['audit_eligible']); held.update(completion['held_reasons'])
                latency.append(completion['age_seconds'])
                value={'model_ran':result is not None,'completion':completion,'hypotheses':result,
                       'scope':'Snapshot hypotheses only; external product identities unvalidated; no operational alerts.'}
                log.write(json.dumps(value,allow_nan=False)+'\n'); log.flush()
    except Exception as error:
        if hasattr(pipeline,'discard_result'): pipeline.discard_result()
        errors.append({'type':type(error).__name__,'message':str(error),'where':'consumer'})
        coordinator.fail((coordinator.last_timestamp or 0)+1e-6)
        slot.close(error)
    finally:
        stop.set(); worker.join(timeout=5.)
        if worker.is_alive(): errors.append({'type':'ShutdownTimeout','message':'Decoder worker did not stop within5 seconds','where':'shutdown'})
    import numpy as np
    summary={'status':'failed' if errors else 'completed','source_video':str(Path(video).resolve()),
             'source_video_sha256':file_sha(video),'mode':'wall-clock-paced replay' if realtime else 'fast latest-slot stress replay',
             'max_seconds':max_seconds,'max_frames':max_frames,'roi':list(roi),'max_result_age_seconds':max_result_age,
             'counts':dict(counters),'buffer':slot.stats(),'mode_frame_counts':dict(modes),'held_reasons':dict(held),
             'capture_to_result_ms':{'median':float(np.median(latency)*1000) if latency else None,
                                     'p95':float(np.percentile(latency,95)*1000) if latency else None},
             'wall_seconds':time.monotonic()-started,'errors':errors,'operational_alerts':False,
             'scope':'Recorded file, no live camera/RTSP/reconnection. Fast mode stresses replacement, not real-time throughput. Visibility evidence must be supplied; exposure/focus are provisional heuristics. No action/SKU/stockout accuracy claim.'}
    if frame_gate is not None and hasattr(frame_gate,'guard'):
        summary['camera_pose_guard']=frame_gate.guard.manifest()
    if review_session is not None:
        summary['camera_review']=review_session.snapshot()
    (output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    if errors: raise RuntimeError('Video monitoring failed; diagnostics saved in summary.json')
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video',required=True); parser.add_argument('--output',default='runs/video-monitor')
    parser.add_argument('--realtime',action='store_true',help='Pace original PTS against monotonic wall clock')
    parser.add_argument('--max-seconds',type=float,default=40.); parser.add_argument('--max-frames',type=int,default=10000)
    parser.add_argument('--roi',default=None); parser.add_argument('--max-result-age',type=float,default=1.)
    parser.add_argument('--camera-calibration',help='Versioned original-camera pixel rectangles and frame dimensions')
    parser.add_argument('--person-mask-weights'); parser.add_argument('--person-mask-metadata')
    parser.add_argument('--visibility-json',help='Intervals {start,end,visible} or {start,end,zones}; unspecified frames/zones remain unknown')
    parser.add_argument('--models',action='store_true',help='Run pinned research models; optional explicit research audit binding')
    parser.add_argument('--identity-cache',action='store_true',help='Optional conservative tight-query tracking; requires explicit clear stable views')
    parser.add_argument('--audit-config',help='Explicit research planogram and matching catalogue/model binding')
    parser.add_argument('--audit-db',help='Durable research state/outbox SQLite file; requires audit config')
    for key in ('checkpoint','metadata','bundle','gallery','postprocess'): parser.add_argument('--'+key)
    parser.add_argument('--threshold',type=float,default=.2); parser.add_argument('--device',default='cuda')
    args=parser.parse_args(); timeline=VisibilityTimeline()
    if bool(args.audit_config)!=bool(args.audit_db): parser.error('Audit config and database are required together')
    if args.audit_config and (not args.models or not args.camera_calibration):
        parser.error('Audit integration requires calibrated models')
    if args.identity_cache and not args.models: parser.error('Identity cache requires --models')
    if bool(args.person_mask_weights)!=bool(args.person_mask_metadata): parser.error('Person masks require both weights and metadata')
    if args.person_mask_weights and not args.camera_calibration: parser.error('Person masks require camera calibration')
    calibration=None
    if args.camera_calibration:
        if not args.models: parser.error('Camera calibration requires --models')
        from .camera_geometry import CameraCalibration
        calibration=CameraCalibration.load(args.camera_calibration)
        if calibration.source_video_sha256 is not None and calibration.source_video_sha256!=file_sha(args.video):
            parser.error('Calibration source video does not match')
    roi=tuple(float(v) for v in args.roi.split(',')) if args.roi else calibration.normalized(calibration.inference_pixel_xyxy) if calibration else (0,0,1,1)
    if args.visibility_json:
        value=json.loads(Path(args.visibility_json).read_text(encoding='utf-8-sig'))
        if 'source_video_sha256' in value and value['source_video_sha256']!=file_sha(args.video):
            parser.error('Visibility annotation video hash does not match source')
        timeline=VisibilityTimeline(value['segments'],tuple(name for name,_ in calibration.zones) if calibration else ())
    pipeline=None; pins=None
    if args.models:
        if any(getattr(args,k) is None for k in ('checkpoint','metadata','bundle','gallery','postprocess')):
            parser.error('Models require checkpoint,metadata,bundle,gallery and pinned postprocess')
        from .sku_projection import load_sku_encoder
        from .sku_retrieval import SKUGallery
        from .image_postprocess import load_postprocess_policy
        from .vision import RFDETRDetector
        from .image_pipeline import ImagePipeline
        encoder=load_sku_encoder(args.bundle,args.device); gallery,meta=SKUGallery.load(args.gallery,encoder.encoder_id)
        policy=load_postprocess_policy(args.postprocess,file_sha(args.checkpoint),encoder.encoder_id,meta['sha256'],args.threshold)
        detector=RFDETRDetector(args.checkpoint,args.metadata,args.threshold,args.device)
        if calibration:
            from .camera_geometry import CalibratedDetector
            detector=CalibratedDetector(detector,calibration)
        pipeline=ImagePipeline(detector,encoder,gallery,meta['policy'],device=args.device,postprocess=policy)
        pins={'checkpoint_sha256':file_sha(args.checkpoint),'encoder_id':encoder.encoder_id,
              'gallery_sha256':meta['sha256'],'postprocess_sha256':file_sha(args.postprocess),'detector_threshold':args.threshold}
        if args.identity_cache:
            from .identity_cache import TrackedImagePipeline
            pipeline=TrackedImagePipeline(pipeline,pins)
        if calibration:
            from .zone_visibility import ZoneVisibility,CalibratedPipeline
            provider=None
            if args.person_mask_weights:
                from .person_masks import PersonMaskModel
                provider=PersonMaskModel(args.person_mask_weights,args.person_mask_metadata,args.device)
            pipeline=CalibratedPipeline(pipeline,calibration,ZoneVisibility(calibration,provider))
    code_pins={name:file_sha(Path(__file__).with_name(name+'.py'))
               for name in ('video_runner','video_monitor','scheduler','image_pipeline','vision','sku_query','sku_encoder','sku_projection','sku_retrieval','image_postprocess','identity_cache','camera_geometry','zone_visibility','person_masks','audit_session','engine','domain','planogram')}
    session=None
    if args.audit_config:
        from .audit_session import DurableAuditSession
        config=json.loads(Path(args.audit_config).read_text(encoding='utf-8-sig'))
        if config.get('timeline_id')!=file_sha(args.video) or config.get('camera_id')!=calibration.camera_id:
            parser.error('Audit timeline/camera mismatch')
        if config.get('calibration_id')!=calibration.context_id:
            parser.error('Audit geometry binding mismatch')
        configured={z['id']:tuple(z['bbox']) for z in config['zones']}
        if configured!={name:calibration.normalized(r) for name,r in calibration.zones}:
            parser.error('Audit zones differ from calibrated zones')
        if set(config['catalog_binding']['gallery_skus'])!=set(gallery.skus):
            parser.error('Audit catalogue membership differs from loaded gallery')
        session=DurableAuditSession(args.audit_db,config,pins)
    try:
        summary=monitor_video(args.video,args.output,pipeline,args.realtime,args.max_seconds,args.max_frames,
                              roi,timeline,args.max_result_age,session,pins,
                              {name:calibration.normalized(r) for name,r in calibration.zones} if calibration else None)
        if session is not None:
            summary['research_audit']={'context_id':session.context_id,'config_sha256':file_sha(args.audit_config),
                                       'database':str(Path(args.audit_db).resolve()),'pending_events':len(session.pending_events()),
                                       'scope':'Research tasks only; visibility evidence/catalogue correspondence still require validation'}
    finally:
        if session is not None: session.close()
    if pins: summary['model_pins']=pins
    summary['identity_cache_enabled']=args.identity_cache
    if calibration: summary.update(camera_calibration=calibration.manifest(),camera_calibration_sha256=file_sha(args.camera_calibration))
    if args.person_mask_weights: summary['person_mask_sha256']=file_sha(args.person_mask_weights)
    if args.identity_cache: summary['identity_cache_statistics']=dict(pipeline.cache.counts)
    summary['source_code_sha256']=code_pins
    if args.models:
        import torch,importlib.metadata
        summary['runtime']={'torch':torch.__version__,'rfdetr':importlib.metadata.version('rfdetr'),
                            'device':args.device,'gpu':torch.cuda.get_device_name() if args.device.startswith('cuda') else None,
                            'matmul_precision':torch.get_float32_matmul_precision(),
                            'cuda_matmul_tf32':torch.backends.cuda.matmul.allow_tf32,'cudnn_tf32':torch.backends.cudnn.allow_tf32}
    if args.visibility_json: summary['visibility_sha256']=file_sha(args.visibility_json)
    import av
    summary['pyav']=av.__version__
    (Path(args.output)/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__': main()
