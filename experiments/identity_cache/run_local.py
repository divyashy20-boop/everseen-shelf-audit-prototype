"""Matched warm GPU work/timing and decision parity on a controlled static-photo sequence."""
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from PIL import Image
from shelf_audit.image_pipeline import ImagePipeline
from shelf_audit.identity_cache import TrackedImagePipeline
from shelf_audit.image_postprocess import load_postprocess_policy
from shelf_audit.sku_projection import load_sku_encoder
from shelf_audit.sku_retrieval import SKUGallery,file_sha
from shelf_audit.vision import RFDETRDetector
from shelf_audit.video_monitor import VideoCoordinator,VideoFrame


def main(output=Path('runs/identity-cache-controlled')):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    protocol_path=Path('experiments/identity_cache/protocol.json'); protocol=json.loads(protocol_path.read_text())
    if (output/'summary.json').exists(): raise ValueError('Preserve prior measured output; choose a fresh run directory')
    image=Image.open(protocol['source_image']).convert('RGB')
    checkpoint='runs/resolution-comparison/artifacts/detector_research.pth'
    encoder=load_sku_encoder('runs/sku-adaptation/artifacts/encoder','cuda')
    gallery,metadata=SKUGallery.load('runs/sku-adaptation/artifacts/gallery_open',encoder.encoder_id)
    profile='runs/image-postprocess/selection.json'
    policy=load_postprocess_policy(profile,file_sha(checkpoint),encoder.encoder_id,metadata['sha256'],.2)
    detector=RFDETRDetector(checkpoint,'runs/resolution-comparison/artifacts/checkpoint.json',.2,'cuda')
    pipeline=ImagePipeline(detector,encoder,gallery,metadata['policy'],device='cuda',postprocess=policy)
    pins={'checkpoint_sha256':file_sha(checkpoint),'encoder_id':encoder.encoder_id,'gallery_sha256':metadata['sha256'],
          'postprocess_sha256':file_sha(profile),'detector_threshold':.2}
    snapshot=output/'source_snapshot'; snapshot.mkdir(exist_ok=True)
    code_pins={}
    for name in ('identity_cache','image_pipeline','video_monitor','video_runner','scheduler','vision','sku_query','sku_encoder','sku_projection','sku_retrieval','image_postprocess'):
        path=Path('shelf_audit')/(name+'.py'); code_pins[name]=file_sha(path); (snapshot/path.name).write_bytes(path.read_bytes())
    (snapshot/'run_local.py').write_bytes(Path(__file__).read_bytes())
    for _ in range(protocol['warmups']): pipeline.predict(image)
    print('Warmup complete; running five alternating matched pairs.',flush=True)
    runs=[]
    for repetition in range(protocol['paired_repetitions']):
        for mode in (('baseline','cache') if repetition%2==0 else ('cache','baseline')):
            tracked=TrackedImagePipeline(pipeline,pins) if mode=='cache' else None
            coordinator=VideoCoordinator(); samples=[]
            for sequence in range(round(protocol['sequence_media_seconds']/protocol['frame_interval_seconds'])):
                t=sequence*protocol['frame_interval_seconds']
                frame=VideoFrame(sequence,t,time.monotonic(),image)
                row,request=coordinator.observe(frame,True)
                if request is None: continue
                result=tracked.predict_request(request) if tracked else pipeline.predict(image)
                callback=(lambda *args:tracked.commit_result(request,result)) if tracked else None
                completion=coordinator.complete(request,result['predictions'],on_valid_result=callback)
                if tracked and not completion['hypothesis_state_committed']: tracked.discard_result()
                samples.append({'sequence':sequence,'timestamp':t,'hypotheses':result,'completion':completion})
            runs.append({'repetition':repetition,'mode':mode,'samples':samples,'cache_statistics':dict(tracked.cache.counts) if tracked else None})
        print('Matched pair',repetition+1,'complete.',flush=True)
    errors=[]; drift=0.; bbox_drift=0.; strict_top5=True; compared=0
    for repetition in range(protocol['paired_repetitions']):
        pair={r['mode']:r for r in runs if r['repetition']==repetition}
        a,b=pair['baseline']['samples'],pair['cache']['samples']
        if [s['sequence'] for s in a]!=[s['sequence'] for s in b]: errors.append('schedule mismatch')
        for baseline,cached in zip(a,b):
            before,after=baseline['hypotheses']['predictions'],cached['hypotheses']['predictions']
            if len(before)!=len(after): errors.append('detection count mismatch')
            if not baseline['completion']['audit_eligible'] or not cached['completion']['audit_eligible']: errors.append('held controlled result')
            for x,y in zip(before,after):
                compared+=1
                if (x['sku'],x['reason'])!=(y['sku'],y['reason']): errors.append('identity/rejection mismatch')
                bbox_drift=max(bbox_drift,max(abs(i-j) for i,j in zip(x['bbox'],y['bbox'])))
                drift=max(drift,abs(x['similarity']-y['similarity']),abs(x['margin']-y['margin']))
                strict_top5 &= [c[0] for c in x['candidates']]==[c[0] for c in y['candidates']]
                if y.get('recognition_source')=='cache' and y['identity_verified_timestamp']>=cached['timestamp']: errors.append('cache verification provenance')
    if bbox_drift>protocol['bbox_absolute_tolerance']: errors.append('bbox tolerance exceeded')
    if drift>protocol['retrieval_score_absolute_tolerance']: errors.append('retrieval tolerance exceeded')
    measurements={}
    for mode in ('baseline','cache'):
        samples=[s for r in runs if r['mode']==mode for s in r['samples']]
        times=[s['hypotheses']['timing']['pipeline_ms'] for s in samples]
        measurements[mode]={'model_calls':len(samples),'encoder_views':sum(s['hypotheses']['timing']['encoder_view_count'] for s in samples),
                            'cache_hits':sum(s['hypotheses'].get('tracking',{}).get('cache_hits',0) for s in samples),
                            'median_pipeline_ms':float(np.median(times)),'p95_pipeline_ms':float(np.percentile(times,95)),
                            'median_total_pair_pipeline_ms':float(np.median([sum(s['hypotheses']['timing']['pipeline_ms'] for s in r['samples']) for r in runs if r['mode']==mode]))}
    if measurements['cache']['cache_hits']==0: errors.append('no observed cache reuse')
    if not strict_top5: errors.append('strict top-five ordering differs')
    if measurements['baseline']['model_calls']!=measurements['cache']['model_calls']: errors.append('unequal detector work')
    summary={'passed':not errors,'errors':errors,'protocol_sha256':file_sha(protocol_path),
             'source_image':protocol['source_image'],'source_image_sha256':file_sha(protocol['source_image']),
             'model_pins':pins,'source_code_sha256':code_pins,'measurements':measurements,
             'encoder_work_reduction':1-measurements['cache']['encoder_views']/measurements['baseline']['encoder_views'],
             'compared_product_decisions':compared,'max_bbox_drift':bbox_drift,'max_similarity_margin_drift':drift,
             'strict_top5_ordering':strict_top5,'operational_alerts':False,'scope':protocol['scope']}
    import torch,importlib.metadata
    summary['runtime']={'torch':torch.__version__,'rfdetr':importlib.metadata.version('rfdetr'),
                        'gpu':torch.cuda.get_device_name(),'matmul_precision':torch.get_float32_matmul_precision(),
                        'cuda_matmul_tf32':torch.backends.cuda.matmul.allow_tf32,'cudnn_tf32':torch.backends.cudnn.allow_tf32}
    (output/'trace.json').write_text(json.dumps(runs,indent=2),encoding='utf-8')
    summary['trace_sha256']=file_sha(output/'trace.json')
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))
    return not errors


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('runs/identity-cache-controlled'))
    args=parser.parse_args()
    raise SystemExit(0 if main(args.output) else 1)
