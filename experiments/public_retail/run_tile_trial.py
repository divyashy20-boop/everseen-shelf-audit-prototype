"""Fixed full-versus-five-call tiled comparison; calibration decision before holdout."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import statistics
import time
from shelf_audit.sku_retrieval import file_sha
from .fetch_gp180 import save

RUN=Path('runs/tile-trial-v1');DATA=Path('runs/tile-holdout-v1')
HITL=Path('runs/hitl-shelves-prepared-v2')
BASE=Path('runs/resolution-comparison/artifacts/detector_research.pth')
META=Path('runs/resolution-comparison/artifacts/checkpoint.json')
GEOMETRY={'method':'hard','iou_threshold':.4,'score_floor':.2}


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def aggregate(records,split):
    truth=sum(len(r['truth']) for r in records);matched=sum(r['matched'] for r in records)
    count=sum(len(r['predictions']) for r in records);tall=sum(r['tall_truth'] for r in records)
    result=dict(split=split,scenes=len(records),truth=truth,matched=matched,predictions=count,
        recall=matched/truth,annotation_precision=matched/count if count else 0.,
        mean_scene_recall=statistics.mean(r['matched']/len(r['truth']) for r in records),
        tall_truth=tall,tall_matched=sum(r['tall_matched'] for r in records),
        tall_recall=sum(r['tall_matched'] for r in records)/tall if tall else None,
        median_ms=statistics.median(r['inference_ms'] for r in records),
        model_calls=sum(r['model_calls'] for r in records))
    if split=='evaluation':
        result['strata']={s:aggregate([r for r in records if r['stratum']==s],s) for s in ('sparse','dense')}
    return result


def gate(b,c):
    if b['split']!=c['split'] or b['truth']!=c['truth']:raise ValueError('Comparable cohorts required')
    gain=c['recall']-b['recall'];loss=b['annotation_precision']-c['annotation_precision']
    ratio=c['median_ms']/b['median_ms'];mean=c['mean_scene_recall']-b['mean_scene_recall']
    checks=dict(recall_gain=gain>=.05,precision_loss=loss<=.05,runtime=ratio<=6.,mean_scene_recall=mean>=0.)
    strata={}
    if b['split']=='evaluation':
        for s in ('sparse','dense'):
            rb,rc=b['strata'][s],c['strata'][s]
            strata[s]=dict(recall_gain=rc['recall']-rb['recall'],precision_loss=rb['annotation_precision']-rc['annotation_precision'])
            checks[s+'_recall']=strata[s]['recall_gain']>=(.05 if s=='dense' else -.02)
            checks[s+'_precision']=strata[s]['precision_loss']<=.05
    return dict(passed=all(checks.values()),checks=checks,recall_gain=gain,precision_loss=loss,
                median_time_ratio=ratio,mean_scene_recall_gain=mean,strata=strata)


def plan():
    if RUN.exists():raise ValueError('Preserve previous tile trial')
    m=read(DATA/'manifest.json');hitl=read(HITL/'manifest.json')
    verification=read('runs/tile-holdout-verification-v1.json')
    if verification['status']!='PASS' or verification['manifest_sha256']!=file_sha(DATA/'manifest.json'):raise ValueError('Verify holdout before planning inference')
    calibration=[r['name'] for r in hitl['records'] if r['split']=='calibration']
    if len(m['records'])!=16 or len(calibration)!=5:raise ValueError('Expected fixed cohorts')
    RUN.mkdir()
    value=dict(schema_version=1,checkpoint=str(BASE),metadata=str(META),checkpoint_sha256=file_sha(BASE),metadata_sha256=file_sha(META),
        holdout_manifest_sha256=file_sha(DATA/'manifest.json'),selection_sha256=file_sha(DATA/'predeclared-selection.json'),
        cohort_verification_sha256=file_sha('runs/tile-holdout-verification-v1.json'),
        calibration_manifest_sha256=file_sha(HITL/'manifest.json'),calibration_names=calibration,
        geometry=GEOMETRY,match_iou=.5,threshold=.2,source_sha256=file_sha(__file__),tile_source_sha256=file_sha('shelf_audit/tiled_detection.py'),
        candidate='Existing weights: full photo plus four 60%-width/height crops anchored at corners; ceil integer sizes; exclusive quadrant-center ownership; reject artificial crop edges within 1%; global hard NMS',
        compute={'baseline_calls':1,'tiled_max_calls':5,'max_raw_proposals_per_call':300,'max_pixels':40_000_000,'sequential':True},
        gate={'min_overall_recall_gain':.05,'max_precision_loss':.05,'max_median_time_ratio':6.,'min_mean_scene_recall_gain':0.,
              'final_min_dense_recall_gain':.05,'final_max_sparse_recall_loss':.02,'final_max_each_stratum_precision_loss':.05},
        protocol='One fixed candidate, no threshold search/training; save calibration decision, then both fixed variants once on final cohort even if calibration fails; no post-holdout tuning',
        calibration_scope='Five already-consumed HITL calibration photos; development check only, not new independent results',
        inference='Pinned RFDETRNano640, unoptimized FP32, TF32 off; one warmed baseline and one warmed five-call candidate before timing; decode excluded, crops/mapping/NMS included',
        usage='Academic/non-commercial research; mirror JPEG provenance and no store-disjoint proof; generic boxes without carton class labels',
        production_policy_changed=False,operational_events=0)
    save(RUN/'predeclared-plan.json',value);print(json.dumps({'stage':'plan','sha256':file_sha(RUN/'predeclared-plan.json')},indent=2),flush=True)


def run():
    p=read(RUN/'predeclared-plan.json')
    if (RUN/'execution-start.json').exists():raise ValueError('Preserve consumed/partial scoring')
    for path,sha in [(BASE,p['checkpoint_sha256']),(META,p['metadata_sha256']),(DATA/'manifest.json',p['holdout_manifest_sha256']),
        (HITL/'manifest.json',p['calibration_manifest_sha256']),(__file__,p['source_sha256']),('shelf_audit/tiled_detection.py',p['tile_source_sha256'])]:
        if file_sha(path)!=sha:raise ValueError('Frozen input changed: '+str(path))
    import numpy as np
    from PIL import Image
    import torch
    from shelf_audit.vision import RFDETRDetector
    from shelf_audit.tiled_detection import TiledDetector,tile_plan
    from shelf_audit.image_postprocess import suppress_predictions
    from shelf_audit.image_evaluation import match_predictions
    calibration=[dict(r,stratum='development',root=HITL) for r in read(HITL/'manifest.json')['records'] if r['name'] in p['calibration_names']]
    evaluation=[dict(r,root=DATA) for r in read(DATA/'manifest.json')['records']]
    for scene in calibration+evaluation:
        tile_plan(*scene['size'])
        if file_sha(scene['root']/scene['image_path'])!=scene['sha256']:raise ValueError('Image changed')
    torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    save(RUN/'execution-start.json',dict(plan_sha256=file_sha(RUN/'predeclared-plan.json'),time_ns=time.time_ns(),
        gpu=torch.cuda.get_device_name(0),packages={n:importlib.metadata.version(n) for n in ('torch','rfdetr')}))
    detector=RFDETRDetector(BASE,META,threshold=.2,device='cuda');tiled=TiledDetector(detector)
    def array(scene):
        with Image.open(scene['root']/scene['image_path']) as im:return np.array(im.convert('RGB'))
    warm=array(calibration[0]);detector.detect(warm);tiled.detect(warm);torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats();records=[]
    def score(scene,part,variant):
        folder=RUN/'scores'/part/variant;folder.mkdir(parents=True,exist_ok=True)
        rgb=array(scene);torch.cuda.synchronize();start=time.perf_counter()
        if variant=='tiled':
            tiled.detect(rgb);trace=tiled.last_trace;predictions=trace['predictions']
        else:
            ds=detector.detect(rgb)
            raw=[dict(bbox=list(d.bbox),confidence=d.confidence,sku=None,source_view='full',source_detection=i) for i,d in enumerate(ds)]
            predictions,removed=suppress_predictions(raw,GEOMETRY)
            trace=dict(size=scene['size'],model_calls=1,raw_mapped=raw,predictions=predictions,suppressed=removed,
                calls=[dict(view=dict(id='full',crop=[0,0,*scene['size']],core=[0,0,*scene['size']]),outputs=[dict(index=i,bbox=r['bbox'],confidence=r['confidence'],mapped_bbox=r['bbox'],rejection=None) for i,r in enumerate(raw)])])
        torch.cuda.synchronize();elapsed=(time.perf_counter()-start)*1000
        w,h=scene['size'];rows=[r for r in scene['truth'] if r.get('class','Product')=='Product']
        truth=[dict(annotation_id=r['annotation_id'],bbox=[r['pixel_xyxy'][0]/w,r['pixel_xyxy'][1]/h,r['pixel_xyxy'][2]/w,r['pixel_xyxy'][3]/h],
                tall=(r['pixel_xyxy'][3]-r['pixel_xyxy'][1])/(r['pixel_xyxy'][2]-r['pixel_xyxy'][0])>=1.5) for r in rows]
        matches,missed=match_predictions(predictions,truth,.2,.5);successful=[m for m in matches if m['truth'] is not None]
        result=dict(name=scene['name'],split=part,stratum=scene['stratum'],variant=variant,image_sha256=scene['sha256'],
            truth=truth,trace=trace,predictions=predictions,matches=matches,missed=missed,matched=len(successful),inference_ms=elapsed,
            model_calls=trace['model_calls'],tall_truth=sum(r['tall'] for r in truth),tall_matched=sum(truth[m['truth']]['tall'] for m in successful))
        save(folder/(scene['name']+'.json'),result)
        print(json.dumps({'stage':part,'variant':variant,'name':scene['name'],'matched':len(successful),'truth':len(truth),'ms':round(elapsed,2)}),flush=True)
        return result
    for scene in sorted(calibration,key=lambda r:r['name']):
        for variant in ('baseline','tiled'):records.append(score(scene,'calibration',variant))
    calibrated={v:aggregate([r for r in records if r['variant']==v],'calibration') for v in ('baseline','tiled')}
    selection=gate(calibrated['baseline'],calibrated['tiled'])
    save(RUN/'calibration-decision.json',dict(calibration=calibrated,gate=selection,chosen='tiled' if selection['passed'] else 'baseline',plan_sha256=file_sha(RUN/'predeclared-plan.json')))
    for scene in sorted(evaluation,key=lambda r:r['name']):
        for variant in ('baseline','tiled'):records.append(score(scene,'evaluation',variant))
    heldout={v:aggregate([r for r in records if r['variant']==v and r['split']=='evaluation'],'evaluation') for v in ('baseline','tiled')}
    finalgate=gate(heldout['baseline'],heldout['tiled'])
    summary=dict(calibration=calibrated,calibration_gate=selection,evaluation=heldout,evaluation_gate=finalgate,
        research_candidate_accepted=selection['passed'] and finalgate['passed'],plan_sha256=file_sha(RUN/'predeclared-plan.json'),
        scored_photo_variants=len(records),scored_model_calls=sum(r['model_calls'] for r in records),warmup_model_calls=6,
        maximum_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),production_policy_changed=False,operational_events=0,
        scope='Fixed public sparse/dense subset; all original rows incl out-of-image kept; no store independence/carton SKU/field stockout proof')
    save(RUN/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['plan','run']);{'plan':plan,'run':run}[parser.parse_args().stage]()
