"""One frozen conditional candidate versus active baseline on fresh public photos."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import time
from shelf_audit.sku_retrieval import file_sha
from .fetch_gp180 import save
from .run_tile_trial import read,aggregate,gate,BASE,META,GEOMETRY

RUN=Path('runs/conditional-trial-v1');DATA=Path('runs/conditional-holdout-v1');CAL=Path('runs/conditional-calibration-v1')

def final_gate(b,c,records):
    result=gate(b,c)
    routed=sum(r['trace']['routing']['routed'] for r in records)
    sparse=[r for r in records if r['stratum']=='sparse']
    mean_calls=sum(r['model_calls'] for r in records)/len(records)
    fraction=sum(r['trace']['routing']['routed'] for r in sparse)/len(sparse)
    result['checks'].update(mean_calls=mean_calls<=3.25,sparse_route_fraction=fraction<=.25)
    result.update(passed=all(result['checks'].values()),routed_images=routed,mean_calls=mean_calls,sparse_route_fraction=fraction)
    return result

def plan():
    if RUN.exists():raise ValueError('Preserve prior trial')
    cal=read(CAL/'policy.json');m=read(DATA/'manifest.json');v=read('runs/conditional-cohort-verification-v1.json')
    if not cal['passed'] or v['status']!='PASS' or v['manifest_sha256']!=file_sha(DATA/'manifest.json'):raise ValueError('Calibration and source verification must pass')
    paths=[BASE,META,CAL/'policy.json',CAL/'plan.json',CAL/'grid-results.json',DATA/'manifest.json',DATA/'predeclared-selection.json',
        Path('runs/conditional-cohort-verification-v1.json'),Path('runs/conditional-calibration-verification-v1.json'),
        Path(__file__),Path('shelf_audit/conditional_tiling.py'),Path('shelf_audit/tiled_detection.py'),Path('shelf_audit/image_postprocess.py'),
        Path('shelf_audit/vision.py'),Path('shelf_audit/domain.py'),Path('shelf_audit/image_evaluation.py'),Path('experiments/public_retail/verify_conditional_trial.py')]
    if read(paths[8])['status']!='PASS':raise ValueError('Calibration verification must pass')
    RUN.mkdir()
    save(RUN/'predeclared-plan.json',dict(schema_version=1,source_pins=[dict(path=p.as_posix(),sha256=file_sha(p)) for p in paths],
        checkpoint=BASE.as_posix(),metadata=META.as_posix(),policy=cal['policy'],geometry=GEOMETRY,match_iou=.5,threshold=.2,
        gate=dict(min_overall_recall_gain=.05,min_dense_recall_gain=.05,max_sparse_recall_loss=.02,max_each_precision_loss=.05,
            max_median_time_ratio=6.,min_mean_scene_recall_gain=0.,max_mean_calls=3.25,max_sparse_route_fraction=.25),
        inference='Pinned Nano640 FP32 unoptimized, TF32 off; one full pass reused within conditional candidate; 1 or 5 calls. One baseline and one routed warmup on old development photo.',
        timing='Decode/model load/JSON writes excluded; full pass, feature extraction, optional crops, mapping and NMS included; baseline and conditional order alternates by sorted photo index.',
        protocol='Single policy fitted only on consumed development images; no holdout tuning or score-driven replacement. Save execution-start before any new-image inference.',
        cohort_images=len(m['records']),terms='Academic/non-commercial SKU110K research; public mirror pixels, original author-bound annotations; no store/pretraining independence proof',
        production_policy_changed=False,operational_events=0))
    print(dict(stage='plan',sha256=file_sha(RUN/'predeclared-plan.json')))

def run():
    p=read(RUN/'predeclared-plan.json')
    if (RUN/'execution-start.json').exists():raise ValueError('Preserve any consumed or partial run')
    for binding in p['source_pins']:
        if file_sha(binding['path'])!=binding['sha256']:raise ValueError('Frozen input changed: '+binding['path'])
    import numpy as np
    import torch
    from PIL import Image
    from shelf_audit.vision import RFDETRDetector
    from shelf_audit.conditional_tiling import ConditionalTiledDetector
    from shelf_audit.image_postprocess import suppress_predictions
    from shelf_audit.image_evaluation import match_predictions
    from shelf_audit.tiled_detection import tile_plan
    scenes=read(DATA/'manifest.json')['records']
    for scene in scenes:
        tile_plan(*scene['size'])
        if file_sha(DATA/scene['image_path'])!=scene['sha256']:raise ValueError('Image changed')
    torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    save(RUN/'execution-start.json',dict(plan_sha256=file_sha(RUN/'predeclared-plan.json'),time_ns=time.time_ns(),
        gpu=torch.cuda.get_device_name(0),packages={n:importlib.metadata.version(n) for n in ('torch','rfdetr')}))
    backend=RFDETRDetector(BASE,META,threshold=.2,device='cuda');conditional=ConditionalTiledDetector(backend,p['policy'])
    with Image.open('runs/tile-holdout-v1/downloads/test_129.jpg') as im:warm=np.array(im.convert('RGB'))
    backend.detect(warm);conditional.detect(warm);torch.cuda.synchronize()
    if conditional.last_trace['model_calls']!=5:raise ValueError('Expected routed development warmup')
    torch.cuda.reset_peak_memory_stats();records=[]
    for index,scene in enumerate(sorted(scenes,key=lambda r:r['name'])):
        with Image.open(DATA/scene['image_path']) as im:rgb=np.array(im.convert('RGB'))
        for variant in (('baseline','conditional') if index%2==0 else ('conditional','baseline')):
            torch.cuda.synchronize();start=time.perf_counter()
            if variant=='conditional':
                conditional.detect(rgb);trace=conditional.last_trace;predictions=trace['predictions']
            else:
                detections=backend.detect(rgb)
                if len(detections)>300:raise ValueError('Backend proposal contract exceeded')
                raw=[dict(bbox=list(d.bbox),confidence=d.confidence,sku=None,source_view='full',source_detection=i) for i,d in enumerate(detections)]
                predictions,removed=suppress_predictions(raw,GEOMETRY);w,h=scene['size']
                trace=dict(size=[w,h],model_calls=1,raw_mapped=raw,predictions=predictions,suppressed=removed,
                    calls=[dict(view=dict(id='full',crop=[0,0,w,h],core=[0,0,w,h]),outputs=[dict(index=i,bbox=r['bbox'],confidence=r['confidence'],mapped_bbox=r['bbox'],rejection=None) for i,r in enumerate(raw)])])
            torch.cuda.synchronize();elapsed=(time.perf_counter()-start)*1000;w,h=scene['size']
            truth=[dict(annotation_id=t['annotation_id'],bbox=[t['pixel_xyxy'][0]/w,t['pixel_xyxy'][1]/h,t['pixel_xyxy'][2]/w,t['pixel_xyxy'][3]/h],
                tall=(t['pixel_xyxy'][3]-t['pixel_xyxy'][1])/(t['pixel_xyxy'][2]-t['pixel_xyxy'][0])>=1.5) for t in scene['truth']]
            matches,missed=match_predictions(predictions,truth,.2,.5);successful=[m for m in matches if m['truth'] is not None]
            r=dict(name=scene['name'],split='evaluation',stratum=scene['stratum'],variant=variant,image_sha256=scene['sha256'],truth=truth,
                trace=trace,predictions=predictions,matches=matches,missed=missed,matched=len(successful),inference_ms=elapsed,
                model_calls=trace['model_calls'],tall_truth=sum(t['tall'] for t in truth),tall_matched=sum(truth[m['truth']]['tall'] for m in successful))
            path=RUN/'scores'/variant/(scene['name']+'.json');path.parent.mkdir(parents=True,exist_ok=True);save(path,r);records.append(r)
            print(json.dumps(dict(name=scene['name'],variant=variant,matched=r['matched'],truth=len(truth),calls=r['model_calls'],ms=round(elapsed,2))),flush=True)
    groups={v:[r for r in records if r['variant']==v] for v in ('baseline','conditional')}
    metrics={v:aggregate(rs,'evaluation') for v,rs in groups.items()};g=final_gate(metrics['baseline'],metrics['conditional'],groups['conditional'])
    summary=dict(evaluation=metrics,evaluation_gate=g,research_candidate_accepted=g['passed'],plan_sha256=file_sha(RUN/'predeclared-plan.json'),
        scored_photo_variants=len(records),scored_model_calls=sum(r['model_calls'] for r in records),warmup_model_calls=6,
        maximum_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),production_policy_changed=False,operational_events=0,
        scope='Fresh challenge cohort after development fit; annotation-relative precision, generic boxes; no SKU/stockout/deployment certification')
    save(RUN/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['plan','run']);{'plan':plan,'run':run}[parser.parse_args().stage]()
