"""Calibration-only shape selection, then sealed selected/baseline store holdout."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
import torch
from shelf_audit.research_shapes import RFDETRShapeDetector,input_shape
from shelf_audit.image_postprocess import suppress_predictions
from shelf_audit.image_evaluation import match_predictions
from shelf_audit.sku_retrieval import file_sha
from .fetch_gp180 import save
from .run_gp180 import pinned,sha

PLAN={'schema_version':1,'candidates':[{'id':'square640','mode':'square','long_side':640},
       {'id':'aspect640','mode':'aspect','long_side':640},{'id':'aspect1024','mode':'aspect','long_side':1024}],
      'checkpoint':'runs/resolution-comparison/artifacts/detector_research.pth',
      'metadata':'runs/resolution-comparison/artifacts/checkpoint.json','score_floor':.2,
      'geometry':{'method':'hard','iou_threshold':.4,'score_floor':.2},'match_iou':.5,
      'selection':'Calibration matched-label count descending, prediction count ascending, long-side ascending, candidate id ascending',
      'promotion_gate':{'minimum_absolute_recall_gain':.05,'max_calibration_median_time_ratio':2.},
      'evaluation':'Only baseline and calibration-selected candidate; selection file saved before any holdout inference',
      'annotation_policy':'All raw author boxes kept, including duplicates/out-of-frame; no truth correction',
      'scope':'Research detection-only diagnostics; not operating stock counts, SKU acceptance or field accuracy'}


def select(rows,plan=PLAN):
    if not rows or any(r['split']!='calibration' for r in rows):raise ValueError('Selection accepts calibration only')
    def key(r):
        candidate=next(c for c in plan['candidates'] if c['id']==r['candidate'])
        return (-r['matched'],r['predictions'],candidate['long_side'],r['candidate'])
    best=min(rows,key=key);baseline=next(r for r in rows if r['candidate']=='square640')
    gain=best['recall']-baseline['recall']
    ratio=best['median_ms']/baseline['median_ms']
    return {'chosen_candidate':best['candidate'],'calibration_recall_gain':gain,'calibration_median_time_ratio':ratio,
            'promotion_allowed':gain>=plan['promotion_gate']['minimum_absolute_recall_gain'] and ratio<=plan['promotion_gate']['max_calibration_median_time_ratio'],
            'scope':'Research selection only; no production policy update'}


def aggregate(records,candidate,split):
    subset=[r for r in records if r['candidate']==candidate and r['split']==split]
    truth=sum(len(r['truth']) for r in subset);matched=sum(r['matched'] for r in subset);predictions=sum(len(r['predictions']) for r in subset)
    return {'candidate':candidate,'split':split,'scenes':len(subset),'truth':truth,'matched':matched,'predictions':predictions,
            'recall':matched/truth,'annotation_precision':matched/predictions if predictions else None,
            'median_ms':float(np.median([r['inference_ms'] for r in subset]))}


def run(cohort,output):
    cohort,output=Path(cohort),Path(output)
    if output.exists():raise ValueError('Preserve previous shape trial')
    manifest=json.loads((cohort/'manifest.json').read_text(encoding='utf-8'))
    calibration=[r for r in manifest['records'] if r['split']=='calibration'];evaluation=[r for r in manifest['records'] if r['split']=='evaluation']
    if set(r['store'] for r in calibration)&set(r['store'] for r in evaluation) or manifest['cross_split_duplicate_pairs']:
        raise ValueError('Store/image split leakage')
    for scene in manifest['records']:
        pinned(cohort,{'path':scene['image_path'],'sha256':scene['image_sha256']})
        pinned(cohort,{'path':scene['annotation_path'],'sha256':scene['annotation_sha256']})
    output.mkdir(parents=True);save(output/'predeclared-plan.json',PLAN)
    pins={'cohort_manifest_sha256':sha(cohort/'manifest.json'),'checkpoint_sha256':file_sha(PLAN['checkpoint']),
          'plan_sha256':sha(output/'predeclared-plan.json')}
    save(output/'pins.json',pins)
    detector=RFDETRShapeDetector(PLAN['checkpoint'],PLAN['metadata'],PLAN['score_floor'],'cuda')
    torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    records=[];failures=[]
    def infer(scene,candidate):
        path=cohort/scene['image_path'];image=Image.open(path).convert('RGB');array=np.array(image)
        detector.mode=candidate['mode'];detector.long_side=candidate['long_side']
        torch.cuda.synchronize();start=time.perf_counter();ds=detector.detect(array);torch.cuda.synchronize();elapsed=(time.perf_counter()-start)*1000
        raw=[{'bbox':list(d.bbox),'confidence':d.confidence,'sku':None} for d in ds]
        predictions,removed=suppress_predictions(raw,PLAN['geometry']);w,h=image.size
        truth=[{'annotation_id':a['row'],'bbox':[a['pixel_xyxy'][0]/w,a['pixel_xyxy'][1]/h,a['pixel_xyxy'][2]/w,a['pixel_xyxy'][3]/h],'sku':a['sku']} for a in scene['truth']]
        matches,missed=match_predictions(predictions,truth,PLAN['score_floor'],PLAN['match_iou'])
        record={'case':scene['case'],'store':scene['store'],'split':scene['split'],'candidate':candidate['id'],
                'input_shape':list(input_shape(w,h,candidate['mode'],candidate['long_side'])),
                'image_sha256':scene['image_sha256'],'raw_predictions':raw,'predictions':predictions,'suppressed':removed,
                'truth':truth,'matches':matches,'missed':missed,'matched':sum(m['truth'] is not None for m in matches),'inference_ms':elapsed}
        save(output/scene['split']/candidate['id']/f"{scene['case']}.json",record)
        return record
    for candidate in PLAN['candidates']:
        detector.mode=candidate['mode'];detector.long_side=candidate['long_side']
        warm=Image.open(cohort/calibration[0]['image_path']).convert('RGB')
        try:
            detector.detect(np.array(warm));torch.cuda.synchronize()
            for scene in calibration:
                folder=output/'calibration'/candidate['id'];folder.mkdir(parents=True,exist_ok=True)
                records.append(infer(scene,candidate))
        except RuntimeError as error:
            failures.append({'candidate':candidate['id'],'stage':'calibration','reason':str(error)});torch.cuda.empty_cache()
            if candidate['id']=='square640':raise
        print(json.dumps({'stage':'calibration','candidate':candidate['id'],'completed':sum(r['candidate']==candidate['id'] for r in records)}),flush=True)
    save(output/'candidate-failures.json',failures)
    complete=[c for c in PLAN['candidates'] if sum(r['candidate']==c['id'] for r in records)==len(calibration)]
    rows=[aggregate(records,c['id'],'calibration') for c in complete]
    selection=select(rows);save(output/'calibration-summary.json',rows);save(output/'selection.json',selection)
    print(json.dumps({'stage':'selection',**selection}),flush=True)
    chosen=[c for c in complete if c['id'] in {'square640',selection['chosen_candidate']}]
    for candidate in chosen:
        detector.mode=candidate['mode'];detector.long_side=candidate['long_side']
        detector.detect(np.array(warm));torch.cuda.synchronize()
        for scene in evaluation:
            (output/'evaluation'/candidate['id']).mkdir(parents=True,exist_ok=True);records.append(infer(scene,candidate))
    evaluation_rows=[aggregate(records,c['id'],'evaluation') for c in chosen]
    summary={'calibration':rows,'selection':selection,'evaluation':evaluation_rows,'pins':pins,'failures':failures,
             'gpu_calls_scored':len(records),'sku_recognition_exercised':False,'operational_events':0,'production_policy_changed':False,
             'scope':PLAN['scope']}
    save(output/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cohort',default='runs/gp180-cohort-v1');p.add_argument('--output',default='runs/gp180-shapes-v1')
    a=p.parse_args();run(a.cohort,a.output)
