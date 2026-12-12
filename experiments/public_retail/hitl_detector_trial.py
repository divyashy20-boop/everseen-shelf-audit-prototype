"""One predeclared adaptation trial; calibration decision precedes final scoring."""
import argparse
import gc
import importlib.metadata
import json
from pathlib import Path
import statistics
import time
from shelf_audit.sku_retrieval import file_sha
from .fetch_gp180 import save

DATA = Path('runs/hitl-shelves-prepared-v2')
RUN = Path('runs/hitl-detector-trial-v1')
BASE = Path('runs/resolution-comparison/artifacts/detector_research.pth')
META = Path('runs/resolution-comparison/artifacts/checkpoint.json')
TRAIN = dict(epochs=5, batch_size=1, grad_accum_steps=4, eval_batch_size=1,
             lr=5e-5, lr_encoder=5e-6, lr_scheduler='step',
             lr_scheduler_kwargs={'lr_drop':4}, warmup_epochs=0., num_workers=0,
             use_ema=False, multi_scale=False, expanded_scales=False,
             scale_jitter=False, augmentation_backend='torchvision',
             early_stopping=False, amp_dtype='fp16', seed=42, run_test=False,
             tensorboard=False, wandb=False, mlflow=False, clearml=False,
             save_dataset_grids=False, eval_backend='faster_coco_eval',
             eval_max_dets=300, checkpoint_interval=5, progress_bar=None)
GEOMETRY = {'method':'hard','iou_threshold':.4,'score_floor':.2}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def aggregate(records, split):
    truth = sum(len(r['truth']) for r in records)
    matched = sum(r['matched'] for r in records)
    predictions = sum(len(r['predictions']) for r in records)
    tall_truth = sum(r['tall_truth'] for r in records)
    groups = {}
    for r in records:
        groups.setdefault(r['group'], []).append(r['matched']/len(r['truth']))
    return dict(split=split, scenes=len(records), groups=len(groups), truth=truth,
                matched=matched, predictions=predictions, recall=matched/truth,
                annotation_precision=matched/predictions if predictions else 0.,
                group_mean_recall=statistics.mean(statistics.mean(v) for v in groups.values()),
                tall_truth=tall_truth, tall_matched=sum(r['tall_matched'] for r in records),
                tall_recall=sum(r['tall_matched'] for r in records)/tall_truth if tall_truth else None,
                median_ms=statistics.median(r['inference_ms'] for r in records))


def gate(baseline, candidate):
    if baseline['split'] != candidate['split'] or baseline['truth'] != candidate['truth']:
        raise ValueError('Comparable split and denominators required')
    gain = candidate['recall']-baseline['recall']
    precision_loss = baseline['annotation_precision']-candidate['annotation_precision']
    group_gain = candidate['group_mean_recall']-baseline['group_mean_recall']
    tall_gain = None if baseline['tall_recall'] is None else candidate['tall_recall']-baseline['tall_recall']
    ratio = candidate['median_ms']/baseline['median_ms']
    checks = dict(recall_gain=gain >= .05, precision_loss=precision_loss <= .05,
                  group_recall=group_gain >= 0., tall_recall=tall_gain is None or tall_gain >= 0.,
                  runtime=ratio <= 2.)
    return dict(checks=checks, passed=all(checks.values()), recall_gain=gain,
                precision_loss=precision_loss, group_recall_gain=group_gain,
                tall_recall_gain=tall_gain, median_time_ratio=ratio)


def plan():
    if RUN.exists():
        raise ValueError('Preserve previous trial')
    verification=read('runs/hitl-intake-verification-v1.json')
    if verification['status']!='PASS' or verification['manifest_sha256']!=file_sha(DATA/'manifest.json'):
        raise ValueError('Verify source intake before planning training')
    from rfdetr.config import TrainConfig
    config=TrainConfig(**TRAIN, dataset_dir=str((DATA/'training-dataset').resolve()),
                       output_dir=str((RUN/'training').resolve()))
    RUN.mkdir()
    value=dict(schema_version=1, dataset=str(DATA), manifest_sha256=file_sha(DATA/'manifest.json'),
               split_sha256=file_sha(DATA/'split.json'), baseline=str(BASE), metadata=str(META),
               baseline_sha256=file_sha(BASE), metadata_sha256=file_sha(META),
               resolved_training=config.model_dump(mode='json'), input_resolution=640,
               checkpoint_selection='Best regular checkpoint by calibration val/mAP_50_95 among exactly five epochs; no test loader',
               scoring={'threshold':.2,'geometry':GEOMETRY,'match_iou':.5,'warmups_per_model':1,
                        'maximum_queries':300,'tall_box':'height/width >= 1.5, geometric proxy only; not carton labels',
                        'timing':'Calibration warmed once per model; final models reconstructed and first cold scene excluded from final median; no decode/load/NMS time'},
               research_gate={'min_recall_gain':.05,'max_precision_loss':.05,'min_group_mean_recall_gain':0.,
                              'min_tall_recall_gain':0.,'max_median_ms_ratio':2.},
               evaluation='Both fixed models on seven final photos once, even if calibration gate fails; never tune after holdout',
               group_metric='Equal group weight, mean scene recall within each visual group; not store independence',
               usage='Academic/non-commercial research: initialization inherits SKU110K-trained weight restriction despite CC0 adaptation data',
               execution_note='v1 stopped during first calibration table print with cp1252 UnicodeEncodeError; v2 repeats identical training parameters/seed from baseline with UTF-8 console, no holdout inference or metric-based tuning',
               previous_attempt_plan_sha256=file_sha('runs/hitl-detector-trial-v1/predeclared-plan.json') if RUN.name!='hitl-detector-trial-v1' else None,
               production_policy_changed=False, operational_events=0,
               source_sha256=file_sha(__file__))
    save(RUN/'predeclared-plan.json',value)
    print(json.dumps({'stage':'plan','sha256':file_sha(RUN/'predeclared-plan.json')},indent=2),flush=True)


def validate():
    p=read(RUN/'predeclared-plan.json')
    for path,expected in [(DATA/'manifest.json',p['manifest_sha256']), (DATA/'split.json',p['split_sha256']),
                          (BASE,p['baseline_sha256']), (META,p['metadata_sha256'])]:
        if file_sha(path)!=expected:raise ValueError('Frozen source changed: '+str(path))
    frozen=RUN/'source-snapshot'/'hitl_detector_trial.py'
    if file_sha(__file__)!=p['source_sha256'] and (not frozen.exists() or file_sha(frozen)!=p['source_sha256']):
        raise ValueError('Original protocol source unavailable')
    return p


def train():
    p=validate()
    if (RUN/'training-start.json').exists():raise ValueError('Preserve training attempt; no silent retries')
    import torch
    from rfdetr import RFDETRNano
    packages={name:importlib.metadata.version(name) for name in ('torch','torchvision','rfdetr','pytorch-lightning','torchmetrics','faster-coco-eval')}
    if not torch.cuda.is_available():raise ValueError('CUDA required for this bounded trial')
    save(RUN/'training-start.json',dict(plan_sha256=file_sha(RUN/'predeclared-plan.json'),packages=packages,
         gpu=torch.cuda.get_device_name(0),time_ns=time.time_ns()))
    start=time.perf_counter()
    model=RFDETRNano(pretrain_weights=str(BASE.resolve()),num_classes=1,resolution=640,device='cuda')
    model.train(**p['resolved_training'])
    checkpoint=RUN/'training'/'checkpoint_best_regular.pth'
    if not checkpoint.exists():raise ValueError('Expected calibration-selected checkpoint missing')
    metadata=dict(model='RFDETRNano',num_classes=1,class_names=['product'],resolution=640,
                  sha256=file_sha(checkpoint),rfdetr=packages['rfdetr'],usage=p['usage'],
                  initialized_from=p['baseline_sha256'],training_images=15,epochs=5)
    save(RUN/'candidate-metadata.json',metadata)
    save(RUN/'training-complete.json',dict(checkpoint=str(checkpoint),sha256=metadata['sha256'],
         elapsed_seconds=time.perf_counter()-start,maximum_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
         plan_sha256=file_sha(RUN/'predeclared-plan.json'),run_test=False))
    print(json.dumps(read(RUN/'training-complete.json'),indent=2),flush=True)


def evaluate():
    p=validate()
    output=RUN/'scoring-v2'
    if output.exists():raise ValueError('Holdout consumed or partial scoring present; preserve evidence')
    complete=read(RUN/'training-complete.json')
    if file_sha(complete['checkpoint'])!=complete['sha256']:raise ValueError('Candidate differs')
    import numpy as np
    import torch
    from PIL import Image
    from shelf_audit.vision import RFDETRDetector
    from shelf_audit.image_postprocess import suppress_predictions
    from shelf_audit.image_evaluation import match_predictions
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    manifest=read(DATA/'manifest.json');split=read(DATA/'split.json')
    for r in manifest['records']:
        if file_sha(DATA/r['image_path'])!=r['sha256']:raise ValueError('Image bytes differ')
    group={name:i for i,g in enumerate(split['groups']) for name in g['members']}
    models={'baseline':(str(BASE),str(META)), 'candidate':(complete['checkpoint'],str(RUN/'candidate-metadata.json'))}
    records={};calls=0
    output.mkdir()
    save(output/'scoring-plan.json',dict(training_plan_sha256=file_sha(RUN/'predeclared-plan.json'),
         execution_source_sha256=file_sha(__file__),candidate_sha256=complete['sha256'],
         amendment='Create result directories; fresh scoring folder. Training, model selection, thresholds, matching and gates unchanged.',
         previous_failed_scoring='runs/hitl-detector-scoring-v1.log',
         previous_failed_calls={'warmup_calibration':1,'scored_calibration_output_not_saved':1,'heldout':0},
         scoring_rules=p['scoring'],research_gate=p['research_gate']))
    save(output/'scoring-start.json',dict(plan_sha256=file_sha(RUN/'predeclared-plan.json'),
         candidate_sha256=complete['sha256'],time_ns=time.time_ns()))
    def score(model_id, detector, scene):
        nonlocal calls
        with Image.open(DATA/scene['image_path']) as image:rgb=np.array(image.convert('RGB'))
        torch.cuda.synchronize();start=time.perf_counter();ds=detector.detect(rgb)
        torch.cuda.synchronize();elapsed=(time.perf_counter()-start)*1000;calls+=1
        raw=[dict(bbox=list(d.bbox),confidence=d.confidence,sku=None) for d in ds]
        predictions,removed=suppress_predictions(raw,GEOMETRY);w,h=scene['size']
        truth=[dict(annotation_id=a['annotation_id'],row=a['row'],
               bbox=[a['pixel_xyxy'][0]/w,a['pixel_xyxy'][1]/h,a['pixel_xyxy'][2]/w,a['pixel_xyxy'][3]/h],
               tall=(a['pixel_xyxy'][3]-a['pixel_xyxy'][1])/(a['pixel_xyxy'][2]-a['pixel_xyxy'][0])>=1.5)
               for a in scene['truth'] if a['class']=='Product']
        matches,missed=match_predictions(predictions,truth,.2,.5)
        successful=[m for m in matches if m['truth'] is not None]
        record=dict(name=scene['name'],split=scene['split'],group=group[scene['name']],model=model_id,
               image_sha256=scene['sha256'],raw_predictions=raw,predictions=predictions,suppressed=removed,
               truth=truth,matches=matches,missed=missed,matched=len(successful),inference_ms=elapsed,
               tall_truth=sum(t['tall'] for t in truth),tall_matched=sum(truth[m['truth']]['tall'] for m in successful))
        folder=output/'scores'/scene['split']/model_id;folder.mkdir(parents=True,exist_ok=True)
        save(folder/(scene['name']+'.json'),record)
        print(json.dumps({'stage':scene['split'],'model':model_id,'scene':scene['name'],'matched':len(successful),'truth':len(truth)}),flush=True)
        return record
    calibration=sorted((r for r in manifest['records'] if r['split']=='calibration'),key=lambda r:r['name'])
    evaluation=sorted((r for r in manifest['records'] if r['split']=='evaluation'),key=lambda r:r['name'])
    def batch(model_id,scenes,warmup):
        detector=RFDETRDetector(*models[model_id],threshold=.2,device='cuda')
        if warmup:
            with Image.open(DATA/calibration[0]['image_path']) as image:detector.detect(np.array(image.convert('RGB')))
            torch.cuda.synchronize()
        result=[score(model_id,detector,r) for r in scenes]
        del detector;gc.collect();torch.cuda.empty_cache()
        return result
    for model_id in models:records[('calibration',model_id)]=batch(model_id,calibration,True)
    calibrated={k:aggregate(records[('calibration',k)],'calibration') for k in models}
    decision=gate(calibrated['baseline'],calibrated['candidate'])
    save(output/'calibration-decision.json',dict(plan_sha256=file_sha(RUN/'predeclared-plan.json'),
         candidate_sha256=complete['sha256'],calibration=calibrated,gate=decision,
         chosen='candidate' if decision['passed'] else 'baseline'))
    for model_id in models:records[('evaluation',model_id)]=batch(model_id,evaluation,False)
    heldout={k:aggregate(records[('evaluation',k)],'evaluation') for k in models}
    # Reconstructed models incur a cold first evaluation call; exclude that call from runtime reporting/gate.
    for k in models:
        heldout[k]['median_ms']=statistics.median(r['inference_ms'] for r in records[('evaluation',k)][1:])
    result=dict(calibration=calibrated,calibration_gate=decision,evaluation=heldout,
                evaluation_gate=gate(heldout['baseline'],heldout['candidate']),
                research_candidate_accepted=decision['passed'] and gate(heldout['baseline'],heldout['candidate'])['passed'],
                scored_calls=calls,warmup_calls=2,plan_sha256=file_sha(RUN/'predeclared-plan.json'),
                candidate_sha256=complete['sha256'],scoring_plan_sha256=file_sha(output/'scoring-plan.json'),
                previous_failed_calibration_calls=2,production_policy_changed=False,operational_events=0,
                scope='27 strict eligible photos; 18 excluded; visual-group split, unknown stores/pretraining overlap; no carton labels or field proof',
                runtime_scope='Calibration has one warmup per model; final timing median omits first cold call per reconstructed model; decode/load/NMS excluded')
    save(output/'summary.json',result);print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['plan','train','evaluate'])
    parser.add_argument('--run',default=str(RUN));args=parser.parse_args();RUN=Path(args.run)
    {'plan':plan,'train':train,'evaluate':evaluate}[args.stage]()
