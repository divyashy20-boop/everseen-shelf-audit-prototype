"""Bounded paired Kaggle training. Test targets copied but never used for model selection."""
import gc
import importlib.metadata
import os
import subprocess
import sys
import time
import traceback

ROOT=Path('/kaggle/working')
ARTIFACTS=ROOT/'artifacts'
ARTIFACTS.mkdir(exist_ok=True)
os.environ['CUDA_VISIBLE_DEVICES']='0'
os.environ['WANDB_MODE']='disabled'
os.environ['RF_HOME']=str(ROOT/'model_cache')


def save(name, value):
    (ARTIFACTS/name).write_text(json.dumps(value,indent=2),encoding='utf-8')


def evaluate_validation(model, dataset, resolution):
    import numpy as np
    import torch
    from PIL import Image
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    gt=COCO(str(dataset/'valid/_annotations.coco.json'))
    predictions, errors, latency=[],[],[]
    for info in gt.dataset['images']:
        with Image.open(dataset/'valid'/info['file_name']) as handle:
            image=handle.convert('RGB')
        torch.cuda.synchronize()
        start=time.perf_counter()
        found=model.predict(image,threshold=.01)
        torch.cuda.synchronize()
        latency.append((time.perf_counter()-start)*1000)
        found=found[np.asarray(foreground_indices(found.class_id),dtype=int)]
        for box,score in zip(found.xyxy,found.confidence):
            x1,y1,x2,y2=map(float,box)
            predictions.append({'image_id':info['id'],'category_id':1,'bbox':[x1,y1,x2-x1,y2-y1],'score':float(score)})
        errors.append(abs(int((found.confidence>=.3).sum())-len(gt.getAnnIds(imgIds=[info['id']]))))
    metrics={'resolution':resolution,'validation_images':len(errors),'prediction_floor':.01,
             'count_threshold':.3,'count_mae_at_0.3':float(np.mean(errors)),
             'inference_p50_ms':float(np.median(latency[1:])),
             'geometry':'raw original CSV, including overshoot','latency_excludes':'JPEG decode, model load; first image omitted'}
    if not predictions: raise RuntimeError('No validation predictions; comparison cannot select a model')
    dt=gt.loadRes(predictions)
    for maximum in (100,300):
        ev=COCOeval(gt,dt,'bbox'); ev.params.maxDets=[1,10,maximum]
        ev.evaluate(); ev.accumulate(); ev.summarize()
        for key,p in [('AP_50_95',ev.eval['precision'][:,:,:,0,2]),('AP_50',ev.eval['precision'][0,:,:,0,2])]:
            metrics[f'{key}_maxDets_{maximum}']=float(p[p>-1].mean())
        recall=ev.eval['recall'][:,:,0,2]
        metrics[f'AR_maxDets_{maximum}']=float(recall[recall>-1].mean())
    save(f'validation_predictions_{resolution}.json',predictions)
    return metrics


def run():
    import torch
    import torchvision
    import numpy as np
    if not torch.cuda.is_available(): raise RuntimeError('A CUDA GPU is required')
    folders=[p.parent.parent for p in Path('/kaggle/input').rglob('annotations_train.csv') if (p.parent.parent/'images').is_dir()]
    if len(folders)!=1: raise RuntimeError(f'Expected one original-format dataset: {folders}')
    dataset=ROOT/'research_dataset'
    manifest=prepare_original_subset(folders[0],dataset,POLICY,FROZEN_TEST,KNOWN_HASHES)
    shutil.copy2(dataset/'data_manifest.json',ARTIFACTS/'data_manifest.json')
    shutil.copy2(dataset/'corrections.jsonl',ARTIFACTS/'training_corrections.jsonl')
    shutil.copy2(dataset/'valid/_annotations.coco.json',ARTIFACTS/'validation_annotations.coco.json')
    shutil.copy2(dataset/'test/_annotations.coco.json',ARTIFACTS/'test_annotations.coco.json')
    save('protocol.json',{'resolutions':[384,640],'train_images':512,'validation_images':64,'epochs':10,'seed':42,
                          'selection':'highest validation AP50:95 maxDets300; exact ties prefer smaller resolution',
                          'test_inference':False,'fixed_thresholds':{'prediction_floor':.01,'count':.3},
                          'policy':POLICY,'limitation':'One seed; bounded research subset, not full benchmark'})
    constraints=ROOT/'constraints.txt'
    constraints.write_text(f'torch=={torch.__version__}\ntorchvision=={torchvision.__version__}\n')
    subprocess.run([sys.executable,'-m','pip','install','-q','-c',str(constraints),'rfdetr[train]==1.11.1'],check=True,timeout=900)
    from rfdetr import RFDETRNano
    results=[]
    for resolution in (384,640):
        random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
        # Identical COCO pretrained weights; custom position grid interpolated at the selected resolution.
        model=RFDETRNano(resolution=resolution,device='cuda')
        train_dir=ROOT/f'training_{resolution}'
        config=dict(dataset_dir=str(dataset),epochs=10,batch_size=4,grad_accum_steps=1,
                    lr=1e-4,lr_encoder=1e-5,lr_scheduler='step',lr_scheduler_kwargs={'lr_drop':8},
                    warmup_epochs=0,resolution=resolution,multi_scale=False,num_workers=2,use_ema=False,
                    output_dir=str(train_dir),device='cuda:0',tensorboard=False,wandb=False,
                    seed=42,early_stopping=False,amp_dtype='fp16',eval_max_dets=300,run_test=False)
        save(f'experiment_{resolution}.json',{'config':config,'rfdetr':importlib.metadata.version('rfdetr'),
              'torch':torch.__version__,'torchvision':torchvision.__version__,'gpu':torch.cuda.get_device_name(0),
              'pretraining':'RF-DETR Nano public COCO weights, same initialization seed; position grid interpolated',
              'epoch_selection':'package validation mAP at maxDets300; input transform may clamp validation boxes; final comparison uses raw targets'})
        torch.cuda.reset_peak_memory_stats(); start=time.perf_counter()
        model.train(**config); torch.cuda.synchronize()
        seconds=time.perf_counter()-start
        memory=torch.cuda.max_memory_allocated()/2**20
        candidates=sorted(train_dir.glob('checkpoint_best*.pth'))
        if not candidates: raise RuntimeError('No exported best checkpoint')
        best=next((p for p in candidates if p.name=='checkpoint_best_total.pth'),candidates[0])
        shutil.copy2(best,ARTIFACTS/f'detector_{resolution}.pth')
        sha=digest(best)
        del model; gc.collect(); torch.cuda.empty_cache()
        model=RFDETRNano(pretrain_weights=str(ARTIFACTS/f'detector_{resolution}.pth'),num_classes=1,resolution=resolution,device='cuda')
        metrics=evaluate_validation(model,dataset,resolution)
        metrics.update(training_seconds=seconds,training_peak_allocated_mib=memory,checkpoint_sha256=sha)
        save(f'validation_{resolution}.json',metrics); results.append(metrics)
        print('RESOLUTION_COMPLETE',json.dumps(metrics),flush=True)
        del model; gc.collect(); torch.cuda.empty_cache()
    winner=max(results,key=lambda m:(m['AP_50_95_maxDets_300'],-m['resolution']))
    save('selection.json',{'status':'completed','rule':'validation AP50:95 maxDets300; exact ties choose lower resolution',
                           'selected_resolution':winner['resolution'],'test_used_for_selection':False,'results':results})
    shutil.copy2(ARTIFACTS/f'detector_{winner["resolution"]}.pth',ARTIFACTS/'detector_research.pth')
    save('checkpoint.json',{'sha256':winner['checkpoint_sha256'],'usage':'academic/non-commercial research',
                           'model':'RFDETRNano','resolution':winner['resolution'],'class_names':['product'],
                           'num_classes':1,'rfdetr':'1.11.1','training_images':512,'epochs':10})
    with (ARTIFACTS/'environment.txt').open('w') as handle:
        subprocess.run([sys.executable,'-m','pip','freeze'],stdout=handle,check=True)
    print('EXPERIMENT_COMPLETE',winner['resolution'],flush=True)


try:
    run()
except Exception as error:
    save('failure.json',{'status':'failed','type':type(error).__name__,'message':str(error),'traceback':traceback.format_exc()})
    raise
