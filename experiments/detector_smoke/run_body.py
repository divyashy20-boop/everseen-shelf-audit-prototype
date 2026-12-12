"""Kaggle body; public_data.py definitions are embedded by build_notebook.py."""
import importlib.metadata
import os
import subprocess
import sys
import time
import traceback

ROOT = Path('/kaggle/working')
ARTIFACTS = ROOT / 'artifacts'
ARTIFACTS.mkdir(exist_ok=True)
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['WANDB_MODE'] = 'disabled'
os.environ['RF_HOME'] = str(ROOT / 'model_cache')


def save(name, value):
    (ARTIFACTS / name).write_text(json.dumps(value, indent=2), encoding='utf-8')


def run_experiment():
    import torch
    import torchvision
    from PIL import Image, ImageDraw
    if not torch.cuda.is_available():
        raise RuntimeError('GPU required for this trial')
    folders = [p.parent for p in Path('/kaggle/input').rglob('images') if (p.parent/'labels').is_dir()]
    if len(folders) != 1:
        raise RuntimeError(f'Expected one image/label dataset, found {folders}')
    dataset = ROOT / 'smoke_dataset'
    manifest = prepare_subset(folders[0], dataset)
    save('data_manifest.json', manifest)
    print('DATA_READY', {k: (v['images'], v['objects']) for k,v in manifest['splits'].items()}, flush=True)
    # Pin only the detector package; preserve Kaggle's working CUDA framework.
    constraints = ROOT/'constraints.txt'
    constraints.write_text(f'torch=={torch.__version__}\ntorchvision=={torchvision.__version__}\n')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-c', str(constraints),
                    'rfdetr[train]==1.11.1'], check=True, timeout=900)
    from rfdetr import RFDETRNano
    model = RFDETRNano(device='cuda')
    config = dict(dataset_dir=str(dataset), epochs=2, batch_size=4, grad_accum_steps=1,
                  lr=1e-4, lr_encoder=1e-5, lr_scheduler='step',
                  lr_scheduler_kwargs={'lr_drop':3}, warmup_epochs=0,
                  resolution=384, multi_scale=False, num_workers=2, use_ema=False,
                  output_dir=str(ROOT/'training'), device='cuda:0', tensorboard=False, wandb=False,
                  seed=42, early_stopping=False)
    save('experiment.json', {'config': config, 'rfdetr': importlib.metadata.version('rfdetr'),
                            'torch': torch.__version__, 'torchvision': torchvision.__version__,
                            'gpu': torch.cuda.get_device_name(0), 'usage': 'research only',
                            'purpose': 'pipeline smoke test; not a full benchmark'})
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    model.train(**config)
    torch.cuda.synchronize()
    training_seconds = time.perf_counter()-start
    save('runtime.json', {'training_seconds': training_seconds,
                         'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20})
    subprocess.run([sys.executable, '-m', 'pip', 'freeze'], stdout=(ARTIFACTS/'environment.txt').open('w'), check=True)
    checkpoints = sorted((ROOT/'training').glob('checkpoint_best*.pth'))
    if not checkpoints:
        raise RuntimeError('Training produced no inference checkpoint')
    best = next((p for p in checkpoints if p.name=='checkpoint_best_total.pth'), checkpoints[0])
    shutil.copy2(best, ARTIFACTS/'detector_research.pth')
    save('checkpoint.json', {'sha256': hashlib.sha256(best.read_bytes()).hexdigest(), 'original': best.name,
                             'usage': 'academic/non-commercial research', 'model': 'RFDETRNano',
                             'resolution':384,'class_names':['product'],'num_classes':1,'rfdetr':'1.11.1'})
    # Evaluate the exported best checkpoint, not the last in-memory training state.
    del model
    torch.cuda.empty_cache()
    model = RFDETRNano(pretrain_weights=str(ARTIFACTS/'detector_research.pth'),
                      num_classes=1, resolution=384, device='cuda')
    # Independent test evaluation on the reserved split, without threshold selection on test.
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import numpy as np
    shutil.copy2(dataset/'test'/'_annotations.coco.json', ARTIFACTS/'test_annotations.coco.json')
    gt = COCO(str(dataset/'test'/'_annotations.coco.json'))
    predictions, latency, errors, returned_classes = [], [], [], set()
    background_filtered = 0
    for info in gt.dataset['images']:
        image = Image.open(dataset/'test'/info['file_name']).convert('RGB')
        torch.cuda.synchronize()
        start = time.perf_counter()
        detected = model.predict(image, threshold=0.01)
        torch.cuda.synchronize()
        latency.append((time.perf_counter()-start)*1000)
        returned_classes.update(map(int, detected.class_id))
        keep = foreground_indices(detected.class_id)
        background_filtered += len(detected)-len(keep)
        detected = detected[np.asarray(keep, dtype=int)]
        for xyxy, score in zip(detected.xyxy, detected.confidence):
            x1,y1,x2,y2 = map(float, xyxy)
            predictions.append({'image_id':info['id'],'category_id':1,
                                'bbox':[x1,y1,x2-x1,y2-y1],'score':float(score)})
        display_mask = detected.confidence >= .3
        count = int(display_mask.sum())
        actual = len(gt.getAnnIds(imgIds=[info['id']]))
        errors.append({'image':info['file_name'],'predicted_at_0.3':count,'ground_truth':actual})
        if info['id'] <= 3:
            scaled = image.copy()
            scaled.thumbnail((1200,1200))
            sx,sy = scaled.width/image.width,scaled.height/image.height
            draw = ImageDraw.Draw(scaled)
            for b in detected.xyxy[display_mask]:
                draw.rectangle((b[0]*sx,b[1]*sy,b[2]*sx,b[3]*sy),outline='lime',width=2)
            draw.rectangle((0,0,scaled.width,22),fill='black')
            draw.text((5,5),f'Research smoke | predicted {count} | labelled {actual} | threshold 0.3',fill='white')
            scaled.save(ARTIFACTS/f'prediction_{info["id"]}.jpg')
            image.save(ARTIFACTS/f'input_{info["id"]}.jpg')
    if returned_classes - {0,1}:
        raise RuntimeError(f'Unexpected custom label IDs: {returned_classes}')
    save('predictions.json', predictions)
    save('count_errors.json', errors)
    metrics = {'status':'completed','test_images':len(errors),'prediction_floor':.01,
               'evaluated_checkpoint_sha256':hashlib.sha256(best.read_bytes()).hexdigest(),
               'display_threshold':.3,'count_mae_at_0.3':float(np.mean([abs(e['predicted_at_0.3']-e['ground_truth']) for e in errors])),
               'inference_p50_ms':float(np.median(latency[1:])), 'latency_includes_preprocessing':True,
               'training_seconds':training_seconds,'returned_class_ids':sorted(returned_classes),
               'foreground_class_id':0,'background_class_id':1,'background_filtered':background_filtered,
               'limitation':'Two epochs on 128 images, 384px. Research pipeline validation; no production accuracy claim.'}
    if predictions:
        dt=gt.loadRes(predictions)
        for maximum in (100,300):
            ev=COCOeval(gt,dt,'bbox')
            ev.params.maxDets=[1,10,maximum]
            ev.evaluate(); ev.accumulate(); ev.summarize()
            # ev.stats[0] hardcodes maxDets=100; calculate AP explicitly for each maximum.
            precision=ev.eval['precision'][:,:,:,0,2]
            valid=precision[precision>-1]
            metrics[f'AP_50_95_maxDets_{maximum}']=float(valid.mean()) if valid.size else None
            metrics[f'AR_maxDets_{maximum}']=float(ev.stats[8])
    else:
        metrics['AP_50_95_maxDets_100']=0
        metrics['AP_50_95_maxDets_300']=0
    save('results.json',metrics)
    print('EXPERIMENT_COMPLETE',json.dumps(metrics),flush=True)


try:
    run_experiment()
except Exception as error:
    save('failure.json', {'status':'failed','type':type(error).__name__,'message':str(error),
                         'traceback':traceback.format_exc()})
    raise
