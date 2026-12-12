"""Evaluate a saved checkpoint on hash-verified, reserved SKU110K images."""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path
import statistics
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts',default='runs/detector-smoke-v2/artifacts')
    parser.add_argument('--images',default='runs/detector-evaluation-images')
    parser.add_argument('--output',default='runs/detector-evaluation')
    parser.add_argument('--annotations',help='Explicit alternate COCO ground truth, with the same fixed test membership')
    parser.add_argument('--image-manifest',help='Explicit alternate image hashes, retaining the same fixed test membership')
    args=parser.parse_args()
    import numpy as np
    import torch
    from PIL import Image, ImageDraw
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from shelf_audit.model_labels import foreground_indices
    from shelf_audit.vision import RFDETRDetector
    artifacts=Path(args.artifacts)
    images=Path(args.images)
    output=Path(args.output)
    output.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((artifacts/'data_manifest.json').read_text())
    hashes={r['file']:r['sha256'] for r in manifest['splits']['test']['records']}
    annotation_path=Path(args.annotations) if args.annotations else artifacts/'test_annotations.coco.json'
    if not args.annotations and manifest['splits']['test'].get('annotations_sha256'):
        if hashlib.sha256(annotation_path.read_bytes()).hexdigest()!=manifest['splits']['test']['annotations_sha256']:
            raise ValueError('Test annotation checksum differs from the frozen data manifest')
    gt=COCO(str(annotation_path))
    if {i['file_name'] for i in gt.dataset['images']} != set(hashes):
        raise ValueError('Test annotation membership differs from the data manifest')
    if args.image_manifest:
        replacement=json.loads(Path(args.image_manifest).read_text())
        if replacement.get('schema_version')!=1 or set(replacement['files'])!=set(hashes):
            raise ValueError('Alternate image manifest changes the fixed test membership')
        hashes=replacement['files']
    for name, expected in hashes.items():
        if Path(name).name!=name: raise ValueError('Unsafe image name')
        if hashlib.sha256((images/name).read_bytes()).hexdigest()!=expected:
            raise ValueError(f'Test image checksum mismatch: {name}')
    detector=RFDETRDetector(artifacts/'detector_research.pth',artifacts/'checkpoint.json',.01,'cuda')
    torch.cuda.reset_peak_memory_stats()
    predictions, counts, latency=[], [], []
    backgrounds=0
    for info in gt.dataset['images']:
        image=Image.open(images/info['file_name']).convert('RGB')
        if image.size!=(info['width'],info['height']):
            raise ValueError('Test image dimensions differ from annotations')
        torch.cuda.synchronize()
        start=time.perf_counter()
        found=detector.model.predict(image,threshold=.01)
        torch.cuda.synchronize()
        latency.append((time.perf_counter()-start)*1000)
        keep=foreground_indices(found.class_id)
        backgrounds+=len(found)-len(keep)
        found=found[np.asarray(keep,dtype=int)]
        for box, score in zip(found.xyxy,found.confidence):
            x1,y1,x2,y2=map(float,box)
            predictions.append({'image_id':info['id'],'category_id':1,
                                'bbox':[x1,y1,x2-x1,y2-y1],'score':float(score)})
        mask=found.confidence>=.3
        predicted=int(mask.sum())
        actual=len(gt.getAnnIds(imgIds=[info['id']]))
        counts.append({'image':info['file_name'],'predicted_at_0.3':predicted,'ground_truth':actual})
        if info['id']<=3:
            preview=image.copy()
            preview.thumbnail((1200,1200))
            sx,sy=preview.width/image.width,preview.height/image.height
            draw=ImageDraw.Draw(preview)
            for b in found.xyxy[mask]:
                draw.rectangle((b[0]*sx,b[1]*sy,b[2]*sx,b[3]*sy),outline='lime',width=2)
            draw.rectangle((0,0,preview.width,25),fill='black')
            draw.text((5,5),f'Research | predicted {predicted} | human labels {actual} | threshold .3',fill='white')
            preview.save(output/f'prediction_{info["id"]}.jpg')
    checkpoint=json.loads((artifacts/'checkpoint.json').read_text())
    result={'status':'completed','evaluated_checkpoint_sha256':checkpoint['sha256'],
            'annotations':str(annotation_path.resolve()),
            'annotations_sha256':hashlib.sha256(annotation_path.read_bytes()).hexdigest(),
            'image_manifest':str(Path(args.image_manifest).resolve()) if args.image_manifest else 'original trial manifest',
            'image_manifest_sha256':hashlib.sha256(Path(args.image_manifest).read_bytes()).hexdigest() if args.image_manifest else None,
            'test_images':len(counts),'test_products':len(gt.dataset['annotations']),
            'prediction_floor':.01,'display_threshold':.3,
            'count_mae_at_0.3':statistics.mean(abs(c['predicted_at_0.3']-c['ground_truth']) for c in counts),
            'inference_p50_ms':statistics.median(latency[1:]),'latency_samples_ms':latency,
            'latency_includes':'PIL RGB preprocessing and model prediction; excludes JPEG decode and model load',
            'latency_warmup':'first test photo omitted from p50',
            'gpu':torch.cuda.get_device_name(),'torch':torch.__version__,
            'rfdetr':importlib.metadata.version('rfdetr'),
            'resolution':checkpoint['resolution'],
            'training_images':checkpoint.get('training_images',manifest['splits']['train']['images']),
            'training_epochs':checkpoint.get('epochs'),
            'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
            'background_filtered':backgrounds,
            'excluded_images_by_original_split':dict(Counter(e['split'] for e in manifest['exclusions'])),
            'limitation':'Frozen bounded research test subset; not an official full benchmark or operational stock-count validation.'}
    if predictions:
        dt=gt.loadRes(predictions)
        for maximum in (100,300):
            evaluation=COCOeval(gt,dt,'bbox')
            evaluation.params.maxDets=[1,10,maximum]
            evaluation.evaluate(); evaluation.accumulate(); evaluation.summarize()
            for key, precision in [('AP_50_95',evaluation.eval['precision'][:,:,:,0,2]),
                                   ('AP_50',evaluation.eval['precision'][0,:,:,0,2])]:
                valid=precision[precision>-1]
                result[f'{key}_maxDets_{maximum}']=float(valid.mean()) if valid.size else None
            recall=evaluation.eval['recall'][:,:,0,2]
            result[f'AR_maxDets_{maximum}']=float(recall[recall>-1].mean())
    else:
        for maximum in (100,300):
            for key in ('AP_50_95','AP_50','AR'):
                result[f'{key}_maxDets_{maximum}']=0
    for filename,value in [('results.json',result),('predictions.json',predictions),('count_errors.json',counts)]:
        (output/filename).write_text(json.dumps(value,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
