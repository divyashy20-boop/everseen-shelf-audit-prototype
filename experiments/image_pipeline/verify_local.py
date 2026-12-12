"""Actual offline full-photo inference and cloud/local output comparison."""
import json
from pathlib import Path
import statistics
import time

from shelf_audit.image_evaluation import match_predictions
from shelf_audit.image_pipeline import ImagePipeline
from shelf_audit.sku_projection import load_sku_encoder
from shelf_audit.sku_retrieval import SKUGallery,file_sha
from shelf_audit.vision import RFDETRDetector


def run():
    import numpy as np
    import torch
    from PIL import Image,ImageDraw
    art=Path('runs/image-pipeline/artifacts'); output=Path('runs/image-pipeline-local'); output.mkdir(exist_ok=True)
    result=json.loads((art/'results.json').read_text())
    encoder=load_sku_encoder('runs/sku-adaptation/artifacts/encoder')
    gallery,meta=SKUGallery.load('runs/sku-adaptation/artifacts/gallery_open',encoder.encoder_id)
    if encoder.encoder_id!=result['sku_encoder_id'] or meta['sha256']!=result['gallery_sha256']:
        raise ValueError('Local model/catalog differs from cloud benchmark')
    detector=RFDETRDetector('runs/resolution-comparison/artifacts/detector_research.pth',
                           'runs/resolution-comparison/artifacts/checkpoint.json',result['threshold'])
    pipeline=ImagePipeline(detector,encoder,gallery,meta['policy'])
    samples=[r for r in json.loads((art/'examples.json').read_text()) if r['scene']['split']=='test']
    cases=[]; first_image=None
    for sample in samples:
        path=art/'examples'/sample['file']
        if file_sha(path)!=sample['sha256']: raise ValueError('Local original photo checksum differs')
        with Image.open(path) as handle: image=handle.convert('RGB')
        if first_image is None: first_image=image
        actual=pipeline.predict(image); expected=sample['scene']['predictions']
        truth=[dict(r,annotation_id=index) for index,r in enumerate(expected)]
        matched,missed=match_predictions(actual['predictions'],truth,result['threshold'],.999)
        checks=[]
        for match in matched:
            if match['truth'] is None:
                checks.append({'passed':False,'reason':'no_cloud_box_match','local_index':match['prediction']}); continue
            left=actual['predictions'][match['prediction']]; right=expected[match['truth']]
            box_difference=max(abs(a-b) for a,b in zip(left['bbox'],right['bbox']))
            confidence_difference=abs(left['confidence']-right['confidence'])
            similarity_difference=abs(left['similarity']-right['similarity'])
            same=left['sku']==right['sku'] and left['reason']==right['reason']
            checks.append({'passed':same and box_difference<=1e-4 and confidence_difference<=1e-4 and similarity_difference<=.001,
                'local_index':match['prediction'],'cloud_index':match['truth'],'box_difference':box_difference,
                'confidence_difference':confidence_difference,'similarity_difference':similarity_difference,
                'same_crop_pixels':left['crop_pixel_xyxy']==right['crop_pixel_xyxy'],
                'identity_reason_agree':same})
        passed=len(actual['predictions'])==len(expected) and not missed and all(c['passed'] for c in checks)
        functional=len(actual['predictions'])==len(expected) and not missed and all(c.get('identity_reason_agree',False) for c in checks)
        cases.append({'file':sample['file'],'level':sample['scene']['level'],'passed':passed,
                      'functional_passed':functional,
                      'local_boxes':len(actual['predictions']),'cloud_boxes':len(expected),'unmatched_cloud':missed,'checks':checks})
        (output/f'{path.stem}-predictions.json').write_text(json.dumps(actual,indent=2),encoding='utf-8')
        preview=image.copy(); preview.thumbnail((1100,1100)); draw=ImageDraw.Draw(preview)
        for record in actual['predictions']:
            x1,y1,x2,y2=record['bbox']; color='lime' if record['sku'] else 'orange'
            draw.rectangle((x1*preview.width,y1*preview.height,x2*preview.width,y2*preview.height),outline=color,width=2)
            if record['sku']: draw.text((x1*preview.width,y1*preview.height),record['sku'],fill=color)
        preview.save(output/f'{path.stem}-preview.jpg')
    if first_image is None: raise ValueError('No selected test photos exported')
    for _ in range(5): pipeline.predict(first_image)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); timings=[]
    for _ in range(20):
        start=time.perf_counter(); actual=pipeline.predict(first_image); torch.cuda.synchronize()
        timings.append((time.perf_counter()-start)*1000)
    value={'gpu':torch.cuda.get_device_name(),'torch':torch.__version__,
        'parity_passed':all(c['passed'] for c in cases),'cases':cases,'photos':len(cases),
        'functional_parity_passed':all(c['functional_passed'] for c in cases),
        'matched_predictions':sum(c['local_boxes']-sum('reason' in x for x in c['checks']) for c in cases),
        'max_confidence_difference':max((x.get('confidence_difference',0) for c in cases for x in c['checks']),default=0),
        'precision':{'matmul':torch.get_float32_matmul_precision(),'matmul_tf32':torch.backends.cuda.matmul.allow_tf32,
                     'cudnn_tf32':torch.backends.cudnn.allow_tf32},
        'benchmark':{'source':samples[0]['file'],'products':len(actual['predictions']),'warmup':5,'runs':20,
                     'p50_ms':statistics.median(timings),'p95_ms':float(np.percentile(timings,95)),
                     'samples_ms':timings,'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
                     'includes':result['latency_includes'],'excludes':'JPEG decode, model load and camera scheduling'},
        'tolerances':{'match_iou':.999,'normalized_box':1e-4,'detector_confidence':1e-4,'sku_similarity':.001},
        'operational_alerts':False}
    (output/'runtime.json').write_text(json.dumps(value,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in value.items() if k!='cases'},indent=2))
    return value


if __name__=='__main__': run()
