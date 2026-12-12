"""Real-image generic product inference; does not infer SKU or stockout from one photo."""
import argparse
from dataclasses import asdict
import json
import importlib.metadata
import hashlib
from pathlib import Path
import statistics
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image',required=True)
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--metadata',required=True)
    parser.add_argument('--threshold',type=float,default=.3)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--output',default='runs/image-audit')
    parser.add_argument('--benchmark-runs',type=int,default=0,
                        help='Optional repeated-image warm latency measurement')
    parser.add_argument('--warmup',type=int,default=5)
    args=parser.parse_args()
    if args.benchmark_runs < 0 or args.warmup < 0:
        parser.error('Benchmark runs and warmup must be nonnegative')
    import numpy as np
    import torch
    from PIL import Image, ImageDraw
    from .vision import RFDETRDetector
    image=Image.open(args.image).convert('RGB')
    rgb=np.array(image)
    detector=RFDETRDetector(args.checkpoint,args.metadata,args.threshold,args.device)
    metadata=json.loads(Path(args.metadata).read_text(encoding='utf-8-sig'))
    if args.device.startswith('cuda'): torch.cuda.synchronize()
    start=time.perf_counter()
    detections=detector.detect(rgb)
    if args.device.startswith('cuda'): torch.cuda.synchronize()
    elapsed=(time.perf_counter()-start)*1000
    result={'source_image':str(Path(args.image).resolve()),'width':image.width,'height':image.height,
            'source_image_sha256':hashlib.sha256(Path(args.image).read_bytes()).hexdigest(),
            'checkpoint_sha256':metadata['sha256'],'resolution':metadata['resolution'],
            'visible_product_detections':len(detections),'threshold':args.threshold,
            'detections':[asdict(d) for d in detections], 'inference_ms':elapsed,
            'status':'single-image perception only; SKU identities unresolved; no stockout decision'}
    if args.benchmark_runs:
        for _ in range(args.warmup):
            detector.detect(rgb)
        gpu=args.device.startswith('cuda')
        if gpu:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        timings=[]
        for _ in range(args.benchmark_runs):
            start=time.perf_counter()
            detector.detect(rgb)
            if gpu: torch.cuda.synchronize()
            timings.append((time.perf_counter()-start)*1000)
        result['benchmark']={'warmup_runs':args.warmup,'measured_runs':args.benchmark_runs,
                             'p50_ms':statistics.median(timings),'mean_ms':statistics.mean(timings),
                             'p95_ms':float(np.percentile(timings,95)),
                             'min_ms':min(timings),'max_ms':max(timings),'samples_ms':timings,
                             'device':torch.cuda.get_device_name() if gpu else args.device,
                             'torch':torch.__version__,'rfdetr':importlib.metadata.version('rfdetr'),
                             'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20 if gpu else None,
                             'includes':'RGB preprocessing, model forward, output conversion; excludes JPEG decode and model load',
                             'protocol':'same source image repeated, batch 1; unoptimized RF-DETR predict'}
    output=Path(args.output)
    output.mkdir(parents=True,exist_ok=True)
    (output/'observations.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    preview=image.copy()
    preview.thumbnail((1200,1200))
    draw=ImageDraw.Draw(preview)
    for d in detections:
        x1,y1,x2,y2=d.bbox
        draw.rectangle((x1*preview.width,y1*preview.height,x2*preview.width,y2*preview.height),outline='lime',width=2)
    preview.save(output/'products.jpg')
    print(json.dumps({'detections':len(detections),'inference_ms':elapsed,
                      'benchmark':result.get('benchmark'),'output':str(output.resolve())},indent=2))


if __name__=='__main__': main()
