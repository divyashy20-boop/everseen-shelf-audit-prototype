"""Verified, offline crop recognition or recognition of saved detector observations."""
import argparse
import json
from pathlib import Path
import statistics
import time

from .sku_retrieval import SKUGallery, file_sha


def detection_crops(image, observations, source_sha):
    """Reject stale/wrong-image boxes before invoking the encoder."""
    from .domain import Detection
    from .rpc_data import rpc_crop
    if observations.get('source_image_sha256') != source_sha:
        raise ValueError('Detector observations refer to a different image')
    if (observations.get('width'), observations.get('height')) != image.size:
        raise ValueError('Detector observation dimensions differ from image')
    records=[]; crops=[]
    for raw in observations['detections']:
        d=Detection(**raw)
        x1,y1,x2,y2=d.bbox
        crop,pixels=rpc_crop(image,[x1*image.width,y1*image.height,
                                     (x2-x1)*image.width,(y2-y1)*image.height])
        records.append({'bbox':list(d.bbox),'confidence':d.confidence,'angle':d.angle,
                        'crop_pixel_xyxy':pixels})
        crops.append(crop)
    return crops,records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--crop',help='One already-cropped product image')
    source.add_argument('--image',help='Original image matching --detections')
    parser.add_argument('--detections',help='observations.json from image_audit')
    parser.add_argument('--bundle',required=True,help='Verified local encoder directory')
    parser.add_argument('--gallery',required=True,help='Gallery with validation-frozen rejection policy')
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--batch-size',type=int,default=32)
    parser.add_argument('--output',default='runs/sku-recognition')
    parser.add_argument('--benchmark-runs',type=int,default=0)
    parser.add_argument('--warmup',type=int,default=5)
    args=parser.parse_args()
    if bool(args.image) != bool(args.detections):
        parser.error('--image requires --detections; --crop cannot use --detections')
    if args.batch_size < 1 or args.benchmark_runs < 0 or args.warmup < 0:
        parser.error('Batch size must be positive; benchmark counts must be nonnegative')
    import numpy as np
    import torch
    from PIL import Image
    from .sku_projection import load_sku_encoder
    image_path=Path(args.crop or args.image)
    source_sha=file_sha(image_path)
    with Image.open(image_path) as handle:
        image=handle.convert('RGB')
    source_observations=None
    if args.image:
        source_observations=json.loads(Path(args.detections).read_text(encoding='utf-8-sig'))
        crops,records=detection_crops(image,source_observations,source_sha)
    else:
        crops=[image]; records=[{'crop_pixel_xyxy':[0,0,image.width,image.height]}]
    start=time.perf_counter()
    encoder=load_sku_encoder(args.bundle,args.device)
    gallery,meta=SKUGallery.load(args.gallery,encoder.encoder_id)
    gpu=args.device.startswith('cuda')
    if gpu: torch.cuda.synchronize()
    load_ms=(time.perf_counter()-start)*1000

    def recognize():
        ranks=[]
        for at in range(0,len(crops),args.batch_size):
            ranks.extend(gallery.rank(encoder.encode(crops[at:at+args.batch_size])))
        return [SKUGallery.decide(r,meta['policy']) for r in ranks]

    start=time.perf_counter(); decisions=recognize()
    if gpu: torch.cuda.synchronize()
    first_ms=(time.perf_counter()-start)*1000
    result={'source_image':str(image_path.resolve()),'source_image_sha256':source_sha,
            'width':image.width,'height':image.height,'encoder_id':encoder.encoder_id,
            'gallery_sha256':meta['sha256'],'policy':meta['policy'],
            'gallery_classes':len(gallery.classes),'gallery_references':len(gallery.skus),
            'encoder_load_ms':load_ms,'first_recognition_ms':first_ms,
            'products':[dict(r,**d) for r,d in zip(records,decisions)],
            'status':'single-image SKU hypotheses only; similarity is not probability; no operational alerts'}
    if source_observations is not None:
        result['detector_observations_sha256']=file_sha(args.detections)
        result['checkpoint_sha256']=source_observations.get('checkpoint_sha256')
        result['detections']=[{'bbox':r['bbox'],'confidence':r['confidence'],'angle':r['angle'],
                               'sku':d['sku']} for r,d in zip(records,decisions)]
    if args.benchmark_runs and crops:
        for _ in range(args.warmup): recognize()
        if gpu:
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        timings=[]
        for _ in range(args.benchmark_runs):
            start=time.perf_counter(); recognize()
            if gpu: torch.cuda.synchronize()
            timings.append((time.perf_counter()-start)*1000)
        result['benchmark']={'warmup_runs':args.warmup,'measured_runs':args.benchmark_runs,
            'products_per_run':len(crops),'batch_size':args.batch_size,
            'p50_ms':statistics.median(timings),'p95_ms':float(np.percentile(timings,95)),
            'samples_ms':timings,'device':torch.cuda.get_device_name() if gpu else args.device,
            'torch':torch.__version__,'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20 if gpu else None,
            'includes':'preprocessing, encoder, transfer, exact gallery search and rejection; excludes disk decode, crop construction and model load',
            'protocol':'same crops repeated, frozen FP32 DINOv2 ViT-S/14 at 224, optional verified metric projection'}
    output=Path(args.output); output.mkdir(parents=True,exist_ok=True)
    (output/'recognition.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({'products':len(crops),'accepted':sum(d['sku'] is not None for d in decisions),
                      'benchmark':result.get('benchmark'),'output':str(output.resolve())},indent=2))


if __name__=='__main__': main()
