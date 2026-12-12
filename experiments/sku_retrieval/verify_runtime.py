"""Same saved crops/gallery/policy on each GPU; no accuracy tuning."""
import argparse
import json
from pathlib import Path
import statistics
import time

from shelf_audit.sku_projection import load_sku_encoder
from shelf_audit.sku_retrieval import SKUGallery, file_sha


def run(artifacts,output,device='cuda',bundle=None):
    import numpy as np
    import torch
    from PIL import Image
    artifacts=Path(artifacts); output=Path(output)
    examples=json.loads((artifacts/'examples.json').read_text())
    crops=[]
    for example in examples:
        path=artifacts/'examples'/example['file']
        if file_sha(path)!=example['sha256']: raise ValueError('Example crop checksum mismatch')
        with Image.open(path) as image: crops.append(image.convert('RGB'))
    if not crops: raise ValueError('No examples to verify')
    encoder=load_sku_encoder(bundle or artifacts/'encoder',device)
    gallery,meta=SKUGallery.load(artifacts/'gallery_open',encoder.encoder_id)
    actual=gallery.rank(encoder.encode(crops)); drift=[]
    checks=[]
    for example,rank in zip(examples,actual):
        decision=SKUGallery.decide(rank,meta['policy'])
        expected=example['decision']
        difference=abs(decision['similarity']-expected['similarity'])
        drift.append(difference)
        if decision['sku']!=expected['sku'] or decision['reason']!=expected['reason'] or difference>1e-4:
            raise ValueError(f'Cloud/local recognition parity failed: {example["file"]}')
        checks.append({'file':example['file'],'true_sku':example['true_sku'],'expected':expected,
                       'actual':decision,'similarity_difference':difference})
    result={'encoder_id':encoder.encoder_id,'gallery_sha256':meta['sha256'],'policy':meta['policy'],
            'gpu':torch.cuda.get_device_name() if device.startswith('cuda') else device,
            'torch':torch.__version__,'parity_examples':len(crops),'parity_passed':True,
            'max_similarity_difference':max(drift),'parity':checks,'benchmarks':{}}
    for count in (1,32):
        batch=[crops[i%len(crops)] for i in range(count)]
        def predict():
            return [SKUGallery.decide(r,meta['policy']) for r in gallery.rank(encoder.encode(batch))]
        for _ in range(5): predict()
        gpu=device.startswith('cuda')
        if gpu: torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        samples=[]
        for _ in range(20):
            start=time.perf_counter(); predict()
            if gpu: torch.cuda.synchronize()
            samples.append((time.perf_counter()-start)*1000)
        result['benchmarks'][str(count)]={'batch_size':count,'warmup':5,'runs':20,
            'p50_ms':statistics.median(samples),'p95_ms':float(np.percentile(samples,95)),
            'samples_ms':samples,'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20 if gpu else None,
            'includes':'PIL crop preprocessing, frozen FP32 encoder, optional metric projection, device transfer, exact retrieval and rejection',
            'excludes':'image decode, crop construction, model loading, detection, camera scheduling',
            'inputs':'first saved crop for batch 1; saved examples cycled to fill batch 32'}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='parity'},indent=2))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts',required=True); parser.add_argument('--output',required=True)
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args(); run(args.artifacts,args.output,args.device)
