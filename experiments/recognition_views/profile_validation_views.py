"""Compute-only view cost on a validation photo; no test candidate evaluation."""
import json
import time
from pathlib import Path
from statistics import median

import numpy as np
import torch
from PIL import Image

from shelf_audit.sku_projection import load_sku_encoder
from shelf_audit.sku_query import QUERY_METHODS,query_views,encode_query_views
from shelf_audit.sku_retrieval import SKUGallery,file_sha
from shelf_audit.image_postprocess import suppress_predictions
from .protocol import PROTOCOL


def run():
    encoder=load_sku_encoder('runs/sku-adaptation/artifacts/encoder','cuda')
    gallery,_=SKUGallery.load('runs/sku-adaptation/artifacts/gallery_open',encoder.encoder_id)
    torch.set_float32_matmul_precision('highest'); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    examples=json.loads(Path('runs/image-pipeline/artifacts/examples.json').read_text())
    example=next(r for r in examples if r['file']=='validation_hard.jpg')
    path=Path('runs/image-pipeline/artifacts/examples')/example['file']
    if file_sha(path)!=example['sha256']: raise ValueError('Validation photo lineage differs')
    with Image.open(path) as source: photo=source.convert('RGB')
    products,_=suppress_predictions(example['scene']['predictions'],PROTOCOL['geometry'])
    rows={}
    for method in QUERY_METHODS:
        queries=[query_views(photo,p['bbox'],method)[0] for p in products]
        for _ in range(3): gallery.rank(encode_query_views(encoder,queries))
        times=[]
        for _ in range(10):
            torch.cuda.synchronize(); start=time.perf_counter()
            gallery.rank(encode_query_views(encoder,queries)); torch.cuda.synchronize()
            times.append((time.perf_counter()-start)*1000)
        rows[method]={'products':len(products),'encoder_views':sum(len(q) for q in queries),
            'median_ms':median(times),'p95_ms':float(np.percentile(times,95)),'samples_ms':times}
    output={'split':'validation','photo_sha256':file_sha(path),'representation':'existing adapted projection',
        'measure':'view preprocessing, encoding/projection, CPU gallery retrieval; excludes view image generation and detector',
        'rows':rows,'warmups':3,'repeats':10,'torch':torch.__version__,'gpu':torch.cuda.get_device_name(),
        'scope':'Validation-photo compute profiling only; no candidate test metrics, gate fitting or selection changes.'}
    target=Path('runs/recognition-views-local'); target.mkdir(exist_ok=True)
    (target/'validation-view-cost.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
    print(json.dumps(dict(output,rows={name:{k:v for k,v in row.items() if k!='samples_ms'} for name,row in rows.items()}),indent=2))


if __name__=='__main__': run()
