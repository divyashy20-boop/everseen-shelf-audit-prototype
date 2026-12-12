"""Actual selected recognition views on original photos and local full-pipeline timing."""
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch
from PIL import Image

from shelf_audit.domain import iou
from shelf_audit.image_pipeline import ImagePipeline
from shelf_audit.image_postprocess import load_postprocess_policy
from shelf_audit.sku_query import query_views,encode_query_views
from shelf_audit.sku_projection import load_sku_encoder
from shelf_audit.sku_retrieval import SKUGallery,file_sha
from shelf_audit.vision import RFDETRDetector


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def selected_paths(selection):
    representation=selection['candidate']['representation']
    return (Path('runs/sku-adaptation/artifacts/encoder') if representation=='adapted' else Path('runs/sku-adaptation/artifacts/encoder/base'),
            Path('runs/sku-adaptation/artifacts/gallery_open') if representation=='adapted' else Path('runs/recognition-views/artifacts/gallery_base'))


def run():
    root=Path('runs/recognition-views/artifacts'); output=Path('runs/recognition-views-local'); output.mkdir(exist_ok=True)
    selection=read(root/'selection.json'); bundle,gallery_path=selected_paths(selection)
    encoder=load_sku_encoder(bundle,'cuda'); gallery,meta=SKUGallery.load(gallery_path,encoder.encoder_id)
    checkpoint=Path('runs/resolution-comparison/artifacts/detector_research.pth')
    load_postprocess_policy(root/'selection.json',file_sha(checkpoint),encoder.encoder_id,meta['sha256'],.2)
    # Establish the same explicit precision contract after all model imports.
    detector=RFDETRDetector(checkpoint,'runs/resolution-comparison/artifacts/checkpoint.json',.2,'cuda')
    selected=ImagePipeline(detector,encoder,gallery,meta['policy'],device='cuda',postprocess=selection)
    old_encoder=load_sku_encoder('runs/sku-adaptation/artifacts/encoder','cuda')
    old_gallery,old_meta=SKUGallery.load('runs/sku-adaptation/artifacts/gallery_open',old_encoder.encoder_id)
    old_selection=read('runs/image-postprocess/selection.json')
    prior=ImagePipeline(detector,old_encoder,old_gallery,old_meta['policy'],device='cuda',postprocess=old_selection)
    scenes=read(root/'test_scenes.json'); examples=read('runs/image-pipeline/artifacts/examples.json')
    photos=[]; images={}
    for level in ('easy','medium','hard'):
        example=next(r for r in examples if r['file']==f'test_{level}.jpg')
        scene=next(s for s in scenes if s['image_id']==example['scene']['image_id'])
        path=Path('runs/image-pipeline/artifacts/examples')/example['file']
        if file_sha(path)!=scene['source_image_sha256']: raise ValueError('Local original photo hash differs')
        with Image.open(path) as handle: image=handle.convert('RGB')
        images[level]=image
        # Isolate recognition parity on exact cloud-cached boxes before full local detector inference.
        queries=[query_views(image,r['bbox'],selection['query_method'])[0] for r in scene['predictions']]
        vectors=encode_query_views(encoder,queries) if queries else np.empty((0,gallery.embeddings.shape[1]))
        from shelf_audit.image_postprocess import decide_identity
        decisions=[]
        for record,rank in zip(scene['predictions'],gallery.rank(vectors) if len(vectors) else []):
            decision=decide_identity(dict(record,**SKUGallery.decide(rank,{'threshold':-1,'margin':0})),selection['identity'])
            if (decision['sku'],decision['reason'])!=(record['sku'],record['reason']): raise ValueError('Selected exact-crop cloud/local identity differs')
            if abs(decision['similarity']-record['similarity'])>.001 or abs(decision['margin']-record['margin'])>.001:
                raise ValueError('Selected exact-crop cloud/local similarity tolerance exceeded')
            decisions.append(decision)
        actual=selected.predict(image); available=set(range(len(scene['predictions']))); full_match=0
        for record in actual['predictions']:
            best=max(available,key=lambda i:iou(record['bbox'],scene['predictions'][i]['bbox'])) if available else None
            if best is None or iou(record['bbox'],scene['predictions'][best]['bbox'])<.999:
                raise ValueError('Full local selected detection geometry differs')
            available.remove(best); expected=scene['predictions'][best]
            if record['query_view_metadata']!=expected['query_view_metadata']:
                raise ValueError('Full local selected crop-view coordinates differ')
            if (record['sku'],record['reason'])!=(expected['sku'],expected['reason']): raise ValueError('Full local selected identity differs')
            full_match+=1
        if available: raise ValueError('Selected cloud geometry missing locally')
        photos.append({'level':level,'exact_crop_identity_decisions_verified':len(decisions),'full_local_boxes_decisions_verified':full_match,
            'accepted':sum(r['sku'] is not None for r in actual['predictions']),
            'max_exact_crop_similarity_difference':max((abs(a['similarity']-b['similarity']) for a,b in zip(decisions,scene['predictions'])),default=0.)})
        (output/f'test_{level}-pipeline.json').write_text(json.dumps(actual,indent=2),encoding='utf-8')
    image=images['hard']
    for _ in range(5): prior.predict(image); selected.predict(image)
    torch.cuda.reset_peak_memory_stats(); samples={'prior_quality':[],'selected_recognition':[]}
    for repeat in range(20):
        items=[('prior_quality',prior),('selected_recognition',selected)]
        if repeat%2: items.reverse()
        for name,pipeline in items: samples[name].append(pipeline.predict(image)['timing'])
    timing={name:{'median_pipeline_ms':median(r['pipeline_ms'] for r in rows),
        'p95_pipeline_ms':float(np.percentile([r['pipeline_ms'] for r in rows],95)),
        'crop_count':rows[0]['crop_count'],'encoder_view_count':rows[0]['encoder_view_count'],'samples':rows} for name,rows in samples.items()}
    result={'functional_parity_passed':True,'selected':selection['selected'],'photos':photos,'paired_hard_photo':timing,
        'selection_sha256':file_sha(root/'selection.json'),'bundle':str(bundle),'gallery':str(gallery_path),
        'torch':torch.__version__,'gpu':torch.cuda.get_device_name(),'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
        'tolerances':{'similarity_abs':.001,'margin_abs':.001,'box_iou':.999,'identical_view_pixel_coordinates_and_decisions':True},
        'scope':'Three original local/cloud photo cases, selected model only. Original cross-runtime detector-score issue remains unresolved. Matched FP32 paired timing, five warmups/20 alternating repeats; no camera capacity claim.'}
    (output/'runtime.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(dict(result,paired_hard_photo={name:{k:v for k,v in row.items() if k!='samples'} for name,row in timing.items()}),indent=2))


if __name__=='__main__': run()
