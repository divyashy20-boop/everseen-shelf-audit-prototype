"""Actual same-runtime integration and paired timing on original local photos."""
import json
from pathlib import Path
from statistics import median

from PIL import Image
import numpy as np
import torch

from shelf_audit.domain import iou
from shelf_audit.image_pipeline import ImagePipeline
from shelf_audit.image_postprocess import postprocess_scene,load_postprocess_policy
from shelf_audit.sku_projection import load_sku_encoder
from shelf_audit.sku_retrieval import SKUGallery,file_sha
from shelf_audit.vision import RFDETRDetector


def run():
    output=Path('runs/image-postprocess-local'); output.mkdir(exist_ok=True)
    selection_path=Path('runs/image-postprocess/selection.json')
    checkpoint=Path('runs/resolution-comparison/artifacts/detector_research.pth')
    encoder=load_sku_encoder('runs/sku-adaptation/artifacts/encoder','cuda')
    gallery,meta=SKUGallery.load('runs/sku-adaptation/artifacts/gallery_open',encoder.encoder_id)
    selection=load_postprocess_policy(selection_path,file_sha(checkpoint),encoder.encoder_id,meta['sha256'],.2)
    detector=RFDETRDetector(checkpoint,'runs/resolution-comparison/artifacts/checkpoint.json',.2,'cuda')
    baseline=ImagePipeline(detector,encoder,gallery,meta['policy'],device='cuda')
    selected=ImagePipeline(detector,encoder,gallery,meta['policy'],device='cuda',postprocess=selection)
    parity=[]; images={}
    for level in ('easy','medium','hard'):
        path=Path(f'runs/image-pipeline/artifacts/examples/test_{level}.jpg')
        with Image.open(path) as photo: images[level]=photo.convert('RGB')
        original=baseline.predict(images[level]); actual=selected.predict(images[level])
        expected=postprocess_scene(original,selection['geometry'],selection['identity'])
        if len(actual['predictions'])!=len(expected['predictions']): raise ValueError('Replay/live kept count differs')
        max_similarity=0.; max_confidence=0.
        for current,replayed in zip(actual['predictions'],expected['predictions']):
            if iou(current['bbox'],replayed['bbox'])<.9999 or current['crop_pixel_xyxy']!=replayed['crop_pixel_xyxy']:
                raise ValueError('Replay/live geometry differs')
            if (current['sku'],current['reason'])!=(replayed['sku'],replayed['reason']):
                raise ValueError('Replay/live identity decision differs')
            max_similarity=max(max_similarity,abs(current['similarity']-replayed['similarity']))
            max_confidence=max(max_confidence,abs(current['confidence']-replayed['confidence']))
        if max_similarity>1e-5 or max_confidence>1e-5: raise ValueError('Same-runtime replay tolerance exceeded')
        parity.append({'level':level,'original_image_sha256':file_sha(path),
            'raw_detections':len(original['predictions']),'kept_detections':len(actual['predictions']),
            'accepted_before':sum(r['sku'] is not None for r in original['predictions']),
            'accepted_after':sum(r['sku'] is not None for r in actual['predictions']),
            'max_similarity_difference':max_similarity,'max_detector_confidence_difference':max_confidence})
        (output/f'test_{level}-pipeline.json').write_text(json.dumps(actual,indent=2),encoding='utf-8')
    photo=images['hard']
    for _ in range(5): baseline.predict(photo); selected.predict(photo)
    torch.cuda.reset_peak_memory_stats(); samples={'baseline':[],'selected':[]}
    for repeat in range(20):
        # Alternate order to reduce systematic thermal/order effects.
        for name,pipeline in ([('baseline',baseline),('selected',selected)] if repeat%2==0 else [('selected',selected),('baseline',baseline)]):
            samples[name].append(pipeline.predict(photo)['timing'])
    stats={name:{'median_pipeline_ms':median(r['pipeline_ms'] for r in rows),
        'p95_pipeline_ms':float(np.percentile([r['pipeline_ms'] for r in rows],95)),
        'median_geometry_substage_ms':median(r['geometry_substage_ms'] for r in rows),
        'crop_count':rows[0]['crop_count'],'samples':rows} for name,rows in samples.items()}
    result={'same_runtime_functional_parity_passed':True,'photos':parity,'paired_hard_photo':stats,
        'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,'warmups_per_profile':5,'repeats_per_profile':20,
        'selection_sha256':file_sha(selection_path),'gpu':torch.cuda.get_device_name(),
        'torch':torch.__version__,'precision':{'matmul':torch.get_float32_matmul_precision(),
            'cuda_matmul_tf32':torch.backends.cuda.matmul.allow_tf32,'cudnn_tf32':torch.backends.cudnn.allow_tf32},
        'tolerances':{'box_iou_min':.9999,'score_abs':1e-5,'sku_similarity_abs':1e-5,'same_pixel_crop_and_decision':True},
        'scope':'Three actual original photos on one local runtime; distinct from unresolved earlier cloud/local confidence parity. Paired timing includes geometry and SKU crops, excludes disk/model load, not camera capacity.'}
    (output/'runtime.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(dict(result,paired_hard_photo={k:{x:v for x,v in stats[k].items() if x!='samples'} for k in stats}),indent=2))


if __name__=='__main__': run()
