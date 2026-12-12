"""Frozen two-photo GP diagnostic; uncalibrated identities always rejected."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from shelf_audit.sku_encoder import DINOEncoder
from shelf_audit.sku_retrieval import SKUGallery,file_sha
from shelf_audit.vision import RFDETRDetector
from shelf_audit.image_pipeline import ImagePipeline
from shelf_audit.image_evaluation import match_predictions
from .run_gp180 import pinned,sha
from .fetch_gp180 import save

PLAN={'schema_version':1,'detector_checkpoint':'runs/resolution-comparison/artifacts/detector_research.pth',
      'detector_metadata':'runs/resolution-comparison/artifacts/checkpoint.json',
      'encoder_bundle':'runs/sku-encoder-local','detector_threshold':.2,
      'geometry':{'method':'hard','iou_threshold':.4,'score_floor':.2},'matching_iou':.5,
      'query_method':'tight','sku_policy':{'reject_all':True},
      'gallery_scope':'Nine studio references selected from independently published expected assortment; all labelled queries known, no unknown calibration pool',
      'out_of_image_oracle_queries':'exclude explicitly; leave original detection ground truth untouched',
      'scope':'Two-photo closed-gallery diagnostic; no GP-calibrated identity acceptance, order/stockout evaluation or operating alerts'}


def run(images,review,output,plan_path):
    images,review,output=map(Path,(images,review,output));plan_path=Path(plan_path)
    plan=json.loads(plan_path.read_text(encoding='utf-8'))
    if plan!=PLAN:raise ValueError('Baseline differs from predeclared plan')
    if output.exists():raise ValueError('Preserve prior baseline')
    manifest=json.loads((images/'manifest.json').read_text(encoding='utf-8'))
    review_manifest=json.loads((review/'review.json').read_text(encoding='utf-8'))
    if review_manifest['images_manifest_sha256']!=sha(images/'manifest.json'):raise ValueError('Review image binding differs')
    refs=sorted([m for m in manifest['images'] if m['role']=='reference'],key=lambda r:r['name'])
    reference_paths=[pinned(images,m) for m in refs]
    for scene in review_manifest['scenes']:
        if file_sha(scene['source_image'])!=scene['source_image_sha256']:raise ValueError('Shelf bytes changed')
    output.mkdir(parents=True);save(output/'predeclared-plan.json',plan)
    import torch
    torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    encoder=DINOEncoder(plan['encoder_bundle'],'cuda')
    reference_embeddings=encoder.encode([Image.open(p).convert('RGB') for p in reference_paths])
    labels=['gp180:'+r['name'].removeprefix('Training/') for r in refs]
    gallery=SKUGallery(reference_embeddings,labels,encoder.encoder_id)
    gallery.save(output/'gallery',refs,plan['sku_policy'])
    np.save(output/'reference_embeddings.npy',reference_embeddings)
    detector=RFDETRDetector(plan['detector_checkpoint'],plan['detector_metadata'],plan['detector_threshold'],'cuda')
    post={'geometry':plan['geometry'],'identity':{'min_detector_confidence':.3,'sku_policy':plan['sku_policy']}}
    pipeline=ImagePipeline(detector,encoder,gallery,plan['sku_policy'],device='cuda',postprocess=post)
    pins={'checkpoint_sha256':file_sha(plan['detector_checkpoint']),'encoder_id':encoder.encoder_id,
          'gallery_sha256':file_sha(output/'gallery/gallery.npz'),'plan_sha256':sha(plan_path),
          'images_manifest_sha256':sha(images/'manifest.json'),'review_manifest_sha256':sha(review/'review.json')}
    reports=[]
    for scene in review_manifest['scenes']:
        folder=output/scene['case'];folder.mkdir();image=Image.open(scene['source_image']).convert('RGB')
        result=pipeline.predict(image);save(folder/'pipeline.json',result)
        # Re-encode saved detector crops so every diagnostic ranking can be replayed offline.
        crops=[image.crop(tuple(r['crop_pixel_xyxy'])) for r in result['predictions']]
        vectors=np.concatenate([encoder.encode(crops[i:i+32]) for i in range(0,len(crops),32)]) if crops else np.empty((0,384),dtype=np.float32)
        np.save(folder/'detected_embeddings.npy',vectors)
        ranks=gallery.rank(vectors) if len(vectors) else []
        for r,saved in zip(ranks,result['predictions']):
            if r['candidates'][0][0]!=saved['candidates'][0][0] or abs(r['best_score']-saved['similarity'])>1e-5:
                raise ValueError('Repeated encoder ranking differs')
        truth=[{'annotation_id':a['row'],'bbox':[a['pixel_xyxy'][0]/image.width,a['pixel_xyxy'][1]/image.height,
                 a['pixel_xyxy'][2]/image.width,a['pixel_xyxy'][3]/image.height],'sku':a['sku']} for a in scene['annotations']]
        matches,missed=match_predictions(result['predictions'],truth,plan['detector_threshold'],plan['matching_iou'])
        eligible=[a for a in scene['annotations'] if a['oracle_query_eligible']]
        oracle=encoder.encode([image.crop(tuple(a['pixel_xyxy'])) for a in eligible])
        np.save(folder/'oracle_embeddings.npy',oracle);oracle_ranks=gallery.rank(oracle)
        oracle_records=[{'row':a['row'],'truth_sku':a['sku'],'rank':r} for a,r in zip(eligible,oracle_ranks)]
        save(folder/'oracle_rankings.json',oracle_records)
        matched=[m for m in matches if m['truth'] is not None]
        closed_correct=sum(ranks[m['prediction']]['candidates'][0][0]==truth[m['truth']]['sku'] for m in matched)
        oracle_correct=sum(r['rank']['candidates'][0][0]==r['truth_sku'] for r in oracle_records)
        report={'case':scene['case'],'size':list(image.size),'truth':truth,'matches':matches,'missed_truth':missed,
                'predictions':len(matches),'raw_predictions':result['raw_detector_count'],'matched':len(matched),
                'detection_precision':len(matched)/len(matches) if matches else None,'detection_recall':len(matched)/len(truth),
                'matched_closed_top1_correct':closed_correct,'matched_closed_top1_accuracy':closed_correct/len(matched) if matched else None,
                'closed_correct_per_all_truth':closed_correct/len(truth),'oracle_eligible':len(eligible),
                'oracle_closed_top1_correct':oracle_correct,'oracle_closed_top1_accuracy':oracle_correct/len(eligible),
                'oracle_excluded_rows':[a['row'] for a in scene['annotations'] if not a['oracle_query_eligible']],
                'accepted_identities':sum(r['sku'] is not None for r in result['predictions']),
                'operational_events':[],'timing':result['timing'],'pins':pins,'scope':plan['scope']}
        save(folder/'report.json',report);reports.append(report)
        preview=image.copy();preview.thumbnail((1100,1100));draw=ImageDraw.Draw(preview)
        for r in result['predictions']:
            x1,y1,x2,y2=r['bbox'];draw.rectangle((x1*preview.width,y1*preview.height,x2*preview.width,y2*preview.height),outline='#ffb000',width=3)
        preview.save(folder/'detector-preview.png');print(json.dumps({'case':scene['case'],'matched':len(matched),'truth':len(truth),'closed_correct':closed_correct,'oracle_correct':oracle_correct,'oracle_eligible':len(eligible)}),flush=True)
    summary={'scope':plan['scope'],'photos':len(reports),'truth_rows':sum(len(r['truth']) for r in reports),
             'predictions':sum(r['predictions'] for r in reports),'matched':sum(r['matched'] for r in reports),
             'matched_closed_top1_correct':sum(r['matched_closed_top1_correct'] for r in reports),
             'oracle_eligible':sum(r['oracle_eligible'] for r in reports),'oracle_closed_top1_correct':sum(r['oracle_closed_top1_correct'] for r in reports),
             'accepted_identities':sum(r['accepted_identities'] for r in reports),'operational_events':0,'pins':pins,
             'unknown_rejection_validated':False,'camera_geometry_calibrated':False,'cases':[r['case'] for r in reports]}
    save(output/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--images',default='runs/gp180-images-v1');p.add_argument('--review',default='runs/gp180-image-review-v1')
    p.add_argument('--output',default='runs/gp180-neural-v1');p.add_argument('--plan',default='runs/gp180-neural-plan-v1.json')
    a=p.parse_args();run(a.images,a.review,a.output,a.plan)
