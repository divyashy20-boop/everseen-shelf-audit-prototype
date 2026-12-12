"""Verify all validation candidates from raw saved feature views, then selected test."""
import json
from pathlib import Path

import numpy as np

from shelf_audit.image_evaluation import evaluate_scenes
from shelf_audit.image_postprocess import suppress_predictions,decide_identity,load_postprocess_policy
from shelf_audit.sku_query import aggregate_features,query_views
from shelf_audit.sku_projection import load_projection,project_vectors
from shelf_audit.sku_retrieval import SKUGallery,file_sha
from shelf_audit.recognition_selection import calibrate_scene_identity,choose_recognition_candidate
from experiments.image_pipeline.verify_results import compare
from .protocol import PROTOCOL,CANDIDATES,IDENTITIES


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def compare_ranked_scenes(actual,expected,label):
    """CPU BLAS/projection replay: fixed 1e-5 score tolerance, exact decisions.

    Geometry, scene truth, SKU/rejection and candidate ordering remain strict.
    This tolerance is declared before any downloaded comparison is inspected.
    """
    if len(actual)!=len(expected): raise ValueError(f'{label}: scene count differs')
    maximum=0.
    for first,second in zip(actual,expected):
        compare({k:v for k,v in first.items() if k!='predictions'},
                {k:v for k,v in second.items() if k!='predictions'},label)
        if len(first['predictions'])!=len(second['predictions']): raise ValueError(f'{label}: prediction count differs')
        for a,b in zip(first['predictions'],second['predictions']):
            for key in ('similarity','margin'):
                difference=abs(a[key]-b[key]); maximum=max(maximum,difference)
                if difference>1e-5: raise ValueError(f'{label}: ranking score tolerance exceeded')
            if [r[0] for r in a['candidates']]!=[r[0] for r in b['candidates']]:
                raise ValueError(f'{label}: candidate ordering differs')
            for (_,left),(_,right) in zip(a['candidates'],b['candidates']):
                difference=abs(left-right); maximum=max(maximum,difference)
                if difference>1e-5: raise ValueError(f'{label}: candidate score tolerance exceeded')
            compare({k:v for k,v in a.items() if k not in ('similarity','margin','candidates')},
                    {k:v for k,v in b.items() if k not in ('similarity','margin','candidates')},label)
    return maximum


def pool(features,method):
    indexes={'tight':[0],'context10':[1],'rotations4':[0,3,4,5],'scales3':[0,1,2]}[method]
    return np.stack([aggregate_features(r[indexes]) for r in features])


def rankings_to_scenes(scenes,rankings,method=None):
    result=[]; at=0
    for scene in scenes:
        predictions=[]
        for original in scene['predictions']:
            record=dict(original,**SKUGallery.decide(rankings[at],{'threshold':-1,'margin':0})); at+=1
            if method:
                indexes={'tight':[0],'context10':[1],'rotations4':[0,3,4,5],'scales3':[0,1,2]}[method]
                record['query_view_metadata']=[original['query_view_metadata'][i] for i in indexes]
            predictions.append(record)
        result.append(dict(scene,predictions=predictions))
    if at!=len(rankings): raise ValueError('Ranking geometry count differs')
    return result


def run():
    import torch
    from PIL import Image
    root=Path('runs/recognition-views/artifacts'); source=Path('runs/image-pipeline/artifacts')
    previous=Path('runs/sku-adaptation/artifacts')
    results=read(root/'results.json'); selection=read(root/'selection.json'); manifest=read(root/'data_manifest.json')
    compare(read(root/'protocol.json'),PROTOCOL,'predeclared protocol')
    compare(manifest,read(source/'data_manifest.json'),'frozen membership')
    for filename,key in [('selection.json','selection_sha256')]:
        if file_sha(root/filename)!=results[key]: raise ValueError('Frozen selection changed')
    for filename,key in [('validation_comparison.json','validation_comparison_sha256'),('protocol.json','protocol_sha256')]:
        if file_sha(root/filename)!=selection[key]: raise ValueError('Comparison/protocol changed')
    for split,sha in selection['source_scene_sha256'].items():
        if file_sha(source/f'{split}_scenes.json')!=sha: raise ValueError('Original frozen scene cache changed')
    known=set(manifest['known']); base_id=results['base_encoder_id']; adapted_id=results['adapted_encoder_id']
    raw,raw_meta=SKUGallery.load(root/'gallery_base',base_id)
    adapted,adapted_meta=SKUGallery.load(previous/'gallery_open',adapted_id)
    compare(raw_meta['records'],adapted_meta['records'],'reference rows')
    if len(raw.skus)!=20480 or set(raw.classes)!=known or any(r['split']!='train' or r['sku'] not in known for r in raw_meta['records']):
        raise ValueError('Raw gallery fitted/reference cohort differs')
    head,meta=load_projection(previous/'encoder',base_id,'cpu')
    gallery_drift=float(np.max(np.abs(project_vectors(head,raw.embeddings,device='cpu')-adapted.embeddings)))
    if gallery_drift>1e-4: raise ValueError('Raw gallery projection differs from frozen catalog')
    with np.load(root/'validation_feature_views.npz',allow_pickle=False) as cache: base=cache['base']
    if base.shape[1:]!=(6,384) or not np.isfinite(base).all(): raise ValueError('Invalid saved validation feature geometry')
    projected=project_vectors(head,base.reshape(-1,384),device='cpu').reshape(len(base),6,128)
    galleries={'base':raw,'adapted':adapted}; original_validation=read(root/'validation_geometry.json')
    if sum(len(s['predictions']) for s in original_validation)!=len(base): raise ValueError('Raw validation feature count differs')
    saved_details=read(root/'validation_comparison.json'); details={}; candidates={}
    for candidate in CANDIDATES:
        name=candidate['name']; rep=candidate['representation']; method=candidate['query_method']
        ranks=galleries[rep].rank(pool(projected if rep=='adapted' else base,method))
        scenes=rankings_to_scenes(original_validation,ranks,method)
        calibration=calibrate_scene_identity(scenes,known,manifest['unknown_validation'],IDENTITIES)
        details[name]={'split':'validation','view_count':candidate['view_count'],'candidate':candidate,'calibration':calibration}
        compare(details[name],saved_details[name],f'candidate/{name}')
        candidates[name]=scenes
    selected=choose_recognition_candidate(details,[r['name'] for r in CANDIDATES])
    if selected!=selection['selected'] or not selection['selected_before_test']: raise ValueError('Validation selection differs')
    winner=details[selected]['calibration']['winner']; compare(winner['policy'],selection['identity'],'identity gate')
    compare(details[selected]['candidate'],selection['candidate'],'representation/query candidate')
    selected_gallery=galleries[selection['candidate']['representation']]
    selected_meta=raw_meta if selection['candidate']['representation']=='base' else adapted_meta
    frozen=read(source/'results.json')
    load_postprocess_policy(root/'selection.json',frozen['detector_sha256'],selected_gallery.encoder_id,selected_meta['sha256'],.2)
    expected_val=[dict(s,predictions=[decide_identity(r,selection['identity']) for r in s['predictions']]) for s in candidates[selected]]
    validation_score_drift=compare_ranked_scenes(expected_val,read(root/'validation_scenes.json'),'selected validation outputs')
    compare(evaluate_scenes(expected_val,known,manifest['unknown_validation'],.2),results['validation'],'validation metrics')
    saved_test=read(root/'test_scenes.json')
    with np.load(root/'selected_test_embeddings.npz',allow_pickle=False) as cache: features=cache['test']
    replay=rankings_to_scenes(saved_test,selected_gallery.rank(features))
    replay=[dict(s,predictions=[decide_identity(r,selection['identity']) for r in s['predictions']]) for s in replay]
    test_score_drift=compare_ranked_scenes(replay,saved_test,'selected test outputs')
    compare(evaluate_scenes(saved_test,known,manifest['unknown_test'],.2),results['test'],'test metrics')
    for level in ('easy','medium','hard'):
        compare(evaluate_scenes([s for s in saved_test if s['level']==level],known,manifest['unknown_test'],.2),results['by_level'][level],'test clutter')
    hashes=read(root/'source_image_hashes.json'); old_train=read(previous/'source_image_hashes.json')
    checked=0; prediction_count=0
    for split,scenes in [('validation',original_validation),('test',saved_test)]:
        originals=read(source/f'{split}_scenes.json')
        if len(scenes)!=len(originals): raise ValueError('Scene membership differs')
        for original,scene in zip(originals,scenes):
            for key in ('image','image_id','split','level','width','height','source_image_sha256','truth'):
                compare(scene[key],original[key],'original scene truth/provenance')
            source_split='val' if split=='validation' else 'test'
            if hashes[f'{source_split}/{scene["image"]}']!=scene['source_image_sha256']: raise ValueError('Scene photo hash differs')
            kept,removed=suppress_predictions(original['predictions'],selection['geometry'])
            compare(scene['suppressed_predictions'],removed,'suppression evidence')
            if len(kept)!=len(scene['predictions']): raise ValueError('Kept geometry differs')
            blank=Image.new('RGB',(scene['width'],scene['height']))
            for old,pred in zip(kept,scene['predictions']):
                for key in ('bbox','confidence','crop_pixel_xyxy','source_prediction_index','raw_detector_confidence'):
                    compare(pred[key],old[key],'kept detector geometry')
                if split=='validation':
                    _,rot=query_views(blank,pred['bbox'],'rotations4'); _,scales=query_views(blank,pred['bbox'],'scales3')
                    metadata=[rot[0],scales[1],scales[2],*rot[1:]]
                else: _,metadata=query_views(blank,pred['bbox'],selection['query_method'])
                compare(pred['query_view_metadata'],metadata,'original-coordinate query views')
                prediction_count+=1
            checked+=1
    for key,sha in hashes.items():
        if key.startswith('train/') and old_train[key]!=sha: raise ValueError('Training reference photo hash differs')
    output={'passed':True,'validation_candidates_recomputed':len(details),'identity_grid_points_each':len(IDENTITIES),
        'selected_test_metrics_decisions_reproduced':True,'original_scene_truth_preserved':True,
        'scene_photos_verified':checked,'query_geometry_records_verified':prediction_count,
        'raw_reference_rows':len(raw.skus),'raw_reference_projected_max_abs_difference':gallery_drift,
        'ranking_replay_abs_tolerance':1e-5,'validation_ranking_max_abs_difference':validation_score_drift,
        'test_ranking_max_abs_difference':test_score_drift,'exact_identity_rejection_and_top5_ordering':True,
        'model_gallery_and_selection_hashes_verified':True,'torch':torch.__version__,
        'scope':'Recomputed all validation candidates from saved base view features with CPU projection; selected test only. Original annotation lineage relies on the previous independently pinned archive audit; new scene/reference hashes match that frozen history.'}
    (root.parent/'verification.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
    print(json.dumps(output,indent=2))


if __name__=='__main__': run()
