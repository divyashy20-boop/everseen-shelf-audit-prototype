"""Recompute every operating point and check frozen scene/label provenance."""
import json
import hashlib
import math
from pathlib import Path
import zipfile

from shelf_audit.image_evaluation import evaluate_scenes,select_detector_threshold,match_predictions
from shelf_audit.domain import iou
from shelf_audit.sku_retrieval import SKUGallery,file_sha


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def compare(actual,expected,label):
    if isinstance(actual,dict):
        if set(actual)!=set(expected): raise ValueError(f'{label}: keys differ')
        for key,value in actual.items(): compare(value,expected[key],f'{label}/{key}')
    elif isinstance(actual,(int,float)) and not isinstance(actual,bool):
        if expected is None or not math.isclose(actual,expected,abs_tol=1e-9,rel_tol=1e-9):
            raise ValueError(f'{label}: numeric value differs')
    elif actual!=expected: raise ValueError(f'{label}: value differs')


def run():
    import numpy as np
    root=Path('runs/image-pipeline'); art=root/'artifacts'
    previous=Path('runs/sku-adaptation/artifacts')
    result=read(art/'results.json'); protocol=read(art/'protocol.json'); selection=read(art/'selection.json')
    manifest=read(art/'data_manifest.json'); original=read(previous/'data_manifest.json')
    if manifest!=original: raise ValueError('Frozen catalog/query/scene membership changed')
    if result['status']!='completed' or result['operational_alerts']: raise ValueError('Invalid benchmark status')
    checkpoint=Path('runs/resolution-comparison/artifacts/detector_research.pth')
    if file_sha(checkpoint)!=result['detector_sha256']: raise ValueError('Detector weight lineage differs')
    if protocol['detector']!=read('runs/resolution-comparison/artifacts/checkpoint.json'):
        raise ValueError('Detector metadata differs')
    gallery,meta=SKUGallery.load(previous/'gallery_open',result['sku_encoder_id'])
    if result['gallery_sha256']!=meta['sha256'] or result['sku_policy']!=meta['policy']:
        raise ValueError('SKU catalog/policy differs')
    hashes=read(art/'source_image_hashes.json'); old_hashes=read(previous/'cached_query_source_hashes.json')
    scenes={key:read(art/f'{key}_scenes.json') for key in ('validation','test')}
    with np.load(previous/'selected_embeddings.npz',allow_pickle=False) as vectors:
        oracle={key:{record['annotation_id']:SKUGallery.decide(rank,meta['policy'])
                     for record,rank in zip(manifest[key],gallery.rank(vectors[key]))}
                for key in scenes}
    total_scenes=0
    for key,items in scenes.items():
        split='val' if key=='validation' else 'test'
        frozen={s['id']:s for s in manifest[f'{key}_scenes']}
        with zipfile.ZipFile(f'runs/rpc-source/instances_{split}2019.json.zip') as archive:
            names=[n for n in archive.namelist() if Path(n).name==f'instances_{split}2019.json']
            if len(names)!=1: raise ValueError('Original annotation archive structure differs')
            raw=archive.read(names[0])
        if hashlib.sha256(raw).hexdigest()!=manifest['annotation_sha256'][split]:
            raise ValueError('Independent original annotation hash differs')
        source=json.loads(raw)
        source_annotations={sid:{} for sid in frozen}
        for annotation in source['annotations']:
            if annotation['image_id'] in frozen:
                source_annotations[annotation['image_id']][annotation['id']]=annotation
        if len(items)!=len(frozen) or {s['image_id'] for s in items}!=set(frozen):
            raise ValueError('Scene membership differs')
        ground={r['annotation_id']:r for r in manifest[key]}
        found=set()
        for scene in items:
            total_scenes+=1; expected=frozen[scene['image_id']]
            if scene['image']!=expected['file_name'] or scene['level']!=expected['level'] or (
                    scene['width'],scene['height'])!=(expected['width'],expected['height']):
                raise ValueError('Scene identity/geometry differs')
            identity=f'{split}/{scene["image"]}'
            if hashes[identity]['sha256']!=scene['source_image_sha256']:
                raise ValueError('Saved source image hash differs')
            if identity in old_hashes and hashes[identity]['sha256']!=old_hashes[identity]:
                raise ValueError('Original query photo hash differs')
            original_annotations=source_annotations[scene['image_id']]
            if {r['annotation_id'] for r in scene['truth']}!=set(original_annotations):
                raise ValueError('Full original scene ground truth differs')
            for record in scene['truth']:
                original_annotation=original_annotations[record['annotation_id']]
                if record['source_bbox_xywh']!=original_annotation['bbox'] or record['sku']!=f'rpc:{original_annotation["category_id"]}':
                    raise ValueError('Original scene annotation geometry/class differs')
                x,y,w,h=record['source_bbox_xywh']
                compare(record['bbox'],[x/scene['width'],y/scene['height'],(x+w)/scene['width'],(y+h)/scene['height']],'normalized truth')
                annotation=record['annotation_id']
                if annotation in ground:
                    found.add(annotation); expected_record=ground[annotation]
                    if record['source_bbox_xywh']!=expected_record['bbox'] or record['sku']!=expected_record['sku']:
                        raise ValueError('Frozen query label/bbox differs')
                    if record['oracle_sku']!=oracle[key][annotation]['sku'] or record['oracle_reason']!=oracle[key][annotation]['reason']:
                        raise ValueError('Oracle comparator differs')
                elif record['sku'] in manifest['known']+manifest['unknown_validation' if key=='validation' else 'unknown_test']:
                    raise ValueError('Unexpected selected-cohort ground truth')
            if key=='test' and any(r['confidence']<selection['threshold'] for r in scene['predictions']):
                raise ValueError('Test predictions below frozen operating point')
            timing=scene['timing']
            if not math.isclose(timing['pipeline_ms'],timing['detector_ms']+timing['crop_recognition_ms'],abs_tol=1e-5):
                raise ValueError('Pipeline timing accounting differs')
        if found!=set(ground): raise ValueError('Selected-cohort ground truth missing')
    rows=read(art/'validation_comparison.json')
    if [r['threshold'] for r in rows]!=protocol['thresholds']: raise ValueError('Confidence grid changed')
    for row in rows:
        compare(evaluate_scenes(scenes['validation'],manifest['known'],manifest['unknown_validation'],row['threshold']),row['result'],'validation operating point')
    winner=select_detector_threshold(rows)
    if winner['threshold']!=selection['threshold'] or not selection['selected_before_test']:
        raise ValueError('Validation selection differs')
    if file_sha(art/'validation_comparison.json')!=selection['validation_comparison_sha256']:
        raise ValueError('Operating-point table changed after selection')
    compare(winner['result'],selection['validation_result'],'saved validation selection')
    for key,items in scenes.items():
        unknown=manifest['unknown_validation' if key=='validation' else 'unknown_test']
        recomputed=evaluate_scenes(items,manifest['known'],unknown,selection['threshold'])
        compare(recomputed,result[key],key)
        for level in ('easy','medium','hard'):
            compare(evaluate_scenes([s for s in items if s['level']==level],manifest['known'],unknown,selection['threshold']),result['by_level'][key][level],f'{key}/{level}')
        counts=recomputed['counts']
        if counts['known_truth']!=sum(r['sku'] in manifest['known'] for r in manifest[key]):
            raise ValueError('Known-product denominator changed')
        if counts['focus_unknown_truth']!=sum(r['sku'] in unknown for r in manifest[key]):
            raise ValueError('Original unknown denominator changed')
        if counts['unknown_truth']-counts['focus_unknown_truth']!=manifest[f'{key}_omitted_other_unknown_queries']:
            raise ValueError('Other unknown distractor count changed')
    for sample in read(art/'examples.json'):
        if file_sha(art/'examples'/sample['file'])!=sample['sha256'] or sample['sha256']!=sample['scene']['source_image_sha256']:
            raise ValueError('Exported original photo hash differs')
    diagnostics={}
    for key,items in scenes.items():
        counts=dict(background_like=0,localization_below_iou_0_5=0,duplicate_like=0)
        for scene in items:
            matches,_=match_predictions(scene['predictions'],scene['truth'],selection['threshold'])
            for match in matches:
                record=scene['predictions'][match['prediction']]
                if match['truth'] is not None or record['sku'] is None: continue
                maximum=max((iou(record['bbox'],r['bbox']) for r in scene['truth']),default=0)
                category='duplicate_like' if maximum>=.5 else 'localization_below_iou_0_5' if maximum>=.1 else 'background_like'
                counts[category]+=1
        if sum(counts.values())!=result[key]['counts']['unmatched_accepted']:
            raise ValueError('Unmatched identity diagnostic differs')
        diagnostics[key]=counts
    verification={'passed':True,'scenes':total_scenes,'threshold':selection['threshold'],
        'operating_points':len(rows),'all_split_level_metrics_reproduced':True,
        'selected_cohort_labels_oracle_decisions_verified':True,
        'other_unknown_distractors_accounted':True,'test_counts':result['test']['counts'],
        'unmatched_accept_diagnosis':diagnostics,
        'diagnostic_scope':'Post-evaluation attribution only; no selection/threshold/model changes. Duplicate-like has max overlap with any GT>=.5; localization-like has .1<=max IoU<.5; background-like has max IoU<.1. These are geometric descriptions, not independently labelled background classes.',
        'all_scene_truth_checked_against_independent_original_archives':True,
        'scope':'Recomputed all confidence, split and clutter-level metrics; every original scene annotation checked against independently downloaded hash-pinned archives; original photo lineage, model provenance and oracle decisions checked.'}
    (root/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
    print(json.dumps(verification,indent=2))


if __name__=='__main__': run()
