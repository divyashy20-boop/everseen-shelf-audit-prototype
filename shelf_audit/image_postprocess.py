"""Deterministic, class-independent duplicate suppression and SKU quality gates."""
import math

from .domain import box, iou
from .sku_retrieval import SKUGallery


def load_postprocess_policy(path,detector_sha256,encoder_id,gallery_sha256,detector_threshold):
    import json
    from pathlib import Path
    value=json.loads(Path(path).read_text(encoding='utf-8'))
    expected={'detector_sha256':detector_sha256,'sku_encoder_id':encoder_id,'gallery_sha256':gallery_sha256}
    if value.get('schema_version')!=1 or value.get('source_pins')!=expected:
        raise ValueError('Postprocessing model/gallery provenance mismatch')
    validate_geometry(value['geometry']); validate_identity(value['identity'])
    if 'query_method' in value:
        from .sku_query import QUERY_METHODS
        if value['query_method'] not in (*QUERY_METHODS,'adaptive_rotations'): raise ValueError('Unsupported recognition query method')
        if value['query_method']=='adaptive_rotations':
            from .adaptive_recognition import validate_router
            validate_router(value.get('router'))
    if value['geometry']['score_floor']!=detector_threshold:
        raise ValueError('Detector threshold differs from frozen postprocessing policy')
    return value


def validate_geometry(policy):
    if not isinstance(policy,dict) or policy.get('method') not in ('none','hard','linear_soft'):
        raise ValueError('Invalid suppression method')
    for key in ('iou_threshold','score_floor'):
        value=policy.get(key)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<value<=1:
            raise ValueError('Invalid suppression threshold')


def suppress_predictions(predictions,policy):
    """Use only geometry/confidence. Stable input-index ties on every device.

    Linear Soft-NMS decays by (1-IoU) above the overlap threshold, then
    reorders the remaining boxes. Records below the fixed score floor are
    removed. No class/recognition/ground-truth information enters selection.
    """
    validate_geometry(policy)
    pending=[]; removed=[]; kept=[]
    for index,record in enumerate(predictions):
        box(record['bbox']); score=record['confidence']
        if isinstance(score,bool) or not isinstance(score,(int,float)) or not math.isfinite(score) or not 0<=score<=1:
            raise ValueError('Invalid detector confidence')
        item=dict(record,source_prediction_index=index,raw_detector_confidence=score)
        if score<policy['score_floor']:
            removed.append(dict(item,suppression_reason='below_score_floor'))
        else: pending.append(item)
    while pending:
        pending.sort(key=lambda r:(-r['confidence'],r['source_prediction_index']))
        winner=pending.pop(0); kept.append(winner); remaining=[]
        for record in pending:
            overlap=iou(winner['bbox'],record['bbox'])
            if policy['method']!='none' and overlap>policy['iou_threshold']:
                if policy['method']=='hard':
                    removed.append(dict(record,suppression_reason='overlap',
                        suppressed_by=winner['source_prediction_index'],suppression_iou=overlap))
                    continue
                record=dict(record,confidence=record['confidence']*(1-overlap))
                if record['confidence']<policy['score_floor']:
                    removed.append(dict(record,suppression_reason='soft_score_below_floor',
                        suppressed_by=winner['source_prediction_index'],suppression_iou=overlap))
                    continue
            remaining.append(record)
        pending=remaining
    return kept,removed


def validate_identity(policy):
    if not isinstance(policy,dict): raise ValueError('Invalid identity gate')
    SKUGallery.validate_policy(policy.get('sku_policy'))
    value=policy.get('min_detector_confidence')
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<=value<=1:
        raise ValueError('Invalid identity detector confidence')


def decide_identity(record,policy):
    validate_identity(policy)
    candidates=record.get('candidates')
    score=record.get('similarity'); margin=record.get('margin')
    if not candidates or len(candidates)<2 or not isinstance(score,(int,float)) or not isinstance(margin,(int,float)):
        raise ValueError('Missing retrieval scores')
    if not math.isfinite(score) or not math.isfinite(margin) or not -1<=score<=1 or not 0<=margin<=2:
        raise ValueError('Invalid retrieval scores')
    if any(not isinstance(sku,str) or not sku or not isinstance(value,(int,float)) or not math.isfinite(value)
           or not -1<=value<=1 for sku,value in candidates):
        raise ValueError('Invalid retrieval candidates')
    if len({sku for sku,_ in candidates})!=len(candidates) or any(candidates[i][1]<candidates[i+1][1] for i in range(len(candidates)-1)):
        raise ValueError('Invalid retrieval candidate ordering')
    if abs(score-candidates[0][1])>1e-6 or abs(margin-(candidates[0][1]-candidates[1][1]))>1e-6:
        raise ValueError('Retrieval score/candidate mismatch')
    result=SKUGallery.decide({'candidates':candidates,'best_score':score,'margin':margin},policy['sku_policy'])
    if record['confidence']<policy['min_detector_confidence']:
        result.update(sku=None,reason='low_detector_confidence')
    return dict(record,**result)


def postprocess_scene(scene,geometry,identity):
    kept,removed=suppress_predictions(scene['predictions'],geometry)
    return dict(scene,predictions=[decide_identity(r,identity) for r in kept],
                suppressed_predictions=removed)
