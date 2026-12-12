"""Optional image-derived routing; reuse the first full pass, cap inference at five."""
import math
import statistics
from .domain import Detection, box
from .image_postprocess import suppress_predictions
from .tiled_detection import tile_plan, map_tile_detection


def density_features(predictions):
    """Only full-view box geometry is available here: no labels or image identity."""
    if len(predictions)>300:
        raise ValueError('Backend exceeded pinned 300-proposal contract')
    areas=[]
    for prediction in predictions:
        b=box(prediction['bbox']);score=prediction['confidence']
        if isinstance(score,bool) or not isinstance(score,(int,float)) or not math.isfinite(score) or not 0<=score<=1:
            raise ValueError('Finite probability required')
        areas.append((b[2]-b[0])*(b[3]-b[1]))
    return dict(count=len(areas),median_area=statistics.median(areas) if areas else None)


def validate_policy(policy):
    if set(policy)!={'schema_version','min_count','max_median_area'} or policy['schema_version']!=1:
        raise ValueError('Unsupported density policy')
    count=policy['min_count'];area=policy['max_median_area']
    if isinstance(count,bool) or not isinstance(count,int) or not 1<=count<=300:
        raise ValueError('Count threshold must be 1..300')
    if isinstance(area,bool) or not isinstance(area,(int,float)) or not math.isfinite(area) or not 0<area<=1:
        raise ValueError('Finite normalized area threshold required')


def wants_tiles(features,policy):
    validate_policy(policy)
    return features['count']>=policy['min_count'] and features['median_area'] is not None and features['median_area']<=policy['max_median_area']


class ConditionalTiledDetector:
    """Full pass then four corner crops only when a frozen density rule fires.

    A budget below five skips all crops and preserves full-view predictions.
    This component does not change the scheduler, SKU identity or alert policy.
    """
    def __init__(self,detector,policy,max_calls=5):
        validate_policy(policy)
        if isinstance(max_calls,bool) or not isinstance(max_calls,int) or not 1<=max_calls<=5:
            raise ValueError('Call budget must be 1..5')
        self.detector=detector;self.policy=dict(policy);self.max_calls=max_calls
        self.geometry={'method':'hard','iou_threshold':.4,'score_floor':.2}
        self.last_trace=None

    def detect(self,rgb_image):
        import numpy as np
        self.last_trace=None
        if not isinstance(rgb_image,np.ndarray) or rgb_image.ndim!=3 or rgb_image.shape[2]!=3 or rgb_image.dtype!=np.uint8:
            raise ValueError('uint8 RGB HWC image required')
        h,w=rgb_image.shape[:2];tiles=tile_plan(w,h)
        calls=[];mapped=[]
        def infer(view):
            x,y,x2,y2=view['crop'];outputs=[]
            detections=self.detector.detect(np.ascontiguousarray(rgb_image[y:y2,x:x2]))
            if len(detections)>300:raise ValueError('Backend exceeded pinned 300-proposal contract')
            for i,d in enumerate(detections):
                # Validate backend confidence even for geometrically rejected fragments.
                density_features([dict(bbox=d.bbox,confidence=d.confidence)])
                result,reason=(list(box(d.bbox)),None) if view['id']=='full' else map_tile_detection(d.bbox,view,w,h)
                outputs.append(dict(index=i,bbox=list(d.bbox),confidence=d.confidence,mapped_bbox=result,rejection=reason))
                if reason is None:mapped.append(dict(bbox=result,confidence=d.confidence,sku=None,source_view=view['id'],source_detection=i))
            calls.append(dict(view=view,outputs=outputs))
        infer(dict(id='full',crop=[0,0,w,h],core=[0,0,w,h]))
        full_predictions,_=suppress_predictions(mapped,self.geometry)
        features=density_features(full_predictions);requested=wants_tiles(features,self.policy)
        routed=requested and self.max_calls==5
        reason='density_rule' if routed else 'insufficient_budget' if requested else 'density_rule_not_met'
        if routed:
            for tile in tiles:infer(tile)
        predictions,suppressed=suppress_predictions(mapped,self.geometry)
        self.last_trace=dict(size=[w,h],model_calls=len(calls),calls=calls,raw_mapped=mapped,
            predictions=predictions,suppressed=suppressed,
            routing=dict(policy=dict(self.policy),features=features,requested=requested,routed=routed,reason=reason,budget=self.max_calls))
        return [Detection(tuple(r['bbox']),r['confidence']) for r in predictions]
