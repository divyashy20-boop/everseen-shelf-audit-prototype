"""Optional baseline-preserving crop additions; confidence and containment only."""
import math
from collections import Counter
from .domain import Detection,box,iou
from .image_postprocess import suppress_predictions
from .conditional_tiling import ConditionalTiledDetector

GEOMETRY={'method':'hard','iou_threshold':.4,'score_floor':.2}
VIEWS={'full','tile_0_0','tile_0_1','tile_1_0','tile_1_1'}

def validate_quality(policy):
    if not isinstance(policy,dict) or set(policy)!={'schema_version','min_crop_confidence','max_containment'} or type(policy['schema_version']) is not int or policy['schema_version']!=1:
        raise ValueError('Unsupported crop quality policy')
    for key in ('min_crop_confidence','max_containment'):
        v=policy[key]
        if key=='max_containment' and v is None:continue
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not .2<=v<=1:
            raise ValueError('Finite bounded crop thresholds required')

def containment(a,b):
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return intersection/min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1]))

def filter_crop_predictions(raw,policy):
    """Keep full-view NMS anchors; accept only qualified, non-overlapping additions.

    No labels, classes or image identity enter this function. Full anchors are
    never replaced by higher-confidence crop boxes. Output is sorted by score
    before evaluation, so matching does not favor anchors over additions.
    """
    validate_quality(policy)
    if len(raw)>1500:raise ValueError('Raw proposal limit exceeded')
    counts=Counter();seen=set()
    for r in raw:
        box(r['bbox']);v=r['confidence'];view=r['source_view'];index=r['source_detection']
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not .2<=v<=1:
            raise ValueError('Invalid raw probability')
        if view not in VIEWS or type(index) is not int or not 0<=index<300 or (view,index) in seen:
            raise ValueError('Invalid source view/index')
        counts[view]+=1;seen.add((view,index))
    if any(n>300 for n in counts.values()):raise ValueError('Per-view proposal limit exceeded')
    full_indices=[i for i,r in enumerate(raw) if r['source_view']=='full']
    anchors,removed=suppress_predictions([raw[i] for i in full_indices],GEOMETRY)
    def record(i):return dict(raw[i],sku=None,source_prediction_index=i,raw_detector_confidence=raw[i]['confidence'])
    kept=[record(full_indices[r['source_prediction_index']]) for r in anchors]
    rejected=[dict(record(full_indices[r['source_prediction_index']]),quality_reason='full_nms_overlap') for r in removed]
    crops=sorted((i for i,r in enumerate(raw) if r['source_view']!='full'),key=lambda i:(-raw[i]['confidence'],i))
    for i in crops:
        r=record(i);reason=None;against=None
        if r['confidence']<policy['min_crop_confidence']:reason='low_crop_confidence'
        else:
            for other in kept:
                if iou(r['bbox'],other['bbox'])>.4:reason='overlap_kept';against=other['source_prediction_index'];break
                if policy['max_containment'] is not None and containment(r['bbox'],other['bbox'])>=policy['max_containment']:
                    reason='contained_kept';against=other['source_prediction_index'];break
        if reason:rejected.append(dict(r,quality_reason=reason,rejected_by=against))
        else:kept.append(r)
    kept.sort(key=lambda r:(-r['confidence'],r['source_prediction_index']))
    return kept,rejected

class QualityTiledDetector:
    """Wrap frozen density routing, then filter mapped crops without more inference."""
    def __init__(self,backend,density_policy,quality_policy,max_calls=5):
        validate_quality(quality_policy);self.quality_policy=dict(quality_policy)
        self.router=ConditionalTiledDetector(backend,density_policy,max_calls=max_calls);self.last_trace=None
    def detect(self,rgb):
        self.last_trace=None;self.router.detect(rgb);trace=self.router.last_trace
        predictions,rejected=filter_crop_predictions(trace['raw_mapped'],self.quality_policy)
        self.last_trace=dict(trace,unfiltered_predictions=trace['predictions'],unfiltered_suppressed=trace['suppressed'],
            predictions=predictions,suppressed=rejected,quality_policy=dict(self.quality_policy))
        return [Detection(tuple(r['bbox']),r['confidence']) for r in predictions]
