"""Research geometry diagnostics, never operational stockout/disorder decisions."""
from itertools import combinations
from math import isfinite


def _area(b):return (b[2]-b[0])*(b[3]-b[1])
def _intersection(a,b):
    return [max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])]
def _inter_area(a,b):
    b=_intersection(a,b);return max(0,b[2]-b[0])*max(0,b[3]-b[1])
def _iou(a,b):
    inter=_inter_area(a,b);return inter/(_area(a)+_area(b)-inter)


def box_diagnostics(predictions,truth,*,match_iou=.5):
    """Look for disjoint small contained pieces when no full box overlaps enough."""
    for box in [p['bbox'] for p in predictions]+[t['bbox'] for t in truth]:
        if len(box)!=4 or not all(isfinite(x) for x in box) or box[0]>=box[2] or box[1]>=box[3]:
            raise ValueError('Finite nondegenerate xyxy required')
    records=[]
    for target in truth:
        b=target['bbox'];overlaps=[_iou(p['bbox'],b) for p in predictions]
        best=max(range(len(overlaps)),key=lambda i:(overlaps[i],-i)) if overlaps else None
        parts=[]
        for i,p in enumerate(predictions):
            ratio=_area(p['bbox'])/_area(b);contained=_inter_area(p['bbox'],b)/_area(p['bbox'])
            if overlaps[i]<match_iou and .1<=ratio<=.7 and contained>=.8:
                parts.append(i)
        pairs=[]
        for i,j in combinations(parts,2):
            a,c=predictions[i]['bbox'],predictions[j]['bbox']
            mutual=_iou(a,c);intersection=_intersection(a,c)
            duplicate_area=_inter_area(intersection,b) if intersection[0]<intersection[2] and intersection[1]<intersection[3] else 0
            coverage=(_inter_area(a,b)+_inter_area(c,b)-duplicate_area)/_area(b)
            if mutual<=.1 and coverage>=.5:
                pairs.append({'predictions':[i,j],'pair_iou':mutual,'truth_union_coverage':coverage})
        max_iou=overlaps[best] if best is not None else 0
        records.append({'annotation_id':target['annotation_id'],'best_prediction':best,'best_iou':max_iou,
                        'contained_partial_predictions':parts,'disjoint_partial_pairs':pairs,
                        'fragmentation_candidate':max_iou<match_iou and bool(pairs),
                        'scope':'Geometry heuristic; requires visual inspection, not physical object truth'})
    return records
