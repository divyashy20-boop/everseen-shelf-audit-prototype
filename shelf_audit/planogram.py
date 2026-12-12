"""Explicit group-order planograms and clock-bound, non-overlapping promotions."""
from datetime import datetime
import hashlib
import json
import math


def utc_seconds(value):
    if not isinstance(value,str):
        raise ValueError('Timezone-aware ISO8601 timestamp required')
    try:
        parsed=datetime.fromisoformat(value.replace('Z','+00:00'))
    except ValueError as error:
        raise ValueError('Timezone-aware ISO8601 timestamp required') from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError('Timezone-aware ISO8601 timestamp required')
    result=parsed.timestamp()
    if not math.isfinite(result): raise ValueError('Finite UTC timestamp required')
    return result


def validate_sequence(value):
    if not isinstance(value,(list,tuple)) or len(value)>64 or any(not isinstance(s,str) or not s for s in value):
        raise ValueError('Sequence needs at most64 nonempty SKU group identifiers')
    if any(a==b for a,b in zip(value,value[1:])):
        raise ValueError('Adjacent repeated groups use expected facings instead')


def validate_merchandising(zone):
    validate_sequence(zone.sequence)
    if zone.sequence and zone.ordered is not True:
        raise ValueError('Group sequence requires an ordered zone')
    if zone.order_direction not in ('left_to_right','right_to_left'):
        raise ValueError('Unsupported planogram order direction')
    for value in (zone.order_x_tolerance,zone.order_row_tolerance):
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<=value<=.5:
            raise ValueError('Order geometry tolerances must be finite fractions in [0,.5]')
    if not isinstance(zone.promotions,(list,tuple)) or len(zone.promotions)>64:
        raise ValueError('At most64 explicit promotions allowed')
    ids=set();intervals=[]
    for p in zone.promotions:
        if not isinstance(p,dict) or set(p)-{'id','start','end','allowed','expected_overrides','sequence'}:
            raise ValueError('Unsupported promotion fields')
        if not isinstance(p.get('id'),str) or not p['id'] or p['id'] in ids:
            raise ValueError('Unique promotion IDs required')
        ids.add(p['id'])
        if 'start' not in p or 'end' not in p:
            raise ValueError('Promotion start and end required')
        start,end=utc_seconds(p['start']),utc_seconds(p['end'])
        if start>=end: raise ValueError('Promotion start must precede end')
        intervals.append((start,end))
        allowed=p.get('allowed',[])
        if not isinstance(allowed,(list,tuple)) or any(not isinstance(s,str) or not s for s in allowed):
            raise ValueError('Promotion allowed list requires SKU identifiers')
        expected=p.get('expected_overrides',{})
        if (not isinstance(expected,dict) or any(not isinstance(s,str) or not s for s in expected)
                or any(isinstance(n,bool) or not isinstance(n,int) or n<0 for n in expected.values())):
            raise ValueError('Expected overrides need nonnegative integer facings')
        if 'sequence' in p:
            validate_sequence(p['sequence'])
            if p['sequence'] and zone.ordered is not True:
                raise ValueError('Promotion sequence requires ordered zone')
    intervals.sort()
    if any(a[1]>b[0] for a,b in zip(intervals,intervals[1:])):
        raise ValueError('Overlapping promotions within one zone are ambiguous')


def configured_skus(zone):
    result=set(zone.expected)|set(zone.allowed)|set(zone.sequence)
    for p in zone.promotions:
        result.update(p.get('allowed',[]));result.update(p.get('expected_overrides',{}))
        result.update(p.get('sequence',[]))
    return result


def effective_rule(zone,wall_time=None):
    expected=dict(zone.expected);allowed=set(zone.allowed);sequence=list(zone.sequence);active=[]
    if zone.promotions and (isinstance(wall_time,bool) or not isinstance(wall_time,(int,float)) or not math.isfinite(wall_time)):
        return {'status':'unknown','reason':'promotion_clock_missing','rule_id':None}
    for p in zone.promotions:
        if utc_seconds(p['start'])<=wall_time<utc_seconds(p['end']):
            active.append(p['id']);allowed.update(p.get('allowed',[]))
            for sku,count in p.get('expected_overrides',{}).items():
                if count:expected[sku]=count
                else:expected.pop(sku,None)
            if 'sequence' in p:sequence=list(p['sequence'])
    # Sequence config establishes relative placement permission, not minimum quantity.
    allowed.update(expected);allowed.update(sequence)
    semantics={'expected':expected,'allowed':sorted(allowed),'sequence':sequence,
               'direction':zone.order_direction,'x_tolerance':zone.order_x_tolerance,
               'row_tolerance':zone.order_row_tolerance,'ordered':zone.ordered}
    ident=hashlib.sha256(json.dumps(semantics,sort_keys=True,allow_nan=False).encode()).hexdigest()
    return {'status':'known',**semantics,'active_promotions':active,'rule_id':ident}


def align_groups(observed,expected):
    """LCS alignment: missing reference groups alone do not imply wrong order."""
    n,m=len(observed),len(expected)
    if n>512 or m>64: raise ValueError('Order alignment resource bound exceeded')
    dp=[[0]*(m+1) for _ in range(n+1)]
    for i in range(n-1,-1,-1):
        for j in range(m-1,-1,-1):
            dp[i][j]=1+dp[i+1][j+1] if observed[i]==expected[j] else max(dp[i+1][j],dp[i][j+1])
    i=j=0;matched=[]
    while i<n and j<m:
        if observed[i]==expected[j]:
            matched.append([i,j]);i+=1;j+=1
        elif dp[i+1][j]>=dp[i][j+1]:i+=1
        else:j+=1
    seen={i for i,j in matched};reference={j for i,j in matched}
    return {'matched_indices':matched,'unmatched_observed_indices':[i for i in range(n) if i not in seen],
            'missing_reference_indices':[j for j in range(m) if j not in reference],
            'minimum_groups_to_remove':n-dp[0][0]}


def order_evidence(zone,detections,rule,uncertain=False):
    if rule['status']!='known':return {'status':'unknown','reason':rule['reason']}
    if not rule['sequence']:return {'status':'not_configured'}
    if uncertain:return {'status':'unknown','reason':'uncertain_product_evidence'}
    if len(detections)>512:return {'status':'unknown','reason':'order_resource_bound'}
    known=[d for d in detections if d.sku in set(rule['sequence'])]
    if known:
        ys=[(d.bbox[1]+d.bbox[3])/2 for d in known]
        if max(ys)-min(ys)>(zone.bbox[3]-zone.bbox[1])*rule['row_tolerance']:
            return {'status':'unknown','reason':'multiple_or_ambiguous_rows'}
    known.sort(key=lambda d:(d.bbox[0]+d.bbox[2])/2,reverse=rule['direction']=='right_to_left')
    for a,b in zip(known,known[1:]):
        if a.sku!=b.sku and abs((a.bbox[0]+a.bbox[2]-b.bbox[0]-b.bbox[2])/2)<=(zone.bbox[2]-zone.bbox[0])*rule['x_tolerance']:
            return {'status':'unknown','reason':'ambiguous_horizontal_order'}
    groups=[]
    for d in known:
        if not groups or groups[-1]!=d.sku:groups.append(d.sku)
    alignment=align_groups(groups,rule['sequence'])
    return {'status':'violation' if alignment['unmatched_observed_indices'] else 'compliant',
            'method':'SKU group subsequence alignment; minimum quantities evaluated separately',
            'observed_groups':groups,'expected_groups':rule['sequence'],**alignment}
