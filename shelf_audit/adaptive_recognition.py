"""Label-free routing: reuse the tight view and encode three extra turns only if needed."""
import math
from .image_postprocess import decide_identity
from .sku_query import aggregate_features,query_views
from .sku_retrieval import SKUGallery


def validate_router(policy):
    if not isinstance(policy,dict): raise ValueError('Invalid recognition router')
    for key,low,high in [('min_detector_confidence',0,1),('low_similarity',-1,1),
                         ('exit_similarity',-1,1),('exit_margin',0,2)]:
        value=policy.get(key)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not low<=value<=high:
            raise ValueError('Invalid recognition router threshold')
    if policy['low_similarity']>policy['exit_similarity']: raise ValueError('Router thresholds reversed')


def route_record(record,policy):
    validate_router(policy)
    confidence=record.get('confidence')
    if isinstance(confidence,bool) or not isinstance(confidence,(int,float)) or not math.isfinite(confidence) or not 0<=confidence<=1:
        raise ValueError('Invalid router detector confidence')
    # Validate tight scores even for predictions that will skip extra inference.
    decide_identity(record,{'min_detector_confidence':0,'sku_policy':{'threshold':-1,'margin':0}})
    if record['confidence']<policy['min_detector_confidence']: return 'low_detector_confidence'
    if record['similarity']<policy['low_similarity']: return 'low_similarity'
    if record['similarity']>=policy['exit_similarity'] and record['margin']>=policy['exit_margin']:
        return 'confident_tight'
    return 'extra_rotations'


def adaptive_rank(image,records,encoder,gallery,router,batch_size=32):
    import numpy as np
    validate_router(router)
    if isinstance(batch_size,bool) or not isinstance(batch_size,int) or batch_size<1: raise ValueError('Invalid adaptive batch size')
    if not records: return [],0
    tight=[query_views(image,r['bbox'],'tight')[0][0] for r in records]
    features=np.concatenate([encoder.encode(tight[a:a+batch_size]) for a in range(0,len(tight),batch_size)])
    if len(features)!=len(records): raise ValueError('Adaptive encoder crop count differs')
    rankings=gallery.rank(features)
    products=[dict(r,**SKUGallery.decide(rank,{'threshold':-1,'margin':0})) for r,rank in zip(records,rankings)]
    routed=[]; extra=[]
    for index,product in enumerate(products):
        reason=route_record(product,router); product['recognition_route']=reason
        product['routing_evidence']={'tight_similarity':product['similarity'],'tight_margin':product['margin'],
                                     'detector_confidence':product['confidence']}
        views,metadata=query_views(image,product['bbox'],'rotations4' if reason=='extra_rotations' else 'tight')
        product['query_view_metadata']=metadata
        if reason=='extra_rotations': routed.append(index); extra.extend(views[1:])
    if extra:
        added=np.concatenate([encoder.encode(extra[a:a+batch_size]) for a in range(0,len(extra),batch_size)])
        if len(added)!=len(extra): raise ValueError('Adaptive extra-view count differs')
        pooled=np.stack([aggregate_features(np.concatenate([features[index:index+1],added[j*3:j*3+3]]))
                         for j,index in enumerate(routed)])
        for index,rank in zip(routed,gallery.rank(pooled)):
            products[index].update(SKUGallery.decide(rank,{'threshold':-1,'margin':0}))
    return products,len(tight)+len(extra)
