"""Explicit original-image crop views and normalized embedding aggregation."""
from .domain import box
from .rpc_data import rpc_crop

QUERY_METHODS=('tight','context10','rotations4','scales3')


def query_views(image,bbox,method):
    from PIL import Image
    if method not in QUERY_METHODS: raise ValueError('Unsupported recognition query method')
    x1,y1,x2,y2=box(bbox); width=(x2-x1)*image.width; height=(y2-y1)*image.height
    x=x1*image.width; y=y1*image.height
    def scaled(fraction):
        crop,pixels=rpc_crop(image,[x-fraction*width,y-fraction*height,
                                    width*(1+2*fraction),height*(1+2*fraction)])
        return crop,{'pixel_xyxy':pixels,'padding_fraction_per_side':fraction,'rotation_degrees':0}
    crop,meta=scaled(0)
    if method=='tight': return [crop],[meta]
    if method=='context10':
        crop,meta=scaled(.1); return [crop],[meta]
    if method=='scales3':
        items=[scaled(f) for f in (0,.1,-.05)]
        return [r[0] for r in items],[r[1] for r in items]
    rotations=[None,Image.Transpose.ROTATE_90,Image.Transpose.ROTATE_180,Image.Transpose.ROTATE_270]
    return [crop if t is None else crop.transpose(t) for t in rotations],[
        dict(meta,rotation_degrees=degrees) for degrees in (0,90,180,270)]


def aggregate_features(features):
    import numpy as np
    values=np.asarray(features,dtype=np.float32)
    if values.ndim!=2 or not len(values) or not np.isfinite(values).all(): raise ValueError('Invalid query view features')
    norms=np.linalg.norm(values,axis=1,keepdims=True)
    if (norms<=0).any(): raise ValueError('Zero query view feature')
    mean=(values/norms).mean(axis=0); length=np.linalg.norm(mean)
    if length<=1e-8: raise ValueError('Cancelling query view features')
    return mean/length


def encode_query_views(encoder,queries,batch_size=32):
    import numpy as np
    if not isinstance(batch_size,int) or batch_size<1 or not queries or any(not q for q in queries):
        raise ValueError('Invalid recognition query batch')
    images=[image for query in queries for image in query]; pieces=[]
    for at in range(0,len(images),batch_size):
        vectors=encoder.encode(images[at:at+batch_size])
        if len(vectors)!=len(images[at:at+batch_size]): raise ValueError('Encoder view count differs')
        pieces.append(vectors)
    features=np.concatenate(pieces); result=[]; at=0
    for query in queries:
        result.append(aggregate_features(features[at:at+len(query)])); at+=len(query)
    return np.stack(result)
