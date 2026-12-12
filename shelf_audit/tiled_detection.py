"""Bounded optional product detection; no scheduling or alert policy changes."""
import math
from .domain import Detection,box
from .image_postprocess import suppress_predictions


def tile_plan(width,height):
    if any(isinstance(v,bool) or not isinstance(v,int) or v<32 for v in (width,height)) or width*height>40_000_000:
        raise ValueError('Bounded image dimensions >=32 required')
    tw,th=math.ceil(width*.6),math.ceil(height*.6)
    result=[]
    for row,y in enumerate((0,height-th)):
        for col,x in enumerate((0,width-tw)):
            result.append(dict(id=f'tile_{row}_{col}',crop=[x,y,x+tw,y+th],
                core=[col*width/2,row*height/2,(col+1)*width/2,(row+1)*height/2]))
    return result


def map_tile_detection(bbox,tile,width,height):
    b=box(bbox);x,y,x2,y2=tile['crop'];tw,th=x2-x,y2-y
    mapped=[(x+b[0]*tw)/width,(y+b[1]*th)/height,(x+b[2]*tw)/width,(y+b[3]*th)/height]
    # A box touching an artificial crop edge may be only a fragment. True image edges are allowed.
    if ((x>0 and b[0]<=.01) or (y>0 and b[1]<=.01) or
        (x2<width and b[2]>=.99) or (y2<height and b[3]>=.99)):
        return mapped,'artificial_crop_edge'
    cx,cy=(mapped[0]+mapped[2])*width/2,(mapped[1]+mapped[3])*height/2
    a,c,d,e=tile['core']
    if not a<=cx<d or not c<=cy<e:return mapped,'other_tile_owns_center'
    return mapped,None


class TiledDetector:
    """Full view + fixed 2x2 overlapping crops, then source-coordinate hard NMS.

    Trace records preserve crop outputs and every geometry rejection. Sequential
    inference caps calls at five and proposals at 1,500; identities stay unknown.
    """
    def __init__(self,detector,max_calls=5,geometry=None):
        if isinstance(max_calls,bool) or not isinstance(max_calls,int) or max_calls<5:
            raise ValueError('Five-call budget required for this fixed tile plan')
        self.detector=detector;self.max_calls=5
        self.geometry=geometry or {'method':'hard','iou_threshold':.4,'score_floor':.2}
        from .image_postprocess import validate_geometry
        validate_geometry(self.geometry)
        self.last_trace=None

    def detect(self,rgb_image):
        import numpy as np
        if rgb_image.ndim!=3 or rgb_image.shape[2]!=3 or rgb_image.dtype!=np.uint8:
            raise ValueError('uint8 RGB HWC image required')
        h,w=rgb_image.shape[:2];tiles=tile_plan(w,h)
        if len(tiles)+1>self.max_calls:raise ValueError('Call budget exceeded before inference')
        jobs=[dict(id='full',crop=[0,0,w,h],core=[0,0,w,h])]+tiles
        calls=[];mapped=[]
        for job in jobs:
            x,y,x2,y2=job['crop']
            detections=self.detector.detect(np.ascontiguousarray(rgb_image[y:y2,x:x2]))
            if len(detections)>300:raise ValueError('Backend exceeded pinned 300-proposal contract')
            outputs=[]
            for i,detection in enumerate(detections):
                result,reason=(list(box(detection.bbox)),None) if job['id']=='full' else map_tile_detection(detection.bbox,job,w,h)
                outputs.append(dict(index=i,bbox=list(detection.bbox),confidence=detection.confidence,
                                    mapped_bbox=result,rejection=reason))
                if reason is None:
                    mapped.append(dict(bbox=result,confidence=detection.confidence,sku=None,
                                       source_view=job['id'],source_detection=i))
            calls.append(dict(view=job,outputs=outputs))
        predictions,suppressed=suppress_predictions(mapped,self.geometry)
        self.last_trace=dict(size=[w,h],model_calls=len(calls),calls=calls,raw_mapped=mapped,
                             predictions=predictions,suppressed=suppressed)
        return [Detection(tuple(r['bbox']),r['confidence']) for r in predictions]
