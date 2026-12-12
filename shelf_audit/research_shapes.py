"""Explicit, research-only RF-DETR shape adapter; checkpoint remains unchanged."""
from .vision import RFDETRDetector,normalize_pixel_detections
from .model_labels import foreground_indices


def input_shape(width,height,mode,long_side):
    if (isinstance(width,bool) or isinstance(height,bool) or not isinstance(width,int) or not isinstance(height,int)
            or width<=0 or height<=0 or mode not in ('square','aspect')
            or isinstance(long_side,bool) or not isinstance(long_side,int)
            or long_side%32 or not 32<=long_side<=1024):raise ValueError('Invalid research input shape')
    if mode=='square':return (long_side,long_side)
    scale=long_side/max(width,height)
    return (max(32,32*round(height*scale/32)),max(32,32*round(width*scale/32)))


class RFDETRShapeDetector(RFDETRDetector):
    def __init__(self,*args,mode='square',long_side=640,**kwargs):
        input_shape(640,480,mode,long_side);super().__init__(*args,**kwargs)
        self.mode=mode;self.long_side=long_side
    def detect(self,rgb_image):
        height,width=rgb_image.shape[:2];shape=input_shape(width,height,self.mode,self.long_side)
        result=self.model.predict(rgb_image,threshold=self.threshold,shape=shape)
        keep=foreground_indices(result.class_id)
        return normalize_pixel_detections(result.xyxy[keep],result.confidence[keep],width,height)
