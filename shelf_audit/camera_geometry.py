"""Versioned rectangular camera calibration and original-coordinate crop inference."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from .domain import Detection,box


def pixels(value,width,height):
    if not isinstance(value,(tuple,list)) or len(value)!=4 or any(isinstance(v,bool) or not isinstance(v,int) for v in value):
        raise ValueError('Calibration rectangles require four integer pixels')
    x1,y1,x2,y2=value
    if not 0<=x1<x2<=width or not 0<=y1<y2<=height or min(x2-x1,y2-y1)<3:
        raise ValueError('Calibration rectangle outside frame or too small')
    return tuple(value)


@dataclass(frozen=True)
class CameraCalibration:
    camera_id: str
    version: str
    width: int
    height: int
    inference_pixel_xyxy: tuple
    zones: tuple
    source_video_sha256: str | None = None

    def __post_init__(self):
        if any(not isinstance(v,str) or not v for v in (self.camera_id,self.version)): raise ValueError('Camera ID/version required')
        if any(isinstance(v,bool) or not isinstance(v,int) or v<3 for v in (self.width,self.height)) or self.width*self.height>3840*2160:
            raise ValueError('Invalid calibrated frame dimensions')
        roi=pixels(self.inference_pixel_xyxy,self.width,self.height)
        if not self.zones or len(self.zones)>64: raise ValueError('One to 64 calibrated zones required')
        names=set()
        for name,coordinates in self.zones:
            if not isinstance(name,str) or not name or name in names: raise ValueError('Unique zone IDs required')
            names.add(name); r=pixels(coordinates,self.width,self.height)
            if r[0]<roi[0] or r[1]<roi[1] or r[2]>roi[2] or r[3]>roi[3]: raise ValueError('Zone outside inference ROI')
        object.__setattr__(self,'inference_pixel_xyxy',roi)
        object.__setattr__(self,'zones',tuple((name,tuple(r)) for name,r in self.zones))
        if self.source_video_sha256 is not None and (not isinstance(self.source_video_sha256,str) or not re.fullmatch('[a-f0-9]{64}',self.source_video_sha256)):
            raise ValueError('Invalid calibrated source-video hash')

    @classmethod
    def load(cls,path):
        data=json.loads(Path(path).read_text(encoding='utf-8-sig'))
        if data.get('schema_version')!=1: raise ValueError('Unsupported calibration schema')
        return cls(data['camera_id'],data['version'],data['width'],data['height'],tuple(data['inference_pixel_xyxy']),
                   tuple((z['id'],tuple(z['pixel_xyxy'])) for z in data['zones']),data.get('source_video_sha256'))

    def manifest(self):
        return {'schema_version':1,'camera_id':self.camera_id,'version':self.version,'width':self.width,'height':self.height,
                'inference_pixel_xyxy':list(self.inference_pixel_xyxy),
                'zones':[{'id':name,'pixel_xyxy':list(r)} for name,r in self.zones],'source_video_sha256':self.source_video_sha256}

    @property
    def context_id(self): return hashlib.sha256(json.dumps(self.manifest(),sort_keys=True,allow_nan=False).encode()).hexdigest()

    def validate_size(self,width,height):
        if (width,height)!=(self.width,self.height): raise ValueError('Camera dimensions changed; recalibration/new session required')

    def normalized(self,r): return (r[0]/self.width,r[1]/self.height,r[2]/self.width,r[3]/self.height)

    def map_detection(self,detection):
        local=box(detection.bbox); x,y,right,bottom=self.inference_pixel_xyxy; w=right-x; h=bottom-y
        global_box=((x+local[0]*w)/self.width,(y+local[1]*h)/self.height,
                    (x+local[2]*w)/self.width,(y+local[3]*h)/self.height)
        result=Detection(global_box,detection.confidence)
        result.inference_geometry={'calibration_id':self.context_id,'local_normalized_xyxy':list(local),
                                   'inference_pixel_xyxy':list(self.inference_pixel_xyxy),
                                   'boundary_uncertain':local[0]*w<=2 or local[1]*h<=2 or (1-local[2])*w<=2 or (1-local[3])*h<=2}
        return result

    def assignment(self,normalized_bbox):
        b=box(normalized_bbox); b=(b[0]*self.width,b[1]*self.height,b[2]*self.width,b[3]*self.height)
        contained=[]; overlaps=[]
        for name,r in self.zones:
            if min(b[2],r[2])>max(b[0],r[0]) and min(b[3],r[3])>max(b[1],r[1]): overlaps.append(name)
            if b[0]>=r[0]-1e-6 and b[1]>=r[1]-1e-6 and b[2]<=r[2]+1e-6 and b[3]<=r[3]+1e-6: contained.append(name)
        if len(contained)==1 and len(overlaps)==1: return {'zone_id':contained[0],'zone_reason':None}
        return {'zone_id':None,'zone_reason':'ambiguous_zone' if len(contained)>1 or len(overlaps)>1 else 'partial_zone_coverage' if overlaps else 'outside_calibrated_zones'}


class CalibratedDetector:
    def __init__(self,detector,calibration): self.detector=detector; self.calibration=calibration; self.context_id=calibration.context_id

    def detect(self,image):
        if len(image.shape)!=3 or image.shape[2]!=3: raise ValueError('RGB camera image required')
        self.calibration.validate_size(image.shape[1],image.shape[0])
        x,y,right,bottom=self.calibration.inference_pixel_xyxy
        return [self.calibration.map_detection(d) for d in self.detector.detect(image[y:bottom,x:right].copy())]
