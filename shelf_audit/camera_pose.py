"""Optional fixed-camera pose veto. Registration never supplies clear visibility.

Homography support establishes agreement with a pinned reference pose, not a
new 3D shelf calibration. Moved/unknown pose requires a hold or recalibration.
"""
import hashlib
import math
from .camera_geometry import pixels
from .video_monitor import BasicFrameGate


def assess_pose(homography, reference_points, current_points, width, height,
                zone_rectangles, max_drift=4., max_residual=3., min_points=20):
    import numpy as np
    if (any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<=0
            for v in (max_drift,max_residual)) or isinstance(min_points,bool) or not isinstance(min_points,int) or min_points<4):
        raise ValueError('Invalid pose evidence limits')
    unknown={'valid':False,'status':'unknown','reason':'insufficient_registration_support'}
    if homography is None:return unknown
    h=np.asarray(homography,dtype=float);src=np.asarray(reference_points,dtype=float);dst=np.asarray(current_points,dtype=float)
    if (h.shape!=(3,3) or src.ndim!=2 or src.shape[1:]!=(2,) or src.shape!=dst.shape
            or not np.isfinite(h).all() or not np.isfinite(src).all() or not np.isfinite(dst).all()
            or abs(np.linalg.det(h))<1e-12 or len(src)<min_points):return unknown
    # Support spread across the image is needed; a match on one package is not a camera pose.
    span=np.ptp(src,axis=0)
    if span[0]<width*.3 or span[1]<height*.15:return dict(unknown,reason='registration_support_clustered')
    if (src<0).any() or (dst<0).any() or (src[:,0]>width).any() or (src[:,1]>height).any() or (dst[:,0]>width).any() or (dst[:,1]>height).any():return unknown
    corners=[]
    for rectangle in zone_rectangles:
        x,y,right,bottom=pixels(rectangle,width,height)
        corners.extend(((x,y),(right,y),(right,bottom),(x,bottom)))
    if not corners:raise ValueError('Pose check requires calibrated zones')
    def project(points):
        value=np.c_[points,np.ones(len(points))]@h.T
        if (np.abs(value[:,2])<1e-8).any() or (value[:,2]>0).any() and (value[:,2]<0).any():return None
        return value[:,:2]/value[:,2,None]
    projected=project(src);mapped=project(np.asarray(corners))
    if projected is None or mapped is None:return dict(unknown,reason='invalid_projective_geometry')
    residual=float(np.percentile(np.linalg.norm(projected-dst,axis=1),95))
    drift=float(np.max(np.linalg.norm(mapped-np.asarray(corners),axis=1)))
    evidence={'inliers':len(src),'residual_p95_px':residual,'maximum_zone_corner_drift_px':drift}
    if residual>max_residual:return dict(unknown,reason='registration_residual_high',**evidence)
    if drift>max_drift:return {'valid':False,'status':'moved','reason':'camera_moved_recalibrate',**evidence}
    return {'valid':True,'status':'stable','reason':None,**evidence}


class ORBMatcher:
    """CPU descriptor matching in pinned static reference anchor regions."""
    def __init__(self,reference,anchors):
        import cv2
        import numpy as np
        self.cv=cv2;self.size=reference.size;self.scale=min(1.,640/reference.width)
        self.small=(round(reference.width*self.scale),round(reference.height*self.scale))
        self.features=cv2.ORB_create(nfeatures=1500,edgeThreshold=19,fastThreshold=12)
        mask=np.zeros((self.small[1],self.small[0]),dtype=np.uint8)
        for rectangle in anchors:
            x,y,right,bottom=pixels(rectangle,*self.size)
            mask[round(y*self.scale):round(bottom*self.scale),round(x*self.scale):round(right*self.scale)]=255
        self.keypoints,self.descriptors=self.features.detectAndCompute(self.gray(reference),mask)

    def gray(self,image):
        import numpy as np
        return np.asarray(image.convert('L').resize(self.small),dtype=np.uint8)

    def estimate(self,image):
        import numpy as np
        cv=self.cv;keys,descriptors=self.features.detectAndCompute(self.gray(image),None)
        if self.descriptors is None or descriptors is None or len(descriptors)<2:return None,[],[]
        matches=cv.BFMatcher(cv.NORM_HAMMING).knnMatch(self.descriptors,descriptors,k=2)
        good=[m for pair in matches if len(pair)==2 for m,n in [pair] if m.distance<.7*n.distance]
        # Unique current keypoints avoid duplicated matches pretending to be independent support.
        selected={}
        for match in sorted(good,key=lambda m:m.distance):selected.setdefault(match.trainIdx,match)
        good=list(selected.values())
        if len(good)<20:return None,[],[]
        src=np.float32([self.keypoints[m.queryIdx].pt for m in good])/self.scale
        dst=np.float32([keys[m.trainIdx].pt for m in good])/self.scale
        cv.setRNGSeed(0)
        h,mask=cv.findHomography(src,dst,cv.RANSAC,3.,maxIters=2000,confidence=.995)
        if h is None or mask is None or float(mask.mean())<.6:return None,[],[]
        selected=mask.ravel().astype(bool)
        return h,src[selected],dst[selected]


class CameraPoseGuard:
    def __init__(self,reference,calibration,anchors,matcher=None,max_drift=4.):
        calibration.validate_size(*reference.size)
        if not anchors:raise ValueError('Static anchor rectangles required')
        self.anchors=tuple(pixels(r,*reference.size) for r in anchors)
        self.calibration=calibration;self.reference=reference.convert('RGB').copy()
        self.reference_sha256=hashlib.sha256(self.reference.tobytes()).hexdigest()
        if isinstance(max_drift,bool) or not isinstance(max_drift,(int,float)) or not math.isfinite(max_drift) or max_drift<=0:raise ValueError('Invalid pose drift tolerance')
        self.max_drift=max_drift;self.matcher=matcher;self.initialization_error=None
        if matcher is None:
            try:self.matcher=ORBMatcher(self.reference,self.anchors)
            except Exception as error:self.initialization_error=type(error).__name__+': '+str(error)

    def manifest(self):
        return {'reference_rgb_sha256':self.reference_sha256,'calibration_id':self.calibration.context_id,
            'anchors_pixel_xyxy':[list(r) for r in self.anchors],'maximum_zone_corner_drift_px':self.max_drift,
            'method':'ORB1500, ratio .7, unique train points, RANSAC3px/.995, min20 spread inliers, min .6 inlier fraction',
            'scope':'Fixed-camera pose agreement only. No automatic clear, rectification or 3D coverage claim.'}

    def evaluate(self,image):
        if image.size!=self.reference.size:return {'valid':False,'status':'unknown','reason':'pose_resolution_changed'}
        if self.initialization_error:return {'valid':False,'status':'unknown','reason':'registration_unavailable','error':self.initialization_error}
        if hashlib.sha256(image.convert('RGB').tobytes()).hexdigest()==self.reference_sha256:
            return {'valid':True,'status':'stable','reason':None,'method':'pinned_reference_pixels_identical'}
        try:
            h,src,dst=self.matcher.estimate(image)
            return assess_pose(h,src,dst,*image.size,[r for name,r in self.calibration.zones],max_drift=self.max_drift)
        except Exception as error:
            return {'valid':False,'status':'unknown','reason':'registration_failed','error':type(error).__name__+': '+str(error)}


class PoseCheckedFrameGate:
    def __init__(self,guard,roi=(0,0,1,1)):
        self.guard=guard;self.basic=BasicFrameGate(roi)

    def measure(self,image):
        result=self.basic.measure(image);evidence=self.guard.evaluate(image)
        valid=evidence.get('valid') is True and evidence.get('status')=='stable'
        if not valid:
            result=dict(result,basic_valid=False,reasons=result['reasons']+[evidence.get('reason') or 'geometry_unverified'])
        return dict(result,camera_pose=evidence)
