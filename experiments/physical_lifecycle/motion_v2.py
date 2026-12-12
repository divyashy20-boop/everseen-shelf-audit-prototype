"""Registration-aware, illumination-compensated scene change; original quality gates.

Blur and a robust frame-wide additive brightness correction only affect the
cheap motion statistic. Product inference, visibility, freshness, confidence,
geometry limits and temporal confirmation/recovery policies remain unchanged.
"""
import math
from collections import deque
import numpy as np
from PIL import Image
from .registered import RegisteredFrameGate

POLICY = {'size':[160,90], 'gaussian_kernel':[9,9], 'gaussian_sigma':2.,
          'brightness_compensation':'median consecutive grayscale difference',
          'pixel_delta':20., 'motion_threshold':.04, 'causal_gray_median_frames':3}


class RegisteredMotionGate(RegisteredFrameGate):
    def __init__(self, registry):
        super().__init__(registry)
        self.previous_motion = None
        self.history = deque(maxlen=3)

    def measure(self, image):
        try:
            row = self.registry.lookup(image)
        except ValueError:
            self.previous_motion = None
            self.history.clear()
            return super().measure(image)
        aligned = self.registry.aligned(image,row)
        quality = super().measure(image)
        x,y,right,bottom = self.basic.roi
        crop = aligned.crop((math.floor(x*image.width),math.floor(y*image.height),
                             math.ceil(right*image.width),math.ceil(bottom*image.height)))
        gray = np.asarray(crop.convert('L').resize(tuple(POLICY['size']),Image.Resampling.BILINEAR),dtype=np.float32)
        self.history.append(gray)
        denoised = np.median(np.stack(self.history),axis=0).astype(np.float32)
        smooth = self.registry.cv.GaussianBlur(denoised,tuple(POLICY['gaussian_kernel']),POLICY['gaussian_sigma'])
        motion, offset = 0.,0.
        if self.previous_motion is not None:
            diff = smooth-self.previous_motion
            offset = float(np.median(diff))
            motion = float((np.abs(diff-offset)>POLICY['pixel_delta']).mean())
        self.previous_motion = smooth
        return dict(quality, motion_uncompensated=quality['motion'],motion=motion,
                    motion_brightness_offset=offset,motion_preprocessing=POLICY)
