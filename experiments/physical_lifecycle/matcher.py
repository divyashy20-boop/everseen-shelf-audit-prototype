"""Stronger static-only feature matching; same support and RANSAC gates."""
import numpy as np


class SIFTMatcher:
    def __init__(self, reference, anchors):
        import cv2
        self.cv = cv2
        self.size = reference.size
        self.features = cv2.SIFT_create(nfeatures=2000, contrastThreshold=.02)
        mask = np.zeros((reference.height, reference.width), np.uint8)
        for x,y,right,bottom in anchors:
            mask[y:bottom,x:right] = 255
        self.keys, self.descriptors = self.features.detectAndCompute(np.asarray(reference.convert('L')), mask)

    def estimate(self, image):
        cv = self.cv
        keys, descriptors = self.features.detectAndCompute(np.asarray(image.convert('L')), None)
        if self.descriptors is None or descriptors is None or len(descriptors) < 2:
            return None, [], []
        matches = cv.BFMatcher(cv.NORM_L2).knnMatch(self.descriptors, descriptors, k=2)
        good = [m for pair in matches if len(pair)==2 for m,n in [pair] if m.distance < .7*n.distance]
        unique = {}
        for match in sorted(good, key=lambda m:m.distance):
            unique.setdefault(match.trainIdx, match)
        good = list(unique.values())
        if len(good) < 20:
            return None, [], []
        src = np.float32([self.keys[m.queryIdx].pt for m in good])
        dst = np.float32([keys[m.trainIdx].pt for m in good])
        cv.setRNGSeed(0)
        h, mask = cv.findHomography(src,dst,cv.RANSAC,3.,maxIters=2000,confidence=.995)
        if h is None or mask is None or float(mask.mean()) < .6:
            return None, [], []
        selected = mask.ravel().astype(bool)
        return h, src[selected], dst[selected]
