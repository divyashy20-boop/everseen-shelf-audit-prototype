"""Optional image primitives; import does not download models or require a GPU."""
from typing import Protocol
from .domain import Detection


def normalize_pixel_detections(boxes, scores, width, height):
    """Convert detector coordinates on the original image into decision-core boxes."""
    if width <= 0 or height <= 0 or len(boxes) != len(scores):
        raise ValueError("Invalid image dimensions or mismatched detections")
    results = []
    for coordinates, score in zip(boxes, scores):
        if len(coordinates) != 4:
            raise ValueError("Expected xyxy model output")
        x1, y1, x2, y2 = map(float, coordinates)
        from math import isfinite
        if not all(isfinite(x) for x in (x1,y1,x2,y2)):
            raise ValueError("Non-finite model box")
        b = (max(0,min(1,x1/width)), max(0,min(1,y1/height)),
             max(0,min(1,x2/width)), max(0,min(1,y2/height)))
        if b[0] < b[2] and b[1] < b[3]:
            results.append(Detection(b, float(score)))
    return results


class RFDETRDetector:
    """Pinned single-class product checkpoint adapter; identities remain unknown."""
    def __init__(self, checkpoint, metadata, threshold=0.3, device='cuda'):
        import hashlib
        import importlib.metadata
        import json
        from pathlib import Path
        checkpoint = Path(checkpoint)
        info = json.loads(Path(metadata).read_text(encoding='utf-8-sig'))
        if info.get('model') != 'RFDETRNano' or info.get('class_names') != ['product'] or info.get('num_classes') != 1:
            raise ValueError('A single-class product RFDETRNano checkpoint is required')
        with checkpoint.open('rb') as handle:
            if hashlib.file_digest(handle, 'sha256').hexdigest() != info.get('sha256'):
                raise ValueError('Checkpoint checksum does not match metadata')
        if importlib.metadata.version('rfdetr') != info['rfdetr']:
            raise ValueError('RF-DETR version differs from the checkpoint manifest')
        if not 0 <= threshold <= 1:
            raise ValueError('Threshold must be in [0,1]')
        from rfdetr import RFDETRNano
        self.model = RFDETRNano(pretrain_weights=str(checkpoint.resolve()), num_classes=1,
                               resolution=info['resolution'], device=device)
        self.threshold = threshold

    def detect(self, rgb_image):
        height, width = rgb_image.shape[:2]
        results = self.model.predict(rgb_image, threshold=self.threshold)
        from .model_labels import foreground_indices
        keep = foreground_indices(results.class_id)
        return normalize_pixel_detections(results.xyxy[keep], results.confidence[keep], width, height)


class Detector(Protocol):
    def detect(self, rgb_image) -> list[Detection]: ...


class Encoder(Protocol):
    def encode(self, rgb_crop) -> list[float]: ...


class FrameDifference:
    def __init__(self):
        self.previous = None

    def score(self, bgr):
        import cv2
        gray = cv2.cvtColor(cv2.resize(bgr, (160, 90)), cv2.COLOR_BGR2GRAY)
        value = 0.0 if self.previous is None else float((cv2.absdiff(gray, self.previous) > 20).mean())
        self.previous = gray
        return value


class OnnxDetector:
    """Explicit export contract: float RGB NCHW input; Nx6 normalized xyxy,score,class output.

    This is NOT a universal YOLO/RF-DETR decoder. Export-specific wrappers must
    implement resize/padding and postprocessing before using this contract.
    """
    def __init__(self, path, size=640):
        import onnxruntime as ort
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.size = size

    def detect(self, rgb_image):
        import cv2
        import numpy as np
        image = cv2.resize(rgb_image, (self.size, self.size))
        tensor = np.transpose(image.astype(np.float32)/255, (2, 0, 1))[None]
        rows = self.session.run(None, {self.session.get_inputs()[0].name: tensor})[0]
        if rows.ndim != 2 or rows.shape[1] != 6:
            raise ValueError("Expected Nx6 normalized detection output; use a model-specific export wrapper")
        return [Detection(tuple(map(float, r[:4])), float(r[4])) for r in rows if r[4] >= .5]
