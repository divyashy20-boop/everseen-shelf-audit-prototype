"""Source-bound research registration: infer original pixels, map boxes to reference.

This is a recorded-source experiment, not a deployed live-registration service.
All precomputed transforms are tied to exact original RGB hashes. Registration
does not supply visibility, product identities, counts, or inventory events.
"""
import hashlib
from PIL import Image
import numpy as np
from shelf_audit.video_monitor import BasicFrameGate
from shelf_audit.zone_visibility import ZoneVisibility
from experiments.end_to_end.photo_video import read, file_sha
from .inspect_v2 import project


class RegistrationIndex:
    def __init__(self, path, calibration):
        import cv2
        self.cv = cv2
        self.path = path
        self.data = read(path)
        self.calibration = calibration
        if self.data['source_sha256'] != calibration.source_video_sha256:
            raise ValueError('Registration source mismatch')
        self.frames = {r['rgb_sha256']: r for r in self.data['frames']}
        if len(self.frames) != len(self.data['frames']):
            raise ValueError('Ambiguous repeated RGB frames in original source')

    def lookup(self, image):
        self.calibration.validate_size(*image.size)
        key = hashlib.sha256(image.convert('RGB').tobytes()).hexdigest()
        row = self.frames.get(key)
        if row is None or row['geometry']['valid'] is not True:
            raise ValueError('Original-frame registration unavailable')
        return row

    def aligned(self, image, row):
        # Quality checks only. Product inference receives the untouched image.
        matrix = np.asarray(row['geometry']['original_to_reference'])
        pixels = self.cv.warpPerspective(np.asarray(image), matrix,
                  (self.calibration.width, self.calibration.height), flags=self.cv.INTER_LINEAR)
        return Image.fromarray(pixels)

    def manifest(self):
        return {'source_sha256': self.data['source_sha256'], 'registration_sha256': file_sha(self.path),
                'reference_rgb_sha256': self.data['reference_rgb_sha256'],
                'calibration_id': self.calibration.context_id,
                'scope': 'Source-bound offline static-anchor 2D registration. Original pixels used for neural inference. No automatic clear or general 3D/camera accuracy claim.'}


class RegisteredFrameGate:
    def __init__(self, registry):
        self.registry = registry
        self.guard = registry
        self.basic = BasicFrameGate(registry.calibration.normalized(registry.calibration.zones[0][1]))

    def measure(self, image):
        try:
            row = self.registry.lookup(image)
            basic = self.basic.measure(self.registry.aligned(image, row))
            return dict(basic, camera_pose={'valid': True, 'status': 'registered', 'reason': None,
                 'raw_camera_fixed': False, 'source_sequence': row['sequence'],
                 'residual_p95_px': row['geometry']['residual_p95_px']})
        except ValueError as error:
            basic = self.basic.measure(image)
            return dict(basic, basic_valid=False, reasons=basic['reasons']+['registration_unavailable'],
                        camera_pose={'valid': False, 'status': 'unknown', 'reason': str(error)})


class RegisteredPipeline:
    def __init__(self, base, registry):
        self.base, self.registry = base, registry
        self.visibility = ZoneVisibility(registry.calibration)

    def predict_request(self, request):
        image = request.frame.image
        row = self.registry.lookup(image)
        if row['sequence'] != request.frame.sequence or abs(row['timestamp']-request.frame.timestamp) > 1e-8:
            raise ValueError('Registration source sequence/time mismatch')
        calibration = self.registry.calibration
        matrix = np.asarray(row['geometry']['original_to_reference'])
        evidence = self.visibility.evaluate(self.registry.aligned(image, row), request.visibility)
        result = self.base.predict(image)
        mapped, outside = [], []
        for prediction in result['predictions']:
            left,top,right,bottom = prediction['bbox']
            corners = np.array(((left,top),(right,top),(right,bottom),(left,bottom))) * [image.width,image.height]
            corners = project(matrix, corners) / [image.width,image.height]
            limits = np.r_[corners.min(axis=0),corners.max(axis=0)]
            clipped = np.clip(limits,0,1)
            record = dict(prediction, original_bbox_normalized=list(prediction['bbox']))
            if clipped[0] >= clipped[2] or clipped[1] >= clipped[3]:
                outside.append(dict(record, mapped_bbox_unclipped=limits.tolist()))
                continue
            record['bbox'] = clipped.tolist()
            record['inference_geometry'] = {'calibration_id':calibration.context_id,
                'boundary_uncertain': bool((limits != clipped).any()),
                'original_rgb_sha256':row['rgb_sha256'], 'registration_sequence':row['sequence']}
            record.update(calibration.assignment(record['bbox']))
            mapped.append(record)
        result.update(predictions=mapped, outside_registered_view_predictions=outside,
                      zone_visibility=evidence, calibration_id=calibration.context_id,
                      calibration=calibration.manifest(), registration=row,
                      inference_pixel_scope='Untouched original frame; only output box coordinates map to pinned reference.')
        return result
