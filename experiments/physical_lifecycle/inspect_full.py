"""Inference-blind original-frame review and static-anchor geometry evidence."""
import hashlib
import sys
from collections import Counter
import av
import numpy as np
from PIL import Image, ImageDraw
from experiments.end_to_end.photo_video import ROOT, read, save, file_sha

OUT = ROOT / 'runs/physical-lifecycle-inspection-full-v3'
SOURCE = ROOT / 'runs/physical-lifecycle-sources-v1/mart/original.mp4'
ZONE = (55, 270, 255, 495)
ANCHORS = ((0, 0, 478, 285), (0, 500, 80, 830), (310, 500, 478, 830), (0, 710, 478, 845))
LIMITS = {'min_inliers': 20, 'max_residual_p95_px': 3.,
          'min_area_ratio': .5, 'max_area_ratio': 2., 'capture_margin_px': 4.}


def project(h, points):
    points = np.c_[points, np.ones(len(points))] @ h.T
    if not np.isfinite(points).all() or (np.abs(points[:,2]) < 1e-8).any() or not (points[:,2] > 0).all():
        raise ValueError('Invalid homogeneous projection')
    return points[:,:2] / points[:,2,None]


def assess(h, src, dst, size):
    if h is None or len(src) < LIMITS['min_inliers']:
        return {'valid': False, 'reason': 'insufficient_static_support'}
    width, height = size
    inverse = np.linalg.inv(h)
    points = project(inverse, dst)
    residual = float(np.percentile(np.linalg.norm(points-src, axis=1), 95))
    span = np.ptp(src, axis=0)
    x,y,right,bottom = ZONE
    corners = np.array(((x,y),(right,y),(right,bottom),(x,bottom)))
    mapped = project(h, corners)
    drift = float(np.max(np.linalg.norm(mapped-corners, axis=1)))
    area = abs(float(np.sum(mapped[:,0]*np.roll(mapped[:,1], -1)-mapped[:,1]*np.roll(mapped[:,0], -1)))) / 2
    area_ratio = area / ((right-x)*(bottom-y))
    margin = LIMITS['capture_margin_px']
    covered = bool((mapped[:,0] >= margin).all() and (mapped[:,0] < width-margin).all()
                   and (mapped[:,1] >= margin).all() and (mapped[:,1] < height-margin).all())
    valid = bool(residual <= LIMITS['max_residual_p95_px'] and span[0] >= width*.3 and span[1] >= height*.15
                 and covered
                 and LIMITS['min_area_ratio'] <= area_ratio <= LIMITS['max_area_ratio'])
    return {'valid': valid, 'reason': None if valid else 'registration_or_coverage_limit',
            'inliers': len(src), 'residual_p95_px': residual, 'zone_corner_displacement_px': drift,
            'area_ratio': area_ratio, 'zone_current_corners': mapped.tolist(),
            'reference_to_original': h.tolist(), 'original_to_reference': inverse.tolist()}


def run():
    if OUT.exists():
        raise ValueError('Preserve previous inspection')
    OUT.mkdir()
    save(OUT / 'plan.json', {'source_sha256': file_sha(SOURCE), 'source_video': str(SOURCE),
         'max_seconds': 64, 'zone_reference_xyxy': ZONE, 'static_anchors_xyxy': ANCHORS, 'geometry_limits': LIMITS,
         'harness_sha256': file_sha(__file__), 'matcher_sha256': file_sha(ROOT / 'experiments/physical_lifecycle/matcher.py'),
         'previous_geometry_evidence_sha256': file_sha(ROOT / 'runs/physical-lifecycle-inspection-v1/registration.json'),
         'matcher': 'SIFT2000 contrast .02, ratio .7, unique current keypoints; same RANSAC3px/.995, 20 spread inliers and .6 fraction. No product keypoints used as reference anchors.',
         'selection': 'Complete original recording, including later zoom and final clear recovery. Initial prefix lacked enough clear time for settle2 plus recover3. This is a separate dynamic-registration protocol, not the fixed-camera pose gate: mapped full-zone capture, spread static support, orientation and residual are required. Zoom between sqrt(.5) and sqrt(2) is explicitly within this recorded-source model; original source remains intact.',
         'scope': 'Inference-blind developer inspection. Static-anchor 2D registration has no 3D camera accuracy claim. Original recording and timestamps remain unmodified.'})
    sys.path.insert(0, str(ROOT / 'tools/registration-runtime'))
    from .matcher import SIFTMatcher
    with av.open(SOURCE) as video:
        reference = next(video.decode(video=0)).to_image().convert('RGB')
    reference.save(OUT / 'reference.png')
    matcher = SIFTMatcher(reference, ANCHORS)
    rows, samples = [], []
    next_sample = 0.
    with av.open(SOURCE) as video:
        for sequence, frame in enumerate(video.decode(video=0)):
            timestamp = float(frame.pts*frame.time_base)
            if timestamp > 64:
                break
            image = frame.to_image().convert('RGB')
            try:
                h, src, dst = matcher.estimate(image)
                evidence = assess(h, src, dst, image.size)
            except Exception as exc:
                evidence = {'valid': False, 'reason': type(exc).__name__+': '+str(exc)}
            rows.append({'sequence': sequence, 'timestamp': timestamp,
                         'rgb_sha256': hashlib.sha256(image.tobytes()).hexdigest(), 'geometry': evidence})
            if timestamp >= next_sample:
                name = f'{sequence:05d}-{timestamp:06.3f}.png'
                image.save(OUT / name)
                samples.append((sequence, timestamp, image.copy(), name))
                next_sample = timestamp + .5
    for start in range(0, len(samples), 30):
        selected = samples[start:start+30]
        canvas = Image.new('RGB', (5*400, ((len(selected)+4)//5)*260), 'white')
        draw = ImageDraw.Draw(canvas)
        for i,(seq,t,image,name) in enumerate(selected):
            crop = image.crop((35,260,455,505))
            crop.thumbnail((396, 230))
            x,y=(i%5)*400,(i//5)*260
            canvas.paste(crop,(x,y+24)); draw.text((x+4,y+4),f'{seq}: {t:.3f}s ORIGINAL ROI',fill='black')
        canvas.save(OUT / f'review-{start//30:02d}.jpg', quality=94)
    save(OUT / 'registration.json', {'source_sha256': file_sha(SOURCE), 'reference_rgb_sha256': hashlib.sha256(reference.tobytes()).hexdigest(),
         'plan_sha256': file_sha(OUT / 'plan.json'), 'frames': rows,
         'counts': dict(Counter('registered' if r['geometry']['valid'] else r['geometry']['reason'] for r in rows)),
         'samples': [{'sequence':s,'timestamp':t,'file':f} for s,t,_,f in samples],
         'no_neural_model_calls': True})
    print('Original geometry observations:', len(rows), Counter('registered' if r['geometry']['valid'] else r['geometry']['reason'] for r in rows), flush=True)


if __name__ == '__main__':
    run()
