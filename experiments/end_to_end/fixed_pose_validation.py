"""Reference-only correction of clustered fixed-camera static anchor support.

The original failed anchor experiment stays intact. New anchors are selected
from a clear raw reference: fixed machine, shelf fixture and floor. Targets
and moving shoppers are not reference landmarks. No numeric limits change.
"""
import hashlib
import sys
from collections import Counter
from pathlib import Path
from .photo_video import ROOT, read, save, file_sha

OUT = ROOT / 'runs/combined-fixed-pose-v2'
INSPECTION = ROOT / 'runs/combined-validation-v1/merl-inspection'
ANCHORS = ((0, 110, 190, 650), (195, 285, 880, 334), (200, 335, 890, 650))


def prepare():
    if OUT.exists():
        raise ValueError('Fresh destination required')
    OUT.mkdir()
    save(OUT / 'plan.json', {'reference': str(INSPECTION / '001.000.png'),
        'reference_sha256': file_sha(INSPECTION / '001.000.png'),
        'source_sha256': read(INSPECTION / 'index.json')['source_sha256'],
        'anchors_pixel_xyxy': ANCHORS,
        'maximum_zone_corner_drift_px': 4, 'min_inliers': 20,
        'selection': 'Raw reference only: unchanged machine, thin shelf fixture/price rail, and empty floor. Added across-frame static floor/fixture support after v1 matched only the left machine and failed the unchanged support-spread requirement.',
        'prior_failure': 'runs/combined-validation-v1/pose-diagnostic.json',
        'pose_code_sha256': file_sha(ROOT / 'shelf_audit/camera_pose.py'),
        'harness_sha256': file_sha(Path(__file__).resolve()),
        'scope': 'Geometry-veto availability on a known fixed source; not independent calibration ground truth or automatic clear evidence.'})
    print('Prepared reference-only static anchor correction')


def run():
    import time
    from PIL import Image
    sys.path.insert(0, str(ROOT / 'tools/registration-runtime'))
    from shelf_audit.camera_pose import CameraPoseGuard
    from shelf_audit.camera_geometry import CameraCalibration
    plan = read(OUT / 'plan.json')
    assert file_sha(plan['reference']) == plan['reference_sha256']
    assert file_sha(ROOT / 'shelf_audit/camera_pose.py') == plan['pose_code_sha256']
    assert file_sha(Path(__file__).resolve()) == plan['harness_sha256']
    reference = Image.open(plan['reference']).convert('RGB')
    calibration = CameraCalibration('merl-fixed', 'fixture-floor-v2', 920, 680, (0, 0, 920, 680),
        (('shelf', (195, 30, 900, 320)),), plan['source_sha256'])
    guard = CameraPoseGuard(reference, calibration, plan['anchors_pixel_xyxy'])
    rows = []
    for snapshot in read(INSPECTION / 'index.json')['snapshots']:
        image = Image.open(INSPECTION / snapshot['file']).convert('RGB')
        started = time.perf_counter()
        rows.append({'timestamp': snapshot['timestamp'], 'sequence': snapshot['sequence'],
                     'pose': guard.evaluate(image), 'wall_ms': (time.perf_counter()-started)*1000})
    controlled = []
    for dx in (2, 12):
        image = Image.new('RGB', reference.size)
        image.paste(reference, (dx, 0))
        controlled.append({'controlled_translation_px': dx, 'pose': guard.evaluate(image)})
    save(OUT / 'result.json', {'records': rows, 'status_counts': dict(Counter(r['pose']['status'] for r in rows)),
        'controlled_translations': controlled, 'guard': guard.manifest(), 'scope': plan['scope']})
    print('Fixed original source:', dict(Counter(r['pose']['status'] for r in rows)))
    print('Artificial translation controls:', controlled)


if __name__ == '__main__':
    {'prepare': prepare, 'run': run}[sys.argv[1]]()
