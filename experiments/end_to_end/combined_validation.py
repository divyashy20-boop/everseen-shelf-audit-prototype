"""Bounded, original-public-video validation of pose and crop recognition fixes.

All evidence directories are append-only. Inspection happens before query
inference; no predictions or physical product changes may be injected.
"""
import argparse
import hashlib
import sys
from pathlib import Path

from .photo_video import ROOT, MODEL_PATHS, read, save, file_sha

OUT = ROOT / 'runs/combined-validation-v1'
RW_SOURCE = ROOT / 'runs/physical-restock-source-v1'


def original_frames(path, seconds):
    """Decode originals in order, choosing the first PTS at/after each request."""
    import av
    requested = iter(sorted(set(seconds)))
    target = next(requested, None)
    results = {}
    with av.open(str(path)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            t = float(frame.pts * frame.time_base)
            if target is None:
                break
            if t + 1e-6 >= target:
                results[target] = (frame.to_image().convert('RGB'), t, index)
                target = next(requested, None)
    if target is not None:
        raise ValueError('Requested original timestamp outside source')
    return results


def prepare():
    from .physical_video import REFERENCES
    if (OUT / 'plan.json').exists():
        raise ValueError('Preserve prepared protocol')
    sources = read(RW_SOURCE / 'source.json')['files']
    for number in (0, 1):
        assert file_sha(RW_SOURCE / f'episode-{number:03d}.mp4') == sources[number]['sha256']
    frames0 = original_frames(RW_SOURCE / 'episode-000.mp4', (0, 5, 9, 13, 18, 35, 40, 45))
    frames1 = original_frames(RW_SOURCE / 'episode-001.mp4', (0,))
    specs = [('enrollment', 0, 0, sku, rect) for sku, rect in REFERENCES.items()]
    specs += [
        ('validation', 0, 5, 'rwrl:blue_lays_bag', (915, 130, 1240, 452)),
        ('validation', 1, 0, 'rwrl:wolf_bag', (453, 239, 606, 418)),
        ('validation', 1, 0, 'rwrl:red_lays_tube', (740, 207, 849, 394)),
        ('validation', 1, 0, 'rwrl:navy_lays_tube', (964, 193, 1135, 398)),
        ('validation', 1, 0, 'unknown:purple_bag', (16, 243, 199, 453)),
        ('validation', 1, 0, 'unknown:pink_bag', (245, 275, 403, 479)),
        ('validation', 1, 0, 'unknown:blue_treats', (260, 549, 407, 660)),
        ('validation', 1, 0, 'unknown:bournville', (808, 576, 937, 711)),
    ]
    records = []
    for split, episode, requested, sku, rect in specs:
        image, t, index = (frames0 if episode == 0 else frames1)[requested]
        dest = OUT / split / f'{len(records):02d}-{sku.split(":")[1]}.png'
        dest.parent.mkdir(exist_ok=True)
        image.crop(rect).save(dest)
        records.append({'split': split, 'sku': sku, 'file': dest.relative_to(OUT).as_posix(),
                        'sha256': file_sha(dest), 'episode': episode, 'source_seconds': t,
                        'source_sequence': index, 'source_sha256': sources[episode]['sha256'],
                        'pixel_xyxy': list(rect)})
    snapshots = []
    for requested, (image, t, index) in frames0.items():
        dest = OUT / 'rwrl-originals' / f'{t:07.3f}.png'
        dest.parent.mkdir(exist_ok=True)
        image.save(dest)
        snapshots.append({'timestamp': t, 'sequence': index, 'file': dest.relative_to(OUT).as_posix(),
                          'sha256': file_sha(dest), 'rgb_sha256': hashlib.sha256(image.tobytes()).hexdigest(),
                          'split': 'enrollment' if requested == 0 else 'validation' if requested == 5 else 'query'})
    pins = [MODEL_PATHS[k] for k in ('checkpoint', 'metadata', 'postprocess')]
    pins += [MODEL_PATHS['encoder'] / 'base' / n for n in ('encoder.json', 'dinov2.pth', 'dinov2-source.zip')]
    pins += sorted((ROOT / 'shelf_audit').glob('*.py'))
    pins += [Path(__file__).resolve()]
    plan = {
        'schema_version': 1, 'source_video': str(RW_SOURCE / 'episode-000.mp4'),
        'source_sha256': sources[0]['sha256'], 'validation_source_sha256': sources[1]['sha256'],
        'records': records, 'snapshots': snapshots,
        'recognition': {'encoder': 'Frozen generic DINOv2 ViT-S/14 base, no RPC projection',
                        'rationale': 'RPC-specific learned projection is out of domain for these new physical product types.',
                        'catalog_semantics': 'Seven locally labelled visual types; manufacturer SKU/barcode identities unverified.',
                        'calibration_method': 'Existing fixed score/margin grid; validation only; min precision .95, max unknown accept .05; reject all if infeasible.',
                        'independence': 'Three known validation crops from another original episode; blue validation is another time in the same scene. Four unknown types from episode 1. Tiny seen-scene engineering diagnostic, not a SKU accuracy benchmark.'},
        'geometry': {'width': 1280, 'height': 720, 'zone_pixel_xyxy': [850, 80, 1280, 500],
                     'inference_pixel_xyxy': [820, 50, 1280, 540],
                     'anchors_pixel_xyxy': [[0, 0, 1280, 80], [500, 510, 1280, 720]],
                     'maximum_zone_corner_drift_px': 4,
                     'action': 'Hold moved/unknown pose; require recalibration. No rectification or automatically clear view.'},
        'visibility': [{'start': 0, 'end': 21, 'visible': True}, {'start': 21, 'end': 49, 'visible': False}],
        'visibility_provenance': 'Same coarse developer-supplied raw-frame intervals as attempt v2. Not independent or automatic clear validation.',
        'expected': {'rwrl:blue_lays_bag': 2},
        'query_truth': [{'timestamp': t, 'target_blue_count': 1 if t < 21 else 2,
                         'recovery_clear_established': False} for t in (9, 13, 18, 35, 40, 45)],
        'physical_acceptance': 'Not established: moving robot camera, gripper after restock, no shelf removal/return cycle.',
        'preparation_pins': {p.relative_to(ROOT).as_posix(): file_sha(p) for p in pins},
        'changes': 'One prescribed crop, one generic encoder and validation-only rejection policy, one fixed pose veto. No threshold sweep on query frames.',
    }
    save(OUT / 'plan.json', plan)
    save(OUT / 'source-intake.json', {
        'MERL': {'video_sha256': read(ROOT / 'runs/video-source/source.json')['video_sha256'],
                 'snapshots_reviewed': 131, 'fixed_camera': True,
                 'suitability': 'Negative-control/occlusion footage available. No confidently countable complete target removal, sustained clear shortage, and clear return lifecycle established from 1-second raw inspection.',
                 'reasons': ['Several interactions are on partly hidden lower trays or the cropped right edge.',
                             'Front-packet removal may expose stock behind it; action labels are not inventory labels.']},
        'github-checkout-candidate': {'sha256': '93e3f7aa893d781e61de49855d736662ab32b54d026f008a55b285b06cdbfd0b',
                                     'suitability': 'Rejected after raw inspection: wide crowded checkout; no usable countable shelf lifecycle.'},
        'RW-RL': {'suitability': 'Real physical restock diagnostic retained. Moving-camera safety veto and recognition fixes can be measured; full positive acceptance cannot be inferred.'}})
    print('Frozen combined protocol:', len(records), 'enrollment/validation crops and six original query frames')


def verify_plan():
    plan = read(OUT / 'plan.json')
    assert file_sha(plan['source_video']) == plan['source_sha256']
    for path, pin in plan['preparation_pins'].items():
        assert file_sha(ROOT / path) == pin, path
    for record in plan['records'] + plan['snapshots']:
        assert file_sha(OUT / record['file']) == record['sha256']
    return plan


def pose_diagnostic():
    import time
    from collections import Counter
    from PIL import Image
    sys.path.insert(0, str(ROOT / 'tools/registration-runtime'))
    from shelf_audit.camera_geometry import CameraCalibration
    from shelf_audit.camera_pose import CameraPoseGuard
    plan = verify_plan()
    geometry = plan['geometry']
    calibration = CameraCalibration('rwrl-combined', 'v1', 1280, 720,
        tuple(geometry['inference_pixel_xyxy']), (('target', tuple(geometry['zone_pixel_xyxy'])),), plan['source_sha256'])
    reference = Image.open(OUT / plan['snapshots'][0]['file']).convert('RGB')
    guard = CameraPoseGuard(reference, calibration, geometry['anchors_pixel_xyxy'])
    records = []
    for t, (image, actual, index) in original_frames(plan['source_video'], range(49)).items():
        started = time.perf_counter()
        value = guard.evaluate(image)
        records.append({'timestamp': actual, 'sequence': index, 'pose': value,
                        'wall_ms': (time.perf_counter() - started) * 1000})
    # Known artificial image translations verify ORB independently of mock tests.
    # These images never enter physical inference or temporal inventory claims.
    controlled = []
    for dx in (0, 2, 12):
        image = Image.new('RGB', reference.size)
        image.paste(reference, (dx, 0))
        controlled.append({'controlled_translation_px': dx, 'pose': guard.evaluate(image)})
    merl = read(OUT / 'merl-inspection/index.json')
    merl_reference = Image.open(OUT / 'merl-inspection/001.000.png').convert('RGB')
    merl_cal = CameraCalibration('merl-fixed', 'pose-control', 920, 680, (0, 0, 920, 680),
        (('shelf', (195, 30, 900, 320)),), merl['source_sha256'])
    merl_guard = CameraPoseGuard(merl_reference, merl_cal, ((0, 110, 190, 600), (200, 650, 900, 680)))
    merl_records = []
    for snapshot in merl['snapshots']:
        image = Image.open(OUT / 'merl-inspection' / snapshot['file']).convert('RGB')
        merl_records.append({'timestamp': snapshot['timestamp'], 'pose': merl_guard.evaluate(image)})
    save(OUT / 'pose-diagnostic.json', {'rwrl': {'manifest': guard.manifest(), 'records': records,
        'status_counts': dict(Counter(r['pose']['status'] for r in records))},
        'controlled_translations': controlled,
        'merl': {'manifest': merl_guard.manifest(), 'records': merl_records,
                 'status_counts': dict(Counter(r['pose']['status'] for r in merl_records))},
        'scope': 'Original-frame pose veto diagnostic plus explicitly artificial ORB controls. No image rectification, independent geometry ground truth or product lifecycle claim.'})
    print('Original pose statuses:', dict(Counter(r['pose']['status'] for r in records)))
    print('Fixed MERL statuses:', dict(Counter(r['pose']['status'] for r in merl_records)))
    print('Controlled translations:', controlled)


def calibrate():
    import torch
    from PIL import Image
    from shelf_audit.sku_encoder import DINOEncoder
    from shelf_audit.sku_retrieval import SKUGallery, calibrate_rejection
    plan = verify_plan()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    encoder = DINOEncoder(MODEL_PATHS['encoder'] / 'base', 'cuda')
    enrollment = [r for r in plan['records'] if r['split'] == 'enrollment']
    validation = [r for r in plan['records'] if r['split'] == 'validation']
    gallery = SKUGallery(encoder.encode([Image.open(OUT / r['file']).convert('RGB') for r in enrollment]),
                         [r['sku'] for r in enrollment], encoder.encoder_id)
    ranked = gallery.rank(encoder.encode([Image.open(OUT / r['file']).convert('RGB') for r in validation]))
    calibration = calibrate_rejection(ranked, [r['sku'] for r in validation], gallery.classes)
    save(OUT / 'recognition-calibration.json', {'calibration': calibration,
        'validation_rankings': [dict(record=r, ranking=q, decision=gallery.decide(q, calibration['policy']))
                                for r, q in zip(validation, ranked)],
        'scope': plan['recognition']['independence'], 'test_queries_used': False,
        'encoder_id': encoder.encoder_id, 'encoder_calls': 2})
    gallery.save(OUT / 'gallery', enrollment, calibration['policy'])
    postprocess = read(MODEL_PATHS['postprocess'])
    postprocess['source_pins'] = {'detector_sha256': file_sha(MODEL_PATHS['checkpoint']),
        'sku_encoder_id': encoder.encoder_id, 'gallery_sha256': file_sha(OUT / 'gallery/gallery.npz')}
    postprocess['identity']['sku_policy'] = calibration['policy']
    postprocess['scope'] = plan['recognition']['independence']
    save(OUT / 'postprocess.json', postprocess)
    print('Validation-only calibration:', calibration)


def inspect_merl():
    import av
    from PIL import Image, ImageDraw
    video = ROOT / 'runs/video-source/1_1_crop.mp4'
    meta = read(ROOT / 'runs/video-source/source.json')
    assert file_sha(video) == meta['video_sha256']
    dest = OUT / 'merl-inspection'
    if dest.exists():
        raise ValueError('Preserve existing raw inspection')
    dest.mkdir(parents=True)
    records, tiles = [], []
    next_time = 0.
    with av.open(str(video)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            t = float(frame.pts * frame.time_base)
            if t + 1e-6 < next_time:
                continue
            image = frame.to_image().convert('RGB')
            name = f'{t:07.3f}.png'
            image.save(dest / name)
            tile = Image.new('RGB', (460, 365), 'white')
            tile.paste(image.resize((460, 340)), (0, 0))
            ImageDraw.Draw(tile).text((8, 344), f'original {t:.3f}s | frame {index}', fill='black')
            records.append({'timestamp': t, 'sequence': index, 'file': name,
                            'rgb_sha256': hashlib.sha256(image.tobytes()).hexdigest()})
            tiles.append(tile)
            next_time += 1.
    for start in range(0, len(tiles), 12):
        sheet = Image.new('RGB', (1840, 1095), '#eeeeee')
        for k, tile in enumerate(tiles[start:start+12]):
            sheet.paste(tile, ((k % 4) * 460, (k // 4) * 365))
        sheet.save(dest / f'contact-{start//12:02d}.jpg', quality=95)
    save(dest / 'index.json', {
        'source_sha256': meta['video_sha256'], 'source': str(video),
        'selection': 'One original frame at each integer second, before any new model query. No edits.',
        'scope': 'Developer source-suitability inspection; not independent stock-count ground truth.',
        'snapshots': records})
    print('Saved original MERL inspection:', len(records), 'frames')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['inspect-merl', 'prepare', 'pose', 'calibrate'])
    args = parser.parse_args()
    {'inspect-merl': inspect_merl, 'prepare': prepare, 'pose': pose_diagnostic, 'calibrate': calibrate}[args.command]()
