"""Real original public-video camera review, plus a saved fixed-source control."""
import argparse
import json
import sys
from pathlib import Path
from experiments.end_to_end.photo_video import ROOT, MODEL_PATHS, read, save, file_sha

OUT = ROOT / 'runs/camera-review-public-v1'
PRIOR = ROOT / 'runs/combined-validation-v1'


def prepare():
    if OUT.exists():
        raise ValueError('Use a new evidence destination')
    history = read(PRIOR / 'evidence-index.json')['files']
    # The prior freezer accidentally inventoried verification-reader SQLite
    # sidecars. Keep that original index; document the exact packaging repair.
    transients = {'runs/combined-validation-v1/audit.sqlite-shm',
                  'runs/combined-validation-v1/audit.sqlite-wal'}
    missing = [path for path in history if not (ROOT / path).is_file()]
    changed = [path for path, pin in history.items() if (ROOT / path).is_file() and file_sha(ROOT / path) != pin]
    assert not changed and set(missing) <= transients
    permanent = {path: pin for path, pin in history.items() if path not in transients}
    assert all(file_sha(ROOT / path) == pin for path, pin in permanent.items())
    prior_plan = read(PRIOR / 'plan.json')
    assert file_sha(prior_plan['source_video']) == prior_plan['source_sha256']
    OUT.mkdir()
    save(OUT / 'previous-evidence-audit.json', {
        'original_index_sha256': file_sha(PRIOR / 'evidence-index.json'),
        'permanent_files_matched': len(permanent), 'permanent_changes': [],
        'original_index_entries': len(history), 'missing_transient_sidecars': missing,
        'repair': 'Preserve the original index. Exclude only these two reader-created temporary SQLite sidecars from new immutable inventories; the primary database and all 297 permanent files match their original pins.',
        'source_versions': 'Current video_runner has intentionally changed. The previous pinned runtime snapshot is retained under combined-validation-v1/runtime-at-execution; old source hashes must be checked against that saved version.'})
    files = [ROOT / 'shelf_audit' / (name+'.py') for name in ('camera_review', 'camera_pose', 'video_runner',
        'video_monitor', 'audit_session', 'camera_geometry', 'zone_visibility', 'image_pipeline')]
    files += [Path(__file__).resolve(), MODEL_PATHS['checkpoint'], MODEL_PATHS['metadata']]
    files += [PRIOR / name for name in ('plan.json', 'gallery/gallery.npz', 'gallery/gallery.json', 'postprocess.json', 'recognition-calibration.json')]
    files += [ROOT / 'runs/combined-fixed-pose-v2' / name for name in ('plan.json', 'result.json')]
    save(OUT / 'plan.json', {'schema_version': 1,
        'source_video': prior_plan['source_video'], 'source_sha256': prior_plan['source_sha256'],
        'reference': str(PRIOR / prior_plan['snapshots'][0]['file']),
        'reference_sha256': prior_plan['snapshots'][0]['sha256'],
        'zone_pixel_xyxy': prior_plan['geometry']['zone_pixel_xyxy'],
        'anchors_pixel_xyxy': prior_plan['geometry']['anchors_pixel_xyxy'],
        'inference_pixel_xyxy': [0, 0, 1280, 720],
        'visibility': prior_plan['visibility'],
        'recognition_scope': prior_plan['recognition']['independence'],
        'camera_review_policy': {'confirm_seconds': 6, 'clear_seconds': 3, 'min_observations': 3, 'max_gap': 2},
        'fixed_control': 'Replay all 131 pinned original-frame pose observations from combined-fixed-pose-v2, not another neural run.',
        'acceptance': {'one_persistent_camera_task': True, 'moves_escalate_same_task': True,
                       'zero_false_fixed_camera_tasks': True, 'inventory_not_trusted': True,
                       'restart_retains_active': True, 'old_evidence_preserved': True},
        'frozen_pins': {p.relative_to(ROOT).as_posix(): file_sha(p) for p in files},
        'previous_evidence_index_sha256': file_sha(PRIOR / 'evidence-index.json'),
        'previous_permanent_files_verified': len(permanent),
        'previous_indexed_transient_sidecars': sorted(transients),
        'scope': 'Research camera review on actual source frames. Not physical stockout/recovery acceptance, automatic visibility, operational delivery or camera-pose ground truth.',
        'crop_decision': 'Use full image. The previous prescribed crop is rejected and not promoted.'})
    print('Prepared real public camera-review run; permanent historical evidence preserved:', len(permanent))


def run():
    from PIL import Image
    import torch
    from shelf_audit.camera_review import CameraReviewSession
    from shelf_audit.camera_geometry import CameraCalibration, CalibratedDetector
    from shelf_audit.camera_pose import CameraPoseGuard, PoseCheckedFrameGate
    from shelf_audit.sku_encoder import DINOEncoder
    from shelf_audit.sku_retrieval import SKUGallery
    from shelf_audit.image_postprocess import load_postprocess_policy
    from shelf_audit.image_pipeline import ImagePipeline
    from shelf_audit.vision import RFDETRDetector
    from shelf_audit.zone_visibility import CalibratedPipeline, ZoneVisibility
    from shelf_audit.video_runner import monitor_video, VisibilityTimeline
    from shelf_audit.audit_session import DurableAuditSession
    plan = read(OUT / 'plan.json')
    assert file_sha(plan['source_video']) == plan['source_sha256']
    assert file_sha(plan['reference']) == plan['reference_sha256']
    for path, pin in plan['frozen_pins'].items():
        assert file_sha(ROOT / path) == pin, path
    save(OUT / 'execution-start.json', {'plan_sha256': file_sha(OUT / 'plan.json')})
    cal = CameraCalibration('rwrl-camera-review', 'full-view-v1', 1280, 720,
        tuple(plan['inference_pixel_xyxy']), (('target', tuple(plan['zone_pixel_xyxy'])),), plan['source_sha256'])
    encoder = DINOEncoder(MODEL_PATHS['encoder'] / 'base', 'cuda')
    gallery, metadata = SKUGallery.load(PRIOR / 'gallery', encoder.encoder_id)
    policy = load_postprocess_policy(PRIOR / 'postprocess.json', file_sha(MODEL_PATHS['checkpoint']),
                                     encoder.encoder_id, metadata['sha256'], .2)
    detector = RFDETRDetector(MODEL_PATHS['checkpoint'], MODEL_PATHS['metadata'], .2, 'cuda')
    base = ImagePipeline(CalibratedDetector(detector, cal), encoder, gallery, metadata['policy'], postprocess=policy)
    reference = Image.open(plan['reference']).convert('RGB')
    save(OUT / 'warmup.json', base.predict(reference))
    sys.path.insert(0, str(ROOT / 'tools/registration-runtime'))
    guard = CameraPoseGuard(reference, cal, plan['anchors_pixel_xyxy'])
    review_config = {'scope': 'research', 'store_id': 'public-rwrl-diagnostic',
                     'camera_id': cal.camera_id, 'timeline_id': plan['source_sha256'],
                     'pose_guard': guard.manifest()}
    save(OUT / 'camera-review-config.json', review_config)
    reviews = CameraReviewSession(OUT / 'camera-review.sqlite', review_config, **plan['camera_review_policy'])
    pins = {'checkpoint_sha256': file_sha(MODEL_PATHS['checkpoint']), 'encoder_id': encoder.encoder_id,
            'gallery_sha256': metadata['sha256'], 'postprocess_sha256': file_sha(PRIOR / 'postprocess.json'),
            'detector_threshold': .2}
    inventory_config = {'scope': 'research', 'store_id': 'public-rwrl-diagnostic', 'camera_id': cal.camera_id,
        'planogram_version': 'blue-min-two-full-view-review', 'timeline_id': plan['source_sha256'], 'calibration_id': cal.context_id,
        'catalog_binding': {'namespace': 'rwrl', 'gallery_skus': gallery.classes, 'runtime_pins': pins,
                           'evidence': {'calibration_sha256': file_sha(PRIOR / 'recognition-calibration.json'),
                                        'scope': plan['recognition_scope']}},
        'zones': [{'id': 'target', 'kind': 'MISC', 'ordered': False,
                   'bbox': list(cal.normalized(plan['zone_pixel_xyxy'])), 'expected': {'rwrl:blue_lays_bag': 2},
                   'allowed': gallery.classes}]}
    save(OUT / 'inventory-config.json', inventory_config)
    inventory = DurableAuditSession(OUT / 'inventory.sqlite', inventory_config, pins)
    try:
        pipeline = CalibratedPipeline(base, cal, ZoneVisibility(cal))
        summary = monitor_video(plan['source_video'], OUT / 'worker', pipeline,
            realtime=True, max_seconds=49, max_frames=800,
            visibility=VisibilityTimeline(plan['visibility'], ('target',)), max_result_age=1,
            audit_session=inventory, audit_runtime_pins=pins,
            zone_rois={'target': tuple(inventory_config['zones'][0]['bbox'])},
            frame_gate=PoseCheckedFrameGate(guard), review_session=reviews)
        save(OUT / 'camera-review-events.json', reviews.pending_events())
        save(OUT / 'camera-review-final.json', reviews.snapshot())
        save(OUT / 'inventory-events.json', inventory.pending_events())
        save(OUT / 'result.json', {'worker_summary': summary, 'model_pins': pins,
            'additional_warmup_calls': 1, 'operational_alerts': False,
            'physical_inventory_acceptance': 'NOT_PASSED', 'scope': plan['scope']})
        print('Actual original-video counts:', summary['counts'], flush=True)
        print('Research camera-review events:', [(e['kind'], e['timestamp']) for e in reviews.pending_events()], flush=True)
    finally:
        reviews.close()
        inventory.close()
    # The fixed-source control is a replay of pinned pose evidence, not live image inference.
    fixed_plan = read(ROOT / 'runs/combined-fixed-pose-v2/plan.json')
    fixed_result = read(ROOT / 'runs/combined-fixed-pose-v2/result.json')
    fixed_config = {'scope': 'research', 'store_id': 'public-merl-diagnostic', 'camera_id': 'merl-fixed',
                    'timeline_id': fixed_plan['source_sha256'], 'pose_guard': fixed_result['guard']}
    fixed = CameraReviewSession(OUT / 'fixed-control.sqlite', fixed_config, **plan['camera_review_policy'])
    try:
        for record in fixed_result['records']:
            fixed.observe({'sequence': record['sequence'], 'timestamp': record['timestamp'],
                           'quality': {'camera_pose': record['pose']}})
        save(OUT / 'fixed-control.json', {'observations': len(fixed_result['records']),
            'snapshot': fixed.snapshot(), 'events': fixed.pending_events(),
            'scope': plan['fixed_control']})
        print('Fixed-camera evidence replay review events:', len(fixed.pending_events()))
    finally:
        fixed.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'run'])
    args = parser.parse_args()
    {'prepare': prepare, 'run': run}[args.command]()
