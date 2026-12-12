"""Execute the frozen combined public-footage diagnostic without injected data."""
import argparse
import json
import sys
from pathlib import Path
from .photo_video import ROOT, MODEL_PATHS, read, save, file_sha
from .combined_validation import OUT, verify_plan

EXECUTION = OUT / 'execution-plan.json'


def prepare():
    plan = verify_plan()
    save(EXECUTION, {
        'plan_sha256': file_sha(OUT / 'plan.json'),
        'recognition_calibration_sha256': file_sha(OUT / 'recognition-calibration.json'),
        'gallery_sha256': file_sha(OUT / 'gallery/gallery.npz'),
        'gallery_metadata_sha256': file_sha(OUT / 'gallery/gallery.json'),
        'postprocess_sha256': file_sha(OUT / 'postprocess.json'),
        'harness_sha256': file_sha(Path(__file__).resolve()),
        'queries': [s for s in plan['snapshots'] if s['split'] == 'query'],
        'paired_comparison': 'Same detector, generic encoder, calibrated gallery and fixed confidence limits. Full image versus one predeclared crop. Six original frames, selected before inference. No operating-point selection from queries.',
        'paced_worker': 'Complete original 48.3-second episode; pose veto, supplied visibility, cropped detection, recognition, temporal research bridge and SQLite. Moving footage is expected to hold safely; no physical positive PASS implied.'})
    print('Frozen 12 paired snapshot calls plus the original-video guarded worker')


def run():
    import av
    import torch
    from PIL import Image, ImageDraw
    from shelf_audit.sku_encoder import DINOEncoder
    from shelf_audit.sku_retrieval import SKUGallery
    from shelf_audit.image_postprocess import load_postprocess_policy
    from shelf_audit.image_pipeline import ImagePipeline
    from shelf_audit.vision import RFDETRDetector
    from shelf_audit.camera_geometry import CameraCalibration, CalibratedDetector
    from shelf_audit.zone_visibility import CalibratedPipeline, ZoneVisibility
    from shelf_audit.video_runner import monitor_video, VisibilityTimeline
    from shelf_audit.audit_session import DurableAuditSession
    from shelf_audit.camera_pose import CameraPoseGuard, PoseCheckedFrameGate
    plan = verify_plan()
    execution = read(EXECUTION)
    paths = {'plan_sha256': OUT / 'plan.json',
        'recognition_calibration_sha256': OUT / 'recognition-calibration.json',
        'gallery_sha256': OUT / 'gallery/gallery.npz',
        'gallery_metadata_sha256': OUT / 'gallery/gallery.json',
        'postprocess_sha256': OUT / 'postprocess.json',
        'harness_sha256': Path(__file__).resolve()}
    for key, path in paths.items():
        assert file_sha(path) == execution[key], key
    save(OUT / 'execution-start.json', {'execution_plan_sha256': file_sha(EXECUTION)})
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    encoder = DINOEncoder(MODEL_PATHS['encoder'] / 'base', 'cuda')
    gallery, metadata = SKUGallery.load(OUT / 'gallery', encoder.encoder_id)
    policy = load_postprocess_policy(OUT / 'postprocess.json', file_sha(MODEL_PATHS['checkpoint']),
                                     encoder.encoder_id, metadata['sha256'], .2)
    detector = RFDETRDetector(MODEL_PATHS['checkpoint'], MODEL_PATHS['metadata'], .2, 'cuda')
    geometry = plan['geometry']
    def calibration(roi, name):
        return CameraCalibration('rwrl-combined', name, 1280, 720, tuple(roi),
            (('target', tuple(geometry['zone_pixel_xyxy'])),), plan['source_sha256'])
    cropped_cal = calibration(geometry['inference_pixel_xyxy'], 'cropped-v1')
    full_cal = calibration((0, 0, 1280, 720), 'full-diagnostic')
    crop_pipeline = ImagePipeline(CalibratedDetector(detector, cropped_cal), encoder, gallery,
                                  metadata['policy'], postprocess=policy)
    full_pipeline = ImagePipeline(CalibratedDetector(detector, full_cal), encoder, gallery,
                                  metadata['policy'], postprocess=policy)
    # Add the isolated optional CPU runtime after ordinary model initialization.
    sys.path.insert(0, str(ROOT / 'tools/registration-runtime'))
    reference = Image.open(OUT / plan['snapshots'][0]['file']).convert('RGB')
    guard = CameraPoseGuard(reference, cropped_cal, geometry['anchors_pixel_xyxy'])
    save(OUT / 'warmup.json', crop_pipeline.predict(reference))
    queries = []
    for snapshot in execution['queries']:
        image = Image.open(OUT / snapshot['file']).convert('RGB')
        variants = {}
        for name, pipeline, cal in (('full', full_pipeline, full_cal), ('crop', crop_pipeline, cropped_cal)):
            result = pipeline.predict(image)
            for prediction in result['predictions']:
                prediction.update(cal.assignment(prediction['bbox']))
            eligible_blue = [p for p in result['predictions'] if p['sku'] == 'rwrl:blue_lays_bag'
                             and p['confidence'] >= .5 and p['zone_id'] == 'target'
                             and not p.get('inference_geometry', {}).get('boundary_uncertain')]
            result['diagnostic_trusted_blue_count'] = len(eligible_blue)
            result['scope'] = 'Snapshot diagnostic only: eligibility here excludes pose/visibility/temporal validation and must not create inventory tasks.'
            variants[name] = result
            preview = image.copy()
            draw = ImageDraw.Draw(preview)
            draw.rectangle(tuple(geometry['zone_pixel_xyxy']), outline='cyan', width=3)
            for prediction in result['predictions']:
                b = prediction['bbox']
                color = 'lime' if prediction in eligible_blue else 'orange'
                draw.rectangle((b[0]*1280, b[1]*720, b[2]*1280, b[3]*720), outline=color, width=2)
                if prediction['sku']:
                    draw.text((b[0]*1280, b[1]*720), prediction['sku'], fill=color)
            dest = OUT / 'query-previews' / f'{snapshot["timestamp"]:07.3f}-{name}.jpg'
            dest.parent.mkdir(exist_ok=True)
            preview.save(dest, quality=95)
        row = {'snapshot': snapshot, 'pose': guard.evaluate(image), 'variants': variants}
        queries.append(row)
        print('Original', snapshot['timestamp'], 'blue hypotheses >=.5:',
              {name: value['diagnostic_trusted_blue_count'] for name, value in variants.items()}, flush=True)
    save(OUT / 'query-results.json', queries)
    pins = {'checkpoint_sha256': file_sha(MODEL_PATHS['checkpoint']), 'encoder_id': encoder.encoder_id,
        'gallery_sha256': metadata['sha256'], 'postprocess_sha256': file_sha(OUT / 'postprocess.json'),
        'detector_threshold': .2}
    config = {'scope': 'research', 'store_id': 'rwrl-public-diagnostic',
        'camera_id': cropped_cal.camera_id, 'planogram_version': 'blue-min-two-crop-calibrated',
        'timeline_id': plan['source_sha256'], 'calibration_id': cropped_cal.context_id,
        'catalog_binding': {'namespace': 'rwrl', 'gallery_skus': gallery.classes, 'runtime_pins': pins,
            'evidence': {'source_sha256': plan['source_sha256'], 'plan_sha256': file_sha(OUT / 'plan.json'),
                        'calibration_sha256': file_sha(OUT / 'recognition-calibration.json'),
                        'scope': plan['recognition']['independence']}},
        'zones': [{'id': 'target', 'kind': 'MISC', 'ordered': False,
                   'bbox': list(cropped_cal.normalized(geometry['zone_pixel_xyxy'])),
                   'expected': plan['expected'], 'allowed': gallery.classes}]}
    save(OUT / 'config.json', config)
    session = DurableAuditSession(OUT / 'audit.sqlite', config, pins)
    try:
        pipeline = CalibratedPipeline(crop_pipeline, cropped_cal, ZoneVisibility(cropped_cal))
        summary = monitor_video(plan['source_video'], OUT / 'worker', pipeline,
            realtime=True, max_seconds=49, max_frames=800,
            roi=cropped_cal.normalized(geometry['inference_pixel_xyxy']),
            visibility=VisibilityTimeline(plan['visibility'], ('target',)),
            max_result_age=1, audit_session=session, audit_runtime_pins=pins,
            zone_rois={'target': tuple(config['zones'][0]['bbox'])},
            frame_gate=PoseCheckedFrameGate(guard, cropped_cal.normalized(geometry['inference_pixel_xyxy'])))
        events = session.pending_events()
        save(OUT / 'events.json', events)
        save(OUT / 'result.json', {'worker_summary': summary, 'events': events,
            'model_pins': pins, 'physical_end_to_end_acceptance': 'NOT_PASSED',
            'operational_alerts': False, 'predictions_injected': False,
            'additional_snapshot_model_calls': 12, 'additional_warmup_model_calls': 1,
            'scope': execution['paced_worker'],
            'limitations': [plan['physical_acceptance'], plan['recognition']['independence'],
                            plan['visibility_provenance']],
            'runtime': {'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(), 'pyav': av.__version__}})
        print('Guarded original-video counts:', json.dumps(summary['counts']), flush=True)
        print('Task events:', len(events), '| physical acceptance: NOT_PASSED')
    finally:
        session.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'run'])
    args = parser.parse_args()
    {'prepare': prepare, 'run': run}[args.command]()
