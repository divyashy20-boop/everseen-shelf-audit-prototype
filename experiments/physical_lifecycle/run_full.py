"""Actual original-video neural inference to durable physical stockout/recovery."""
import argparse
import json
import sys
from pathlib import Path
from experiments.end_to_end.photo_video import ROOT, MODEL_PATHS, read, save, file_sha

OUT = ROOT / 'runs/physical-lifecycle-public-full-v6'
LABELS = ROOT / 'runs/physical-lifecycle-labels-v4'
INSPECTION = ROOT / 'runs/physical-lifecycle-inspection-multi-v5'
REFERENCE = ROOT / 'runs/physical-lifecycle-inspection-v2/reference.png'


def prepare():
    if OUT.exists():
        raise ValueError('Preserve existing physical trial')
    labels = read(LABELS / 'labels.json')
    registration = read(INSPECTION / 'registration.json')
    assert len(registration['frames']) == 1899
    source = ROOT / 'runs/physical-lifecycle-sources-v1/mart/original.mp4'
    assert file_sha(source) == labels['source_sha256'] == registration['source_sha256']
    OUT.mkdir()
    pins = [LABELS / 'labels.json', INSPECTION / 'plan.json', INSPECTION / 'registration.json', REFERENCE, INSPECTION / 'reference-station-1.png',
            MODEL_PATHS['checkpoint'],MODEL_PATHS['metadata'],MODEL_PATHS['encoder'] / 'base/encoder.json',
            MODEL_PATHS['encoder'] / 'base/dinov2.pth',MODEL_PATHS['encoder'] / 'base/dinov2-source.zip',
            ROOT / 'runs/combined-validation-v1/postprocess.json']
    pins += [ROOT / 'experiments/physical_lifecycle' / n for n in ('run_full.py','registered.py','inspect_v2.py','matcher.py','motion_v2.py','count_scope.py','inspect_multi_v5.py')]
    pins += [ROOT / 'tests/test_presence_recovery.py']
    pins += list((ROOT / 'shelf_audit').glob('*.py'))
    pins += [LABELS / r['file'] for r in labels['enrollment']]
    save(OUT / 'plan.json', {'source_video':str(source),'source_sha256':labels['source_sha256'],
        'max_seconds':64, 'max_frames':2000, 'original_frames_expected':1899,
        'zone_reference_xyxy':labels['zone_reference_xyxy'], 'visibility':labels['visibility_segments'],
        'expected':labels['expected'], 'detector_threshold':.2, 'audit_confidence_floor':.5,
        'recognition_policy': {'threshold':.75,'margin':.05,'reject_all':False},
        'geometry_policy':read(INSPECTION / 'plan.json'),
        'motion_policy':'Gaussian9/sigma2; median additive brightness compensation; causal median of three grayscale frames. Same motion20/.04, original quality checks, no future frames.',
        'count_scope':'Expected SKU count subaudit; only confident known allowed nonexpected SKU boundary crossings excluded; every weak, unknown and expected-SKU boundary record remains.',
        'temporal_policy':{'confirm_seconds':6,'clear_seconds':3,'max_gap':5},
        'acceptance': ['Trusted initial left-zone cola count one before removal.',
                      'One SHELF_STOCKOUT OPEN on clear physically removed left bottle, after existing confirmation.',
                      'Same task RESOLVED after clear physical return and existing recovery period.',
                      'No other inventory task, no events during supplied blocked windows.',
                      'Every full audited observation matches physical shortage/presence state; every positive lower-bound recovery proof is <= original-image visible-cola count. Exact-count accuracy reported separately.',
                      'Original pixels, original timestamps, actual neural boxes and identity scores; no injected detections.'],
        'frozen_pins':{p.relative_to(ROOT).as_posix():file_sha(p) for p in pins},
        'scope':'Complete original public tabletop/step physical removal/return recording, with supplied developer visibility/count labels and three manual camera calibration stations; same-scene visual enrollment; offline source-bound 2D registration and expected-SKU count projection. Engineering validation on a consumed source, not independent human ground truth, automated visibility, live operation or retail field accuracy.'})
    print('Physical lifecycle protocol frozen before neural inference.', flush=True)


def run():
    from PIL import Image
    import torch
    from shelf_audit.sku_encoder import DINOEncoder
    from shelf_audit.sku_retrieval import SKUGallery
    from shelf_audit.image_pipeline import ImagePipeline
    from shelf_audit.vision import RFDETRDetector
    from shelf_audit.camera_geometry import CameraCalibration
    from shelf_audit.audit_session import DurableAuditSession
    from shelf_audit.video_runner import monitor_video, VisibilityTimeline
    plan = read(OUT / 'plan.json')
    assert file_sha(plan['source_video']) == plan['source_sha256']
    for path,pin in plan['frozen_pins'].items():
        assert file_sha(ROOT / path) == pin, path
    save(OUT / 'execution-start.json', {'plan_sha256':file_sha(OUT / 'plan.json')})
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    encoder = DINOEncoder(MODEL_PATHS['encoder'] / 'base','cuda')
    labels = read(LABELS / 'labels.json')
    records = labels['enrollment']
    images = [Image.open(LABELS / r['file']).convert('RGB') for r in records]
    gallery = SKUGallery(encoder.encode(images),[r['sku'] for r in records],encoder.encoder_id)
    gallery.save(OUT / 'gallery',records,plan['recognition_policy'])
    prior_policy = read(ROOT / 'runs/combined-validation-v1/postprocess.json')
    policy = {'schema_version':1, 'geometry':prior_policy['geometry'],
              'identity': {'min_detector_confidence':.3,'sku_policy':plan['recognition_policy']},
              'query_method':'tight',
              'source_pins':{'detector_sha256':file_sha(MODEL_PATHS['checkpoint']),
                             'sku_encoder_id':encoder.encoder_id,'gallery_sha256':file_sha(OUT / 'gallery/gallery.npz')},
              'scope':'Unchanged numerical operating point, transferred to same-scene visual enrollment. Not manufacturer SKU calibration or fresh recognition benchmark.'}
    save(OUT / 'postprocess.json',policy)
    detector = RFDETRDetector(MODEL_PATHS['checkpoint'],MODEL_PATHS['metadata'],.2,'cuda')
    base = ImagePipeline(detector,encoder,gallery,plan['recognition_policy'],postprocess=policy)
    save(OUT / 'warmup-original.json',base.predict(Image.open(REFERENCE).convert('RGB')))
    sys.path.insert(0,str(ROOT / 'tools/registration-runtime'))
    from .registered import RegistrationIndex
    from .motion_v2 import RegisteredMotionGate
    from .count_scope import SKUScopedRegisteredPipeline
    calibration = CameraCalibration('public-mart-physical','registered-left-slot-v1',478,850,(0,0,478,850),
                                   (('left_slot',tuple(plan['zone_reference_xyxy'])),),plan['source_sha256'])
    registry = RegistrationIndex(INSPECTION / 'registration.json',calibration)
    save(OUT / 'registration-manifest.json',registry.manifest())
    pins = {'checkpoint_sha256':file_sha(MODEL_PATHS['checkpoint']),'encoder_id':encoder.encoder_id,
            'gallery_sha256':file_sha(OUT / 'gallery/gallery.npz'),'postprocess_sha256':file_sha(OUT / 'postprocess.json'),
            'detector_threshold':.2,'registration_sha256':file_sha(INSPECTION / 'registration.json')}
    config = {'scope':'research','store_id':'public-physical-mart','camera_id':calibration.camera_id,
              'planogram_version':'left-cola-facing-min-one','timeline_id':plan['source_sha256'],
              'calibration_id':calibration.context_id,
              'catalog_binding':{'namespace':'mart','gallery_skus':gallery.classes,'runtime_pins':pins,
                                'evidence':{'enrollment_sha256':file_sha(LABELS / 'labels.json'),'scope':plan['scope']}},
              'zones':[{'id':'left_slot','kind':'MISC','ordered':False,
                        'bbox':list(calibration.normalized(plan['zone_reference_xyxy'])),
                        'expected':plan['expected'],'allowed':gallery.classes}]}
    save(OUT / 'config.json',config)
    session = DurableAuditSession(OUT / 'audit.sqlite',config,pins)
    try:
        pipeline = SKUScopedRegisteredPipeline(base,registry,plan['expected'],gallery.classes)
        summary = monitor_video(plan['source_video'],OUT / 'worker',pipeline,realtime=True,
                   max_seconds=plan['max_seconds'],max_frames=plan['max_frames'],
                   roi=calibration.normalized(plan['zone_reference_xyxy']),
                   visibility=VisibilityTimeline(plan['visibility']),max_result_age=1,
                   audit_session=session,audit_runtime_pins=pins,frame_gate=RegisteredMotionGate(registry))
        events = session.pending_events()
        save(OUT / 'events.json',events)
        persisted = session.db.execute('SELECT payload FROM audit_states WHERE context=?', (session.context_id,)).fetchone()
        save(OUT / 'final-state.json',{'context_id':session.context_id,'state':json.loads(persisted[0])})
        save(OUT / 'result.json',{'worker_summary':summary,'events':events,'model_pins':pins,
             'additional_warmup_calls':1,'gallery_encoder_batches':1,'source_pixels_original':True,
             'predictions_or_counts_injected':False,'scope':plan['scope'],
             'physical_lifecycle_acceptance':'PENDING_INDEPENDENT_ACCOUNTING'})
        print(json.dumps({'counts':summary['counts'],'events':[(e['kind'],e['status'],e['timestamp']) for e in events]},indent=2),flush=True)
    finally:
        session.close()


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=('prepare','run'))
    globals()[parser.parse_args().command]()
