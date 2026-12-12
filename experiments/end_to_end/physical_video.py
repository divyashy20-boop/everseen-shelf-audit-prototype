"""Attempt physical restock validation without injected predictions or recovery."""
import json
from pathlib import Path
from .photo_video import ROOT,MODEL_PATHS,read,save,file_sha
from .physical_source import OUT as SOURCE_DIR

OUT=ROOT/'runs/physical-restock-attempt-v2'
REFERENCES={
 'rwrl:blue_lays_bag':(895,125,1195,430),
 'rwrl:wolf_bag':(635,100,824,354),
 'rwrl:red_lays_tube':(325,60,445,292),
 'rwrl:navy_lays_tube':(440,95,560,335),
 'rwrl:green_tube':(140,40,295,250),
 'rwrl:purple_tube':(225,50,388,279),
 'rwrl:tango_box':(83,95,194,237),
}

def prepare():
    import av
    if OUT.exists():raise ValueError('Use fresh attempt; preserve existing results')
    source=read(SOURCE_DIR/'source.json')['files'][0]
    video=SOURCE_DIR/'episode-000.mp4'
    assert file_sha(video)==source['sha256']
    with av.open(str(video)) as container:frame=next(container.decode(video=0));image=frame.to_image().convert('RGB')
    OUT.mkdir()
    # Crops are enrollment inputs only. Test video and query images are untouched.
    refs=[]
    for sku,bbox in REFERENCES.items():
        dest=OUT/'enrollment'/(sku.split(':')[1]+'.png');dest.parent.mkdir(exist_ok=True)
        image.crop(bbox).save(dest)
        refs.append({'sku':sku,'file':dest.relative_to(OUT).as_posix(),'sha256':file_sha(dest),
            'source_video_sha256':source['sha256'],'source_seconds':0,'pixel_xyxy':bbox})
    save(OUT/'plan.json',{'schema_version':1,'source_video':str(video),'source_sha256':source['sha256'],
        'reference_records':refs,'reference_selection':'Manual enrollment from the first original frame, before neural inference. Seen-scene diagnostic, not independent catalog accuracy.',
        'catalog_semantics':'Local visual product types, not verified manufacturer barcode/SKU identities.',
        'zone_pixel_xyxy':[850,80,1280,500],
        'visibility':[{'start':0,'end':21,'visible':True},{'start':21,'end':49,'visible':False}],
        'visibility_provenance':'Developer visual inspection of raw 5-second contact sheets: initial target countable; later camera movement and gripper overlap. Coarse supplied intervals, not independent human occlusion ground truth.',
        'expected':{'rwrl:blue_lays_bag':2},
        'physical_observations':[{'source_seconds':0,'shelf_blue_bags':1},
            {'source_seconds':5,'shelf_blue_bags':1},{'source_seconds':20,'shelf_blue_bags':1},
            {'source_seconds':35,'shelf_blue_bags':2,'gripper_overlaps_target':True},
            {'source_seconds':40,'shelf_blue_bags':2,'gripper_overlaps_target':True},
            {'source_seconds':45,'shelf_blue_bags':2,'gripper_overlaps_target':True}],
        'acceptance':{'shelf_removal_and_restock_required':True,'matching_catalog_required':True,
            'validated_visibility_and_geometry_required':True,'confirmed_open_and_resolve_required':True},
        'policy':'One bounded exploratory transfer of the frozen RPC numeric profile to newly enrolled visual classes; not calibrated for RW-RL. No threshold tuning on this video.',
        'pins':{str(p.relative_to(ROOT)):file_sha(p) for p in
            [MODEL_PATHS['checkpoint'],MODEL_PATHS['metadata'],MODEL_PATHS['postprocess'],Path(__file__).resolve()]}})
    print('Frozen physical attempt, reference crops and limitations')

def run():
    import torch
    from PIL import Image
    from shelf_audit.sku_projection import load_sku_encoder
    from shelf_audit.sku_retrieval import SKUGallery
    from shelf_audit.image_pipeline import ImagePipeline
    from shelf_audit.vision import RFDETRDetector
    from shelf_audit.camera_geometry import CameraCalibration,CalibratedDetector
    from shelf_audit.zone_visibility import CalibratedPipeline,ZoneVisibility
    from shelf_audit.video_runner import monitor_video,VisibilityTimeline
    from shelf_audit.audit_session import DurableAuditSession
    plan=read(OUT/'plan.json');assert file_sha(plan['source_video'])==plan['source_sha256']
    for path,pin in plan['pins'].items():assert file_sha(ROOT/path)==pin
    save(OUT/'execution-start.json',{'plan_sha256':file_sha(OUT/'plan.json')})
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    encoder=load_sku_encoder(MODEL_PATHS['encoder'],'cuda')
    images=[Image.open(OUT/r['file']).convert('RGB') for r in plan['reference_records']]
    gallery=SKUGallery(encoder.encode(images),list(REFERENCES),encoder.encoder_id)
    policy=read(MODEL_PATHS['postprocess'])
    gallery.save(OUT/'gallery',plan['reference_records'],policy['identity']['sku_policy'])
    gallery_sha=file_sha(OUT/'gallery/gallery.npz')
    policy['source_pins']['gallery_sha256']=gallery_sha
    policy['scope']=plan['policy'];save(OUT/'postprocess.json',policy)
    pins={'checkpoint_sha256':file_sha(MODEL_PATHS['checkpoint']),'encoder_id':encoder.encoder_id,
        'gallery_sha256':gallery_sha,'postprocess_sha256':file_sha(OUT/'postprocess.json'),'detector_threshold':.2}
    calibration=CameraCalibration('rwrl-physical-attempt','v1',1280,720,(0,0,1280,720),
        (('target',tuple(plan['zone_pixel_xyxy'])),),plan['source_sha256'])
    detector=CalibratedDetector(RFDETRDetector(MODEL_PATHS['checkpoint'],MODEL_PATHS['metadata'],.2,'cuda'),calibration)
    base=ImagePipeline(detector,encoder,gallery,policy['identity']['sku_policy'],postprocess=policy)
    image=Image.open(SOURCE_DIR/'episode-000-inspection/000.000.jpg').convert('RGB')
    save(OUT/'warmup.json',base.predict(image))
    config={'scope':'research','store_id':'rwrl-diagnostic','camera_id':calibration.camera_id,
        'planogram_version':'blue-bag-minimum-two','timeline_id':plan['source_sha256'],
        'calibration_id':calibration.context_id,
        'catalog_binding':{'namespace':'rwrl','gallery_skus':gallery.classes,'runtime_pins':pins,
            'evidence':{'source_sha256':plan['source_sha256'],'enrollment':plan['reference_records'],
                'recognition_operating_point':'Exploratory transfer; unvalidated for this footage'}},
        'zones':[{'id':'target','kind':'MISC','ordered':False,'bbox':list(calibration.normalized(plan['zone_pixel_xyxy'])),
            'expected':plan['expected'],'allowed':gallery.classes}]}
    save(OUT/'config.json',config);session=DurableAuditSession(OUT/'audit.sqlite',config,pins)
    try:
        pipeline=CalibratedPipeline(base,calibration,ZoneVisibility(calibration))
        summary=monitor_video(plan['source_video'],OUT/'worker',pipeline,realtime=True,max_seconds=49,max_frames=800,
            visibility=VisibilityTimeline(plan['visibility'],('target',)),max_result_age=1,
            audit_session=session,audit_runtime_pins=pins,zone_rois={'target':tuple(config['zones'][0]['bbox'])})
        events=session.pending_events();save(OUT/'events.json',events)
        save(OUT/'result.json',{'worker_summary':summary,'events':events,'actual_physical_video':True,
            'neural_predictions_injected':False,'operational_alerts':False,
            'physical_end_to_end_acceptance':'NOT_PASSED','reasons':[
                'Moving camera, no validated registration or full-coverage geometry.',
                'Coarse developer visibility labels; no independently validated clear view after restock.',
                'Seen-scene visual enrollment and transferred rejection thresholds, not validated manufacturer SKU recognition.',
                'This clip restocks the shelf; a shelf removal-and-return lifecycle is not established.'],
            'scope':'Executed physical-footage diagnostic. Research tasks do not establish real-world stockout/recovery accuracy.'})
        print(json.dumps({'counts':summary['counts'],'events':events,'acceptance':'NOT_PASSED'},indent=2))
    finally:session.close()

if __name__=='__main__':
    import sys
    {'prepare':prepare,'run':run}[sys.argv[1]]()
