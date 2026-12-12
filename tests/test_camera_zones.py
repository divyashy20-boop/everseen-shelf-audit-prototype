import unittest
from dataclasses import FrozenInstanceError, replace
try:
    import numpy as np
    from PIL import Image
except ImportError:
    np=Image=None
from shelf_audit.camera_geometry import CameraCalibration, CalibratedDetector
from shelf_audit.domain import Detection
from shelf_audit.zone_visibility import ZoneVisibility, CalibratedPipeline
from shelf_audit.video_monitor import VideoCoordinator, VideoFrame
from shelf_audit.image_pipeline import ImagePipeline
from shelf_audit.sku_retrieval import SKUGallery
from shelf_audit.identity_cache import IdentityCache


def calibration():
    return CameraCalibration('camera','v1',320,180,(40,0,280,180),
                             (('left',(40,0,160,180)),('right',(160,0,280,180))))


def image():
    pattern=np.random.default_rng(17).integers(60,200,(180,320),dtype=np.uint8)
    return Image.fromarray(pattern).convert('RGB')


class Provider:
    def __init__(self,mask): self.mask=mask; self.calls=0
    def predict(self,im):
        self.calls+=1
        if isinstance(self.mask,Exception): raise self.mask
        return {'person_mask':self.mask,'person_count':1}


@unittest.skipUnless(np is not None and Image is not None,'Optional image dependencies required')
class GeometryTests(unittest.TestCase):
    def test_detector_receives_exact_crop_and_maps_original_coordinates(self):
        class Detector:
            def detect(self,im): self.seen=im; return [Detection((.1,.2,.4,.8),.9)]
        d=Detector(); c=calibration(); rgb=np.arange(180*320*3,dtype=np.uint8).reshape(180,320,3)
        result=CalibratedDetector(d,c).detect(rgb)[0]
        np.testing.assert_array_equal(d.seen,rgb[:,40:280]); self.assertFalse(np.shares_memory(d.seen,rgb))
        np.testing.assert_allclose(result.bbox,(64/320,.2,136/320,.8),atol=1e-12)
        self.assertFalse(result.inference_geometry['boundary_uncertain'])

    def test_dimension_and_non_rgb_fail_closed(self):
        d=CalibratedDetector(None,calibration())
        for array in (np.zeros((180,320)),np.zeros((181,320,3))):
            with self.assertRaises(ValueError): d.detect(array)

    def test_immutable_nested_configuration_and_version_namespace(self):
        c=CameraCalibration('c','1',20,20,[0,0,20,20],[['z',[0,0,20,20]]])
        self.assertIsInstance(c.zones[0][1],tuple)
        with self.assertRaises(FrozenInstanceError): c.version='2'
        self.assertNotEqual(c.context_id,replace(c,version='2').context_id)

    def test_invalid_calibrations_rejected(self):
        for change in ({'width':True},{'source_video_sha256':'bad'},{'zones':(('a',(0,0,100,100)),)},
                       {'zones':(('a',(40,0,160,180)),('a',(160,0,280,180)))},
                       {'inference_pixel_xyxy':(0.,0,320,180)}):
            with self.assertRaises(ValueError): replace(calibration(),**change)

    def test_unique_containment_partial_and_spanning_assignment(self):
        c=calibration()
        self.assertEqual(c.assignment((.2,.2,.4,.8))['zone_id'],'left')
        self.assertEqual(c.assignment((.4,.2,.6,.8))['zone_reason'],'ambiguous_zone')
        self.assertEqual(c.assignment((0,.2,.3,.8))['zone_reason'],'partial_zone_coverage')
        self.assertEqual(c.assignment((0,.2,.1,.8))['zone_reason'],'outside_calibrated_zones')

    def test_overlapping_zone_is_not_assigned_even_with_unique_containment(self):
        c=replace(calibration(),zones=(('a',(40,0,200,180)),('b',(160,0,280,180))))
        self.assertEqual(c.assignment((100/320,.2,180/320,.8))['zone_reason'],'ambiguous_zone')

    def test_original_rgb_recognition_crop_and_edge_identity_rejection(self):
        class Detector:
            def detect(self,im): return [Detection((0,0,.5,.5),.9)]
        class Encoder:
            encoder_id='test'
            def encode(self,images): self.seen=images; return [[1,0] for _ in images]
        e=Encoder(); c=calibration(); im=image(); gallery=SKUGallery([[1,0],[0,1]],['a','b'],'test')
        p=ImagePipeline(CalibratedDetector(Detector(),c),e,gallery,{'threshold':.85,'margin':.05},device='cpu')
        result=p.predict(im); record=result['predictions'][0]
        self.assertEqual(e.seen[0].size,(120,90))
        np.testing.assert_array_equal(np.array(e.seen[0]),np.array(im)[:90,40:160])
        self.assertIsNone(record['sku']); self.assertEqual(record['reason'],'roi_boundary_uncertain')

    def test_boundary_cannot_reuse_confirmed_identity(self):
        c=IdentityCache(); im=image(); r={'bbox':[.2,.2,.4,.8],'confidence':.9,'crop_pixel_xyxy':[64,36,128,144]}
        product=dict(r,sku='a',reason=None,candidates=[['a',1],['b',0]],similarity=1,margin=1)
        for t in (0,3): c.commit(c.prepare(im,[r],t,int(t),0,True,'same',.3),[product])
        plan=c.prepare(im,[dict(r,inference_geometry={'boundary_uncertain':True})],6,6,0,True,'same',.3)
        self.assertFalse(plan.reused); self.assertEqual(plan.reasons,('roi_boundary_uncertain',))


@unittest.skipUnless(np is not None and Image is not None,'Optional image dependencies required')
class VisibilityTests(unittest.TestCase):
    def test_person_overlap_blocks_one_zone_without_clearing_other(self):
        mask=np.zeros((180,320),bool); mask[:,40:100]=True
        z=ZoneVisibility(calibration(),Provider(mask)).evaluate(image())
        self.assertFalse(z['zones']['left']['visible']); self.assertIsNone(z['zones']['right']['visible'])
        self.assertEqual(z['zones']['left']['person_mask_fraction'],.5); self.assertFalse(z['global_visibility'])

    def test_no_person_is_unknown_and_supplied_clear_can_be_vetoed(self):
        empty=np.zeros((180,320),bool); gate=ZoneVisibility(calibration(),Provider(empty))
        self.assertIsNone(gate.evaluate(image())['global_visibility'])
        self.assertTrue(gate.evaluate(image(),True)['global_visibility'])
        empty[:,40:100]=True
        self.assertFalse(gate.evaluate(image(),True)['global_visibility'])

    def test_model_failure_and_malformed_mask_never_clear(self):
        for mask in (RuntimeError('failed'),np.zeros((2,2),bool),np.zeros((180,320),float)):
            result=ZoneVisibility(calibration(),Provider(mask)).evaluate(image(),True)
            self.assertIsNone(result['global_visibility']); self.assertEqual(result['provider']['status'],'failed')

    def test_supplied_blocked_skips_model_and_missing_zone_is_unknown(self):
        provider=Provider(RuntimeError('should not run')); z=ZoneVisibility(calibration(),provider)
        self.assertFalse(z.evaluate(image(),False)['global_visibility']); self.assertEqual(provider.calls,0)
        clean=ZoneVisibility(calibration()).evaluate(image(),{'left':True})
        self.assertTrue(clean['zones']['left']['visible']); self.assertIsNone(clean['zones']['right']['visible'])

    def test_invalid_quality_or_supplied_values_cannot_clear(self):
        gate=ZoneVisibility(calibration())
        self.assertIsNone(gate.evaluate(Image.new('RGB',(320,180)),True)['global_visibility'])
        for supplied in ('yes',{'bad':True},{'left':1}):
            with self.assertRaises(ValueError): gate.evaluate(image(),supplied)

    def test_worker_visibility_veto_prevents_commit(self):
        class Gate:
            def measure(self,im): return {'motion':0,'basic_valid':True,'reasons':[]}
        for visible,reason in ((False,'result_visibility_blocked'),(None,'result_visibility_unknown')):
            c=VideoCoordinator(gate=Gate()); _,job=c.observe(VideoFrame(0,0,100,image()),True); calls=[]
            completion=c.complete(job,[],100.1,result_visibility=visible,on_valid_result=lambda *a:calls.append(a))
            self.assertIn(reason,completion['held_reasons']); self.assertFalse(calls)

    def test_worker_clear_cannot_override_capture_unknown(self):
        class Gate:
            def measure(self,im): return {'motion':0,'basic_valid':True,'reasons':[]}
        c=VideoCoordinator(gate=Gate()); _,job=c.observe(VideoFrame(0,0,100,image()))
        self.assertIn('visibility_unknown',c.complete(job,[],100.1,result_visibility=True)['held_reasons'])

    def test_calibrated_wrapper_passes_veto_before_cache_and_binds_request(self):
        class Inner:
            detector=type('Detector',(),{'context_id':calibration().context_id})()
            def synchronize(self): pass
            def predict_request(self,request): self.seen=request; return {'predictions':[],'timing':{}}
            def commit_result(self,request,result): self.committed=request; return True
            def discard_result(self): pass
        class Gate:
            def measure(self,im): return {'motion':0,'basic_valid':True,'reasons':[]}
        c=VideoCoordinator(gate=Gate()); _,job=c.observe(VideoFrame(0,0,100,image()),True)
        mask=np.zeros((180,320),bool); mask[:,40:100]=True
        inner=Inner(); p=CalibratedPipeline(inner,calibration(),ZoneVisibility(calibration(),Provider(mask)))
        result=p.predict_request(job); self.assertFalse(inner.seen.visibility)
        self.assertTrue(p.commit_result(job,result)); self.assertIs(inner.committed,inner.seen)
        with self.assertRaises(ValueError): p.commit_result(job,result)

    def test_actual_cache_confirmations_then_person_veto_force_fresh_identity(self):
        from shelf_audit.identity_cache import TrackedImagePipeline
        class Detector:
            def detect(self,im): return [Detection((.1,.2,.4,.8),.9)]
        class Encoder:
            encoder_id='test'
            def __init__(self): self.calls=0
            def encode(self,images): self.calls+=len(images); return [[1,0] for _ in images]
        class Gate:
            def measure(self,im): return {'motion':0,'basic_valid':True,'reasons':[]}
        e=Encoder(); c=calibration(); gallery=SKUGallery([[1,0],[0,1]],['a','b'],'test')
        post={'geometry':{'method':'hard','iou_threshold':.4,'score_floor':.2},
              'identity':{'min_detector_confidence':.3,'sku_policy':{'threshold':.85,'margin':.05}}}
        base=ImagePipeline(CalibratedDetector(Detector(),c),e,gallery,{'threshold':.85,'margin':.05},device='cpu',postprocess=post)
        tracked=TrackedImagePipeline(base,{'model':'fixed'}); mask=np.zeros((180,320),bool)
        p=CalibratedPipeline(tracked,c,ZoneVisibility(c,Provider(mask))); coordinator=VideoCoordinator(gate=Gate(),max_frame_gap=10)
        for sequence,t in enumerate((0,3,6)):
            if t==6: mask[:,40:100]=True
            _,job=coordinator.observe(VideoFrame(sequence,t,100+t,image()),True); result=p.predict_request(job)
            complete=coordinator.complete(job,result['predictions'],100+t+.1,
                result_visibility=result['zone_visibility']['global_visibility'],on_valid_result=lambda *a:p.commit_result(job,result))
            if not complete['hypothesis_state_committed']: p.discard_result()
            if t<6: self.assertTrue(complete['hypothesis_state_committed'])
            else:
                self.assertFalse(complete['hypothesis_state_committed']); self.assertEqual(result['tracking']['cache_hits'],0)
                self.assertIn('result_visibility_blocked',complete['held_reasons'])
        self.assertEqual(e.calls,3); self.assertFalse(tracked.cache.tracks)


if __name__=='__main__': unittest.main()
