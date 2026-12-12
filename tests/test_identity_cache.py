import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec('PIL') and importlib.util.find_spec('numpy'),'Optional image dependencies required')
class CacheTests(unittest.TestCase):
    def setUp(self):
        from PIL import Image
        from shelf_audit.identity_cache import IdentityCache
        self.image=Image.new('RGB',(100,100),'red'); self.cache=IdentityCache()
        self.record={'bbox':[0,0,1,1],'crop_pixel_xyxy':[0,0,100,100],'confidence':.9}
        self.product=dict(self.record,sku='a',reason=None,candidates=[['a',.95],['b',.1]],similarity=.95,margin=.85)

    def plan(self,t,**kwargs):
        return self.cache.prepare(kwargs.pop('image',self.image),kwargs.pop('records',[self.record]),t,int(t*10),
                                  kwargs.pop('epoch',0),kwargs.pop('safe',True),kwargs.pop('namespace','version1'),kwargs.pop('min_detector_confidence',.3))

    def seed(self):
        self.cache.commit(self.plan(0),[self.product]); self.cache.commit(self.plan(3),[self.product])

    def test_two_fresh_confirmations_and_original_verification_ttl(self):
        first=self.plan(0); self.cache.commit(first,[self.product])
        second=self.plan(3); self.assertFalse(second.reused); self.cache.commit(second,[self.product])
        third=self.plan(6); self.assertEqual(third.reused[0]['sku'],'a'); self.cache.commit(third,[self.product])
        self.assertEqual(self.cache.tracks[third.tracks[0]]['verified_at'],3)
        expired=self.plan(9); self.assertFalse(expired.reused); self.assertEqual(expired.reasons,('verification_expired',))

    def test_changed_product_in_same_box_gets_new_track_and_no_old_sku(self):
        from PIL import Image
        self.seed(); old=self.cache.next_id
        change=self.plan(6,image=Image.new('RGB',(100,100),'blue'))
        self.assertFalse(change.reused); self.assertGreaterEqual(change.tracks[0],old)
        self.assertEqual(change.reasons,('appearance_changed',))

    def test_incremental_appearance_drift_compares_to_fresh_identity_anchor(self):
        from PIL import Image
        self.image=Image.new('RGB',(100,100),(100,100,100)); self.seed()
        near=self.plan(4,image=Image.new('RGB',(100,100),(102,102,102))); self.assertTrue(near.reused)
        self.cache.commit(near,[self.product])
        drift=self.plan(5,image=Image.new('RGB',(100,100),(104,104,104)))
        self.assertFalse(drift.reused); self.assertEqual(drift.reasons,('identity_anchor_changed',))

    def test_ambiguous_many_to_one_and_one_to_many_do_not_reuse(self):
        self.seed(); duplicate=self.plan(6,records=[self.record,self.record])
        self.assertFalse(duplicate.reused); self.assertNotEqual(*duplicate.tracks)
        self.cache.commit(duplicate,[self.product,self.product])
        merged=self.plan(7); self.assertFalse(merged.reused); self.assertEqual(merged.reasons,('ambiguous_match',))

    def test_missing_detection_never_bridges_identity_on_return(self):
        self.seed(); old=next(iter(self.cache.tracks)); missing=self.plan(4,records=[]); self.cache.commit(missing,[])
        returning=self.plan(5); self.assertFalse(returning.reused); self.assertNotEqual(returning.tracks[0],old)

    def test_epoch_namespace_gap_resolution_and_unsafe_capture_reset(self):
        from PIL import Image
        for change in ({'epoch':1},{'namespace':'new-gallery'},{'safe':False},{'image':Image.new('RGB',(200,100),'red')}):
            self.setUp(); self.seed(); result=self.plan(6,**change); self.assertFalse(result.reused)
        self.setUp(); self.seed(); self.assertFalse(self.plan(8).reused)

    def test_rejection_and_contradiction_require_new_confirmations(self):
        self.seed(); refresh=self.plan(9); changed=dict(self.product,sku='b')
        self.cache.commit(refresh,[changed]); self.assertFalse(self.plan(10).reused)
        self.cache.commit(self.plan(11),[dict(self.product,sku=None,reason='low_similarity')])
        self.assertFalse(self.plan(12).reused)

    def test_current_low_detector_confidence_prevents_reuse(self):
        self.seed(); low=self.plan(6,records=[dict(self.record,confidence=.25)])
        self.assertFalse(low.reused); self.assertEqual(low.reasons,('low_detector_confidence',))

    def test_one_observation_cannot_supply_two_fresh_confirmations(self):
        plan=self.plan(0); self.cache.commit(plan,[self.product])
        with self.assertRaisesRegex(ValueError,'Expired/foreign'): self.cache.commit(plan,[self.product])
        self.assertFalse(self.plan(3).reused)

    def test_capacity_bound_and_foreign_or_expired_commit(self):
        from shelf_audit.identity_cache import IdentityCache
        self.cache=IdentityCache(max_tracks=1); overflow=self.plan(0,records=[self.record,self.record])
        self.assertFalse(self.cache.tracks); self.assertEqual(overflow.fresh_indices,(0,1))
        with self.assertRaisesRegex(ValueError,'Unsafe'): self.cache.commit(overflow,[self.product,self.product])
        first=self.plan(1); second=self.plan(2)
        with self.assertRaisesRegex(ValueError,'Expired/foreign'): self.cache.commit(first,[self.product])
        other=IdentityCache()
        with self.assertRaisesRegex(ValueError,'Expired/foreign'): other.commit(second,[self.product])

    def test_malformed_clocks_config_and_detection_fail_closed(self):
        from shelf_audit.identity_cache import IdentityCache
        for kwargs in ({'ttl':True},{'ttl':float('nan')},{'max_tracks':0},{'match_iou':.2,'ambiguity_iou':.3}):
            with self.assertRaises(ValueError): IdentityCache(**kwargs)
        for kwargs in ({'records':[dict(self.record,confidence=float('nan'))]}, {'records':[dict(self.record,crop_pixel_xyxy=[0,0,101,100])]}, {'safe':'yes'}):
            with self.assertRaises(ValueError): self.plan(0,**kwargs)


@unittest.skipUnless(importlib.util.find_spec('PIL') and importlib.util.find_spec('numpy'),'Optional image dependencies required')
class CacheIntegrationTests(unittest.TestCase):
    def setup_pipeline(self):
        from PIL import Image
        from shelf_audit.domain import Detection
        from shelf_audit.image_pipeline import ImagePipeline
        from shelf_audit.identity_cache import TrackedImagePipeline
        from shelf_audit.sku_retrieval import SKUGallery
        class Detector:
            def detect(self,image): return [Detection((0,0,1,1),.9)]
        class Encoder:
            encoder_id='test'
            def __init__(self): self.count=0; self.on_encode=None
            def encode(self,images):
                self.count+=len(images)
                if self.on_encode: self.on_encode()
                return [[1,0] if im.getpixel((0,0))[0]>im.getpixel((0,0))[2] else [0,1] for im in images]
        encoder=Encoder(); gallery=SKUGallery([[1,0],[0,1]],['red','blue'],'test')
        post={'geometry':{'method':'hard','iou_threshold':.4,'score_floor':.2},
              'identity':{'min_detector_confidence':.3,'sku_policy':{'threshold':.85,'margin':.05}}}
        raw=ImagePipeline(Detector(),encoder,gallery,{'threshold':.85,'margin':.05},device='cpu',postprocess=post)
        return TrackedImagePipeline(raw,{'model':'test-v1'}),encoder,Image.new('RGB',(100,100),'red')

    def coordinator(self):
        from shelf_audit.video_monitor import VideoCoordinator
        class Gate:
            def measure(self,image): return {'motion':0,'basic_valid':True,'reasons':[]}
        return VideoCoordinator(gate=Gate(),max_frame_gap=10)

    def run_request(self,c,p,image,sequence,t,visible=True,after_predict=None):
        from shelf_audit.video_monitor import VideoFrame
        _,request=c.observe(VideoFrame(sequence,t,100+t,image),visible)
        self.assertIsNotNone(request); result=p.predict_request(request)
        if after_predict: after_predict()
        completion=c.complete(request,result['predictions'],100+t+.1,on_valid_result=lambda *args:p.commit_result(request,result))
        if not completion['hypothesis_state_committed']: p.discard_result()
        return result,completion

    def test_actual_encoder_work_skipped_only_after_two_fresh_confirmations(self):
        p,encoder,image=self.setup_pipeline(); c=self.coordinator()
        for seq,t in enumerate((0,3,6)):
            result,completion=self.run_request(c,p,image,seq,t)
        self.assertEqual(encoder.count,2); self.assertEqual(result['timing']['encoder_view_count'],0)
        self.assertEqual(result['predictions'][0]['sku'],'red'); self.assertEqual(result['predictions'][0]['recognition_source'],'cache')
        self.assertTrue(completion['hypothesis_state_committed']); self.assertFalse(completion['audit_committed'])

    def test_product_change_causes_actual_fresh_recognition(self):
        from PIL import Image
        p,encoder,image=self.setup_pipeline(); c=self.coordinator()
        self.run_request(c,p,image,0,0); self.run_request(c,p,image,1,3)
        result,_=self.run_request(c,p,Image.new('RGB',(100,100),'blue'),2,6)
        self.assertEqual(encoder.count,3); self.assertEqual(result['predictions'][0]['sku'],'blue')
        self.assertEqual(result['tracking']['cache_hits'],0)

    def test_interaction_during_encoder_cannot_seed_cache_and_unsafe_views_never_reuse(self):
        from shelf_audit.video_monitor import VideoFrame
        p,encoder,image=self.setup_pipeline(); c=self.coordinator()
        result,completion=self.run_request(c,p,image,0,0,after_predict=lambda:c.observe(VideoFrame(1,.1,100.1,image),False))
        self.assertFalse(completion['hypothesis_state_committed']); self.assertFalse(p.cache.tracks)
        for seq,t in ((2,3),(3,6)):
            result,_=self.run_request(c,p,image,seq,t,visible=False)
            self.assertFalse(result['tracking']['hypothesis_state_committed']); self.assertEqual(result['tracking']['cache_hits'],0)
        self.assertEqual(encoder.count,3)

    def test_stale_result_cannot_seed_or_keep_cache(self):
        from shelf_audit.video_monitor import VideoFrame
        p,encoder,image=self.setup_pipeline(); c=self.coordinator()
        _,request=c.observe(VideoFrame(0,0,100,image),True); result=p.predict_request(request)
        completion=c.complete(request,result['predictions'],102,on_valid_result=lambda *args:p.commit_result(request,result))
        self.assertFalse(completion['hypothesis_state_committed']); p.discard_result(); self.assertFalse(p.cache.tracks)

    def test_pending_context_and_model_policy_changes_are_guarded(self):
        from shelf_audit.video_monitor import VideoFrame
        p,encoder,image=self.setup_pipeline(); c=self.coordinator()
        self.run_request(c,p,image,0,0); self.run_request(c,p,image,1,3)
        p.pipeline.postprocess['identity']['sku_policy']['threshold']=.99
        result,_=self.run_request(c,p,image,2,6)
        self.assertEqual(result['tracking']['cache_hits'],0)
        _,request=c.observe(VideoFrame(3,9,109,image),True); p.predict_request(request)
        with self.assertRaises(RuntimeError): p.predict_request(request)
        p.discard_result()

    def test_coordinator_commit_requires_predictions_and_foreign_owner_fails(self):
        from shelf_audit.video_monitor import VideoFrame
        c=self.coordinator(); _,job=c.observe(VideoFrame(0,0,100,None),True)
        with self.assertRaisesRegex(ValueError,'explicit predictions'): c.complete(job,None,100.1,on_valid_result=lambda *args:None)
        other=self.coordinator(); other.observe(VideoFrame(0,0,100,None),True)
        with self.assertRaisesRegex(ValueError,'another video session'): other.complete(job,[],100.1,on_valid_result=lambda *args:None)

    def test_track_capacity_bypasses_reuse_without_failing_valid_inference(self):
        from shelf_audit.identity_cache import IdentityCache
        from shelf_audit.domain import Detection
        p,encoder,image=self.setup_pipeline(); p.cache=IdentityCache(max_tracks=1)
        class Two:
            def detect(self,image): return [Detection((0,0,.5,1),.9),Detection((.5,0,1,1),.9)]
        p.pipeline.detector=Two(); result,completion=self.run_request(self.coordinator(),p,image,0,0)
        self.assertTrue(completion['audit_eligible']); self.assertFalse(completion['hypothesis_state_committed'])
        self.assertEqual(result['timing']['encoder_view_count'],2); self.assertFalse(p.cache.tracks)

    @unittest.skipUnless(importlib.util.find_spec('av'),'Optional decoder required')
    def test_actual_threaded_video_reuses_static_identity_and_refreshes_changed_product(self):
        import av,numpy as np,json,tempfile
        from fractions import Fraction
        from pathlib import Path
        from unittest.mock import patch
        from shelf_audit.video_runner import monitor_video,VisibilityTimeline
        from shelf_audit.video_monitor import VideoCoordinator
        from shelf_audit.scheduler import Scheduler
        p,encoder,_=self.setup_pipeline()
        def coordinator(**kwargs):
            return VideoCoordinator(scheduler=Scheduler(idle_seconds=.2,burst_seconds=.1,settle_seconds=.2),**kwargs)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'controlled.mkv'
            with av.open(str(path),'w') as container:
                stream=container.add_stream('ffv1',rate=10); stream.width=160; stream.height=90; stream.pix_fmt='bgr0'
                for sequence in range(20):
                    pattern=(np.indices((90,160)).sum(axis=0)%2*60).astype('uint8')
                    rgb=np.empty((90,160,3),dtype='uint8'); rgb[:,:,0]=140+pattern; rgb[:,:,1]=20; rgb[:,:,2]=20
                    if sequence>=10: rgb=rgb[:,:,[2,1,0]].copy()
                    frame=av.VideoFrame.from_ndarray(rgb,format='rgb24'); frame.pts=sequence; frame.time_base=Fraction(1,10)
                    for packet in stream.encode(frame): container.mux(packet)
                for packet in stream.encode(): container.mux(packet)
            with patch('shelf_audit.video_runner.VideoCoordinator',side_effect=coordinator):
                try:
                    summary=monitor_video(path,Path(folder)/'run',p,realtime=True,max_seconds=2,
                                          visibility=VisibilityTimeline([{'start':0,'end':2,'visible':True}]))
                except RuntimeError:
                    self.fail((Path(folder)/'run/summary.json').read_text())
            values=[json.loads(line) for line in (Path(folder)/'run/hypotheses.jsonl').read_text().splitlines()]
            self.assertGreater(summary['counts']['identity_cache_hits'],0)
            for value in values:
                expected='red' if value['completion']['sequence']<10 else 'blue'
                self.assertEqual(value['hypotheses']['predictions'][0]['sku'],expected)
            self.assertLess(encoder.count,summary['counts']['model_calls'])
            self.assertFalse(summary['operational_alerts'])


if __name__=='__main__': unittest.main()
