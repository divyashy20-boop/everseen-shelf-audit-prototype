import copy
from pathlib import Path
import tempfile
import unittest
from shelf_audit.audit_session import DurableAuditSession
from shelf_audit.video_monitor import VideoCoordinator, VideoFrame
from shelf_audit.video_runner import VisibilityTimeline

PINS={'model':'controlled'}
CONFIG={'scope':'research','store_id':'controlled','camera_id':'camera','planogram_version':'v1','timeline_id':'controlled',
        'catalog_binding':{'runtime_pins':PINS,'namespace':'demo','gallery_skus':['demo:a','demo:b'],'evidence':'Injected test observations'},
        'zones':[{'id':'left','bbox':[0,0,.45,1],'expected':{'demo:a':1}},
                 {'id':'right','bbox':[.55,0,1,1],'expected':{'demo:b':1}}]}


class Gate:
    def __init__(self,name='global'): self.name=name
    def measure(self,image):
        motion=image.get(self.name,0)
        return {'motion':motion,'basic_valid':not image.get('invalid',False),'reasons':['invalid'] if image.get('invalid') else []}


def frame(n,t,left=0,right=0):
    return VideoFrame(n,t,100+t,{'global':max(left,right),'left':left,'right':right})


def coordinator(session=None):
    return VideoCoordinator(gate=Gate(),max_frame_gap=10,zone_gates={'left':Gate('left'),'right':Gate('right')},
                            on_invalidate=session.invalidate if session else None,
                            on_zone_invalidate=session.invalidate if session else None)


class PartialZoneTests(unittest.TestCase):
    def test_blocked_left_does_not_veto_clear_right_or_commit_global_cache(self):
        c=coordinator(); _,job=c.observe(frame(0,0),zone_visibility={'left':False,'right':True}); calls=[]
        result=c.complete(job,[],100.1,result_zone_visibility={'left':False,'right':True},
                          on_zone_audit=lambda f,p,v:calls.append(v),on_valid_result=lambda *a:calls.append('cache'))
        self.assertEqual(calls,[{'left':False,'right':True}])
        self.assertFalse(result['audit_eligible']); self.assertTrue(result['partial_audit_committed'])
        self.assertFalse(result['hypothesis_state_committed'])
    def test_changes_during_inference_reject_only_changed_zone(self):
        c=coordinator(); _,job=c.observe(frame(0,0),True)
        c.observe(frame(1,.1,left=.2),True); calls=[]
        result=c.complete(job,[],100.2,result_zone_visibility={'left':True,'right':True},
                          on_zone_audit=lambda f,p,v:calls.append(v))
        self.assertEqual(calls,[{'left':None,'right':True}])
        self.assertIn('zone_changed_during_inference',result['zone_held_reasons']['left'])
        self.assertFalse(result['audit_eligible'])
    def test_capture_unknown_cannot_be_promoted_by_worker_clear(self):
        c=coordinator(); _,job=c.observe(frame(0,0))
        calls=[]; result=c.complete(job,[],100.1,result_zone_visibility={'left':True,'right':True},
                                   on_zone_audit=lambda *a:calls.append(a))
        self.assertFalse(calls); self.assertFalse(any(result['zone_audit_eligible'].values()))
    def test_missing_worker_evidence_never_commits_partial_audit(self):
        c=coordinator(); _,job=c.observe(frame(0,0),True); calls=[]
        result=c.complete(job,[],100.1,on_zone_audit=lambda *a:calls.append(a))
        self.assertFalse(calls); self.assertFalse(any(result['zone_audit_eligible'].values()))
    def test_stale_or_failed_source_blocks_every_zone(self):
        for failed in (False,True):
            c=coordinator(); _,job=c.observe(frame(0,0),True)
            if failed:c.fail(.1)
            calls=[]; result=c.complete(job,[],100.2 if failed else 102,result_zone_visibility={'left':True,'right':True},
                                      on_zone_audit=lambda *a:calls.append(a))
            self.assertFalse(calls); self.assertFalse(any(result['zone_audit_eligible'].values()))
    def test_zone_clear_transition_requires_fresh_settling(self):
        c=coordinator(); c.observe(frame(0,0),zone_visibility={'left':False,'right':True})
        _,job=c.observe(frame(1,1),True)
        result=c.complete(job,[],101.1,result_zone_visibility={'left':True,'right':True},on_zone_audit=lambda *a:None)
        self.assertFalse(result['zone_audit_eligible']['left'])
        self.assertIn('zone_interaction_or_settling',result['zone_held_reasons']['left'])
        _,job=c.observe(frame(2,3),True)
        result=c.complete(job,[],103.1,result_zone_visibility={'left':True,'right':True},on_zone_audit=lambda *a:None)
        self.assertTrue(result['zone_audit_eligible']['left'])
    def test_gap_and_foreign_owner_do_not_admit_partial_result(self):
        c=coordinator(); _,job=c.observe(frame(0,0),True); c.max_frame_gap=.5
        c.observe(frame(1,2),True)
        self.assertFalse(any(c.complete(job,[],100.1,result_zone_visibility={'left':True,'right':True})['zone_audit_eligible'].values()))
        other=coordinator(); other.observe(frame(0,0),True)
        with self.assertRaisesRegex(ValueError,'another video session'): other.complete(job,[],100.2)
    def test_bad_or_inconsistent_zone_maps_fail_closed(self):
        c=coordinator(); _,job=c.observe(frame(0,0),True)
        for values in ({'left':True},{'left':True,'right':'yes'},{'left':True,'right':True,'extra':False}):
            with self.assertRaises(ValueError): c.complete(job,[],100.1,result_zone_visibility=values)
        with self.assertRaisesRegex(ValueError,'mismatch'):
            c.complete(job,[],100.1,result_visibility=True,result_zone_visibility={'left':False,'right':True})
    def test_future_left_invalidation_does_not_poison_older_right_audit_timestamp(self):
        with tempfile.TemporaryDirectory() as folder:
            session=DurableAuditSession(Path(folder)/'audit.sqlite',CONFIG,PINS)
            try:
                c=coordinator(session)
                for n,t in enumerate((0,3)):
                    _,job=c.observe(frame(n,t),True)
                    c.complete(job,[],100+t+.1,result_zone_visibility={'left':True,'right':True},
                               on_zone_audit=lambda f,p,v:session.process(str(f.sequence),f.timestamp,p,v,PINS))
                _,job=c.observe(frame(2,6),True)
                c.observe(frame(3,6.1,left=.2),True)
                result=c.complete(job,[],106.2,result_zone_visibility={'left':True,'right':True},
                                  on_zone_audit=lambda f,p,v:session.process(str(f.sequence),f.timestamp,p,v,PINS))
                self.assertEqual([e['zone'] for e in result['audit_result']['events']],['right'])
                self.assertEqual(result['audit_result']['zones']['left']['status'],'held')
            finally:session.close()
    def test_zone_timeline_unknown_defaults_and_caller_mutation(self):
        segments=[{'start':1,'end':2,'zones':{'right':True}}]
        t=VisibilityTimeline(segments,('left','right')); segments[0]['zones']['left']=True
        self.assertIsNone(t.at(1)); self.assertEqual(t.zones_at(1,('left','right')),{'left':None,'right':True})
        self.assertEqual(t.zones_at(0,('left','right')),{'left':None,'right':None})
        for bad in ([{'start':0,'end':1,'visible':True,'zones':{'left':True}}],
                    [{'start':0,'end':1,'zones':{'extra':True}}]):
            with self.assertRaises(ValueError):VisibilityTimeline(bad,('left','right'))

    def test_legacy_global_invalidator_still_runs_without_zone_invalidator(self):
        calls=[]
        c=VideoCoordinator(gate=Gate(),zone_gates={'left':Gate('left'),'right':Gate('right')},
                           on_invalidate=lambda t:calls.append(t))
        c.observe(frame(0,0),True); c.observe(frame(1,.1,left=.2),True)
        self.assertEqual(calls,[.1])

    def test_worker_rejects_same_zone_names_with_different_geometry(self):
        from shelf_audit.video_runner import monitor_video
        with tempfile.TemporaryDirectory() as folder:
            session=DurableAuditSession(Path(folder)/'audit.sqlite',CONFIG,PINS)
            try:
                with self.assertRaisesRegex(ValueError,'geometry must match'):
                    monitor_video('unused',Path(folder)/'run',object(),audit_session=session,audit_runtime_pins=PINS,
                                  zone_rois={'left':(0,0,.4,1),'right':(.55,0,1,1)})
            finally:session.close()

    def test_busy_left_bursts_do_not_reset_quiet_right_confirmation(self):
        with tempfile.TemporaryDirectory() as folder:
            session=DurableAuditSession(Path(folder)/'audit.sqlite',CONFIG,PINS)
            try:
                c=coordinator(session);events=[]
                for n in range(25):
                    t=n*.25
                    _,job=c.observe(frame(n,t,left=.2),zone_visibility={'left':False,'right':True})
                    self.assertIsNotNone(job)
                    result=c.complete(job,[],100+t+.1,result_zone_visibility={'left':False,'right':True},
                                      on_zone_audit=lambda f,p,v:session.process(str(f.sequence),f.timestamp,p,v,PINS))
                    self.assertTrue(result['zone_audit_eligible']['right'])
                    events+=result['audit_result']['events']
                self.assertEqual([(e['zone'],e['timestamp']) for e in events],[('right',6)])
            finally:session.close()


if __name__=='__main__': unittest.main()
