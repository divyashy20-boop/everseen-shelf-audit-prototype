import unittest
import numpy as np
from shelf_audit.camera_geometry import CameraCalibration
from shelf_audit.camera_pose import assess_pose,CameraPoseGuard,PoseCheckedFrameGate
from shelf_audit.video_monitor import VideoCoordinator,VideoFrame

POINTS=np.array([(x,y) for x in (10,35,60,85,110) for y in (10,35,60,85)],dtype=float)
CAL=CameraCalibration('test','v1',128,96,(0,0,128,96),(('zone',(20,20,100,90)),))


class CameraPoseTests(unittest.TestCase):
    def test_same_pose_and_small_noise_accept_but_translation_requires_recalibration(self):
        result=assess_pose(np.eye(3),POINTS,POINTS+.25,128,96,[(20,20,100,90)])
        self.assertTrue(result['valid'])
        shifted=np.array([[1,0,8],[0,1,0],[0,0,1]],dtype=float)
        result=assess_pose(shifted,POINTS,POINTS+[8,0],128,96,[(20,20,100,90)])
        self.assertEqual(result['status'],'moved');self.assertFalse(result['valid'])

    def test_clustered_support_does_not_certify_whole_zone(self):
        points=POINTS*.05+20
        self.assertFalse(assess_pose(np.eye(3),points,points,128,96,[(20,20,100,90)])['valid'])

    def test_inconsistent_matches_singular_or_missing_estimate_hold(self):
        for h in (None,np.zeros((3,3)),np.eye(2),np.full((3,3),float('nan'))):
            self.assertFalse(assess_pose(h,POINTS,POINTS,128,96,[(20,20,100,90)])['valid'])
        self.assertFalse(assess_pose(np.eye(3),POINTS,POINTS+7,128,96,[(20,20,100,90)])['valid'])

    def test_provider_failure_is_unknown_even_with_quality_clear(self):
        from PIL import Image
        class Matcher:
            def estimate(self,image):raise RuntimeError('lost landmarks')
        reference=Image.fromarray(np.random.default_rng(1).integers(30,230,(96,128,3),dtype=np.uint8))
        guard=CameraPoseGuard(reference,CAL,[(0,0,128,96)],Matcher())
        changed=reference.copy();changed.putpixel((0,0),(0,0,0))
        gate=PoseCheckedFrameGate(guard)
        self.assertFalse(gate.measure(changed)['basic_valid'])
        self.assertEqual(guard.evaluate(changed)['reason'],'registration_failed')
        self.assertFalse(guard.evaluate(reference.resize((64,48)))['valid'])

    def test_camera_shift_rejects_inflight_audit_and_recovery_settles(self):
        from PIL import Image
        class Matcher:
            shift=0
            def estimate(self,image):
                h=np.array([[1,0,self.shift],[0,1,0],[0,0,1]],dtype=float)
                return h,POINTS,POINTS+[self.shift,0]
        reference=Image.fromarray(np.random.default_rng(2).integers(30,230,(96,128,3),dtype=np.uint8))
        image=reference.copy();image.putpixel((0,0),(0,0,0))
        matcher=Matcher();guard=CameraPoseGuard(reference,CAL,[(0,0,128,96)],matcher)
        c=VideoCoordinator(gate=PoseCheckedFrameGate(guard))
        _,job=c.observe(VideoFrame(0,0,100,image),True)
        matcher.shift=8;c.observe(VideoFrame(1,.1,100.1,image),True)
        calls=[];r=c.complete(job,[],100.2,on_audit=lambda *a:calls.append(a))
        self.assertFalse(calls);self.assertFalse(r['audit_eligible'])
        matcher.shift=0;row,_=c.observe(VideoFrame(2,.2,100.2,image),True)
        self.assertFalse(row['audit_eligible_at_capture'])

    def test_invalid_limits_are_rejected(self):
        for value in (0,-1,True,float('nan')):
            with self.assertRaises(ValueError):assess_pose(np.eye(3),POINTS,POINTS,128,96,[(20,20,100,90)],max_drift=value)


if __name__=='__main__':unittest.main()
