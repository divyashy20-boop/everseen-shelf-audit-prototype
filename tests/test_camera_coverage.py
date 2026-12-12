"""Research v2 migration checks against the real versioned camera configuration."""
import hashlib,json,unittest
from pathlib import Path
try:
    import numpy as np
    from PIL import Image
except ImportError:
    np=Image=None
from shelf_audit.camera_geometry import CameraCalibration,CalibratedDetector
from shelf_audit.domain import Detection
from shelf_audit.zone_visibility import ZoneVisibility
from shelf_audit.visibility_recovery import VisibilityRecovery
from shelf_audit.visibility_labels import validate_labels

ROOT=Path(__file__).resolve().parents[1]

class CoverageMigrationTests(unittest.TestCase):
    def setUp(self):
        self.old=CameraCalibration.load(ROOT/'configs/merl_camera_research.json')
        self.new=CameraCalibration.load(ROOT/'configs/merl_camera_research_v2.json')

    def test_original_file_and_zones_preserved_new_context(self):
        self.assertEqual(hashlib.sha256((ROOT/'configs/merl_camera_research.json').read_bytes()).hexdigest(),'94473c40f001de537d974985f171f6b1460fd8ada4d412b27804653fd0c14466')
        self.assertEqual(self.new.zones[:3],self.old.zones)
        self.assertNotEqual(self.new.context_id,self.old.context_id)
        self.assertEqual(self.new.source_video_sha256,self.old.source_video_sha256)

    @unittest.skipUnless(np is not None and Image is not None,'Optional image dependencies required')
    def test_lower_rows_in_actual_rgb_crop_original_coordinates(self):
        class Detector:
            def detect(self,rgb): self.seen=rgb; return [Detection((.3,.85,.4,.95),.9)]
        d=Detector(); rgb=np.arange(680*920*3,dtype=np.uint8).reshape(680,920,3)
        result=CalibratedDetector(d,self.new).detect(rgb)[0]
        np.testing.assert_array_equal(d.seen,rgb[25:330,180:920])
        np.testing.assert_allclose(result.bbox,(402/920,284.25/680,476/920,314.75/680),atol=1e-12)
        self.assertEqual(self.new.assignment(result.bbox)['zone_id'],'shelf_left_bottom')
        self.assertEqual(self.old.assignment(result.bbox)['zone_reason'],'outside_calibrated_zones')

    def test_zone_boundary_is_ambiguous_not_silently_assigned(self):
        self.assertEqual(self.new.assignment(self.new.normalized((520,290,540,310)))['zone_reason'],'ambiguous_zone')
        self.assertEqual(self.new.assignment(self.new.normalized((700,290,740,320)))['zone_id'],'shelf_right_bottom')

    @unittest.skipUnless(np is not None and Image is not None,'Optional image dependencies required')
    def test_old_three_zone_clear_input_cannot_clear_five_zone_camera(self):
        rgb=np.random.default_rng(23).integers(40,210,(680,920,3),dtype=np.uint8)
        result=ZoneVisibility(self.new).evaluate(Image.fromarray(rgb),{name:True for name,_ in self.old.zones})
        self.assertIsNone(result['global_visibility'])
        for name in ('shelf_left_bottom','shelf_right_bottom'): self.assertIsNone(result['zones'][name]['visible'])

    def test_context_change_resets_recovery_and_old_label_binding_rejected(self):
        names=[name for name,_ in self.new.zones]; recovery=VisibilityRecovery(names)
        for t in (0,1,2): result=recovery.update(t,{name:True for name in names},self.old.context_id)
        self.assertTrue(result['global_visibility'])
        result=recovery.update(3,{name:True for name in names},self.new.context_id)
        self.assertIsNone(result['global_visibility']); self.assertEqual(result['zones'][names[0]]['reset'],'context_changed')
        labels={'schema_version':1,'label_schema':'zone-foreground-visibility-v1','manifest_sha256':'old'}
        manifest={'protocol':{'label_schema':'zone-foreground-visibility-v1'}}
        with self.assertRaisesRegex(ValueError,'manifest mismatch'): validate_labels(labels,manifest,'new')

if __name__=='__main__': unittest.main()
