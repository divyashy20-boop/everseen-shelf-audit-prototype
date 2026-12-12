import unittest
import numpy as np
from shelf_audit.domain import Detection
from shelf_audit.tiled_detection import tile_plan,map_tile_detection,TiledDetector


class TileTests(unittest.TestCase):
    def test_odd_sized_photo_has_covered_cores_and_bounded_crops(self):
        plan=tile_plan(101,79)
        self.assertEqual(plan[0]['crop'],[0,0,61,48])
        self.assertEqual(plan[-1]['crop'],[40,31,101,79])
        for y in range(79):
            for x in range(101):
                self.assertEqual(sum(t['core'][0]<=x+.5<t['core'][2] and t['core'][1]<=y+.5<t['core'][3] for t in plan),1)

    def test_mapping_internal_fragments_and_real_image_edges(self):
        tile=tile_plan(100,100)[0]
        result,reason=map_tile_detection([0,0,.2,.2],tile,100,100)
        self.assertIsNone(reason);self.assertEqual(result,[0,0,.12,.12])
        _,reason=map_tile_detection([.7,.1,1,.3],tile,100,100)
        self.assertEqual(reason,'artificial_crop_edge')
        _,reason=map_tile_detection([.85,.1,.95,.3],tile,100,100)
        self.assertEqual(reason,'other_tile_owns_center')
        result,reason=map_tile_detection([.25,.25,.5,.5],tile_plan(100,100)[-1],100,100)
        self.assertIsNone(reason);self.assertEqual(result,[.55,.55,.7,.7])

    def test_duplicate_full_and_tile_product_yields_one_unknown_identity(self):
        class Backend:
            def __init__(self):self.calls=0
            def detect(self,image):
                self.calls+=1
                if self.calls==1:return [Detection((.12,.12,.24,.24),.8)]
                if self.calls==2:return [Detection((.2,.2,.4,.4),.9)]
                return []
        backend=Backend();detector=TiledDetector(backend)
        result=detector.detect(np.zeros((100,100,3),dtype=np.uint8))
        self.assertEqual(backend.calls,5);self.assertEqual(len(result),1)
        self.assertEqual(result[0].bbox,(.12,.12,.24,.24));self.assertIsNone(result[0].sku)
        self.assertEqual(detector.last_trace['predictions'][0]['source_view'],'tile_0_0')

    def test_fail_before_backend_on_wrong_input_or_budget(self):
        class Backend:
            def detect(self,image):raise AssertionError('Should not infer')
        with self.assertRaises(ValueError):TiledDetector(Backend(),max_calls=4)
        with self.assertRaises(ValueError):TiledDetector(Backend()).detect(np.zeros((8,8,3),dtype=np.uint8))
        with self.assertRaises(ValueError):TiledDetector(Backend()).detect(np.zeros((32,32,3),dtype=np.float32))
