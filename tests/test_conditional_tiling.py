import unittest
import numpy as np
from shelf_audit.domain import Detection
from shelf_audit.conditional_tiling import ConditionalTiledDetector,density_features,wants_tiles

POLICY={'schema_version':1,'min_count':2,'max_median_area':.02}

class Backend:
    def __init__(self,full):self.full=full;self.calls=[]
    def detect(self,image):
        self.calls.append(image.shape)
        if len(self.calls)==1:return self.full
        if len(self.calls)==2:return [Detection((.2,.2,.4,.4),.9)]
        return []

class ConditionalTileTests(unittest.TestCase):
    def test_crowded_route_reuses_full_pass_and_preserves_unknown(self):
        backend=Backend([Detection((.12,.12,.24,.24),.8),Detection((.7,.7,.8,.8),.8)])
        detector=ConditionalTiledDetector(backend,POLICY)
        result=detector.detect(np.zeros((100,100,3),dtype=np.uint8))
        self.assertEqual(len(backend.calls),5)
        self.assertEqual(backend.calls.count((100,100,3)),1)
        self.assertEqual(len(result),2)
        self.assertTrue(all(d.sku is None for d in result))
        self.assertTrue(detector.last_trace['routing']['routed'])

    def test_sparse_and_empty_stop_after_full_pass(self):
        for full in ([],[Detection((.1,.1,.4,.4),.8)]):
            backend=Backend(full);detector=ConditionalTiledDetector(backend,POLICY)
            detector.detect(np.zeros((100,100,3),dtype=np.uint8))
            self.assertEqual(len(backend.calls),1)
            self.assertEqual(detector.last_trace['routing']['reason'],'density_rule_not_met')

    def test_budget_skips_all_crops_without_losing_baseline(self):
        backend=Backend([Detection((.12,.12,.24,.24),.8),Detection((.7,.7,.8,.8),.8)])
        detector=ConditionalTiledDetector(backend,POLICY,max_calls=4)
        self.assertEqual(len(detector.detect(np.zeros((100,100,3),dtype=np.uint8))),2)
        self.assertEqual(len(backend.calls),1)
        self.assertEqual(detector.last_trace['routing']['reason'],'insufficient_budget')

    def test_duplicates_do_not_inflate_routing_count(self):
        backend=Backend([Detection((.1,.1,.2,.2),.8)]*20)
        detector=ConditionalTiledDetector(backend,POLICY)
        detector.detect(np.zeros((100,100,3),dtype=np.uint8))
        self.assertEqual(detector.last_trace['routing']['features']['count'],1)
        self.assertEqual(len(backend.calls),1)

    def test_invalid_input_policy_and_overflow_fail_closed(self):
        for policy in (dict(POLICY,min_count=True),dict(POLICY,max_median_area=float('nan')),dict(POLICY,filename='x')):
            with self.assertRaises(ValueError):ConditionalTiledDetector(Backend([]),policy)
        backend=Backend([]);detector=ConditionalTiledDetector(backend,POLICY)
        with self.assertRaises(ValueError):detector.detect(np.zeros((8,8,3),dtype=np.uint8))
        self.assertEqual(len(backend.calls),0)
        with self.assertRaises(ValueError):density_features([{'bbox':[0,0,.1,.1],'confidence':float('inf')}])
        backend=Backend([Detection((0,0,.1,.1),.8)]*301)
        with self.assertRaises(ValueError):ConditionalTiledDetector(backend,POLICY).detect(np.zeros((100,100,3),dtype=np.uint8))

    def test_boundary_policy_is_only_box_geometry(self):
        features={'count':2,'median_area':.02}
        self.assertTrue(wants_tiles(features,POLICY))
        self.assertFalse(wants_tiles({'count':2,'median_area':.02001},POLICY))
