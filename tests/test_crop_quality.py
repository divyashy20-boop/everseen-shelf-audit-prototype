import unittest
import numpy as np
from shelf_audit.crop_quality import filter_crop_predictions,QualityTiledDetector
from shelf_audit.domain import Detection

POLICY={'schema_version':1,'min_crop_confidence':.5,'max_containment':.9}
def raw(b,score,view='full',index=0):return dict(bbox=b,confidence=score,sku=None,source_view=view,source_detection=index)

class CropQualityTests(unittest.TestCase):
    def test_high_confidence_crop_never_replaces_full_anchor(self):
        anchors=[raw([.1,.1,.3,.3],.3)]
        kept,rejected=filter_crop_predictions(anchors+[raw([.11,.11,.31,.31],.99,'tile_0_0')],POLICY)
        self.assertEqual(kept[0]['bbox'],anchors[0]['bbox']);self.assertEqual(len(kept),1)
        self.assertEqual(rejected[0]['quality_reason'],'overlap_kept')
    def test_packet_interior_and_large_cover_are_rejected_but_adjacent_is_kept(self):
        anchors=[raw([.2,.2,.4,.4],.8)]
        proposals=[raw([.25,.25,.3,.3],.9,'tile_0_0'),raw([.1,.1,.6,.6],.8,'tile_0_1'),raw([.6,.6,.7,.7],.7,'tile_1_1')]
        kept,rejected=filter_crop_predictions(anchors+proposals,POLICY)
        self.assertEqual(len(kept),2);self.assertEqual([r['quality_reason'] for r in rejected],['contained_kept']*2)
    def test_low_crop_score_and_crop_duplicates_are_rejected(self):
        kept,rejected=filter_crop_predictions([raw([.1,.1,.2,.2],.49,'tile_0_0'),raw([.6,.6,.7,.7],.8,'tile_1_0'),raw([.6,.6,.7,.7],.9,'tile_1_1')],POLICY)
        self.assertEqual(len(kept),1);self.assertEqual(kept[0]['confidence'],.9)
        self.assertEqual({r['quality_reason'] for r in rejected},{'low_crop_confidence','overlap_kept'})
    def test_empty_full_and_source_limits_fail_closed(self):
        self.assertEqual(filter_crop_predictions([],POLICY),([],[]))
        for records in ([raw([0,0,.2,.2],.8,'label')],[raw([0,0,.2,.2],.8)]*2,[raw([0,0,.2,.2],float('nan'))]):
            with self.assertRaises(ValueError):filter_crop_predictions(records,POLICY)
        with self.assertRaises(ValueError):filter_crop_predictions([],dict(POLICY,min_crop_confidence=True))
    def test_sparse_wrapper_does_not_add_calls_and_strips_identity(self):
        class Backend:
            calls=0
            def detect(self,image):self.calls+=1;return [Detection((.1,.1,.2,.2),.8,'untrusted_sku')]
        backend=Backend();wrapped=QualityTiledDetector(backend,{'schema_version':1,'min_count':200,'max_median_area':.002},POLICY)
        result=wrapped.detect(np.zeros((100,100,3),dtype=np.uint8))
        self.assertEqual(backend.calls,1);self.assertIsNone(result[0].sku)
        self.assertEqual(wrapped.last_trace['model_calls'],1)
