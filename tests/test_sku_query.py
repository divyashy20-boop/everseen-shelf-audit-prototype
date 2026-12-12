import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec('PIL') and importlib.util.find_spec('numpy'),'Pillow/NumPy required')
class QueryViewTests(unittest.TestCase):
    def test_original_context_trim_rotation_coordinates_and_boundary_clipping(self):
        from PIL import Image
        from shelf_audit.sku_query import query_views
        photo=Image.new('RGB',(100,80)); bbox=(.2,.25,.6,.75)
        tight,meta=query_views(photo,bbox,'tight'); self.assertEqual(meta[0]['pixel_xyxy'],[20,20,60,60])
        wide,meta=query_views(photo,bbox,'context10'); self.assertEqual(meta[0]['pixel_xyxy'],[16,16,64,64])
        scales,meta=query_views(photo,bbox,'scales3'); self.assertEqual(meta[2]['pixel_xyxy'],[22,22,58,58])
        rotations,meta=query_views(photo,(.2,.25,.6,.5),'rotations4')
        self.assertEqual(rotations[0].size,(40,20)); self.assertEqual(rotations[1].size,(20,40))
        self.assertEqual([m['rotation_degrees'] for m in meta],[0,90,180,270])
        _,meta=query_views(photo,(0,0,.5,.5),'context10'); self.assertEqual(meta[0]['pixel_xyxy'][:2],[0,0])
        with self.assertRaises(ValueError): query_views(photo,bbox,'invalid')

    def test_normalized_view_aggregation_and_cancelled_views_rejection(self):
        import numpy as np
        from shelf_audit.sku_query import aggregate_features,encode_query_views
        np.testing.assert_allclose(aggregate_features([[2,0],[0,3]]),[2**-.5,2**-.5],atol=1e-6)
        with self.assertRaises(ValueError): aggregate_features([[1,0],[-1,0]])
        class Encoder:
            def __init__(self): self.calls=[]
            def encode(self,images): self.calls.append(len(images)); return np.asarray(images)
        encoder=Encoder(); result=encode_query_views(encoder,[[[1,0],[0,1]],[[1,0]]],2)
        self.assertEqual(encoder.calls,[2,1]); self.assertEqual(result.shape,(2,2))


class RecognitionSelectionTests(unittest.TestCase):
    def test_candidate_selection_requires_validation_and_prefers_fewer_views_on_ties(self):
        from shelf_audit.recognition_selection import choose_recognition_candidate
        def detail(views,split='validation'):
            return {'split':split,'view_count':views,'calibration':{'winner':{'summary':{
                'correct_known_identity_recall':.4,'accepted_identity_precision':.96}}}}
        rows={'many':detail(4),'one':detail(1)}
        self.assertEqual(choose_recognition_candidate(rows,['many','one']),'one')
        rows['one']['split']='test'
        with self.assertRaisesRegex(ValueError,'validation'): choose_recognition_candidate(rows,['many','one'])

    def test_global_precision_includes_unmatched_accepts_and_unknowns(self):
        from shelf_audit.recognition_selection import calibrate_scene_identity
        from tests.test_image_postprocess import record
        scene={'split':'validation','truth':[{'annotation_id':1,'sku':'a','bbox':[0,0,.5,.5]},
               {'annotation_id':2,'sku':'unknown','bbox':[.5,.5,1,1]}],
               'predictions':[record(),record((.5,.5,1,1),.8),record((.6,0,1,.4),.7)]}
        policy={'min_detector_confidence':.2,'sku_policy':{'threshold':.85,'margin':.05}}
        result=calibrate_scene_identity([scene],{'a'},{'unknown'},[policy])
        self.assertIsNone(result['winner']); self.assertEqual(result['rows'][0]['summary']['accepted_identity_precision'],1/3)
        with self.assertRaisesRegex(ValueError,'validation only'):
            calibrate_scene_identity([dict(scene,split='test')],{'a'},{'unknown'},[policy])
        for target in (float('nan'),True,1.1):
            with self.assertRaises(ValueError): calibrate_scene_identity([scene],{'a'},{'unknown'},[policy],min_precision=target)
        rejected=calibrate_scene_identity([scene],{'a'},{'unknown'},[{'min_detector_confidence':.2,'sku_policy':{'reject_all':True}}])
        self.assertEqual(rejected['rows'][0]['summary']['accepted'],0)


if __name__=='__main__': unittest.main()
