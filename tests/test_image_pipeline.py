import importlib.util
import unittest
from shelf_audit.image_evaluation import evaluate_scenes,match_predictions,select_detector_threshold


def truth(identity,sku='a',bbox=(0,0,.5,.5),oracle='a'):
    return {'annotation_id':identity,'sku':sku,'bbox':list(bbox),'oracle_sku':oracle}


def prediction(sku='a',bbox=(0,0,.5,.5),score=.9):
    return {'sku':sku,'bbox':list(bbox),'confidence':score,'candidates':[[sku or 'a',.9]]}


class ImageEvaluationTests(unittest.TestCase):
    def evaluate(self,gt,pred):
        return evaluate_scenes([{'truth':gt,'predictions':pred}],{'a','b'},{'unknown'},.3)

    def test_duplicate_predictions_cannot_inflate_identity_recall(self):
        result=self.evaluate([truth(1)],[prediction(),prediction(score=.8)])
        self.assertEqual(result['counts']['known_correct'],1)
        self.assertEqual(result['counts']['unmatched_accepted'],1)
        self.assertEqual(result['metrics']['accepted_identity_precision'],.5)

    def test_geometry_matching_cannot_choose_labels_to_hide_wrong_identity(self):
        gt=[truth(1,'a',(0,0,.8,.8)),truth(2,'b',(.1,.1,.9,.9),oracle='b')]
        matches,_=match_predictions([prediction('b',(0,0,.8,.8))],gt)
        self.assertEqual(matches[0]['truth'],0)
        self.assertEqual(self.evaluate(gt,[prediction('b',(0,0,.8,.8))])['counts']['known_wrong'],1)

    def test_other_unknown_pool_is_not_background_or_ignored(self):
        result=self.evaluate([truth(1,'other',oracle=None)],[prediction()])
        self.assertEqual(result['counts']['unknown_accepted'],1)
        self.assertEqual(result['counts']['other_unknown_accepted'],1)
        self.assertEqual(result['counts']['unmatched_predictions'],0)
        self.assertEqual(result['metrics']['accepted_identity_precision'],0)

    def test_misses_rejections_and_wrong_identities_are_distinct(self):
        result=self.evaluate([truth(1),truth(2,'b',(.6,.6,1,1),oracle='b')],[prediction(None)])
        self.assertEqual(result['counts']['known_missed'],1)
        self.assertEqual(result['counts']['known_rejected'],1)
        self.assertEqual(result['counts']['crop_lost_oracle_correct'],1)
        self.assertEqual(result['metrics']['known_detector_recall'],.5)

    def test_threshold_selection_refuses_test_and_ties_prefer_higher_threshold(self):
        rows=[{'split':'validation','threshold':t,'result':{'metrics':{'detection_f1':.5}}} for t in (.1,.8)]
        self.assertEqual(select_detector_threshold(rows)['threshold'],.8)
        rows[0]['split']='test'
        with self.assertRaisesRegex(ValueError,'validation only'): select_detector_threshold(rows)

    def test_invalid_geometry_or_duplicate_truth_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'Duplicate'): self.evaluate([truth(1),truth(1)],[])
        with self.assertRaisesRegex(ValueError,'box'): self.evaluate([truth(1)],[prediction(bbox=(0,0,0,1))])


@unittest.skipUnless(importlib.util.find_spec('PIL') and importlib.util.find_spec('numpy'),
                     'Pillow/NumPy required for actual crop images')
class ImagePipelineTests(unittest.TestCase):
    def test_multiview_encodes_original_context_but_keeps_detection_geometry(self):
        from PIL import Image
        from shelf_audit.domain import Detection
        from shelf_audit.image_pipeline import ImagePipeline
        from shelf_audit.sku_retrieval import SKUGallery
        class Detector:
            def detect(self,image): return [Detection((.2,.2,.6,.6),.9)]
        class Encoder:
            encoder_id='base'
            def __init__(self): self.sizes=[]
            def encode(self,images): self.sizes.extend(i.size for i in images); return [[1,0] for i in images]
        encoder=Encoder(); gallery=SKUGallery([[1,0],[0,1]],['a','b'],'base')
        post={'geometry':{'method':'hard','iou_threshold':.4,'score_floor':.2},'query_method':'scales3',
              'identity':{'min_detector_confidence':.3,'sku_policy':{'threshold':.85,'margin':.05}}}
        result=ImagePipeline(Detector(),encoder,gallery,{'threshold':.85,'margin':.05},device='cpu',postprocess=post).predict(Image.new('RGB',(100,100)))
        self.assertEqual(encoder.sizes,[(40,40),(48,48),(36,36)])
        self.assertEqual(result['predictions'][0]['crop_pixel_xyxy'],[20,20,60,60])
        self.assertEqual(result['predictions'][0]['bbox'],[.2,.2,.6,.6])
        self.assertEqual(result['timing']['encoder_view_count'],3)
        self.assertEqual(len(result['predictions'][0]['query_view_metadata']),3)

    def test_suppression_precedes_crop_encoding_and_quality_gate_preserves_detection(self):
        from PIL import Image
        from shelf_audit.domain import Detection
        from shelf_audit.image_pipeline import ImagePipeline
        from shelf_audit.sku_retrieval import SKUGallery
        class Detector:
            def detect(self,image): return [Detection((0,0,.5,.5),.9),Detection((0,0,.5,.5),.8),
                                           Detection((.5,.5,1,1),.25)]
        class Encoder:
            encoder_id='base'
            def __init__(self): self.count=0
            def encode(self,images): self.count+=len(images); return [[1,0] for i in images]
        encoder=Encoder(); gallery=SKUGallery([[1,0],[0,1]],['a','b'],'base')
        post={'geometry':{'method':'hard','iou_threshold':.4,'score_floor':.2},
              'identity':{'min_detector_confidence':.3,'sku_policy':{'threshold':.85,'margin':.05}}}
        pipe=ImagePipeline(Detector(),encoder,gallery,{'threshold':.85,'margin':.05},device='cpu',postprocess=post)
        result=pipe.predict(Image.new('RGB',(100,100)))
        self.assertEqual(encoder.count,2); self.assertEqual(result['raw_detector_count'],3)
        self.assertEqual(len(result['suppressed_predictions']),1)
        self.assertEqual(result['predictions'][0]['sku'],'a')
        self.assertEqual(result['predictions'][1]['reason'],'low_detector_confidence')
        self.assertEqual(result['predictions'][1]['confidence'],.25)
        self.assertAlmostEqual(result['timing']['pipeline_ms'],result['timing']['detector_ms']+result['timing']['crop_recognition_ms'])

    def test_original_coordinates_batching_empty_input_and_identity_guard(self):
        from PIL import Image
        from shelf_audit.domain import Detection
        from shelf_audit.image_pipeline import ImagePipeline
        from shelf_audit.sku_retrieval import SKUGallery
        class Detector:
            def __init__(self): self.items=[Detection((.101,.201,.599,.799),.9)]
            def detect(self,image): return self.items
        class Encoder:
            encoder_id='base'
            def __init__(self): self.sizes=[]
            def encode(self,images): self.sizes.extend(i.size for i in images); return [[1,0] for i in images]
        detector=Detector(); encoder=Encoder(); gallery=SKUGallery([[1,0],[0,1]],['a','b'],'base')
        pipe=ImagePipeline(detector,encoder,gallery,{'threshold':.8,'margin':.1},device='cpu',batch_size=1)
        result=pipe.predict(Image.new('RGB',(100,50)))
        self.assertEqual(result['predictions'][0]['crop_pixel_xyxy'],[10,10,60,40])
        self.assertEqual(encoder.sizes,[(50,30)])
        self.assertEqual(result['predictions'][0]['confidence'],.9)
        self.assertEqual(result['predictions'][0]['sku'],'a')
        detector.items=[]; self.assertEqual(pipe.predict(Image.new('RGB',(100,50)))['predictions'],[])
        self.assertEqual(len(encoder.sizes),1)
        encoder.encoder_id='different'
        with self.assertRaisesRegex(ValueError,'mismatch'): ImagePipeline(detector,encoder,gallery,{'threshold':.8,'margin':.1})
