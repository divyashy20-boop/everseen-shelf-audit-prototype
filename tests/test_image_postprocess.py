import copy
import json
import tempfile
import unittest
from pathlib import Path

from shelf_audit.image_postprocess import suppress_predictions,decide_identity,postprocess_scene,load_postprocess_policy
from experiments.image_postprocess.run import select_geometry,select_identity


def record(bbox=(0,0,.5,.5),confidence=.9,sku='a'):
    return {'bbox':list(bbox),'confidence':confidence,'sku':sku,'reason':None,
            'similarity':.9,'margin':.1,'candidates':[['a',.9],['b',.8]]}


def geometry(method='hard',threshold=.5):
    return {'method':method,'iou_threshold':threshold,'score_floor':.2}


IDENTITY={'min_detector_confidence':.2,'sku_policy':{'threshold':.85,'margin':.05}}


class PostprocessTests(unittest.TestCase):
    def test_duplicate_suppression_ignores_sku_and_preserves_inputs(self):
        original=[record(sku='b'),record(confidence=.8)]
        before=copy.deepcopy(original)
        kept,removed=suppress_predictions(original,geometry())
        self.assertEqual(len(kept),1); self.assertEqual(len(removed),1)
        self.assertEqual(kept[0]['sku'],'b')
        self.assertEqual(removed[0]['suppressed_by'],0)
        self.assertEqual(original,before)

    def test_adjacent_same_sku_products_survive(self):
        kept,_=suppress_predictions([record(),record((.5,0,1,.5),.8)],geometry())
        self.assertEqual(len(kept),2)

    def test_soft_decay_reorders_candidates_and_keeps_original_confidence(self):
        records=[record(),record((.1,0,.6,.5),.8),record((.6,.6,1,1),.5)]
        kept,_=suppress_predictions(records,geometry('linear_soft'))
        self.assertEqual([r['source_prediction_index'] for r in kept],[0,2,1])
        self.assertAlmostEqual(kept[-1]['confidence'],.8/3)
        self.assertEqual(kept[-1]['raw_detector_confidence'],.8)
        self.assertEqual(decide_identity(kept[-1],dict(IDENTITY,min_detector_confidence=.3))['reason'],'low_detector_confidence')

    def test_soft_identical_boxes_drop_and_ties_are_stable(self):
        kept,removed=suppress_predictions([record(),record()],geometry('linear_soft'))
        self.assertEqual(kept[0]['source_prediction_index'],0)
        self.assertEqual(removed[0]['suppression_reason'],'soft_score_below_floor')

    def test_overlap_equal_to_threshold_survives(self):
        records=[record(),record((.1,0,.6,.5),.8)]
        from shelf_audit.domain import iou
        kept,_=suppress_predictions(records,geometry(threshold=iou(records[0]['bbox'],records[1]['bbox'])))
        self.assertEqual(len(kept),2)

    def test_geometry_invalid_nan_boolean_and_out_of_bounds(self):
        for bad in (True,float('nan'),0,1.1):
            with self.assertRaises(ValueError): suppress_predictions([],geometry(threshold=bad))
        with self.assertRaises(ValueError): suppress_predictions([record((-1,0,1,1))],geometry())

    def test_identity_recalibration_and_ambiguous_or_unknown_rejection(self):
        item=record(); item.update(sku=None,reason='low_similarity',similarity=.8,
                                  margin=.1,candidates=[['a',.8],['b',.7]])
        loose={'min_detector_confidence':.2,'sku_policy':{'threshold':.75,'margin':.05}}
        self.assertEqual(decide_identity(item,loose)['sku'],'a')
        self.assertEqual(decide_identity(item,IDENTITY)['reason'],'low_similarity')
        self.assertIsNone(decide_identity(item,dict(loose,sku_policy={'threshold':.75,'margin':.15}))['sku'])
        bad=copy.deepcopy(item); bad['margin']=.8
        with self.assertRaisesRegex(ValueError,'mismatch'): decide_identity(bad,loose)

    def test_no_truth_information_enters_postprocessing(self):
        first={'predictions':[record(),record(confidence=.8)],'truth':[{'sku':'a'}]}
        other=copy.deepcopy(first); other['truth']=[{'sku':'different'}]
        self.assertEqual(postprocess_scene(first,geometry(),IDENTITY)['predictions'],
                         postprocess_scene(other,geometry(),IDENTITY)['predictions'])

    def test_selectors_refuse_test_and_require_global_precision(self):
        baseline={'metrics':{'detection_recall':.9}}
        rows=[{'split':'validation','index':0,'removed_predictions':2,
               'result':{'metrics':{'detection_recall':.8,'detection_f1':.95}}},
              {'split':'validation','index':1,'removed_predictions':0,
               'result':{'metrics':{'detection_recall':.9,'detection_f1':.9}}}]
        self.assertEqual(select_geometry(rows,baseline)['index'],1)
        rows[0]['split']='test'
        with self.assertRaisesRegex(ValueError,'validation only'): select_geometry(rows,baseline)
        rows=[{'split':'validation','index':0,'summary':{'accepted_identity_precision':.94,
            'matched_all_unknown_false_accept':.01,'correct_known_identity_recall':.6}},
              {'split':'validation','index':1,'summary':{'accepted_identity_precision':.96,
            'matched_all_unknown_false_accept':.04,'correct_known_identity_recall':.4}}]
        self.assertEqual(select_identity(rows)['index'],1)
        rows[1]['summary']['matched_all_unknown_false_accept']=.06
        self.assertIsNone(select_identity(rows))
        rows[0]['split']='test'
        with self.assertRaisesRegex(ValueError,'validation only'): select_identity(rows)

    def test_selected_policy_refuses_different_model_gallery_or_detection_floor(self):
        value={'schema_version':1,'geometry':geometry(),'identity':IDENTITY,
               'source_pins':{'detector_sha256':'detector','sku_encoder_id':'encoder','gallery_sha256':'gallery'}}
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'selection.json'; path.write_text(json.dumps(value))
            self.assertEqual(load_postprocess_policy(path,'detector','encoder','gallery',.2),value)
            for detector,encoder,gallery,floor in [('other','encoder','gallery',.2),
                ('detector','other','gallery',.2),('detector','encoder','other',.2),
                ('detector','encoder','gallery',.1)]:
                with self.assertRaises(ValueError): load_postprocess_policy(path,detector,encoder,gallery,floor)


if __name__=='__main__': unittest.main()
