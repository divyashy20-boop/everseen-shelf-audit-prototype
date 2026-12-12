import copy
import tempfile
import unittest
from pathlib import Path
from shelf_audit.audit_session import DurableAuditSession
from shelf_audit.operations import rank_tasks
from shelf_audit.sku_retrieval import SKUGallery
from tests.test_presence_recovery import CONFIG,PINS,product

class OccupancyTests(unittest.TestCase):
    def test_unknown_and_weak_occupied_bins_never_open_absence(self):
        for predictions in ([product(None)],[product(confidence=.2)],
                            [product(None),product()], [product(None,bbox=[0,.1,.2,.4])]):
            with tempfile.TemporaryDirectory() as folder:
                s=DurableAuditSession(Path(folder)/'s.sqlite',copy.deepcopy(CONFIG),PINS)
                try:
                    for t in (0,3,6,9,12):
                        r=s.process(str(t),t,predictions,{'slot':True},PINS)
                        self.assertFalse(r['events'])
                        occupancy=r['zones']['slot']['current_occupancy']
                        self.assertEqual(occupancy['state'],'OCCUPIED_UNKNOWN')
                        self.assertFalse(occupancy['absence_eligible'])
                finally:s.close()
    def test_no_boxes_is_a_candidate_not_a_certified_empty_bin(self):
        with tempfile.TemporaryDirectory() as folder:
            s=DurableAuditSession(Path(folder)/'s.sqlite',copy.deepcopy(CONFIG),PINS)
            try:
                r=s.process('0',0,[],{'slot':True},PINS)
                self.assertEqual(r['zones']['slot']['current_occupancy']['state'],'NO_PRODUCT_DETECTED')
                self.assertFalse(r['events'])
            finally:s.close()
    def test_expected_sku_not_forced_when_distractor_wins(self):
        rank={'sku_scores':{'test:a':.8,'test:b':.95},'candidates':[('test:b',.95),('test:a',.8)],
              'best_score':.95,'margin':.15,'ranking':['test:b','test:a']}
        result=SKUGallery.decide_expected(rank,{'threshold':.75,'margin':.05},['test:a'])
        self.assertIsNone(result['sku'])
        self.assertEqual(result['global_identity']['sku'],'test:b')
    def test_expected_match_keeps_full_gallery_ambiguity(self):
        rank={'sku_scores':{'test:a':.9,'test:b':.88},'candidates':[('test:a',.9),('test:b',.88)],
              'best_score':.9,'margin':.02,'ranking':['test:a','test:b']}
        self.assertIsNone(SKUGallery.decide_expected(rank,{'threshold':.75,'margin':.05},['test:a'])['sku'])

class OperationsTests(unittest.TestCase):
    def test_sales_margin_age_rank_and_cause_checks(self):
        tasks=[{'sku':s,'kind':'SHELF_STOCKOUT','zone':s,'absence_since_utc':0} for s in ('a','b')]
        records={'a':{'observed_at':3600,'units_per_hour':10,'unit_price_rupees':50,'unit_margin_rupees':10,'backroom_units':8},
                 'b':{'observed_at':3600,'units_per_hour':2,'unit_price_rupees':100,'unit_margin_rupees':20,'visible_elsewhere':1}}
        rows=rank_tasks(tasks,records,3600,synthetic=True)
        self.assertEqual([r['sku'] for r in rows],['a','b'])
        self.assertEqual(rows[0]['urgency_score'],100)
        self.assertIn('replenishment',rows[0]['cause_checks'][0])
        self.assertIn('misplacement',rows[1]['cause_checks'][0])
    def test_stale_data_does_not_rank_by_invented_sales(self):
        rows=rank_tasks([{'sku':'a','kind':'SHELF_STOCKOUT'}],{'a':{'observed_at':0}},1000)
        self.assertIsNone(rows[0]['urgency_score'])
    def test_future_and_negative_inputs_rejected(self):
        with self.assertRaises(ValueError):rank_tasks([{'sku':'a','kind':'SHELF_STOCKOUT','absence_since_utc':101}],{},100)
        with self.assertRaises(ValueError):rank_tasks([{'sku':'a','kind':'SHELF_STOCKOUT'}],{'a':{'observed_at':100,'units_per_hour':-1,'unit_price_rupees':50,'unit_margin_rupees':10}},100)
