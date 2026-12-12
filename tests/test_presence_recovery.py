import copy
import tempfile
import unittest
from pathlib import Path
from shelf_audit.audit_session import DurableAuditSession

PINS={'detector':'fixed','gallery':'fixed'}
CONFIG={'scope':'research','store_id':'s','camera_id':'c','timeline_id':'original',
        'planogram_version':'v','catalog_binding':{'namespace':'test','gallery_skus':['test:a','test:b'],
        'runtime_pins':PINS,'evidence':'original product references'},
        'zones':[{'id':'slot','bbox':[0,0,1,1],'expected':{'test:a':1},'allowed':['test:a'],'ordered':False}]}


def product(sku='test:a',confidence=.9,bbox=None,**extra):
    return {'sku':sku,'confidence':confidence,'bbox':bbox or [.1,.1,.2,.4],**extra}


class PositivePresenceRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.path=Path(self.temp.name)/'audit.sqlite'
        self.config=copy.deepcopy(CONFIG);self.session=DurableAuditSession(self.path,self.config,PINS)
    def tearDown(self):
        self.session.close();self.temp.cleanup()
    def step(self,t,predictions,visible=True):
        return self.session.process(str(t),t,predictions,{'slot':visible},PINS)
    def open(self):
        for t in (0,3,6):result=self.step(t,[])
        self.assertEqual(result['events'][0]['status'],'OPEN')
    def partial(self):
        return [product(),product(None,.8,[.6,.1,.7,.4])]
    def test_unknown_alone_cannot_open_a_count_task(self):
        for t in (0,3,6,9):
            result=self.step(t,[product(None)])
            self.assertEqual(result['events'],[])
            self.assertEqual(result['zones']['slot']['status'],'held')
    def test_confident_presence_clears_count_task_without_certifying_full_zone(self):
        self.open(); self.assertEqual(self.step(7,self.partial())['events'],[])
        result=self.step(10,self.partial()); zone=result['zones']['slot']
        self.assertEqual(result['events'][0]['status'],'RESOLVED')
        self.assertEqual(result['events'][0]['reason'],'confirmed_known_presence_lower_bound')
        self.assertEqual(zone['status'],'held')
        self.assertEqual(zone['last_trusted_state']['known_counts'],{'test:a':0})
        self.assertEqual(zone['presence_lower_bounds']['test:a']['visible_facings_lower_bound'],1)
    def test_blocked_visibility_resets_positive_recovery(self):
        self.open();self.step(7,self.partial());self.step(8,self.partial(),False)
        self.assertEqual(self.step(10,self.partial())['events'],[])
        self.assertEqual(self.step(12,self.partial())['events'],[])
        self.assertEqual(self.step(13,self.partial())['events'][0]['status'],'RESOLVED')
    def test_weak_and_capture_boundary_uncertain_expected_products_cannot_clear(self):
        self.open()
        for t,p in ((7,product(confidence=.49)),(10,product(inference_geometry={'boundary_uncertain':True})),
                    (13,product(None))):
            self.assertEqual(self.step(t,[p]+self.partial()[1:])['events'],[])
        self.assertEqual(len(self.session.pending_events()),1)
    def test_duplicate_boxes_do_not_meet_two_facing_minimum(self):
        self.session.close();self.config['zones'][0]['expected']['test:a']=2
        self.session=DurableAuditSession(self.path,self.config,PINS);self.open()
        for t in (7,10):
            self.assertEqual(self.step(t,[product(),product()]+self.partial()[1:])['events'],[])
        two=[product(),product(bbox=[.3,.1,.4,.4])]+self.partial()[1:]
        self.assertEqual(self.step(11,two)['events'],[])
        self.assertEqual(self.step(14,two)['events'][0]['status'],'RESOLVED')
    def test_partial_count_evidence_does_not_clear_misplacement(self):
        wrong=product('test:b')
        for t in (0,3,6):result=self.step(t,[wrong])
        self.assertEqual({e['kind'] for e in result['events']},{'MISPLACEMENT','SHELF_STOCKOUT'})
        self.step(7,self.partial());result=self.step(10,self.partial())
        self.assertEqual([e['kind'] for e in result['events']],['SHELF_STOCKOUT'])
        self.assertEqual([e['kind'] for e in result['zones']['slot']['active_tasks']],['MISPLACEMENT'])
    def test_restart_and_idempotence_preserve_pending_recovery_semantics(self):
        self.open();self.step(7,self.partial());self.session.close()
        self.session=DurableAuditSession(self.path,self.config,PINS)
        first=self.step(10,self.partial());self.assertEqual(first['events'],[])
        self.assertEqual(self.step(10,self.partial()),first)
        self.assertEqual(self.step(13,self.partial())['events'][0]['status'],'RESOLVED')
    def test_partial_expected_box_crossing_zone_cannot_clear(self):
        self.session.close();self.config['zones'][0]['bbox']=[0,0,.5,1]
        self.session=DurableAuditSession(self.path,self.config,PINS);self.open()
        for t in (7,10):
            result=self.step(t,[product(bbox=[.4,.1,.6,.4])])
            self.assertEqual(result['events'],[])
            self.assertNotIn('presence_lower_bounds',result['zones']['slot'])


if __name__=='__main__':unittest.main()
