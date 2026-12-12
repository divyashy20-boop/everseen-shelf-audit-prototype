import json
import tempfile
import unittest
from pathlib import Path
from shelf_audit.domain import Detection, Zone, Catalog, assign, deduplicate
from shelf_audit.scheduler import Scheduler
from shelf_audit.engine import audit, TemporalValidator
from shelf_audit.storage import EventStore
from shelf_audit.benchmark import convert
from shelf_audit.__main__ import replay


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.zone=Zone('shelf',(0,0,.6,1),expected={'A':2})
        self.d=Detection((.1,.1,.2,.9),.9,'A')
        self.issue={'x':{'priority':30,'kind':'SHELF_STOCKOUT'}}

    def test_scheduler_burst_settled_and_idle(self):
        s=Scheduler()
        self.assertTrue(s.tick(0,0)['audit'])
        self.assertFalse(s.tick(.1,0)['infer'])
        self.assertFalse(s.tick(.25,.2)['audit'])
        self.assertEqual(s.tick(2.25,0)['reason'],'settled')
        self.assertFalse(s.tick(2.5,0)['infer'])
        with self.assertRaises(ValueError): s.tick(2.5,0)

    def test_short_disappearance_never_alerts(self):
        v=TemporalValidator()
        for t in (0,1,2): self.assertEqual(v.update(t,self.issue),[])
        self.assertEqual(v.update(3,{}),[])
        self.assertFalse(v.active)

    def test_open_deduplicate_and_resolve(self):
        v=TemporalValidator()
        v.update(0,self.issue); v.update(3,self.issue)
        self.assertEqual(v.update(6,self.issue)[0]['status'],'OPEN')
        self.assertEqual(v.update(9,self.issue),[])
        self.assertEqual(v.update(12,{}),[])
        self.assertEqual(v.update(15,{})[0]['status'],'RESOLVED')

    def test_occlusion_does_not_confirm_or_resolve(self):
        v=TemporalValidator()
        v.update(0,self.issue); v.update(3,self.issue); v.update(4,None)
        self.assertEqual(v.update(8,self.issue),[])
        v.update(11,self.issue); v.update(14,self.issue)
        self.assertEqual(v.update(15,None),[])
        self.assertTrue(v.active)

    def test_long_gap_resets_confirmation(self):
        v=TemporalValidator()
        v.update(0,self.issue); v.update(3,self.issue)
        self.assertEqual(v.update(30,self.issue),[])

    def test_unknown_prevents_absence_claim(self):
        issues,states=audit([self.zone],[Detection(self.d.bbox,.9)],{},0)
        self.assertNotIn('SHELF_STOCKOUT',{i['kind'] for i in issues.values()})
        self.assertTrue(states[0]['uncertain'])

    def test_misc_zone_allows_products_and_tilt(self):
        z=Zone('bucket',(.7,0,1,1),kind='BUCKET',allowed=['A'],ordered=False)
        issues,_=audit([z],[Detection((.8,.2,.9,.9),.9,'A',80)],{},0)
        self.assertEqual(issues,{})

    def test_disorder_separate_from_misplacement(self):
        issues,_=audit([self.zone],[Detection(self.d.bbox,.9,'A',60)],{},0)
        kinds={i['kind'] for i in issues.values()}
        self.assertIn('DISORDER',kinds)
        self.assertNotIn('MISPLACEMENT',kinds)

    def test_fresh_inventory_only_and_not_proof(self):
        kinds=lambda ts: {i['kind'] for i in audit([self.zone],[],{'A':{'on_hand':10,'observed_at':ts}},10)[0].values()}
        self.assertIn('INVENTORY_MISMATCH_REVIEW',kinds(0))
        self.assertNotIn('INVENTORY_MISMATCH_REVIEW',kinds(-500))
        self.assertNotIn('INVENTORY_MISMATCH_REVIEW',kinds(20))

    def test_geometry_and_duplicates(self):
        self.assertEqual(len(deduplicate([self.d,self.d])),1)
        self.assertIsNone(assign(self.d,[self.zone,Zone('overlap',(0,0,1,1))]))
        with self.assertRaises(ValueError): Detection((0,0,2,1),.9)

    def test_retrieval_unknown_and_dimensions(self):
        c=Catalog([('A',[1,0]),('B',[0,1]),('A',[1,.01])])
        self.assertEqual(c.search([1,0])['sku'],'A')
        self.assertIsNone(c.search([1,1])['sku'])
        with self.assertRaises(ValueError): c.search([1,2,3])
        with self.assertRaises(ValueError): c.search([0,0])

    def test_outbox_survives_restart_and_deduplicates(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'events.sqlite'
            s=EventStore(path); ident=s.put({'hello':1}); s.put({'hello':1}); s.close()
            s=EventStore(path)
            self.assertEqual(len(s.pending()),1)
            s.acknowledge(ident)
            self.assertEqual(s.pending(),[])
            s.close()

    def test_public_annotation_conversion(self):
        with tempfile.TemporaryDirectory() as d:
            src,dst=Path(d)/'in.csv',Path(d)/'out.json'
            src.write_text('a.jpg,1,2,5,8,object,10,10\n',encoding='utf-8')
            self.assertEqual(convert(src,dst),(1,1))
            self.assertEqual(json.loads(dst.read_text())['annotations'][0]['bbox'],[1,2,4,6])

    def test_complete_demo(self):
        cfg=json.loads(Path('configs/demo.json').read_text(encoding='utf-8-sig'))
        frames=[json.loads(l) for l in Path('data/demo.jsonl').read_text().splitlines()]
        with tempfile.TemporaryDirectory() as d:
            summary=replay(cfg,frames,d)
            events=json.loads((Path(d)/'events.json').read_text())
            self.assertLess(summary['scheduled_detector_calls'],len(frames)//2)
            self.assertEqual({e['kind'] for e in events},{'SHELF_STOCKOUT','INVENTORY_MISMATCH_REVIEW','MISPLACEMENT','DISORDER'})
            self.assertEqual(sum(e['status']=='RESOLVED' for e in events),2)
            self.assertTrue(all(e['zone']=='drinks' for e in events))


if __name__=='__main__': unittest.main()
