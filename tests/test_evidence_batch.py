import unittest
from experiments.evidence_batch.cartons import merge
from experiments.evidence_batch.blocker import metrics

class EvidenceBatchTests(unittest.TestCase):
 def box(self,b):return {'bbox':b,'confidence':.9}
 def test_vertical_fragments_merge(self):
  rows=[self.box([.1,.1,.2,.3]),self.box([.1,.32,.2,.6])]
  result=merge(rows,1000,1000,.85,.35)
  self.assertEqual(len(result),1);self.assertEqual(result[0]['source_indices'],[0,1]);self.assertEqual(result[0]['bbox'],[.1,.1,.2,.6])
 def test_neighbour_cartons_remain_separate(self):
  rows=[self.box([.1,.1,.2,.6]),self.box([.21,.1,.31,.6])]
  self.assertEqual(len(merge(rows,1000,1000,.85,.35)),2)
 def test_guard_protects_stacked_complete_tall_products(self):
  rows=[self.box([.1,.1,.2,.3]),self.box([.1,.32,.2,.6])]
  self.assertEqual(len(merge(rows,1000,1000,.85,.35,protect_full_tall=True)),2)
 def test_full_box_prevents_fragment_replacement(self):
  rows=[self.box([.1,.1,.2,.3]),self.box([.1,.32,.2,.6]),self.box([.1,.1,.2,.6])]
  self.assertEqual(len(merge(rows,1000,1000,.85,.35)),3)
 def test_metrics_do_not_erase_unknown_registration(self):
  rows=[{'blocked':True,'geometry_valid':False},{'blocked':True,'geometry_valid':True},{'blocked':False,'geometry_valid':True}]
  m=metrics(rows,[False,True,True]);self.assertEqual(m['blocked_truth'],2);self.assertEqual(m['blocked_recall'],.5);self.assertEqual(m['false_blocks'],1);self.assertEqual(m['registration_unknown'],1)
