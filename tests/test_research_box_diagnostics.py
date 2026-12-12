import unittest
from shelf_audit.research_box_diagnostics import box_diagnostics


class BoxDiagnosticTests(unittest.TestCase):
    def check(self,boxes):
        return box_diagnostics([{'bbox':b} for b in boxes],[{'annotation_id':1,'bbox':[0,0,1,1]}])[0]

    def test_disjoint_fragments_are_candidate_only(self):
        result=self.check([[0,0,1,.4],[0,.6,1,1]])
        self.assertTrue(result['fragmentation_candidate'])
        self.assertAlmostEqual(result['disjoint_partial_pairs'][0]['truth_union_coverage'],.8)

    def test_overlapping_duplicates_do_not_count_as_two_parts(self):
        self.assertFalse(self.check([[0,0,1,.4],[0,.01,1,.41]])['fragmentation_candidate'])

    def test_full_box_or_tiny_unrelated_boxes_are_not_fragmentation(self):
        self.assertFalse(self.check([[0,0,1,1],[0,0,1,.4],[0,.6,1,1]])['fragmentation_candidate'])
        self.assertFalse(self.check([[0,0,.1,.1],[2,2,3,3]])['fragmentation_candidate'])
        self.assertEqual(self.check([])['best_iou'],0)

    def test_invalid_geometry_rejected(self):
        for box in ([0,0,0,1],[0,0,float('nan'),1],[0,0,1]):
            with self.assertRaises(ValueError):self.check([box])
