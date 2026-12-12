import tempfile
import unittest
from pathlib import Path
try:
    import numpy as np
except ImportError:
    np=None
from shelf_audit.sku_retrieval import SKUGallery,calibrate_rejection,retrieval_metrics


@unittest.skipIf(np is None,'NumPy vision environment required')
class RetrievalTests(unittest.TestCase):
    def test_margin_compares_distinct_skus_not_two_views(self):
        g=SKUGallery([[1,0],[.999,.01],[0,1]],['cola','cola','zero'],'encoder')
        r=g.rank([[1,0]])[0]
        self.assertGreater(r['margin'],.9)
        self.assertEqual(SKUGallery.decide(r,{'threshold':.8,'margin':.08})['sku'],'cola')

    def test_similar_skus_are_unknown(self):
        g=SKUGallery([[1,0],[.999,.01]],['cola','zero'],'encoder')
        self.assertIsNone(SKUGallery.decide(g.rank([[1,0]])[0],{'threshold':.8,'margin':.08})['sku'])

    def test_bad_policy_cannot_silently_accept_every_product(self):
        rank=SKUGallery([[1,0],[0,1]],['a','b'],'encoder').rank([[1,0]])[0]
        for policy in ({'threshold':float('nan'),'margin':0}, {'threshold':.8,'margin':-1},
                       {'threshold':.8,'margin':0,'reject_all':'false'}, {}):
            with self.assertRaisesRegex(ValueError,'policy'): SKUGallery.decide(rank,policy)

    def test_gallery_integrity_and_encoder_mismatch(self):
        g=SKUGallery([[1,0],[0,1]],['a','b'],'encoder')
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory); g.save(path,[{},{}],{'threshold':.8,'margin':.1})
            loaded,_=SKUGallery.load(path,'encoder'); self.assertEqual(loaded.classes,['a','b'])
            with self.assertRaises(ValueError): SKUGallery.load(path,'other-preprocessing')
            (path/'gallery.npz').write_bytes(b'tampered')
            with self.assertRaisesRegex(ValueError,'checksum'): SKUGallery.load(path,'encoder')

    def test_invalid_vectors_rejected(self):
        for vectors in ([[0,0],[1,0]],[[float('nan'),0],[0,1]]):
            with self.assertRaises(ValueError): SKUGallery(vectors,['a','b'],'encoder')
        g=SKUGallery([[1,0],[0,1]],['a','b'],'encoder')
        with self.assertRaises(ValueError): g.rank([[1,0,0]])

    def test_impossible_validation_policy_rejects_all(self):
        ranked=[{'best_score':.9,'margin':.1,'candidates':[('a',.9),('b',.8)],'ranking':['a','b']}]*2
        result=calibrate_rejection(ranked,['a','new'],{'a','b'})
        self.assertTrue(result['policy']['reject_all'])
        self.assertIsNone(SKUGallery.decide(ranked[0],result['policy'])['sku'])

    def test_unknowns_not_in_closed_accuracy_denominator(self):
        g=SKUGallery([[1,0],[0,1]],['a','b'],'encoder')
        m=retrieval_metrics(g.rank([[1,0],[1,0]]),['a','new'],g.classes,{'threshold':.8,'margin':.1})
        self.assertEqual(m['top1'],1); self.assertEqual(m['unknown_false_accept'],1)
        self.assertEqual(m['accepted_overall_precision'],.5)
