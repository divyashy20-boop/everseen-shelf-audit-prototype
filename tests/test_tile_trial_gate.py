import copy
import unittest
from experiments.public_retail.run_tile_trial import gate


class TileGateTests(unittest.TestCase):
    def pair(self,split='evaluation'):
        b=dict(split=split,truth=1000,recall=.75,annotation_precision=.9,median_ms=50.,mean_scene_recall=.75)
        c=dict(b,recall=.83,annotation_precision=.89,median_ms=250.,mean_scene_recall=.83)
        if split=='evaluation':
            b['strata']={'sparse':dict(recall=.9,annotation_precision=.9),'dense':dict(recall=.7,annotation_precision=.9)}
            c['strata']={'sparse':dict(recall=.9,annotation_precision=.9),'dense':dict(recall=.8,annotation_precision=.89)}
        return b,c

    def test_overall_gain_does_not_hide_stratum_regression_or_excess_compute(self):
        b,c=self.pair();self.assertTrue(gate(b,c)['passed'])
        for field,value in [('sparse',.84),('dense',.71)]:
            changed=copy.deepcopy(c);changed['strata'][field]['recall']=value
            self.assertFalse(gate(b,changed)['passed'])
        changed=copy.deepcopy(c);changed['strata']['dense']['annotation_precision']=.8
        self.assertFalse(gate(b,changed)['passed'])
        self.assertFalse(gate(b,dict(c,median_ms=301.))['passed'])

    def test_calibration_precision_and_denominators_guarded(self):
        b,c=self.pair('calibration');self.assertTrue(gate(b,c)['passed'])
        self.assertFalse(gate(b,dict(c,annotation_precision=.8))['passed'])
        with self.assertRaises(ValueError):gate(b,dict(c,truth=999))
        with self.assertRaises(ValueError):gate(b,dict(c,split='evaluation'))
