import unittest
from experiments.public_retail.hitl_detector_trial import gate


class TrialGateTests(unittest.TestCase):
    def record(self,**overrides):
        result=dict(split='calibration',truth=100,recall=.5,annotation_precision=.8,
                    group_mean_recall=.5,tall_recall=.4,median_ms=50.)
        return dict(result,**overrides)

    def test_gain_cannot_hide_precision_or_tall_regression(self):
        base=self.record()
        self.assertTrue(gate(base,self.record(recall=.6,group_mean_recall=.6))['passed'])
        self.assertFalse(gate(base,self.record(recall=.6,annotation_precision=.7))['passed'])
        self.assertFalse(gate(base,self.record(recall=.6,tall_recall=.3))['passed'])
        self.assertFalse(gate(base,self.record(recall=.6,group_mean_recall=.4))['passed'])
        self.assertFalse(gate(base,self.record(recall=.6,median_ms=101))['passed'])

    def test_wrong_denominator_or_split_rejected(self):
        for candidate in (self.record(split='evaluation'),self.record(truth=99)):
            with self.assertRaises(ValueError):gate(self.record(),candidate)
