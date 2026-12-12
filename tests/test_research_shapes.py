import copy
import unittest
from shelf_audit.research_shapes import input_shape
from experiments.public_retail.prepare_gp180_cohort import choose,RULES
from experiments.public_retail.run_gp180_shapes import select


class ShapeProtocolTests(unittest.TestCase):
    def test_aspect_shape_landscape_portrait_and_square(self):
        self.assertEqual(input_shape(3264,2448,'aspect',640),(480,640))
        self.assertEqual(input_shape(2448,3264,'aspect',640),(640,480))
        self.assertEqual(input_shape(3264,2448,'aspect',1024),(768,1024))
        self.assertEqual(input_shape(2448,3264,'square',640),(640,640))

    def test_bad_shapes_rejected(self):
        for args in ((0,1,'square',640),(True,1,'square',640),(1,1,'bad',640),
                     (1,1,'square',True),(1,1,'square',641),(1,1,'square',1056)):
            with self.subTest(args=args),self.assertRaises(ValueError):input_shape(*args)

    def test_store_split_is_deterministic_and_excludes_seen_cases(self):
        registry=[{'case':f's{store}_{n}','store':store,'status':'eligible','annotations':3}
                  for store in ('1','2','3','5') for n in range(12)]
        a=choose(registry);self.assertEqual(a,choose(list(reversed(registry))))
        self.assertNotIn('s2_9',{r['case'] for r in a})
        self.assertFalse({r['store'] for r in a if r['split']=='calibration'}&{r['store'] for r in a if r['split']=='evaluation'})

    def test_quarantine_not_silently_replaced_with_bad_data(self):
        registry=[{'case':f's{store}_{n}','store':store,'status':'quarantined','annotations':3}
                  for store in ('1','2','3','5') for n in range(6)]
        with self.assertRaises(ValueError):choose(registry)

    def rows(self):
        return [{'candidate':'square640','split':'calibration','matched':90,'predictions':100,'recall':.9,'median_ms':10},
                {'candidate':'aspect640','split':'calibration','matched':96,'predictions':101,'recall':.96,'median_ms':12},
                {'candidate':'aspect1024','split':'calibration','matched':94,'predictions':100,'recall':.94,'median_ms':25}]

    def test_holdout_cannot_choose_candidate(self):
        rows=self.rows();rows[0]['split']='evaluation'
        with self.assertRaises(ValueError):select(rows)

    def test_small_gain_and_slow_candidate_do_not_pass_gate(self):
        rows=self.rows();self.assertTrue(select(rows)['promotion_allowed'])
        rows[1].update(matched=91,recall=.91);rows[2].update(matched=89,recall=.89)
        self.assertFalse(select(rows)['promotion_allowed'])
        rows=self.rows();rows[1]['median_ms']=21
        self.assertFalse(select(rows)['promotion_allowed'])

    def test_fixed_tie_break_uses_predictions_then_input_cost(self):
        rows=self.rows()
        for r in rows:r.update(matched=90,predictions=100,recall=.9)
        # Same640-pixel tie is finally resolved by the declared candidate id.
        self.assertEqual(select(rows)['chosen_candidate'],'aspect640')
