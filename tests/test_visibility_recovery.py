import copy,json,tempfile,unittest
from pathlib import Path
from shelf_audit.visibility_recovery import VisibilityRecovery
from shelf_audit.visibility_labels import validate_labels,load_labels,blocked_metrics


class RecoveryTests(unittest.TestCase):
    def make(self): return VisibilityRecovery(['a','b'],clear_seconds=2,min_clear_observations=3,max_gap=1)
    def test_elapsed_time_and_repeated_clear_both_required(self):
        r=self.make()
        for t in (0,.5,1,1.5): self.assertIsNone(r.update(t,{'a':True,'b':True},'c')['global_visibility'])
        self.assertTrue(r.update(2,{'a':True,'b':True},'c')['global_visibility'])
    def test_unknown_or_blocked_resets_without_resolving_other_zone(self):
        for raw in (None,False):
            r=self.make()
            for t in (0,1,2): r.update(t,{'a':True,'b':True},'c')
            result=r.update(2.5,{'a':raw,'b':True},'c')
            self.assertIs(result['zones']['a']['visible'],raw); self.assertTrue(result['zones']['b']['visible'])
            self.assertIsNone(r.update(3,{'a':True,'b':True},'c')['zones']['a']['visible'])
    def test_missing_zone_is_unknown_and_can_never_be_invented_clear(self):
        r=self.make()
        for t in (0,1,2,3): value=r.update(t,{'a':True},'c')
        self.assertTrue(value['zones']['a']['visible']); self.assertIsNone(value['zones']['b']['visible'])
    def test_gap_and_context_change_reset_clear_history(self):
        for t,context,reason in ((4,'c','observation_gap'),(3,'new-camera','context_changed')):
            r=self.make()
            for tick in (0,1,2): r.update(tick,{'a':True,'b':True},'c')
            result=r.update(t,{'a':True,'b':True},context)
            self.assertIsNone(result['global_visibility']); self.assertEqual(result['zones']['a']['reset'],reason)
    def test_bad_observations_validate_before_mutating_state(self):
        r=self.make(); r.update(0,{'a':True},'c')
        for t,values,context in ((0,{},'c'),(-1,{},'c'),(float('nan'),{},'c'),(1,{'other':True},'c'),(1,{'a':1},'c'),(1,{},'')):
            with self.assertRaises(ValueError): r.update(t,values,context)
            self.assertEqual(r.last_timestamp,0)
    def test_invalid_configuration_rejected(self):
        for changes in ({'zones':['a','a']},{'zones':'a'},{'zones':list(map(str,range(65)))},{'clear_seconds':True},{'max_gap':0},{'min_clear_observations':1}):
            values=dict(zones=['a'],clear_seconds=2,max_gap=1,min_clear_observations=3); values.update(changes)
            with self.assertRaises(ValueError): VisibilityRecovery(**values)


class LabelContractTests(unittest.TestCase):
    def fixture(self):
        manifest={'protocol':{'label_schema':'zone-foreground-visibility-v1'},'rows':[{'sequence':1}], 'calibration':{'zones':[{'id':'a'}]}}
        labels={'schema_version':1,'label_schema':'zone-foreground-visibility-v1','manifest_sha256':'pin',
                'reviewer':{'id':'reviewer','kind':'assistant','blinded_to_predictions':True,'independently_adjudicated':False},
                'rows':[{'sequence':1,'zones':{'a':{'visible':False,'occluder':'hand','note':'foreground hand covers the shelf'}}}]}
        return labels,manifest
    def test_complete_blinded_labels_and_provenance_required(self):
        value,manifest=self.fixture(); self.assertIs(validate_labels(value,manifest,'pin'),value)
        for mutate in (lambda v:v.update(manifest_sha256='wrong'),lambda v:v['reviewer'].update(independently_adjudicated=True),
                       lambda v:v['reviewer'].update(blinded_to_predictions=False),lambda v:v.update(rows=[]),
                       lambda v:v['rows'][0].update(sequence=True),lambda v:v['rows'][0]['zones'].update(b={'visible':None})):
            v=copy.deepcopy(value); mutate(v)
            with self.assertRaises(ValueError): validate_labels(v,manifest,'pin')
    def test_contradictory_and_unexplained_labels_rejected(self):
        value,manifest=self.fixture()
        for changes in ({'visible':True},{'visible':None},{'visible':'clear'},{'occluder':'none'},{'note':''}):
            v=copy.deepcopy(value); v['rows'][0]['zones']['a'].update(changes)
            with self.assertRaises(ValueError): validate_labels(v,manifest,'pin')
        for record in ({'occluder':'uncertain','note':'uncertain'},None):
            v=copy.deepcopy(value); v['rows'][0]['zones']['a']=record
            with self.assertRaises(ValueError): validate_labels(v,manifest,'pin')
        duplicated=copy.deepcopy(manifest); duplicated['rows']*=2
        with self.assertRaisesRegex(ValueError,'distinct increasing'): validate_labels(value,duplicated,'pin')
    def test_unknown_truth_excluded_and_abstention_not_counted_as_detected_blockage(self):
        m=blocked_metrics([False,False,False,True,True,None],[False,None,True,False,None,False])
        self.assertEqual(m['blocked_recall'],1/3); self.assertEqual(m['blocked_not_detected'],2)
        self.assertEqual(m['blocked_left_unknown'],1); self.assertEqual(m['unsafe_clear'],1)
        self.assertEqual(m['false_blocked_rate'],.5); self.assertEqual(m['excluded_unknown_truth'],1)
    def test_missing_class_metrics_are_undefined(self):
        m=blocked_metrics([True,None],[None,False]); self.assertIsNone(m['blocked_recall']); self.assertIsNone(m['blocked_precision'])
        with self.assertRaises(ValueError): blocked_metrics([True],[])
    def test_freeze_checksum_rejects_changed_review(self):
        from shelf_audit.sku_retrieval import file_sha
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); v,m=self.fixture(); manifest=root/'manifest.json'; manifest.write_text(json.dumps(m)); v['manifest_sha256']=file_sha(manifest)
            labels=root/'labels.json'; labels.write_text(json.dumps(v)); frozen=root/'freeze'; frozen.write_text(file_sha(labels))
            load_labels(labels,manifest,frozen); labels.write_text(json.dumps(v)+' ')
            with self.assertRaisesRegex(ValueError,'Frozen'): load_labels(labels,manifest,frozen)


if __name__=='__main__': unittest.main()
