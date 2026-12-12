import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from shelf_audit.audit_session import DurableAuditSession
from shelf_audit.demo_dashboard import durable_scenario_view, load_planogram_evidence, write


class PlanogramDashboardTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.pins={'model':'controlled'}
        self.config={'scope':'research','store_id':'demo','camera_id':'demo','planogram_version':'v1',
                     'timeline_id':'controlled','time_origin_utc':'2026-10-04T00:00:00Z',
                     'catalog_binding':{'runtime_pins':self.pins,'namespace':'demo',
                                        'gallery_skus':['demo:cola','demo:offer'],'evidence':'Injected observations'},
                     'zones':[{'id':'shelf','bbox':[0,0,1,1],'expected':{'demo:cola':1},
                               'sequence':['demo:cola'],'promotions':[{'id':'offer',
                               'start':'2026-10-04T00:00:09Z','end':'2026-10-04T00:00:18Z',
                               'allowed':['demo:offer']}]}]}
        ps=[{'bbox':[.1,.4,.2,.6],'confidence':.9,'sku':'demo:cola'},
            {'bbox':[.4,.4,.5,.6],'confidence':.9,'sku':'demo:offer'}]
        self.inputs=[{'t':t,'predictions':ps,'visibility':{'shelf':t!=9}} for t in (0,3,6,9,12,15,18,21,24)]
        session=DurableAuditSession(self.root/'state.sqlite',self.config,self.pins)
        try:self.results=[session.process(str(i['t']),i['t'],i['predictions'],i['visibility'],self.pins) for i in self.inputs]
        finally:session.close()
    def tearDown(self):self.temp.cleanup()
    def view(self, inputs=None, results=None):
        return durable_scenario_view(self.config,inputs or self.inputs,results or self.results)

    def test_policy_and_stale_physical_evidence_are_separate_during_occlusion(self):
        row=self.view()['snapshots'][3];z=row['zones'][0]
        self.assertEqual(z['status'],'held');self.assertFalse(z['state_current'])
        self.assertEqual(z['trusted_state']['observed_at'],6)
        self.assertNotIn('demo:offer',z['trusted_state']['planogram_rule']['allowed'])
        self.assertIn('demo:offer',z['current_rule']['allowed'])
        self.assertEqual(row['tasks'],[])
        self.assertEqual([e['status'] for e in row['events']],['OPEN','CANCELLED'])

    def test_seek_has_no_future_events_and_expiry_requires_new_confirmation(self):
        rows=self.view()['snapshots']
        self.assertEqual(rows[0]['events'],[]);self.assertEqual(len(rows[2]['tasks']),1)
        self.assertEqual([e['status'] for e in rows[2]['events']],['OPEN'])
        self.assertEqual(rows[6]['tasks'],[]);self.assertEqual(rows[7]['tasks'],[])
        self.assertEqual(len(rows[8]['tasks']),1)
        self.assertNotIn('demo:offer',rows[6]['zones'][0]['current_rule']['allowed'])

    def test_view_does_not_alias_inputs_results_or_previous_snapshots(self):
        view=self.view();view['snapshots'][-1]['events'][0]['detail']['changed']=True
        self.assertNotIn('changed',self.results[2]['events'][0]['detail'])
        self.assertNotIn('changed',view['snapshots'][2]['events'][0]['detail'])

    def test_held_observation_cannot_replace_trusted_counts(self):
        altered=copy.deepcopy(self.results)
        altered[3]['zones']['shelf']['last_trusted_state']['observed_at']=9
        with self.assertRaisesRegex(ValueError,'Held zone'):self.view(results=altered)

    def test_audited_zone_requires_current_clear_observation(self):
        altered=copy.deepcopy(self.inputs);altered[0]['visibility']['shelf']=None
        with self.assertRaisesRegex(ValueError,'current clear'):self.view(inputs=altered)

    def test_invalid_cancellation_and_task_state_rejected(self):
        altered=copy.deepcopy(self.results);altered[3]['events'][0]['previous_rule_id']=altered[3]['events'][0]['rule_id']
        with self.assertRaisesRegex(ValueError,'changed policy'):self.view(results=altered)
        altered=copy.deepcopy(self.results);altered[2]['zones']['shelf']['active_tasks']=[]
        with self.assertRaisesRegex(ValueError,'task state'):self.view(results=altered)

    def test_source_alignment_and_terminal_event_without_open_rejected(self):
        with self.assertRaises(ValueError):self.view(inputs=self.inputs[:-1])
        altered=copy.deepcopy(self.results);altered[0]['timestamp']=1
        with self.assertRaises(ValueError):self.view(results=altered)
        altered=copy.deepcopy(self.results);altered[2]['events'][0]['status']='RESOLVED'
        with self.assertRaisesRegex(ValueError,'without an observed open'):self.view(results=altered)

    def test_modified_indexed_source_and_path_escape_rejected(self):
        # Rejected before constructing views or creating a dashboard bundle.
        write(self.root/'input.json',self.inputs)
        pin=hashlib.sha256((self.root/'input.json').read_bytes()).hexdigest()
        write(self.root/'evidence-index.json',{'input.json':pin})
        write(self.root/'input.json',[])
        with self.assertRaisesRegex(ValueError,'evidence changed'):load_planogram_evidence(self.root)
        write(self.root/'evidence-index.json',{'../outside':pin})
        with self.assertRaisesRegex(ValueError,'outside root'):load_planogram_evidence(self.root)
