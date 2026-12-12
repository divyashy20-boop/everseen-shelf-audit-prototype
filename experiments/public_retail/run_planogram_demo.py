"""Controlled order/promotion software evidence, separate from public model accuracy."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
from shelf_audit.audit_session import DurableAuditSession

ROOT = Path(__file__).resolve().parents[2]
SKUS = ['demo:cola', 'demo:juice', 'demo:water', 'demo:offer']
PINS = {'model': 'CONTROLLED-NO-NEURAL-MODEL'}


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def products(skus):
    return [{'bbox': [.06+i*.21,.4,.18+i*.21,.6], 'confidence': .9, 'sku': s}
            for i,s in enumerate(skus)]


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--output', default='runs/planogram-controlled-v1')
    output = Path(parser.parse_args().output).resolve()
    if output.exists(): raise ValueError('Use a fresh planogram demo output')
    output.mkdir(parents=True)
    config = {'scope': 'research', 'store_id': 'controlled', 'camera_id': 'controlled',
              'planogram_version': 'ordered-v1', 'timeline_id': 'explicit-simulation',
              'time_origin_utc': '2026-10-04T00:00:00Z',
              'catalog_binding': {'runtime_pins': PINS, 'namespace': 'demo', 'gallery_skus': SKUS,
                                  'evidence': 'Explicit injected observations; no neural inference or store truth'},
              'zones': [{'id':'shelf','bbox':[0,0,1,1], 'expected':{s:1 for s in SKUS[:3]},
                         'allowed':SKUS[:3], 'sequence':SKUS[:3]}]}
    cases = {}
    for name in ('order', 'missing', 'promotion', 'ambiguous'):
        cfg = copy.deepcopy(config); cfg['timeline_id'] += ':'+name
        wrong = [SKUS[1],SKUS[0],SKUS[2]]
        initial = wrong if name in ('order','ambiguous') else SKUS[:3:2] if name=='missing' else SKUS
        inputs = [{'t':t,'predictions':products(initial),'visibility':{'shelf':True}} for t in (0,3,6)]
        if name == 'promotion':
            cfg['zones'][0]['promotions'] = [{'id':'festival-offer','start':'2026-10-04T00:00:09Z',
                                             'end':'2026-10-04T00:00:18Z','allowed':[SKUS[3]]}]
            inputs += [{'t':t,'predictions':products(SKUS),'visibility':{'shelf':t!=9}} for t in (9,12,15,18,21,24)]
        else:
            corrected = products(SKUS[:3])
            if name == 'ambiguous': corrected[0]['bbox'] = [.06,.05,.18,.15]
            inputs += [{'t':t,'predictions':corrected,'visibility':{'shelf':True}} for t in (9,12)]
        case_dir = output/name; case_dir.mkdir()
        session = DurableAuditSession(case_dir/'audit.sqlite', cfg, PINS); results=[]
        for item in inputs:
            if name=='promotion' and item['t']==12:
                session.close(); session=DurableAuditSession(case_dir/'audit.sqlite',cfg,PINS)
            results.append(session.process(str(item['t']),item['t'],item['predictions'],item['visibility'],PINS))
        last = inputs[-1]
        assert results[-1]==session.process(str(last['t']),last['t'],last['predictions'],last['visibility'],PINS)
        events=session.pending_events()
        if name=='promotion': session.acknowledge(next(e['id'] for e in events if e['status']=='CANCELLED'))
        session.close(); session=DurableAuditSession(case_dir/'audit.sqlite',cfg,PINS)
        pending=session.pending_events();session.close()
        write(case_dir/'config.json',cfg);write(case_dir/'inputs.json',inputs)
        write(case_dir/'results.json',results);write(case_dir/'events.json',events)
        cases[name]={'observations':len(inputs),'events':len(events),'pending_after_restart':len(pending)}
    snapshot=output/'source';snapshot.mkdir()
    files=['shelf_audit/domain.py','shelf_audit/engine.py','shelf_audit/planogram.py',
           'shelf_audit/audit_session.py','shelf_audit/__main__.py','shelf_audit/video_runner.py',
           'tests/test_planogram.py','experiments/public_retail/run_planogram_demo.py',
           'experiments/public_retail/verify_planogram.py']
    for relative in files:
        target=snapshot/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/relative,target)
    write(output/'summary.json',{'cases':cases,'observations':sum(c['observations'] for c in cases.values()),
                                'events':sum(c['events'] for c in cases.values()),
                                'scope':'Controlled software lifecycle; no public shelf accuracy or neural-model claim'})
    manifest={str(p.relative_to(output)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest()
              for p in output.rglob('*') if p.is_file()}
    write(output/'evidence-index.json',manifest)
    print(json.dumps({'output':str(output),'cases':cases},indent=2))


if __name__=='__main__': main()
