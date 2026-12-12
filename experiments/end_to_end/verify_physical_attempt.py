"""Verify accounting of a failed physical validation; never reinterpret it as PASS."""
import json
import shutil
import sqlite3
from collections import Counter
from .photo_video import ROOT,read,save,file_sha
from .physical_source import OUT as SOURCE
from .physical_video import OUT


def verify():
    plan=read(OUT/'plan.json');result=read(OUT/'result.json')
    assert result['physical_end_to_end_acceptance']=='NOT_PASSED'
    assert file_sha(plan['source_video'])==plan['source_sha256']
    assert file_sha(OUT/'plan.json')==read(OUT/'execution-start.json')['plan_sha256']
    for path,pin in plan['pins'].items():assert file_sha(ROOT/path)==pin
    for ref in plan['reference_records']:assert file_sha(OUT/ref['file'])==ref['sha256']
    hypotheses=[json.loads(s) for s in (OUT/'worker/hypotheses.jsonl').read_text().splitlines()]
    frames=[json.loads(s) for s in (OUT/'worker/frames.jsonl').read_text().splitlines()]
    counts=result['worker_summary']['counts']
    assert len(frames)==counts['decoded_frames']==725
    assert len(hypotheses)==counts['model_calls']==counts['consumed_requests']==180
    assert all(h['model_ran'] and isinstance(h['hypotheses']['predictions'],list) for h in hypotheses)
    assert all(abs(f['timestamp']-i/15)<1e-8 for i,f in enumerate(frames))
    receipts=[h['completion']['audit_result'] for h in hypotheses if h['completion']['audit_result']]
    statuses=Counter(r['zones']['target']['status'] for r in receipts)
    holds=Counter(x for r in receipts for x in r['zones']['target']['held_reasons'])
    events=[e for r in receipts for e in r['events']]
    assert events==result['events']==read(OUT/'events.json')==[]
    assert statuses=={'held':22}
    assert all(not r['zones']['target']['active_tasks'] and r['zones']['target']['last_trusted_state'] is None for r in receipts)
    for h in hypotheses:
        if h['hypotheses']['zone_visibility']['zones']['target']['supplied_visibility'] is False:
            assert not h['completion']['audit_committed']
    with sqlite3.connect(OUT/'audit.sqlite') as db:
        assert db.execute('SELECT COUNT(*) FROM audit_receipts').fetchone()[0]==len(receipts)
        assert db.execute('SELECT COUNT(*) FROM audit_outbox').fetchone()[0]==0
        state=json.loads(db.execute('SELECT payload FROM audit_states').fetchone()[0])
        assert state['zones']['target']['active']=={} and state['zones']['target']['trusted_state'] is None
    report={'evidence_accounting':'PASS','physical_end_to_end_acceptance':'NOT_PASSED',
        'decoded_original_frames':len(frames),'actual_worker_neural_calls':len(hypotheses),
        'additional_warmup_model_calls':1,'additional_reference_encoder_batches':1,
        'trusted_zone_audits':statuses.get('audited',0),'held_database_receipts':len(receipts),
        'held_zone_reasons':dict(holds),'task_events':len(events),
        'candidate_blue_bag_target_accepts':sum(p['sku']=='rwrl:blue_lays_bag' and p.get('zone_id')=='target'
            for h in hypotheses for p in h['hypotheses']['predictions']),
        'note':'Candidate identity accepts are unvalidated transferred-profile outputs, not correct-SKU counts. No physical removal/stockout/restock resolution accuracy measured.'}
    save(OUT/'verification.json',report)
    harness=ROOT/'experiments/end_to_end/physical_video.py'
    assert not (OUT/'harness_at_execution.py').exists();shutil.copyfile(harness,OUT/'harness_at_execution.py')
    files=[p for p in OUT.rglob('*') if p.is_file()]+[p for p in SOURCE.rglob('*') if p.is_file()]
    files+=[Path(__file__).resolve(),ROOT/'docs/PHYSICAL_VIDEO_VALIDATION_2026_10_08.md']
    pins={p.relative_to(ROOT).as_posix():file_sha(p) for p in sorted(files)}
    save(OUT/'evidence-index.json',{'schema_version':1,'files':pins,'physical_acceptance':'NOT_PASSED'})
    assert all(file_sha(ROOT/p)==sha for p,sha in pins.items())
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    from pathlib import Path
    verify()
