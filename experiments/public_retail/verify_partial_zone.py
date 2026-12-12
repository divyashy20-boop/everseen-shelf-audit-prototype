"""Independent trace/SQLite/lifecycle accounting; no runtime coordinator or audit imports."""
import hashlib
import json
from pathlib import Path
import sqlite3
import av


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rows(path):return [json.loads(line) for line in Path(path).read_text().splitlines()]


def main(controlled='runs/partial-zone-controlled-video-v3',output='runs/partial-zone-verification-v3.json'):
    controlled=Path(controlled)
    public=Path('runs/partial-zone-public-video')
    output=Path(output)
    if output.exists():raise ValueError('Preserve prior verification')
    errors=[]
    def check(condition,name):
        if not condition:errors.append(name)
    trace=rows(controlled/'run/frames.jsonl');results=rows(controlled/'run/hypotheses.jsonl')
    summary=json.loads((controlled/'run/summary.json').read_text())
    config=json.loads((controlled/'config.json').read_text())
    annotations=json.loads((controlled/'visibility.json').read_text())
    check(sha(controlled/'controlled.mkv')==annotations['source_video_sha256']==config['timeline_id'],'source binding')
    with av.open(str(controlled/'controlled.mkv')) as c:
        timestamps=[float(f.pts*f.time_base) for f in c.decode(video=0)]
    check(len(timestamps)==len(trace)==summary['counts']['decoded_frames']==140,'actual decoded frames')
    check(all(abs(t-row['timestamp'])<1e-9 for t,row in zip(timestamps,trace)),'original decoded timestamps')
    trace_by_sequence={r['sequence']:r for r in trace}
    events=[];partial=0
    for row in results:
        completed=row['completion'];frame=trace_by_sequence[completed['sequence']]
        result=completed['audit_result']
        if completed['audit_committed']:
            check(result is not None,'committed receipt present')
            events+=result['events']
        if completed['partial_audit_committed']:
            partial+=1
            check(not completed['hypothesis_state_committed'],'partial never commits global cache')
            check(frame['timestamp']>=7 and frame['zones']['left']['visibility'] is False
                  and frame['zones']['right']['visibility'] is True,'captured supplied evidence')
            check(completed['zone_audit_eligible']=={'left':False,'right':True},'independent zone permission')
            check(result['zones']['left']['status']=='held' and result['zones']['right']['status']=='audited','independent zone state')
            check(len(result['zones']['left']['active_tasks'])==1,'held active task preserved')
            check(result['zones']['left']['last_trusted_state']['observed_at']==6,'held trusted counts not replaced')
            check(all(p['sku']=='demo:b' for p in row['hypotheses']['predictions']),'injected right identity')
    check(partial==summary['counts']['partial_research_audit_commits']==2,'partial accounting')
    check([(e['status'],e['zone'],e['timestamp']) for e in events]==[
        ('OPEN','left',6.),('OPEN','right',6.),('RESOLVED','right',12.)],'independent event lifecycle')
    # Minimum three absence observations spanning six seconds; two presence observations spanning three.
    observed={name:[] for name in ('left','right')}
    for row in results:
        result=row['completion']['audit_result']
        if result:
            for name,z in result['zones'].items():
                if z['status']=='audited':
                    observed[name].append((result['timestamp'],z['last_trusted_state']['known_counts']))
    check([t for t,c in observed['left']]==[0,3,6],'left trusted observation suffix')
    check([t for t,c in observed['right']]==[0,3,6,9,12],'right trusted observation suffix')
    with sqlite3.connect(controlled/'audit.sqlite') as db:
        durable=[json.loads(v) for (v,) in db.execute('SELECT payload FROM audit_outbox ORDER BY rowid')]
        check(durable==[{k:v for k,v in e.items() if k!='id'} for e in events],'atomic durable events equal trace')
        state=json.loads(db.execute('SELECT payload FROM audit_states').fetchone()[0])
        check(len(state['zones']['left']['active'])==1 and not state['zones']['right']['active'],'durable independent active state')
    unknown=json.loads((controlled/'unknown-run/summary.json').read_text())
    check(unknown['counts']['research_audit_commits']==0,'missing clear evidence cannot audit')
    pub=json.loads((public/'summary.json').read_text());pr=rows(public/'hypotheses.jsonl');pf=rows(public/'frames.jsonl')
    check(pub['counts']['decoded_frames']==len(pf)==90,'public frame count')
    check(pub['source_video_sha256']==sha(pub['source_video']),'public source pin')
    check(all(all(z['visibility'] is None for z in r['zones'].values()) for r in pf),'public source clear unknown')
    check(all(not any(r['completion']['zone_audit_eligible'].values()) and not r['completion']['audit_committed']
              and not r['completion']['hypothesis_state_committed'] for r in pr),'public default holds/cache')
    check(pub['counts']['partial_research_audit_commits']==0 and pub['operational_alerts'] is False,'no public operational alert')
    check(sum(r['model_ran'] for r in pr)==pub['counts']['model_calls']==1,'actual model accounting')
    check(sum(len(r['hypotheses']['predictions']) for r in pr if r['model_ran'])==pub['counts']['product_boxes']==83,'public product accounting')
    for name,pin in pub['source_code_sha256'].items():
        candidates=[Path('shelf_audit')/(name+'.py'),Path('runs/partial-zone-source-snapshot')/(name+'.py')]
        check(any(p.exists() and sha(p)==pin for p in candidates),'recorded public runtime '+name)
    version=json.loads((controlled/'verification.json').read_text())
    for name,pin in version['runtime_pins'].items():check(sha(Path('shelf_audit')/name)==pin,'final controlled runtime '+name)
    result={'status':'PASS' if not errors else 'FAIL','errors':errors,'controlled_frames':140,
            'partial_commits':partial,'lifecycle_events':len(events),'public_frames':90,
            'public_model_calls':1,'public_partial_commits':0,'public_cache_commits':0,
            'verifier_sha256':sha(__file__),'input_hashes':{str(p):sha(p) for p in
                (controlled/'run/summary.json',controlled/'run/frames.jsonl',controlled/'run/hypotheses.jsonl',
                 controlled/'verification.json',public/'summary.json',public/'frames.jsonl',public/'hypotheses.jsonl')},
            'scope':'Independent saved-source/trace/lifecycle accounting. Controlled product identities; no real stockout accuracy claim.'}
    output.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    if errors:raise SystemExit(1)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--controlled',default='runs/partial-zone-controlled-video-v3')
    parser.add_argument('--output',default='runs/partial-zone-verification-v3.json')
    args=parser.parse_args();main(args.controlled,args.output)
