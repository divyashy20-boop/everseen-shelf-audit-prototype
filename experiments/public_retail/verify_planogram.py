"""Independent artifact/lifecycle checks. Does not import the audit implementation."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sqlite3


def read(path): return json.loads(path.read_text(encoding='utf-8'))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',default='runs/planogram-controlled-v1')
    parser.add_argument('--output',default='runs/planogram-verification-v1.json')
    args=parser.parse_args();root=Path(args.input).resolve();output=Path(args.output).resolve()
    if output.exists():raise ValueError('Use fresh verification output')
    checks={}
    manifest=read(root/'evidence-index.json')
    checks['all_evidence_hashes']=all(hashlib.sha256((root/name).read_bytes()).hexdigest()==sha for name,sha in manifest.items())
    expected={'order':[('PLANOGRAM_ORDER','OPEN',6),('PLANOGRAM_ORDER','RESOLVED',12)],
              'missing':[('SHELF_STOCKOUT','OPEN',6),('SHELF_STOCKOUT','RESOLVED',12)],
              'promotion':[('MISPLACEMENT','OPEN',6),('MISPLACEMENT','CANCELLED',9),('MISPLACEMENT','OPEN',24)],
              'ambiguous':[('PLANOGRAM_ORDER','OPEN',6)]}
    for name, wanted in expected.items():
        folder=root/name;cfg=read(folder/'config.json');inputs=read(folder/'inputs.json')
        results=read(folder/'results.json');events=read(folder/'events.json')
        checks[name+'_lifecycle']=[(e['kind'],e['status'],e['timestamp']) for e in events]==wanted
        checks[name+'_receipt_events']=[e for r in results for e in r['events']]==events
        checks[name+'_no_operational_claim']=all(e['operational_alert'] is False for e in events)
        for i in range(3):
            skus=[p['sku'] for p in sorted(inputs[i]['predictions'],key=lambda p:sum(p['bbox'][::2]))]
            reference=cfg['zones'][0]['sequence'];it=iter(reference)
            subsequence=all(any(v==s for v in it) for s in skus if s in reference)
            if name in ('order','ambiguous'):assert not subsequence
            else:assert subsequence
        uri=(folder/'audit.sqlite').as_uri()+'?mode=ro'
        with sqlite3.connect(uri,uri=True) as db:
            receipts=[json.loads(row[0]) for row in db.execute('SELECT result FROM audit_receipts ORDER BY rowid')]
            outbox=[(ident,json.loads(payload),delivered) for ident,payload,delivered in db.execute('SELECT id,payload,delivered FROM audit_outbox ORDER BY rowid')]
            checks[name+'_database_receipts']=receipts==results
            checks[name+'_database_outbox']=[{'id':ident,**payload} for ident,payload,delivered in outbox]==events
            checks[name+'_ack_persisted']=sum(delivered for _,_,delivered in outbox)==(1 if name=='promotion' else 0)
        if name=='promotion':
            origin=datetime.fromisoformat(cfg['time_origin_utc'].replace('Z','+00:00')).timestamp()
            promo=cfg['zones'][0]['promotions'][0]
            start=datetime.fromisoformat(promo['start'].replace('Z','+00:00')).timestamp()-origin
            end=datetime.fromisoformat(promo['end'].replace('Z','+00:00')).timestamp()-origin
            checks['explicit_promotion_boundaries']=(start,end)==(9,18)
            checks['cancellation_not_physical_recovery']=events[1]['reason']=='planogram_rule_changed' and results[3]['zones']['shelf']['status']=='held'
            checks['trusted_state_not_overwritten_while_blocked']=results[3]['zones']['shelf']['last_trusted_state']['observed_at']==6
            checks['expiry_requires_fresh_confirmation']=all(not r['events'] for r in results if r['timestamp'] in (18,21))
        if name=='ambiguous':
            checks['uncertain_layout_preserves_task']=all(r['zones']['shelf']['status']=='held' and len(r['zones']['shelf']['active_tasks'])==1 for r in results[3:])
    report={'status':'PASS' if all(checks.values()) else 'FAIL','checks':checks,'indexed_files':len(manifest),
            'scope':'Independent controlled lifecycle and SQLite/hash checks; no real-store accuracy claim'}
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
    if report['status']!='PASS':raise SystemExit(1)


if __name__=='__main__':main()
