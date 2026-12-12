"""Preliminary comparison against original-format CSV copies; first-party audit is separate."""
import hashlib
import json
from pathlib import Path
from shelf_audit.label_audit import scan_csv

root=Path('runs/label-audit')
manifest=json.loads(Path('runs/detector-smoke-v3/artifacts/data_manifest.json').read_text())
wanted={r['file'] for s in manifest['splits'].values() for r in s['records']}
wanted.update(e['image'] for e in manifest['exclusions'])
report={'source':'https://www.kaggle.com/datasets/lordrovks/sku110k-fixed',
        'status':'preliminary; not yet verified against first-party archive',
        'splits':{},'files':{},'selected_count_mismatches':[],'images':{}}
for split,raw in (('train','train'),('valid','val'),('test','test')):
    path=root/'original-format'/f'annotations_{raw}.csv'
    rows,stats=scan_csv(path,wanted)
    report['splits'][split]=stats
    report['files'][path.name]={'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'bytes':path.stat().st_size}
    for r in manifest['splits'][split]['records']:
        count=len(rows.get(r['file'],[]))
        report['images'][r['file']]={'split':split,'original_format_count':count,'trial_label_count':r['objects']}
        if count!=r['objects']: report['selected_count_mismatches'].append(r['file'])
(root/'interim.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in report.items() if k!='images'},indent=2))
