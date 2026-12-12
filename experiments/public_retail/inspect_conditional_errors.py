"""Post-score proposal attribution for the next development phase; no tuning."""
import json
from pathlib import Path
from collections import defaultdict
from PIL import Image
from .fetch_gp180 import save
from shelf_audit.sku_retrieval import file_sha

def inspect():
    run=Path('runs/conditional-trial-v1');out=run/'proposal-diagnostic.json'
    if out.exists():raise ValueError('Preserve diagnosis')
    rows=[];views=defaultdict(lambda:dict(predictions=0,matched=0,unmatched=0))
    for path in sorted((run/'scores'/'conditional').glob('*.json')):
        c=json.loads(path.read_text());bp=run/'scores'/'baseline'/path.name;b=json.loads(bp.read_text())
        matched={m['prediction'] for m in c['matches'] if m['truth'] is not None}
        for i,p in enumerate(c['predictions']):
            key=p['source_view'];views[key]['predictions']+=1;views[key]['matched']+=i in matched;views[key]['unmatched']+=i not in matched
        rows.append(dict(name=c['name'],stratum=c['stratum'],routed=c['trace']['routing']['routed'],features=c['trace']['routing']['features'],
            baseline_sha256=file_sha(bp),conditional_sha256=file_sha(path),match_gain=c['matched']-b['matched'],
            additional_predictions=len(c['predictions'])-len(b['predictions']),
            additional_unmatched=(len(c['predictions'])-c['matched'])-(len(b['predictions'])-b['matched']),
            precision_loss=b['matched']/len(b['predictions'])-c['matched']/len(c['predictions'])))
    rejected=[]
    for r in json.loads(Path('runs/conditional-holdout-v1/manifest.json').read_text())['rejected']:
        with Image.open(Path('runs/conditional-holdout-v1/downloads')/r['name']) as im:
            rejected.append(dict(r,size=list(im.size),format=im.format,exif_orientation=im.getexif().get(274,1)))
    result=dict(rows=rows,post_NMS_source_view_counts=dict(views),source_contract_exclusions=rejected,
        additional_matches=sum(r['match_gain'] for r in rows),additional_unmatched=sum(r['additional_unmatched'] for r in rows),
        scope='Post-holdout descriptive evidence; all 16 scored photos now consumed. Unmatched is annotation-relative, not physical false-positive adjudication. No new rule, threshold, inference or alert.')
    save(out,result);print(json.dumps(result,indent=2))

if __name__=='__main__':inspect()
