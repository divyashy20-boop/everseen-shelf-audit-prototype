"""Measure corner-clipping proposals using verified original CSVs; never rewrite ground truth."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from shelf_audit.label_audit import clip_xyxy

root=Path('runs/label-audit')
source=root/'first-party/artifacts'
summary={'status':'completed','source':'original author-linked archive CSVs',
         'policy':'diagnostic only; proposals are not applied to train/validation/test',
         'splits':{}}
with (root/'clipping-review.jsonl').open('w',encoding='utf-8') as review:
    for split in ('train','val','test'):
        path=source/f'annotations_{split}.csv'
        totals=Counter()
        changed_images=set()
        quarantine_images=set()
        fractions=[]
        with path.open(encoding='utf-8-sig',newline='') as handle:
            for row_number,row in enumerate(csv.reader(handle),1):
                if not row: continue
                name,x1,y1,x2,y2,label,width,height=row
                if label!='object': raise ValueError('Unexpected original class')
                box=tuple(map(float,(x1,y1,x2,y2)))
                width,height=int(width),int(height)
                totals['boxes']+=1
                try:
                    proposal=clip_xyxy(box,width,height)
                except ValueError as error:
                    totals['requires_review_boxes']+=1
                    quarantine_images.add(name)
                    review.write(json.dumps({'split':split,'image':name,'row':row_number,
                                             'original_xyxy':box,'reason':str(error)})+'\n')
                    continue
                if proposal['changed']:
                    totals['clip_proposal_boxes']+=1
                    changed_images.add(name)
                    fractions.append(proposal['visible_area_fraction'])
                    review.write(json.dumps({'split':split,'image':name,'row':row_number,**proposal})+'\n')
        fractions.sort()
        def percentile(p):
            return fractions[round((len(fractions)-1)*p)] if fractions else None
        summary['splits'][split]={**dict(totals),'images_with_clip_proposals':len(changed_images),
                                  'images_requiring_review':sorted(quarantine_images),
                                  'fraction_below_0.90_count':sum(v<.9 for v in fractions),
                                  'fraction_below_0.50_count':sum(v<.5 for v in fractions),
                                  'clipped_box_retained_area_min':percentile(0),
                                  'clipped_box_retained_area_p05':percentile(.05),
                                  'clipped_box_retained_area_p50':percentile(.5),
                                  'csv_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
(root/'clipping-impact.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(summary,indent=2))
