"""Export untouched original CSV targets for the already fixed test membership."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from shelf_audit.label_audit import scan_csv

root=Path('runs/label-audit')
csv_path=root/'first-party/artifacts/annotations_test.csv'
old_path=Path('runs/detector-smoke-v3/artifacts/test_annotations.coco.json')
previous=json.loads(old_path.read_text())
images=previous['images']
rows,_=scan_csv(csv_path,{i['file_name'] for i in images})
annotations=[]
differences=[]
for image in images:
    original=rows[image['file_name']]
    if any((r['width'],r['height'])!=(image['width'],image['height']) for r in original):
        raise ValueError('Original dimensions differ from the fixed test image schema')
    boxes=[]
    for row in original:
        x1,y1,x2,y2=row['xyxy']
        if not (x1<x2 and y1<y2): raise ValueError('Invalid original target')
        box=[x1,y1,x2-x1,y2-y1]
        boxes.append(box)
        annotations.append({'id':len(annotations)+1,'image_id':image['id'],
                            'category_id':1,'bbox':box,'area':box[2]*box[3],'iscrowd':0})
    old=[a['bbox'] for a in previous['annotations'] if a['image_id']==image['id']]
    def counts(values): return Counter(tuple(round(v,4) for v in b) for b in values)
    before,after=counts(old),counts(boxes)
    differences.append({'image':image['file_name'],'old_count':len(old),'original_count':len(boxes),
                        'boxes_with_changed_geometry':sum((after-before).values())})
csv_hash=hashlib.sha256(csv_path.read_bytes()).hexdigest()
coco={'info':{'description':'Untouched original SKU110K CSV targets; frozen PS1 test membership',
              'source':'https://trax-geometry.s3.amazonaws.com/cvpr_challenge/SKU110K_fixed.tar.gz',
              'csv_sha256':csv_hash,'transform':'xyxy to xywh only; no clipping or label removal'},
      'images':images,'annotations':annotations,
      'categories':[{'id':1,'name':'product','supercategory':'product'}]}
destination=root/'canonical-test'
destination.mkdir(exist_ok=True)
output=destination/'test_annotations.coco.json'
output.write_text(json.dumps(coco),encoding='utf-8')
report={'status':'completed','images':len(images),'annotations':len(annotations),'csv_sha256':csv_hash,
        'original_coco_sha256':hashlib.sha256(output.read_bytes()).hexdigest(),
        'prior_coco_sha256':hashlib.sha256(old_path.read_bytes()).hexdigest(),
        'geometry_changes':sum(r['boxes_with_changed_geometry'] for r in differences),
        'count_mismatches':[r['image'] for r in differences if r['old_count']!=r['original_count']],
        'images_comparison':differences,'policy':'original boxes preserved; test membership and model frozen'}
(destination/'manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in report.items() if k!='images_comparison'},indent=2))
