"""Freeze a metadata-selected store-disjoint public detection diagnostic cohort."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from PIL import Image
from shelf_audit.public_planogram import parse_annotations
from shelf_audit.sku_retrieval import file_sha
from .fetch_gp180 import save
from .fetch_gp180_images import extract_images
from .run_gp180 import sha

RULES={'seed':'PS1-GP-store-split-v1','calibration_stores':['1','2'],'evaluation_stores':['3','5'],
       'per_store':4,'minimum_annotations':2,'excluded_cases':['s2_9','s4_46'],
       'selection':'Ascending SHA256(seed:case) within store, after strict schema/member availability checks; no model scores',
       'scope':'Original annotation subset and store-disjoint scene holdout; no exhaustive human label adjudication',
       'cross_split_duplicate_policy':'Reject exact file/pixel duplicates or dhash distance<=4 before any inference'}


def choose(registry,rules=RULES):
    selected=[]
    for split,stores in (('calibration',rules['calibration_stores']),('evaluation',rules['evaluation_stores'])):
        for store in stores:
            candidates=[r for r in registry if r['status']=='eligible' and r['store']==store
                        and r['case'] not in rules['excluded_cases'] and r['annotations']>=rules['minimum_annotations']]
            candidates.sort(key=lambda r:hashlib.sha256((rules['seed']+':'+r['case']).encode()).hexdigest())
            if len(candidates)<rules['per_store']:raise ValueError('Insufficient eligible scenes for the predeclared split')
            selected.extend(dict(r,split=split) for r in candidates[:rules['per_store']])
    return selected


def dhash(image):
    small=image.convert('L').resize((9,8),Image.Resampling.BILINEAR)
    values=list(small.getdata());return sum((values[y*9+x]>values[y*9+x+1])<<(y*8+x) for y in range(8) for x in range(8))


def prepare(output):
    output=Path(output)
    if output.exists():raise ValueError('Preserve previous cohort')
    archive=Path('runs/gp180-images-v1/Grocery_products.7z')
    acquired=json.loads(Path('runs/gp180-images-v1/manifest.json').read_text(encoding='utf-8'))
    if file_sha(archive)!=acquired['archive_sha256']:raise ValueError('Archive fingerprint differs')
    index_path=Path('runs/gp180-source-v1/reference-archive-index.json')
    index=json.loads(index_path.read_text(encoding='utf-8'));all_members={m['name']:m for m in index['members']}
    targets={m['name']:m for m in index['members'] if re.fullmatch(r'bb/s\d+_\d+\.csv',m['name'])}
    output.mkdir(parents=True);save(output/'split-rules.json',RULES)
    payloads=extract_images(archive,targets,sum(m['uncompressed'] for m in index['members'])+1024)
    registry=[]
    for name,payload in payloads.items():
        path=output/'metadata'/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(payload)
        store,image=re.fullmatch(r'bb/s(\d+)_(\d+)\.csv',name).groups();case=f's{store}_{image}'
        record={'case':case,'store':store,'annotation_member':name,'annotation_path':path.relative_to(output).as_posix(),
                'annotation_sha256':sha(path),'shelf_member':f'Testing/store{store}/images/{image}.jpg'}
        try:
            rows=parse_annotations(payload.decode('utf-8-sig'));record.update(status='eligible',annotations=len(rows))
            if record['shelf_member'] not in all_members:record.update(status='quarantined',reason='missing_image_member')
        except (ValueError,UnicodeError) as error:record.update(status='quarantined',reason=str(error),annotations=0)
        registry.append(record)
    save(output/'registry.json',registry);selected=choose(registry);save(output/'selected-before-image-decode.json',selected)
    selected_images=extract_images(archive,{r['shelf_member']:all_members[r['shelf_member']] for r in selected},sum(m['uncompressed'] for m in index['members'])+1024)
    records=[]
    for r in selected:
        path=output/'images'/r['shelf_member'];path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(selected_images[r['shelf_member']])
        with Image.open(path) as original:
            image=original.convert('RGB');size=list(image.size);pixel_sha=hashlib.sha256(image.tobytes()).hexdigest();phash=dhash(image)
        annotations=parse_annotations((output/r['annotation_path']).read_text(encoding='utf-8-sig'))
        for a in annotations:
            b=a['pixel_xyxy'];a['outside_image']=not (0<=b[0]<b[2]<=size[0] and 0<=b[1]<b[3]<=size[1])
        records.append({**r,'image_path':path.relative_to(output).as_posix(),'image_sha256':sha(path),
                        'pixel_sha256':pixel_sha,'dhash':phash,'size':size,'truth':annotations,
                        'image_crc32':all_members[r['shelf_member']]['crc32']})
    duplicate_pairs=[]
    for a in records:
        for b in records:
            if a['split']=='calibration' and b['split']=='evaluation':
                distance=(a['dhash']^b['dhash']).bit_count()
                if a['image_sha256']==b['image_sha256'] or a['pixel_sha256']==b['pixel_sha256'] or distance<=4:
                    duplicate_pairs.append({'calibration':a['case'],'evaluation':b['case'],'dhash_distance':distance})
    save(output/'duplicate-check.json',{'cross_split_pairs':duplicate_pairs,'threshold':4})
    if duplicate_pairs:raise ValueError('Cross-split image duplication; no valid holdout inference')
    manifest={'rules':RULES,'archive_sha256':acquired['archive_sha256'],'source_index_sha256':sha(index_path),
              'registry_sha256':sha(output/'registry.json'),'selected_sha256':sha(output/'selected-before-image-decode.json'),
              'records':records,'quarantined_metadata':[r for r in registry if r['status']!='eligible'],
              'cross_split_duplicate_pairs':[],'terms':'Academic research only; no commercial use',
              'scope':RULES['scope']}
    save(output/'manifest.json',manifest)
    print(json.dumps({'scenes':len(records),'splits':dict(Counter(r['split'] for r in records)),
                      'truth':dict(Counter({s:sum(len(r['truth']) for r in records if r['split']==s) for s in ('calibration','evaluation')})),
                      'quarantined_metadata':len(manifest['quarantined_metadata']),'cases':[(r['case'],r['split']) for r in records]},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='runs/gp180-cohort-v1');a=p.parse_args();prepare(a.output)
