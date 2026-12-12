"""Offline source-byte, original-coordinate and group-isolation audit."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import zipfile
import zlib
from PIL import Image
from shelf_audit.sku_retrieval import file_sha
from shelf_audit.public_shelf_data import import_hitl
from .fetch_gp180 import save


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def verify(output):
    data=Path('runs/hitl-shelves-prepared-v2');output=Path(output)
    if output.exists():raise ValueError('Preserve verification')
    manifest=read(data/'manifest.json');plan=read(data/'intake-plan.json');split=read(data/'split.json')
    archive=Path('runs/hitl-shelves-source-v1/supermarket-shelves-dataset.zip')
    assert file_sha(data/'intake-plan.json')==manifest['plan_sha256']
    assert file_sha(data/'split.json')==manifest['split_sha256']
    assert file_sha(archive)==manifest['archive_sha256']==plan['archive_sha256']
    assert file_sha('runs/detector-data-research-v1/dataset-metadata.json')==plan['author_metadata_sha256']
    all_records=manifest['records']+manifest['quarantined']
    assert len(all_records)==len({r['name'] for r in all_records})==45
    counts=Counter();raw_counts=Counter();rows_by_split=Counter()
    with zipfile.ZipFile(archive) as z:
        for record in all_records:
            annotation=data/record['annotation_path'];payload=z.read(record['annotation_member'])
            assert payload==annotation.read_bytes() and file_sha(annotation)==record['annotation_sha256']
            assert zlib.crc32(payload)==z.getinfo(record['annotation_member']).CRC
            raw=json.loads(payload);raw_counts.update(o['classTitle'] for o in raw['objects'])
            if record in manifest['quarantined']:
                try:import_hitl(raw)
                except ValueError as error:assert str(error)==record['reason']
                else:raise AssertionError('Unexpected quarantined valid annotation')
                continue
            image=data/record['image_path'];payload=z.read(record['image_member'])
            assert payload==image.read_bytes() and file_sha(image)==record['sha256']
            assert zlib.crc32(payload)==record['image_crc32']==z.getinfo(record['image_member']).CRC
            assert zlib.crc32(annotation.read_bytes())==record['annotation_crc32']
            # Build targets directly from untouched original objects, without importer.
            truth=[{'row':i,'annotation_id':o['id'],'class':o['classTitle'],
                    'pixel_xyxy':o['points']['exterior'][0]+o['points']['exterior'][1]}
                   for i,o in enumerate(raw['objects'],1)]
            assert truth==record['truth']
            assert record['size']==[raw['size']['width'],raw['size']['height']]
            counts.update(o['classTitle'] for o in raw['objects'])
            rows_by_split[record['split']]+=sum(t['class']=='Product' for t in truth)
            with Image.open(image) as im:
                im.load();assert im.format=='JPEG' and im.getexif().get(274,1)==1 and list(im.size)==record['size']
                assert hashlib.sha256(im.convert('RGB').tobytes()).hexdigest()==record['pixel_sha256']
                small=im.convert('L').resize((9,8),Image.Resampling.BILINEAR);values=list(small.getdata());fingerprint=0
                for y in range(8):
                    for x in range(8):
                        if values[y*9+x]>values[y*9+x+1]:fingerprint|=1<<(y*8+x)
                assert fingerprint==record['dhash']
    assert dict(counts)==manifest['class_counts'] and dict(rows_by_split)==manifest['product_rows_by_split']
    assert raw_counts=={'Product':9967,'Price':1776}
    records=sorted(manifest['records'],key=lambda r:r['name']);adj={r['name']:set() for r in records};links=[]
    for i,a in enumerate(records):
        assert a['split']==split['membership'][a['name']]
        for b in records[i+1:]:
            distance=(a['dhash']^b['dhash']).bit_count()
            if a['sha256']==b['sha256'] or a['pixel_sha256']==b['pixel_sha256'] or distance<=4:
                adj[a['name']].add(b['name']);adj[b['name']].add(a['name'])
                links.append({'a':a['name'],'b':b['name'],'dhash_distance':distance})
                assert a['split']==b['split']
    unseen=set(adj);groups=[]
    while unseen:
        todo=[min(unseen)];component=set()
        while todo:
            name=todo.pop()
            if name in component:continue
            component.add(name);todo.extend(adj[name]-component)
        unseen-=component;groups.append(sorted(component))
    groups.sort(key=lambda names:hashlib.sha256(('PS1-HITL-groups-v1:'+','.join(names)).encode()).hexdigest())
    assert [g['members'] for g in split['groups']]==groups and links==split['linked_pairs']
    for i,names in enumerate(groups):
        expected='train' if i<15 else 'calibration' if i<20 else 'evaluation'
        assert all(split['membership'][name]==expected for name in names)
    for part,folder in [('train','train'),('calibration','valid')]:
        coco=read(data/'training-dataset'/folder/'_annotations.coco.json');images=[];annotations=[]
        for r in [r for r in manifest['records'] if r['split']==part]:
            image_id=len(images)+1;w,h=r['size']
            assert file_sha(data/'training-dataset'/folder/r['name'])==r['sha256']
            images.append(dict(id=image_id,file_name=r['name'],width=w,height=h,license=1))
            for t in r['truth']:
                if t['class']!='Product':continue
                x1,y1,x2,y2=t['pixel_xyxy']
                annotations.append(dict(id=len(annotations)+1,image_id=image_id,category_id=1,
                                        bbox=[x1,y1,x2-x1,y2-y1],area=(x2-x1)*(y2-y1),iscrowd=0))
        assert coco['images']==images and coco['annotations']==annotations
        assert coco['categories']==[{'id':1,'name':'product','supercategory':'product'}]
    assert not (data/'training-dataset'/'test').exists()
    previous=Path('runs/resolution-comparison/artifacts/data_manifest.json')
    assert file_sha(previous)==manifest['previous_manifest_sha256']
    known={r['sha256'] for s in read(previous)['splits'].values() for r in s['records']}
    assert not known&{r['sha256'] for r in records} and not manifest['known_prior_file_overlap']
    result=dict(status='PASS',raw_images=45,eligible_images=len(records),quarantined=len(manifest['quarantined']),
                raw_class_counts=dict(raw_counts),eligible_class_counts=dict(counts),product_rows_by_split=dict(rows_by_split),
                visual_groups=len(groups),manifest_sha256=file_sha(data/'manifest.json'),
                heldout_absent_from_training_export=True,known_prior_byte_overlap=0,
                scope='Original source bytes/CRC, coordinates, decoded pixels, visual split and COCO export audit; no store independence or annotation semantic correctness proof')
    save(output,result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='runs/hitl-intake-verification-v1.json');verify(p.parse_args().output)
