"""Safe CC0 source intake and visual-group split; never train on sparse GP labels."""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path,PurePosixPath
import re
import zipfile
from PIL import Image
from shelf_audit.public_shelf_data import import_hitl,grouped_split
from shelf_audit.sku_retrieval import file_sha
from .prepare_gp180_cohort import dhash
from .fetch_gp180 import save


def prepare(output):
    output=Path(output)
    if output.exists():raise ValueError('Preserve prior dataset preparation')
    archive=Path('runs/hitl-shelves-source-v1/supermarket-shelves-dataset.zip')
    metadata=Path('runs/detector-data-research-v1/dataset-metadata.json')
    info=json.loads(metadata.read_text(encoding='utf-8-sig'))['info']
    if info['ownerUser']!='humansintheloop' or info['licenses']!=[{'name':'CC0-1.0'}]:raise ValueError('Author/terms changed')
    if not 1<=archive.stat().st_size<=256*1024*1024:raise ValueError('Archive byte budget exceeded')
    output.mkdir(parents=True)
    plan={'source':'humansintheloop/supermarket-shelves-dataset','terms':'CC0-1.0','archive_sha256':file_sha(archive),
          'archive_bytes':archive.stat().st_size,'author_metadata_sha256':file_sha(metadata),'expected_images':45,
          'selection':'Audit all 45 images; quarantine whole scenes failing strict schema/resource/decode checks; group eligible exact file/pixel or dHash<=4 via connected components, seed PS1-HITL-groups-v1; 60/20/remaining percent of groups',
          'training_targets':'Product only; preserve original coordinates; reject malformed/out-of-bounds sources; exclude Price explicitly',
          'evaluation_targets':'All original Product rows untouched; tall-box height/width>=1.5 is geometric subgroup, not a carton class',
          'capture_independence':'Store/capture labels absent; visual-group split is not store-disjoint proof',
          'limits':{'archive_unpacked_bytes':256*1024*1024,'member_bytes':16*1024*1024,'pixels':40_000_000},
          'model_inference':False}
    save(output/'intake-plan.json',plan)
    records=[];classes=Counter();seen_images=set();quarantined=[]
    with zipfile.ZipFile(archive) as z:
        infos=z.infolist()
        if len(infos)>150 or sum(i.file_size for i in infos)>plan['limits']['archive_unpacked_bytes']:raise ValueError('Archive resource limits')
        names=[i.filename for i in infos]
        if len(set(names))!=len(names):raise ValueError('Duplicate archive names')
        for i in infos:
            name=i.filename
            if (':' in name or '\\' in name or PurePosixPath(name).is_absolute() or
                    any(p in ('','.', '..') for p in name.rstrip('/').split('/')) or i.file_size>plan['limits']['member_bytes']):
                raise ValueError('Unsafe archive member')
        image_members={PurePosixPath(n).name:n for n in names if '/images/' in n and n.lower().endswith('.jpg')}
        if not image_members:
            image_members={PurePosixPath(n).name:n for n in names if '/img/' in n and n.lower().endswith('.jpg')}
        annotations=sorted(n for n in names if '/annotations/' in n and n.endswith('.jpg.json'))
        if len(image_members)!=45 or len(annotations)!=45:raise ValueError('Expected all 45 author image/annotation pairs')
        for name in annotations:
            image_name=PurePosixPath(name).name.removesuffix('.json')
            if not re.fullmatch(r'\d{3}\.jpg',image_name) or image_name not in image_members:raise ValueError('Unbound scene')
            seen_images.add(image_name);raw_annotation=z.read(name)
            a=output/'source'/'annotations'/(image_name+'.json');a.parent.mkdir(parents=True,exist_ok=True);a.write_bytes(raw_annotation)
            try:
                value=import_hitl(json.loads(raw_annotation))
                raw_image=z.read(image_members[image_name])
                with Image.open(io.BytesIO(raw_image)) as im:
                    if im.format!='JPEG' or list(im.size)!=value['size'] or im.getexif().get(274,1)!=1:raise ValueError('Image contract differs')
                    im.load();rgb=im.convert('RGB');pixel_sha=hashlib.sha256(rgb.tobytes()).hexdigest();fingerprint=dhash(rgb)
            except (ValueError,OSError) as error:
                quarantined.append({'name':image_name,'image_member':image_members[image_name],
                                    'annotation_member':name,'annotation_path':a.relative_to(output).as_posix(),
                                    'annotation_sha256':file_sha(a),'reason':str(error)})
                continue
            p=output/'source'/'images'/image_name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw_image)
            classes.update(value['class_counts'])
            records.append({'name':image_name,'image_member':image_members[image_name],'annotation_member':name,
                            'image_path':p.relative_to(output).as_posix(),'annotation_path':a.relative_to(output).as_posix(),
                            'sha256':file_sha(p),'annotation_sha256':file_sha(a),'pixel_sha256':pixel_sha,'dhash':fingerprint,
                            'image_crc32':z.getinfo(image_members[image_name]).CRC,'annotation_crc32':z.getinfo(name).CRC,
                            'size':value['size'],'truth':value['rows'],'class_counts':value['class_counts']})
    assert seen_images==set(image_members)
    # Reject exact byte overlap with known baseline training/validation images.
    previous=Path('runs/resolution-comparison/artifacts/data_manifest.json')
    existing=json.loads(previous.read_text(encoding='utf-8'))
    known={r['sha256']:r['file'] for s in existing['splits'].values() for r in s['records']}
    overlap=[{'image':r['name'],'previous':known[r['sha256']]} for r in records if r['sha256'] in known]
    if overlap:raise ValueError('Known earlier detector data overlap')
    split=grouped_split(records);save(output/'split.json',split)
    for r in records:r['split']=split['membership'][r['name']]
    # Build train/calibration exports; final-test targets stay outside the training dataset.
    for split_name,destination in [('train','train'),('calibration','valid')]:
        folder=output/'training-dataset'/destination;folder.mkdir(parents=True)
        coco={'info':{'description':'Bounded HITL CC0 shelf adaptation'},'licenses':[{'id':1,'name':'CC0-1.0'}],
              'images':[],'annotations':[],'categories':[{'id':1,'name':'product','supercategory':'product'}]}
        for r in [r for r in records if r['split']==split_name]:
            image_id=len(coco['images'])+1;w,h=r['size']
            coco['images'].append({'id':image_id,'file_name':r['name'],'width':w,'height':h,'license':1})
            (folder/r['name']).write_bytes((output/r['image_path']).read_bytes())
            for row in r['truth']:
                if row['class']!='Product':continue
                x1,y1,x2,y2=row['pixel_xyxy']
                coco['annotations'].append({'id':len(coco['annotations'])+1,'image_id':image_id,'category_id':1,
                                            'bbox':[x1,y1,x2-x1,y2-y1],'area':(x2-x1)*(y2-y1),'iscrowd':0})
        save(folder/'_annotations.coco.json',coco)
    manifest={'plan_sha256':file_sha(output/'intake-plan.json'),'archive_sha256':plan['archive_sha256'],
              'split_sha256':file_sha(output/'split.json'),'previous_manifest_sha256':file_sha(previous),
              'known_prior_file_overlap':overlap,'records':records,'class_counts':dict(classes),'quarantined':quarantined,
              'split_counts':dict(Counter(r['split'] for r in records)),
              'product_rows_by_split':dict(Counter({s:sum(a['class']=='Product' for r in records if r['split']==s for a in r['truth']) for s in ('train','calibration','evaluation')})),
              'scope':'Author-labelled product/price subset; visual grouping only; no model outcomes or carton category labels'}
    save(output/'manifest.json',manifest)
    print(json.dumps({k:v for k,v in manifest.items() if k not in ('records','quarantined')},indent=2));print('quarantined',len(quarantined))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='runs/hitl-shelves-prepared-v2');prepare(p.parse_args().output)
