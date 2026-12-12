"""Frozen catalog/query membership for author-linked RPC, preserving official splits."""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random


def rpc_crop(image,bbox):
    if len(bbox)!=4 or not all(math.isfinite(v) for v in bbox): raise ValueError('Invalid crop coordinates')
    x,y,w,h=bbox
    if w<=0 or h<=0: raise ValueError('Nonpositive crop')
    box=(max(0,math.floor(x)),max(0,math.floor(y)),min(image.width,math.ceil(x+w)),min(image.height,math.ceil(y+h)))
    if box[0]>=box[2] or box[1]>=box[3]: raise ValueError('Invisible crop')
    return image.crop(box),list(box)


def prepare_rpc(root,pins,seed=42,references=5,scenes_per_level=60):
    root=Path(root); rng=random.Random(seed)
    manifest={'dataset':'diyer22/retail-product-checkout-dataset','usage':'CC BY-NC-SA 4.0 research',
              'seed':seed,'references_per_sku':references,'scenes_per_level':scenes_per_level,
              'annotation_sha256':{},'gallery':[],'validation':[],'test':[],
              'crop_geometry':'oracle original boxes, integer outward rounding and image-bound clipping',
              'limitations':'No near-duplicate/perceptual leakage or encoder pretraining-overlap audit'}
    data={}
    for split in ('train','val','test'):
        raw=(root/f'instances_{split}2019.json').read_bytes()
        sha=hashlib.sha256(raw).hexdigest()
        if split in pins and sha!=pins[split]: raise ValueError(f'RPC annotation hash changed: {split}')
        manifest['annotation_sha256'][split]=sha; data[split]=json.loads(raw)
    categories=data['train']['categories']
    ids=sorted(c['id'] for c in categories)
    if len(ids)!=200 or len(set(ids))!=200: raise ValueError('Expected 200 unique RPC SKU classes')
    if any(sorted(c['id'] for c in data[s]['categories'])!=ids for s in ('val','test')):
        raise ValueError('Split category schemas differ')
    shuffled=ids.copy(); rng.shuffle(shuffled)
    sku=lambda cid:f'rpc:{cid}'
    manifest['unknown_validation']=[sku(i) for i in shuffled[:20]]
    manifest['unknown_test']=[sku(i) for i in shuffled[20:40]]
    manifest['known']=[sku(i) for i in sorted(shuffled[40:])]
    manifest['category_names']={sku(c['id']):c['name'] for c in categories}
    images={s:{i['id']:i for i in data[s]['images']} for s in data}
    def record(split,ann):
        info=images[split][ann['image_id']]
        name=info['file_name']
        if Path(name).name!=name: raise ValueError('Unsafe RPC image name')
        if ann['category_id'] not in ids: raise ValueError('Unexpected RPC class')
        return {'split':split,'image':name,'image_id':info['id'],'annotation_id':ann['id'],
                'bbox':ann['bbox'],'width':info['width'],'height':info['height'],
                'sku':sku(ann['category_id']),'level':info.get('level','exemplar')}
    per_sku=defaultdict(list)
    for ann in data['train']['annotations']: per_sku[ann['category_id']].append(ann)
    for cid in ids:
        candidates=sorted(per_sku[cid],key=lambda a:a['id']); random.Random(seed+cid).shuffle(candidates)
        chosen=candidates[:references]
        if len(chosen)!=references or len({a['image_id'] for a in chosen})!=references:
            raise ValueError('Insufficient unique reference images')
        manifest['gallery'].extend(record('train',a) for a in chosen)
    for split,key in [('val','validation'),('test','test')]:
        chosen=set()
        for level in ('easy','medium','hard'):
            pool=sorted((i for i in data[split]['images'] if i.get('level')==level),key=lambda i:i['file_name'])
            random.Random(seed).shuffle(pool)
            if len(pool)<scenes_per_level: raise ValueError('Insufficient clutter-stratified scenes')
            chosen.update(i['id'] for i in pool[:scenes_per_level])
        allowed=set(manifest['known']+manifest['unknown_validation' if split=='val' else 'unknown_test'])
        all_records=[record(split,a) for a in data[split]['annotations'] if a['image_id'] in chosen]
        manifest[key]=[r for r in all_records if r['sku'] in allowed]
        manifest[f'{key}_omitted_other_unknown_queries']=sum(r['sku'] not in allowed for r in all_records)
        manifest[f'{key}_scenes']=[i for i in data[split]['images'] if i['id'] in chosen]
    names={s:{r['image'] for r in manifest[k]} for s,k in [('train','gallery'),('val','validation'),('test','test')]}
    if names['train']&names['val'] or names['train']&names['test'] or names['val']&names['test']:
        raise ValueError('RPC filename overlap across selected splits')
    return manifest
