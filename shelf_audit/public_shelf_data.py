"""Strict research import and deterministic visual-group split for HITL shelves."""
from collections import Counter
import hashlib
import math


def import_hitl(value):
    if not isinstance(value,dict) or not isinstance(value.get('size'),dict):raise ValueError('Image size required')
    w,h=value['size'].get('width'),value['size'].get('height')
    if any(isinstance(n,bool) or not isinstance(n,int) or n<=0 for n in (w,h)) or w*h>40_000_000:
        raise ValueError('Bounded positive image size required')
    objects=value.get('objects')
    if not isinstance(objects,list) or not 1<=len(objects)<=4096:raise ValueError('Bounded rectangle list required')
    rows=[];seen=set()
    for index,o in enumerate(objects,1):
        if not isinstance(o,dict) or o.get('classTitle') not in ('Product','Price') or o.get('geometryType')!='rectangle':
            raise ValueError('Unexpected class or geometry')
        identity=o.get('id');points=o.get('points')
        if isinstance(identity,bool) or not isinstance(identity,int) or identity in seen:raise ValueError('Unique integer annotation ID required')
        seen.add(identity)
        if not isinstance(points,dict) or points.get('interior')!=[]:raise ValueError('Plain rectangles required')
        exterior=points.get('exterior')
        if not isinstance(exterior,list) or len(exterior)!=2 or any(not isinstance(p,list) or len(p)!=2 for p in exterior):
            raise ValueError('Two rectangle corners required')
        coords=[n for p in exterior for n in p]
        if any(isinstance(n,bool) or not isinstance(n,(int,float)) or not math.isfinite(n) for n in coords):
            raise ValueError('Finite numeric corners required')
        x1,y1,x2,y2=coords
        if not 0<=x1<x2<=w or not 0<=y1<y2<=h:raise ValueError('Out-of-bounds/nonpositive rectangle; review required')
        rows.append({'row':index,'annotation_id':identity,'class':o['classTitle'],'pixel_xyxy':coords})
    return {'size':[w,h],'rows':rows,'class_counts':dict(Counter(r['class'] for r in rows))}


def grouped_split(records,seed='PS1-HITL-groups-v1',distance=4):
    """Connected near-duplicate groups remain together, independent of model scores."""
    if len(records)<5 or len({r['name'] for r in records})!=len(records):raise ValueError('Unique scene records required')
    if isinstance(distance,bool) or not isinstance(distance,int) or not 0<=distance<=64:raise ValueError('dHash distance required')
    records=sorted(records,key=lambda r:r['name']);parents=list(range(len(records)));links=[]
    def root(i):
        while parents[i]!=i:i=parents[i]
        return i
    for i,a in enumerate(records):
        for j in range(i+1,len(records)):
            b=records[j];d=(a['dhash']^b['dhash']).bit_count()
            if a['sha256']==b['sha256'] or a['pixel_sha256']==b['pixel_sha256'] or d<=distance:
                parents[root(j)]=root(i);links.append({'a':a['name'],'b':b['name'],'dhash_distance':d})
    groups={}
    for i,r in enumerate(records):groups.setdefault(root(i),[]).append(r['name'])
    ordered=sorted(groups.values(),key=lambda names:hashlib.sha256((seed+':'+','.join(names)).encode()).hexdigest())
    if len(ordered)<5:raise ValueError('Insufficient visually distinct groups')
    train=max(1,int(len(ordered)*.6));valid=max(1,int(len(ordered)*.2))
    membership={name:('train' if i<train else 'calibration' if i<train+valid else 'evaluation')
                for i,names in enumerate(ordered) for name in names}
    return {'seed':seed,'dhash_threshold':distance,'group_counts':{'train':train,'calibration':valid,'evaluation':len(ordered)-train-valid},
            'groups':[{'members':names,'split':membership[names[0]]} for names in ordered],'membership':membership,'linked_pairs':links,
            'scope':'Visual-group-disjoint image split; unknown source/store/capture identities and pretraining overlap'}
