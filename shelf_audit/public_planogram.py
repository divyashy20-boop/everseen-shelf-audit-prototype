"""Research-only GP graph/annotation intake; no inferred camera calibration."""
from collections import Counter
import math
from pathlib import PurePosixPath
import re

DIRS=('n','ne','e','se','s','sw','w','nw')


def reference_path(value):
    if (not isinstance(value,str) or len(value)>256 or '\\' in value or ':' in value
            or not value.startswith('Food/') or value.startswith('/')
            or any(p in ('','.', '..') for p in value.split('/'))
            or PurePosixPath(value).suffix!='.jpg'):
        raise ValueError('Canonical relative Food/*.jpg reference required')
    return value


def sku_for(path):return 'gp180:'+reference_path(path)


def canonical_graph(value):
    # Original archive uses Italian field names plus an author's absolute path.
    # Normalize this specific published schema; never interpret that path on disk.
    if isinstance(value,dict) and set(value)=={'oggetti','grafo'}:
        if not isinstance(value['oggetti'],list) or not 1<=len(value['oggetti'])<=64:
            raise ValueError('Bounded original product objects required')
        objects=[]
        for obj in value['oggetti']:
            if not isinstance(obj,dict) or set(obj)!={'width','height','name','img_path'} or not isinstance(obj['name'],str):
                raise ValueError('Unexpected original product fields')
            raw=obj['img_path']
            objects.append({k:obj[k] for k in ('height','width')}|{'img_path':author_reference_path(raw,require_prefix=True)})
        return {'objects':objects,'graph':value['grafo']}
    return value


def import_graph(value):
    schema='original_oggetti_grafo' if isinstance(value,dict) and 'oggetti' in value else 'corrected_objects_graph'
    value=canonical_graph(value)
    if not isinstance(value,dict) or set(value)!={'objects','graph'}:
        raise ValueError('Expected objects and graph only')
    objects,nodes=value['objects'],value['graph']
    if not isinstance(objects,list) or not 1<=len(objects)<=64:
        raise ValueError('At most64 product references required')
    if not isinstance(nodes,list) or not 1<=len(nodes)<=512:
        raise ValueError('At most512 facing nodes required')
    paths=[]
    for obj in objects:
        if not isinstance(obj,dict) or set(obj)!={'height','width','img_path'}:
            raise ValueError('Unexpected product fields')
        paths.append(reference_path(obj['img_path']))
        for key in ('height','width'):
            x=obj[key]
            if isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) or x<=0:
                raise ValueError('Positive finite relative dimensions required')
    if len(set(paths))!=len(paths):raise ValueError('Duplicate product reference')
    for i,node in enumerate(nodes):
        if not isinstance(node,dict) or set(node)!={'ogg',*DIRS}:
            raise ValueError('Unexpected graph node fields')
        p=node['ogg']
        if isinstance(p,bool) or not isinstance(p,int) or not 0<=p<len(paths):
            raise ValueError('Invalid product index')
        for key in DIRS:
            j=node[key]
            if isinstance(j,bool) or not isinstance(j,int) or not -1<=j<len(nodes) or j==i:
                raise ValueError('Invalid graph edge')
    for i,node in enumerate(nodes):
        for key,opposite in (('e','w'),('w','e')):
            j=node[key]
            if j!=-1 and nodes[j][opposite]!=i:raise ValueError('Nonreciprocal horizontal edge')
    covered=set();chains=[]
    for root,node in enumerate(nodes):
        if node['w']!=-1:continue
        chain=[];j=root
        while j!=-1:
            if j in covered:raise ValueError('Horizontal cycle or reused facing')
            covered.add(j);chain.append(j);j=nodes[j]['e']
        skus=[sku_for(paths[nodes[i]['ogg']]) for i in chain]
        groups=[s for i,s in enumerate(skus) if i==0 or s!=skus[i-1]]
        if len(groups)>64:raise ValueError('Chain exceeds rule group limit')
        chains.append({'root':root,'nodes':chain,'skus':skus,'sequence':groups,
                       'expected':dict(sorted(Counter(skus).items()))})
    if len(covered)!=len(nodes):raise ValueError('Horizontal cycle without a western root')
    return {'namespace':'gp180','source_schema':schema,'references':paths,'facings':len(nodes),
            'expected':dict(sorted(Counter(sku_for(paths[n['ogg']]) for n in nodes).items())),
            'horizontal_chains':chains,'camera_calibrated':False,
            'geometry_note':'Horizontal adjacency chains are not calibrated physical shelf rows or camera ROIs'}


_POINT=r'\[(-?\d+),\s*(-?\d+)\]'
_ROW=re.compile(r'(.+\.jpg),'+','.join([_POINT]*4)+r',?')
_AUTHOR_PREFIX='X:/Grocery stores/Grocery_products/Training//'
_AUTHOR_PREFIXES=(_AUTHOR_PREFIX,'D:/Dataset/Grocery_products/Training/')


def author_reference_path(value,*,require_prefix=False):
    """Strip only observed author prefixes as text; never open an author path."""
    if isinstance(value,str):
        for prefix in _AUTHOR_PREFIXES:
            if value.startswith(prefix):return reference_path(value[len(prefix):])
    if require_prefix:raise ValueError('Expected published author reference prefix')
    return reference_path(value)


def parse_annotations(text):
    # The distributed bb/*.csv contains unquoted four-corner pairs, not xyxy CSV.
    if not isinstance(text,str) or len(text)>256*1024:raise ValueError('Bounded annotation text required')
    lines=text.splitlines()
    if not 1<=len(lines)<=512:raise ValueError('Bounded nonempty annotation rows required')
    result=[]
    for number,line in enumerate(lines,1):
        match=_ROW.fullmatch(line)
        if match is None:raise ValueError(f'Malformed annotation row {number}')
        raw=match.group(1)
        ref=author_reference_path(raw)
        coords=list(map(int,match.groups()[1:]));points=list(zip(coords[::2],coords[1::2]))
        x1,y1=points[0];x2,y2=points[2]
        if points!=[(x1,y1),(x2,y1),(x2,y2),(x1,y2)] or x1>=x2 or y1>=y2:
            raise ValueError(f'Nonrectangular annotation row {number}')
        if max(map(abs,coords))>100000:raise ValueError('Pixel coordinates exceed resource bound')
        result.append({'row':number,'sku':sku_for(ref),'reference':ref,
                       'pixel_xyxy':[x1,y1,x2,y2],
                       'negative_coordinate':min(coords)<0})
    return result


def compare_counts(graph,annotations):
    """Descriptive author-label accounting only; no absence or order proof."""
    actual=Counter(a['sku'] for a in annotations);expected=graph['expected']
    rows=[{'sku':sku,'expected':expected.get(sku,0),'annotated':actual.get(sku,0),
           'shortfall':max(0,expected.get(sku,0)-actual.get(sku,0)),
           'surplus':max(0,actual.get(sku,0)-expected.get(sku,0))}
          for sku in sorted(set(expected)|set(actual))]
    overlaps=[]
    for i,a in enumerate(annotations):
        x1,y1,x2,y2=a['pixel_xyxy'];area=(x2-x1)*(y2-y1)
        for b in annotations[i+1:]:
            u1,v1,u2,v2=b['pixel_xyxy']
            intersection=max(0,min(x2,u2)-max(x1,u1))*max(0,min(y2,v2)-max(y1,v1))
            iou=intersection/(area+(u2-u1)*(v2-v1)-intersection)
            if iou>=.8:overlaps.append({'rows':[a['row'],b['row']],'iou':iou,'same_sku':a['sku']==b['sku']})
    return {'per_sku':rows,'expected_facings':sum(expected.values()),
            'annotated_facings':len(annotations),'shortfall':sum(r['shortfall'] for r in rows),
            'surplus':sum(r['surplus'] for r in rows),'operational_events':[],
            'order_status':'not_evaluated_without_camera_alignment',
            'evidence_type':'published expected graph versus author-labelled annotation counts; no neural predictions',
            'negative_coordinate_rows':[a['row'] for a in annotations if a['negative_coordinate']],
            'high_overlap_pairs':overlaps,'annotation_policy':'Preserve all original rows; no clipping or deduplication'}
