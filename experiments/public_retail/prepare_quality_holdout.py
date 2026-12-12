"""Predeclared smaller fresh public test; no recycling acquired reserves."""
import argparse
from collections import defaultdict,Counter
import csv
import hashlib
import math
from pathlib import Path
import zlib
from shelf_audit.sku_retrieval import file_sha
from .fetch_gp180 import save
from .run_tile_trial import read
from . import prepare_tile_holdout as acquisition
from .prepare_conditional_holdout import fingerprint

OUT=Path('runs/crop-quality-holdout-v1');OLD=Path('runs/conditional-holdout-v1')
CSV=acquisition.CSV;AUDIT=acquisition.AUDIT;TARGETS={'sparse':8,'dense':4};SEED='PS1-crop-quality-holdout-v1'

def plan():
    if OUT.exists():raise ValueError('Preserve selection')
    old=read(OLD/'predeclared-selection.json');excluded=set(old['excluded_names'])|{r['name'] for rows in old['candidates'].values() for r in rows}
    if file_sha(CSV)!=old['csv_sha256'] or file_sha(AUDIT)!=old['author_audit_sha256']:raise ValueError('Author source changed')
    paths=sorted({r['path'] for r in old['prior_paths']}|{p.as_posix() for p in (OLD/'downloads').glob('*.jpg')})
    known=set(old['known_prior_image_sha256'])|{file_sha(path) for path in paths}
    scenes=defaultdict(list);sizes={}
    with CSV.open(encoding='utf-8-sig',newline='') as f:
        for i,row in enumerate(csv.reader(f),1):
            if len(row)!=8 or row[5]!='object':raise ValueError('CSV schema changed')
            name=row[0];size=list(map(int,row[6:]))
            if name in sizes and sizes[name]!=size:raise ValueError('Dimensions conflict')
            sizes[name]=size;scenes[name].append(dict(annotation_id=i,pixel_xyxy=list(map(float,row[1:5]))))
    pools={};pool_sizes={}
    for part in TARGETS:
        available=[]
        for name,truth in scenes.items():
            w,h=sizes[name];correct=50<=len(truth)<=150 if part=='sparse' else 301<=len(truth)<=1000
            if name in excluded or not correct or min(w,h)<32 or w*h>40_000_000:continue
            if any(not all(math.isfinite(v) for v in t['pixel_xyxy']) or t['pixel_xyxy'][0]>=t['pixel_xyxy'][2] or t['pixel_xyxy'][1]>=t['pixel_xyxy'][3] for t in truth):continue
            available.append(dict(name=name,stratum=part,size=[w,h],truth=truth))
        available.sort(key=lambda r:hashlib.sha256((SEED+':'+r['name']).encode()).hexdigest());pool_sizes[part]=len(available)
        limit=12 if part=='sparse' else 6
        if len(available)<limit:raise ValueError('Insufficient untouched candidates')
        pools[part]=available[:limit]
    OUT.mkdir()
    save(OUT/'predeclared-selection.json',dict(seed=SEED,csv_path=CSV.as_posix(),csv_sha256=file_sha(CSV),author_audit_sha256=file_sha(AUDIT),
        excluded_names=sorted(excluded),prior_bindings=[dict(path=(OLD/name).as_posix(),sha256=file_sha(OLD/name)) for name in ('manifest.json','predeclared-selection.json','download-manifest.json')],
        prior_paths=[dict(path=path,sha256=file_sha(path)) for path in paths],known_prior_image_sha256=sorted(known),
        candidates=pools,pool_sizes=pool_sizes,target_counts=TARGETS,mirror=old['mirror'],remote_prefix=old['remote_prefix'],limits=old['limits'],
        selection='First eight sparse and four dense valid sources in hash order, maximum twelve/six attempts. All previous acquisitions excluded, even unscored reserves; no score-driven replacement.',
        coordinates=old['coordinates'],image_lineage=old['image_lineage'],terms=old['terms'],duplicate_rule=old['duplicate_rule'],
        scope='Smaller imbalanced fresh challenge sample due remaining untouched dense pool; not full benchmark/store-disjoint/production validation'))
    print(dict(stage='plan',pool_sizes=pool_sizes,excluded=len(excluded),prior_photos=len(paths)))

def fetch():acquisition.OUT=OUT;acquisition.fetch()

def prepare():
    from PIL import Image
    from .prepare_gp180_cohort import dhash
    if (OUT/'manifest.json').exists():raise ValueError('Preserve prepared sources')
    p=read(OUT/'predeclared-selection.json');d=read(OUT/'download-manifest.json')
    assert d['selection_sha256']==file_sha(OUT/'predeclared-selection.json') and file_sha(CSV)==p['csv_sha256'] and file_sha(AUDIT)==p['author_audit_sha256']
    for entry in p['prior_bindings']+p['prior_paths']:assert file_sha(entry['path'])==entry['sha256']
    prior=[]
    for entry in p['prior_paths']:
        with Image.open(entry['path']) as im:
            im.load();rgb=im.convert('RGB');prior.append(dict(path=entry['path'],sha256=entry['sha256'],pixel_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),dhash=dhash(rgb)))
    selected=[];rejected=[];downloads={r['name']:r for r in d['records']}
    def near(a,b):return a['sha256']==b['sha256'] or a['pixel_sha256']==b['pixel_sha256'] or (a['dhash']^b['dhash']).bit_count()<=4
    for part,rows in p['candidates'].items():
        count=0
        for r in rows:
            if count==p['target_counts'][part]:break
            path=OUT/'downloads'/r['name'];entry=downloads[r['name']]
            assert file_sha(path)==entry['sha256'] and zlib.crc32(path.read_bytes())==entry['crc32']
            try:
                f,size=fingerprint(path,r['size'])
                if f['sha256'] in p['known_prior_image_sha256']:raise ValueError('Known prior image byte match')
                close=next((a for a in prior+selected if near(f,a)),None)
                if close:raise ValueError('Prior/selected visual match: '+close.get('name',close.get('path','')))
            except (OSError,ValueError) as error:rejected.append(dict(name=r['name'],reason=str(error)));continue
            w,h=size;outside=sum(not(0<=t['pixel_xyxy'][0]<t['pixel_xyxy'][2]<=w and 0<=t['pixel_xyxy'][1]<t['pixel_xyxy'][3]<=h) for t in r['truth'])
            selected.append(dict(r,**f,image_path=path.relative_to(OUT).as_posix(),crc32=entry['crc32'],outside_rows=outside));count+=1
        if count!=p['target_counts'][part]:raise ValueError('Insufficient valid sources; preserve failed cohort')
    result=dict(selection_sha256=file_sha(OUT/'predeclared-selection.json'),download_manifest_sha256=file_sha(OUT/'download-manifest.json'),records=selected,rejected=rejected,
        locally_screened_prior=prior,stratum_counts=dict(Counter(r['stratum'] for r in selected)),total_original_rows=sum(len(r['truth']) for r in selected),out_of_image_rows=sum(r['outside_rows'] for r in selected),scope=p['scope'])
    save(OUT/'manifest.json',result);print({k:v for k,v in result.items() if k not in ('records','locally_screened_prior')})

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['plan','fetch','prepare']);{'plan':plan,'fetch':fetch,'prepare':prepare}[parser.parse_args().stage]()
