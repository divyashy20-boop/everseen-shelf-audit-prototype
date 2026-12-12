"""Fresh public cohort excludes every previously acquired tile candidate."""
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

OUT=Path('runs/conditional-holdout-v1')
CSV=acquisition.CSV;AUDIT=acquisition.AUDIT
OLD=Path('runs/tile-holdout-v1')
SEED='PS1-conditional-holdout-v1'

def plan():
    if OUT.exists():raise ValueError('Preserve cohort plan')
    old=read(OLD/'predeclared-selection.json')
    if file_sha(CSV)!=old['csv_sha256'] or file_sha(AUDIT)!=old['author_audit_sha256']:raise ValueError('Original CSV changed')
    excluded=set(old['previous_test_names'])|{r['name'] for rows in old['candidates'].values() for r in rows}
    prior=read(OLD/'manifest.json')['locally_screened_prior']
    paths=sorted({r['path'] for r in prior}|{p.as_posix() for p in (OLD/'downloads').glob('*.jpg')})
    known=set(old['known_prior_image_sha256'])|{file_sha(path) for path in paths}
    scenes=defaultdict(list);sizes={}
    with CSV.open(encoding='utf-8-sig',newline='') as f:
        for i,row in enumerate(csv.reader(f),1):
            if len(row)!=8 or row[5]!='object':raise ValueError('Unexpected CSV schema')
            size=list(map(int,row[6:]));name=row[0]
            if name in sizes and sizes[name]!=size:raise ValueError('Inconsistent dimensions')
            sizes[name]=size;scenes[name].append(dict(annotation_id=i,pixel_xyxy=list(map(float,row[1:5]))))
    pools={};pool_sizes={}
    for part in ('sparse','dense'):
        records=[]
        for name,truth in scenes.items():
            w,h=sizes[name];n=len(truth)
            correct=50<=n<=150 if part=='sparse' else 301<=n<=1000
            if name in excluded or not correct or min(w,h)<32 or w*h>40_000_000:continue
            if any(not all(math.isfinite(x) for x in t['pixel_xyxy']) or t['pixel_xyxy'][0]>=t['pixel_xyxy'][2] or t['pixel_xyxy'][1]>=t['pixel_xyxy'][3] for t in truth):continue
            records.append(dict(name=name,stratum=part,size=[w,h],truth=truth))
        records.sort(key=lambda r:hashlib.sha256((SEED+':'+r['name']).encode()).hexdigest())
        if len(records)<12:raise ValueError('Insufficient candidates')
        pools[part]=records[:12];pool_sizes[part]=len(records)
    OUT.mkdir()
    save(OUT/'predeclared-selection.json',dict(seed=SEED,csv_path=CSV.as_posix(),csv_sha256=file_sha(CSV),author_audit_sha256=file_sha(AUDIT),
        prior_bindings=[dict(path=(OLD/name).as_posix(),sha256=file_sha(OLD/name)) for name in ('manifest.json','predeclared-selection.json','download-manifest.json')],
        excluded_names=sorted(excluded),prior_paths=[dict(path=p,sha256=file_sha(p)) for p in paths],known_prior_image_sha256=sorted(known),
        candidates=pools,pool_sizes=pool_sizes,mirror=old['mirror'],remote_prefix=old['remote_prefix'],limits=old['limits'],
        selection='First eight valid images per stratum in frozen hash order, maximum twelve attempts; no model scores. All 24 prior tile acquisitions excluded, even six unscored reserves.',
        coordinates=old['coordinates'],terms=old['terms'],image_lineage=old['image_lineage'],duplicate_rule=old['duplicate_rule']))
    print(dict(stage='plan',pool_sizes=pool_sizes,excluded=len(excluded),prior_photos=len(paths)))

def fetch():
    # Reuse audited bounded public downloader without editing its original source.
    acquisition.OUT=OUT;acquisition.fetch()

def fingerprint(path,expected_size=None):
    from PIL import Image
    from .prepare_gp180_cohort import dhash
    with Image.open(path) as im:
        if im.format!='JPEG' or im.getexif().get(274,1)!=1 or min(im.size)<32 or im.width*im.height>40_000_000 or (expected_size is not None and list(im.size)!=expected_size):raise ValueError('Source JPEG contract differs')
        im.load();rgb=im.convert('RGB')
        return dict(sha256=file_sha(path),pixel_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),dhash=dhash(rgb)),list(im.size)

def prepare():
    from PIL import Image
    from .prepare_gp180_cohort import dhash
    if (OUT/'manifest.json').exists():raise ValueError('Preserve prepared cohort')
    p=read(OUT/'predeclared-selection.json');d=read(OUT/'download-manifest.json')
    assert d['selection_sha256']==file_sha(OUT/'predeclared-selection.json') and file_sha(CSV)==p['csv_sha256']
    assert file_sha(AUDIT)==p['author_audit_sha256']
    for binding in p['prior_bindings']+p['prior_paths']:assert file_sha(binding['path'])==binding['sha256']
    prior=[]
    # Prior acquisitions with EXIF=0 still participate in duplicate screening.
    for path in p['prior_paths']:
        with Image.open(path['path']) as im:
            im.load();rgb=im.convert('RGB');prior.append(dict(path=path['path'],sha256=path['sha256'],pixel_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),dhash=dhash(rgb)))
    downloaded={r['name']:r for r in d['records']};selected=[];rejected=[]
    def near(a,b):return a['sha256']==b['sha256'] or a['pixel_sha256']==b['pixel_sha256'] or (a['dhash']^b['dhash']).bit_count()<=4
    for part,rows in p['candidates'].items():
        n=0
        for r in rows:
            if n==8:break
            path=OUT/'downloads'/r['name'];entry=downloaded[r['name']]
            assert file_sha(path)==entry['sha256'] and zlib.crc32(path.read_bytes())==entry['crc32']
            try:
                f,size=fingerprint(path,r['size'])
                if size!=r['size']:raise ValueError('Source JPEG contract differs')
                if f['sha256'] in p['known_prior_image_sha256']:raise ValueError('Known prior image byte match')
                close=next((a for a in prior+selected if near(f,a)),None)
                if close:raise ValueError('Prior/selected visual match: '+close.get('name',close.get('path','')))
            except (ValueError,OSError) as error:
                rejected.append(dict(name=r['name'],reason=str(error)));continue
            w,h=size;outside=sum(not(0<=t['pixel_xyxy'][0]<t['pixel_xyxy'][2]<=w and 0<=t['pixel_xyxy'][1]<t['pixel_xyxy'][3]<=h) for t in r['truth'])
            selected.append(dict(r,**f,image_path=path.relative_to(OUT).as_posix(),crc32=entry['crc32'],outside_rows=outside));n+=1
        if n!=8:raise ValueError('Insufficient valid sources; preserve failed cohort')
    m=dict(selection_sha256=file_sha(OUT/'predeclared-selection.json'),download_manifest_sha256=file_sha(OUT/'download-manifest.json'),
        records=selected,rejected=rejected,locally_screened_prior=prior,stratum_counts=dict(Counter(r['stratum'] for r in selected)),
        total_original_rows=sum(len(r['truth']) for r in selected),out_of_image_rows=sum(r['outside_rows'] for r in selected),
        scope='New public challenge subset; excludes all prior acquired candidates; local visual screening only, no store-disjoint or author-image-byte proof')
    save(OUT/'manifest.json',m);print({k:v for k,v in m.items() if k not in ('records','locally_screened_prior')})

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['plan','fetch','prepare']);{'plan':plan,'fetch':fetch,'prepare':prepare}[parser.parse_args().stage]()
