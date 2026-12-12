"""Pre-inference deterministic untouched SKU110K challenge cohort; public mirror photos."""
import argparse
from collections import defaultdict,Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import zipfile
import zlib
from shelf_audit.sku_retrieval import file_sha
from .fetch_gp180 import save

OUT=Path('runs/tile-holdout-v1')
CSV=Path('runs/label-audit/original-format/annotations_test.csv')
AUDIT=Path('runs/label-audit/first-party-v2/artifacts/audit.json')


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def plan():
    if OUT.exists():raise ValueError('Preserve holdout plan')
    expected=read(AUDIT)['original_csv']['annotations_test.csv']['sha256']
    if file_sha(CSV)!=expected:raise ValueError('First-party CSV binding differs')
    prior=[];used=set();known=set()
    for p in sorted(Path('runs').rglob('data_manifest.json')):
        d=read(p)
        for s in d.get('splits',{}).values():
            for r in s.get('records',[]):
                used.add(r.get('file',''));known.add(r.get('sha256',''))
        prior.append(dict(path=p.as_posix(),sha256=file_sha(p)))
    scenes=defaultdict(list);sizes={}
    with CSV.open(encoding='utf-8-sig',newline='') as f:
        for number,row in enumerate(csv.reader(f),1):
            name=row[0]
            if len(row)!=8 or not re.fullmatch(r'test_\d+\.jpg',name) or row[5]!='object':raise ValueError('Unexpected CSV schema')
            coords=list(map(float,row[1:5]));size=list(map(int,row[6:]))
            if name in sizes and sizes[name]!=size:raise ValueError('Conflicting source dimensions')
            sizes[name]=size;scenes[name].append(dict(annotation_id=number,pixel_xyxy=coords))
    eligible=[]
    for name,truth in scenes.items():
        w,h=sizes[name]
        if name in used or min(w,h)<32 or w*h>40_000_000 or any(not all(math.isfinite(v) for v in t['pixel_xyxy']) or t['pixel_xyxy'][0]>=t['pixel_xyxy'][2] or t['pixel_xyxy'][1]>=t['pixel_xyxy'][3] for t in truth):continue
        count=len(truth);stratum='sparse' if 50<=count<=150 else 'dense' if 301<=count<=1000 else None
        if stratum:eligible.append(dict(name=name,stratum=stratum,size=[w,h],truth=truth))
    pools={}
    for part in ('sparse','dense'):
        rows=sorted((r for r in eligible if r['stratum']==part),key=lambda r:hashlib.sha256(('PS1-tile-holdout-v1:'+r['name']).encode()).hexdigest())
        if len(rows)<12:raise ValueError('Insufficient untouched candidates')
        pools[part]=rows[:12]
    OUT.mkdir()
    value=dict(seed='PS1-tile-holdout-v1',csv_path=str(CSV),csv_sha256=file_sha(CSV),author_audit_sha256=file_sha(AUDIT),
        prior_manifests=prior,known_prior_image_sha256=sorted(known-{''}),previous_test_names=sorted(n for n in used if n.startswith('test_')),
        candidates=pools,selection='First eight per stratum passing source-image and prior/exact/visual duplicate checks in frozen hash order; at most twelve candidates per stratum; no inference outcomes',
        mirror='thedatasith/sku110k-annotations',remote_prefix='SKU110K_fixed/images/test/',
        image_lineage='Public original-format mirror, not independently byte-verified against author image archive; dimensions/decoded pixels and hashes recorded',
        terms='Academic/non-commercial research; author SKU110K terms retained',
        coordinates='Original positive finite boxes retained, including out-of-image rows; no clipping or class changes',
        limits={'max_candidates':24,'max_download_member_bytes':8*1024*1024,'max_archive_bytes':16*1024*1024,'max_pixels':40_000_000},
        duplicate_rule='Reject file/pixel duplicates or bilinear dHash distance <=4 against selected photos and locally available prior shelf photos; unknown store/pretraining/other training pixels remain unverified')
    save(OUT/'predeclared-selection.json',value)
    print(json.dumps({'stage':'plan','sparse_pool':len(pools['sparse']),'dense_pool':len(pools['dense']),'prior_test_excluded':len(value['previous_test_names'])}),flush=True)


def fetch():
    from concurrent.futures import ThreadPoolExecutor
    from kaggle.api.kaggle_api_extended import KaggleApi
    p=read(OUT/'predeclared-selection.json');dest=OUT/'downloads';dest.mkdir(exist_ok=True)
    api=KaggleApi();api.authenticate()
    def get(record):
        name=record['name'];target=dest/name;archive=dest/(name+'.zip')
        if target.exists() or archive.exists():raise ValueError('Preserve previous download')
        api.dataset_download_file(p['mirror'],p['remote_prefix']+name,path=str(dest),quiet=True)
        if archive.exists():
            if archive.stat().st_size>p['limits']['max_archive_bytes']:raise ValueError('Archive too large')
            with zipfile.ZipFile(archive) as z:
                members=z.infolist()
                if len(members)!=1:raise ValueError('Expected one JPEG member')
                info=members[0];parts=info.filename.replace('\\','/').split('/')
                if Path(info.filename).name!=name or ':' in info.filename or any(x in ('','.', '..') for x in parts) or info.file_size>p['limits']['max_download_member_bytes']:raise ValueError('Unsafe JPEG member')
                payload=z.read(info);target.write_bytes(payload);crc=zlib.crc32(payload)
        elif target.exists():crc=zlib.crc32(target.read_bytes())
        else:raise ValueError('Download missing')
        if target.stat().st_size>p['limits']['max_download_member_bytes']:raise ValueError('JPEG too large')
        result=dict(name=name,bytes=target.stat().st_size,sha256=file_sha(target),crc32=crc)
        print(json.dumps({'stage':'download',**result}),flush=True);return result
    candidates=[r for rows in p['candidates'].values() for r in rows]
    with ThreadPoolExecutor(max_workers=3) as pool:records=list(pool.map(get,candidates))
    save(OUT/'download-manifest.json',dict(selection_sha256=file_sha(OUT/'predeclared-selection.json'),records=records))


def prepare():
    from PIL import Image
    from .prepare_gp180_cohort import dhash
    if (OUT/'manifest.json').exists():raise ValueError('Preserve prepared holdout')
    p=read(OUT/'predeclared-selection.json');download=read(OUT/'download-manifest.json')
    assert download['selection_sha256']==file_sha(OUT/'predeclared-selection.json')
    assert file_sha(CSV)==p['csv_sha256'] and file_sha(AUDIT)==p['author_audit_sha256']
    for prior in p['prior_manifests']:assert file_sha(prior['path'])==prior['sha256']
    # Explicit available prior shelf photos; do not pretend missing training images were screened visually.
    paths=set(Path('runs/label-audit/canonical-test/images').glob('*.jpg'))
    paths.update(Path('runs/hitl-shelves-prepared-v2/source/images').glob('*.jpg'))
    gp=Path('runs/gp180-cohort-v1')
    paths.update(gp/r['image_path'] for r in read(gp/'manifest.json')['records'])
    soft=Path('runs/gp180-softdrinks-diagnostic-v1')
    paths.update(soft/r['path'] for r in read(soft/'images.json')['images'] if r['role']=='shelf')
    prior_pixels=[]
    for path in sorted(paths):
        with Image.open(path) as im:
            rgb=im.convert('RGB');prior_pixels.append(dict(path=path.as_posix(),sha256=file_sha(path),pixel_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),dhash=dhash(rgb)))
    selected=[];rejected=[];downloaded={r['name']:r for r in download['records']}
    def close(a,b):return a['sha256']==b['sha256'] or a['pixel_sha256']==b['pixel_sha256'] or (a['dhash']^b['dhash']).bit_count()<=4
    for part,rows in p['candidates'].items():
        accepted=0
        for r in rows:
            if accepted==8:break
            path=OUT/'downloads'/r['name'];d=downloaded[r['name']]
            assert file_sha(path)==d['sha256'] and zlib.crc32(path.read_bytes())==d['crc32']
            try:
                with Image.open(path) as im:
                    if im.format!='JPEG' or list(im.size)!=r['size'] or im.getexif().get(274,1)!=1:raise ValueError('Source JPEG contract differs')
                    im.load();rgb=im.convert('RGB');fingerprint=dict(sha256=d['sha256'],pixel_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),dhash=dhash(rgb))
                if d['sha256'] in p['known_prior_image_sha256']:raise ValueError('Known prior image byte match')
                match=next((a for a in prior_pixels+selected if close(fingerprint,a)),None)
                if match:raise ValueError('Prior/selected visual match: '+match.get('name',match.get('path','')))
            except (ValueError,OSError) as error:
                rejected.append(dict(name=r['name'],reason=str(error)));continue
            w,h=r['size'];outside=sum(not(0<=t['pixel_xyxy'][0]<t['pixel_xyxy'][2]<=w and 0<=t['pixel_xyxy'][1]<t['pixel_xyxy'][3]<=h) for t in r['truth'])
            selected.append(dict(r,**fingerprint,image_path=path.relative_to(OUT).as_posix(),crc32=d['crc32'],outside_rows=outside));accepted+=1
        if accepted!=8:raise ValueError('Insufficient audited candidates; preserve failed cohort, never choose by scores')
    result=dict(selection_sha256=file_sha(OUT/'predeclared-selection.json'),download_manifest_sha256=file_sha(OUT/'download-manifest.json'),
        records=selected,rejected=rejected,locally_screened_prior=prior_pixels,stratum_counts=dict(Counter(r['stratum'] for r in selected)),
        total_original_rows=sum(len(r['truth']) for r in selected),out_of_image_rows=sum(r['outside_rows'] for r in selected),
        scope='Untouched selected test photos, sparse/dense challenge subset; mirror image lineage, visual distinctness locally only; not store-disjoint/full benchmark/carton labels')
    save(OUT/'manifest.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('records','locally_screened_prior')},indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['plan','fetch','prepare']);args=parser.parse_args()
    {'plan':plan,'fetch':fetch,'prepare':prepare}[args.stage]()
