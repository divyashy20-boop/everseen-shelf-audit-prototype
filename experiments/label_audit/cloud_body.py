"""CPU-only first-party archive verification; label_audit.py is embedded before this cell."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
import time
import traceback
import urllib.request
from PIL import Image, ImageChops, ImageStat

ROOT=Path('/kaggle/working')
ARTIFACTS=ROOT/'artifacts'
ARTIFACTS.mkdir(exist_ok=True)
SOURCE='https://trax-geometry.s3.amazonaws.com/cvpr_challenge/SKU110K_fixed.tar.gz'


def save(name,value):
    (ARTIFACTS/name).write_text(json.dumps(value,indent=2),encoding='utf-8')


def run():
    started=time.perf_counter()
    selected={r['file']:r for s in MANIFEST['splits'].values() for r in s['records']}
    exclusions={r['image']:r for r in MANIFEST['exclusions']}
    wanted=set(selected)|set(exclusions)
    roots=[p.parent for p in Path('/kaggle/input').rglob('images') if (p.parent/'labels').is_dir()]
    if len(roots)!=1: raise ValueError('Expected one YOLO mirror dataset')
    mirror=roots[0]
    hashes, annotations, archive_names={}, {}, set()
    pixel_checks={}
    with urllib.request.urlopen(SOURCE,timeout=60) as response:
        metadata={'url':SOURCE,'etag':response.headers.get('ETag'),
                  'version_id':response.headers.get('x-amz-version-id'),
                  'last_modified':response.headers.get('Last-Modified'),
                  'content_length':int(response.headers['Content-Length'])}
        if metadata['content_length']>13_000_000_000:
            raise ValueError('Archive exceeds declared audit budget')
        save('archive_source.json',metadata)
        print('FIRST_PARTY_STREAM_STARTED',metadata,flush=True)
        with tarfile.open(fileobj=response,mode='r|gz',bufsize=1024*1024) as package:
            for index, member in enumerate(package):
                if index%1000==0: print('ARCHIVE_MEMBERS',index,'seconds',time.perf_counter()-started,flush=True)
                if not member.isfile(): continue
                name=Path(member.name).name
                if name in wanted and member.name.startswith('SKU110K_fixed/images/'):
                    if name in hashes: raise ValueError('Duplicate original archive image')
                    if member.size>64*1024*1024: raise ValueError('Unexpected image size')
                    content=package.extractfile(member).read()
                    hashes[name]=hashlib.sha256(content).hexdigest()
                    raw='val' if name.startswith('val_') else name.split('_')[0]
                    mirror_path=mirror/'images'/raw/name
                    mirror_hash=hashlib.sha256(mirror_path.read_bytes()).hexdigest()
                    if name in selected and mirror_hash!=selected[name]['sha256']:
                        raise ValueError(f'Mounted mirror image changed since training: {name}')
                    with Image.open(io.BytesIO(content)) as source_image, Image.open(mirror_path) as mirror_image:
                        same_size=source_image.size==mirror_image.size
                        check={'encoded_sha256_matches':hashes[name]==mirror_hash,
                               'original_dimensions':list(source_image.size),
                               'mirror_dimensions':list(mirror_image.size),'dimensions_match':same_size}
                        if check['encoded_sha256_matches']:
                            check.update(rgb_pixels_identical=True,mean_absolute_rgb_difference=0.0,max_rgb_difference=0)
                        elif same_size:
                            original_rgb=source_image.convert('RGB')
                            mirror_rgb=mirror_image.convert('RGB')
                            difference=ImageChops.difference(original_rgb,mirror_rgb)
                            extrema=difference.getextrema()
                            check.update(rgb_pixels_identical=all(v[1]==0 for v in extrema),
                                         mean_absolute_rgb_difference=sum(ImageStat.Stat(difference).mean)/3,
                                         max_rgb_difference=max(v[1] for v in extrema),
                                         original_rgb_sha256=hashlib.sha256(original_rgb.tobytes()).hexdigest(),
                                         mirror_rgb_sha256=hashlib.sha256(mirror_rgb.tobytes()).hexdigest())
                        else:
                            check.update(rgb_pixels_identical=False,mean_absolute_rgb_difference=None)
                    pixel_checks[name]=check
                    save('original_image_hashes.json',hashes)
                    save('pixel_checks.json',pixel_checks)
                elif member.name.startswith('SKU110K_fixed/annotations/') and name in (
                        'annotations_train.csv','annotations_val.csv','annotations_test.csv'):
                    if name in archive_names or member.size>100_000_000:
                        raise ValueError('Unexpected original annotation member')
                    archive_names.add(name)
                    content=package.extractfile(member).read()
                    (ARTIFACTS/name).write_bytes(content)
                    annotations[name]={'sha256':hashlib.sha256(content).hexdigest(),'bytes':len(content)}
                if len(hashes)==len(wanted) and len(annotations)==3:
                    print('ALL_REQUIRED_MEMBERS_FOUND',flush=True)
                    break
    missing=wanted-set(hashes)
    if missing or len(annotations)!=3:
        raise ValueError(f'Missing original data: images={sorted(missing)}, CSV={len(annotations)}')
    save('original_image_hashes.json',hashes)
    comparisons, totals={}, {}
    for split,raw in (('train','train'),('valid','val'),('test','test')):
        csv_path=ARTIFACTS/f'annotations_{raw}.csv'
        rows,summary=scan_csv(csv_path,wanted)
        totals[split]=summary
        names={r['file'] for r in MANIFEST['splits'][split]['records']}
        names.update(e['image'] for e in MANIFEST['exclusions'] if e['split']==raw)
        for name in sorted(names):
            label=mirror/'labels'/raw/(Path(name).stem+'.txt')
            text=label.read_text(encoding='utf-8-sig')
            if name in selected:
                label_hash=hashlib.sha256(text.encode()).hexdigest()
                if label_hash!=selected[name]['label_sha256']:
                    raise ValueError(f'Mirror label differs from training manifest: {name}')
            with Image.open(mirror/'images'/raw/name) as image: actual_size=image.size
            report=compare_image(rows.get(name,[]),text,actual_size)
            report.update({'split':split,'selected':name in selected,
                          'image_sha256_matches_first_party':hashes[name]==hashlib.sha256((mirror/'images'/raw/name).read_bytes()).hexdigest()})
            comparisons[name]=report
    result={'status':'completed','source':metadata,'original_csv':annotations,
            'selected_images':len(selected),'excluded_images_audited':len(exclusions),
            'first_party_selected_image_hash_matches':sum(pixel_checks[n]['encoded_sha256_matches'] for n in selected),
            'selected_file_hash_mismatches':[n for n in selected if not pixel_checks[n]['encoded_sha256_matches']],
            'selected_rgb_pixel_mismatches':[n for n in selected if not pixel_checks[n]['rgb_pixels_identical']],
            'selected_original_image_dimension_mismatches':[n for n in selected if not pixel_checks[n]['dimensions_match']],
            'pixel_checks':pixel_checks,
            'original_split_statistics':totals,
            'selected_count_mismatches':[n for n,r in comparisons.items() if r['selected'] and not r['counts_match']],
            'selected_coordinate_mismatches':[n for n,r in comparisons.items() if r['selected'] and not r['raw_coordinates_match']],
            'published_conversion_mismatches':[n for n,r in comparisons.items() if not r['matches_published_conversion']],
            'dimension_mismatches':[n for n,r in comparisons.items() if not r['image_dimensions_match']],
            'comparisons':comparisons,'elapsed_seconds':time.perf_counter()-started,
            'limitation':'Matching original labels proves lineage, not annotation completeness or physical count.'}
    save('audit.json',result)
    print('AUDIT_COMPLETE', {k:v for k,v in result.items() if k!='comparisons'},flush=True)


try:
    run()
except Exception as error:
    save('failure.json',{'status':'failed','error':str(error),'traceback':traceback.format_exc()})
    raise
