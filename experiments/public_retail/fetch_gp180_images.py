"""Resumable public archive acquisition and bounded in-memory JPEG extraction."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
from pathlib import Path
import time
import zlib
import requests
import py7zr
from PIL import Image
from .fetch_gp180 import DRIVE_ID,save
from .range_file import RangeFile
from .run_gp180 import sha,pinned,sources
from .fetch_gp180_annotations import CollectFactory,Collected

URL='https://drive.usercontent.google.com/download'
PARAMS={'id':DRIVE_ID,'export':'download','confirm':'t'}


def selected_members(benchmark,index):
    targets=set()
    for case in ('s2_9','s4_46'):
        r=json.loads((Path(benchmark)/f'{case}.json').read_text(encoding='utf-8'))
        targets.add(r['shelf_image']['archive_member']);targets.update(i['archive_member'] for i in r['reference_images'])
    members={m['name']:m for m in index['members'] if m['name'] in targets}
    if len(targets)!=11 or set(members)!=targets:raise ValueError('Exactly two indexed shelves and nine references required')
    for name,m in members.items():
        if ('\\' in name or ':' in name or any(p in ('','.', '..') for p in name.split('/'))
                or not name.endswith('.jpg') or m['directory'] or not 1<=m['uncompressed']<=8*1024*1024):
            raise ValueError('Unsafe/oversized indexed image')
    return members


def extract_images(archive_path,members,max_unpacked):
    if py7zr.__version__!='1.1.3':raise ValueError('Require tested decoder py7zr==1.1.3')
    factory=CollectFactory(members)
    with py7zr.SevenZipFile(archive_path,'r',max_extract_size=max_unpacked) as archive:
        streams=archive.header.main_streams
        if len(streams.unpackinfo.folders)!=1 or len(streams.packinfo.packsizes)!=1:raise ValueError('Unexpected solid archive layout')
        streams.unpackinfo.folders[0].get_decompressor(streams.packinfo.packsizes[0]).block_size=4096
        for name,m in members.items():
            f=archive.getinfo(name)
            if f.uncompressed!=m['uncompressed'] or f.crc32!=m['crc32']:raise ValueError('Member metadata changed')
        try:archive.extract(targets=list(members),factory=factory)
        except Collected:pass
    if factory.completed!=set(members):raise ValueError('Image subset incomplete')
    return {name:factory.products[name].buffer.getvalue() for name in members}


def run(output,source,annotations,benchmark,workers=4,chunk_bytes=8*1024*1024):
    output,source,annotations,benchmark=map(Path,(output,source,annotations,benchmark))
    sm,am,index=sources(source,annotations);members=selected_members(benchmark,index)
    if not 1<=workers<=4 or not 1024<=chunk_bytes<=16*1024*1024:raise ValueError('Bounded download configuration required')
    total=sm['archive_bytes']
    if not 32<=total<=2*1024**3:raise ValueError('Public archive exceeds deliberate 2GiB limit')
    output.mkdir(parents=True,exist_ok=True);chunks=output/'chunks';chunks.mkdir(exist_ok=True)
    binding={'url':URL,'public_id':DRIVE_ID,'archive_bytes':total,'chunk_bytes':chunk_bytes,
             'source_manifest_sha256':sha(source/'manifest.json'),'source_index_sha256':sha(source/'reference-archive-index.json'),
             'expected_header_sha256':sha(source/'ranges/0-31.bin')}
    config=output/'acquisition.json'
    if config.exists():
        if json.loads(config.read_text(encoding='utf-8'))!=binding:raise ValueError('Resume source/config mismatch')
    else:save(config,binding)
    if (output/'manifest.json').exists():raise ValueError('Successful acquisition is immutable; choose fresh output')
    jobs=[];records=[];resumed=0;started=time.monotonic()
    for start in range(0,total,chunk_bytes):
        end=min(total-1,start+chunk_bytes-1);path=chunks/f'{start}-{end}.bin';meta=path.with_suffix('.json')
        if meta.exists():
            r=json.loads(meta.read_text(encoding='utf-8'));pinned(output,r)
            if (r['start']!=start or r['end']!=end or r['total']!=total
                    or r['bytes']!=end-start+1):raise ValueError('Resume range mismatch')
            records.append(r);resumed+=r['bytes']
        else:jobs.append((start,end,path,meta))
    def fetch(job):
        start,end,path,meta=job
        with requests.Session() as session:
            reader=RangeFile(session,URL,params=PARAMS,budget=end-start+33,block_size=min(65536,end-start+33))
            if reader.total!=total or hashlib.sha256(reader.prefix).hexdigest()!=binding['expected_header_sha256']:
                raise ValueError('Public archive changed during acquisition')
            payload=reader._fetch(start,end);record=dict(reader.requests[-1])
        temp=path.with_suffix('.partial');temp.write_bytes(payload);temp.replace(path)
        record['path']=path.relative_to(output).as_posix();save(meta,record)
        return record
    # Chunks carry exact range/length/hash records; completed chunks are verified on resume.
    # Failed chunks do not get an authoritative record and are fetched again next run.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(fetch,j) for j in jobs]
        for f in as_completed(futures):
            records.append(f.result());completed=sum(r['bytes'] for r in records)
            if len(records)%8==0 or completed==total:
                print(json.dumps({'stage':'download','completed_bytes':completed,'total_bytes':total,
                                  'percent':round(100*completed/total,1),'elapsed_seconds':round(time.monotonic()-started,1)}),flush=True)
    records.sort(key=lambda r:r['start']);archive_path=output/'Grocery_products.7z'
    temporary=output/'Grocery_products.7z.partial';digest=hashlib.sha256()
    with temporary.open('wb') as target:
        for r in records:
            data=pinned(output,r).read_bytes();digest.update(data);target.write(data)
    if temporary.stat().st_size!=total:raise ValueError('Assembled archive length mismatch')
    # Compare every previously acquired range byte-for-byte, including compressed header.
    with temporary.open('rb') as full:
        for r in sm['archive_ranges']+am['archive_ranges']:
            full.seek(r['start'])
            if hashlib.sha256(full.read(r['bytes'])).hexdigest()!=r['sha256']:raise ValueError('Archive differs from earlier indexed bytes')
    temporary.replace(archive_path)
    print(json.dumps({'stage':'extract','archive_sha256':digest.hexdigest(),'selected_jpegs':len(members)}),flush=True)
    payloads=extract_images(archive_path,members,sum(m['uncompressed'] for m in index['members'])+1024)
    images=[]
    for name,payload in payloads.items():
        path=output/'members'/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(payload)
        if zlib.crc32(payload)!=members[name]['crc32']:raise ValueError('Selected image CRC mismatch')
        with Image.open(path) as image:
            if image.format!='JPEG' or image.width*image.height>40_000_000:raise ValueError('Expected bounded JPEG')
            image.load();size=list(image.size)
        images.append({'name':name,'path':path.relative_to(output).as_posix(),'bytes':len(payload),
                       'sha256':sha(path),'crc32':zlib.crc32(payload),'size':size,
                       'role':'shelf' if name.startswith('Testing/') else 'reference'})
    manifest={'binding':binding,'archive_sha256':digest.hexdigest(),'archive_bytes':total,
              'archive_path':archive_path.relative_to(output).as_posix(),'chunks':records,
              'images':images,'resumed_bytes':resumed,'new_payload_bytes':total-resumed,
              'header_probe_bytes':32*len(jobs),'etag_available':any(r['etag'] for r in records),
              'prior_source_ranges_identical':True,'selected_member_crcs_verified':True,
              'author_published_archive_sha256':None,'whole_archive_member_crcs_verified':False,
              'scope':'Public academic-research photos; acquired full archive hash is a local fingerprint, not an author-published checksum',
              'elapsed_seconds':time.monotonic()-started}
    save(output/'manifest.json',manifest);print(json.dumps({'stage':'complete','images':len(images),'output':str(output)},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='runs/gp180-images-v1')
    p.add_argument('--source',default='runs/gp180-source-v1');p.add_argument('--annotations',default='runs/gp180-annotations-v3')
    p.add_argument('--benchmark',default='runs/gp180-benchmark-v3');p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();run(a.output,a.source,a.annotations,a.benchmark,a.workers)
