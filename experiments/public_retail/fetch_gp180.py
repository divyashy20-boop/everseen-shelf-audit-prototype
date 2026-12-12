"""Pinned public planogram graphs and bounded original-reference archive index intake."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import requests

from .range_file import RangeFile

REVISION='7509e7d7783039f39a88edc6e411333bcf6fb2af'
GIST_REVISION='17da23ec98bf75249f1337bfef4e9b9681527b15'
GIST='09778eab24c0d16b8447d6ca3360c7b2'
AUTHOR_ARCHIVE='http://vision.deis.unibo.it/joomla/images/research/Product-recognition/PlanogramDataset.zip'
DRIVE_ID='1vvB1hvKhr4pE8zUpPImlogA6kof-kLVN'


def save(path,value):path.write_text(json.dumps(value,indent=2),encoding='utf-8')


def run(output):
    output=Path(output)
    if output.exists():raise ValueError('Preserve prior GP180 intake; use a fresh output')
    output.mkdir(parents=True);session=requests.Session();sources=[];received=0
    def fetch(url,name):
        nonlocal received
        with session.get(url,stream=True,timeout=(5,15)) as r:
            r.raise_for_status();data=bytearray()
            for chunk in r.iter_content(65536):
                received+=len(chunk);data.extend(chunk)
                if received>2*1024*1024:raise ValueError('Pinned metadata byte budget exceeded')
        path=output/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
        sources.append({'path':name,'url':url,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
        return bytes(data)
    metadata=json.loads(fetch(f'https://api.github.com/gists/{GIST}/{GIST_REVISION}','gist-metadata.json'))
    if metadata['history'][0]['version']!=GIST_REVISION:raise ValueError('Gist revision mismatch')
    for name in ('README.md','s2_9.json','s4_46.json'):
        info=metadata['files'][name]
        if info.get('truncated') or info['size']>65536:raise ValueError('Unexpected gist size')
        data=fetch(info['raw_url'],'graphs/'+name)
        if len(data)!=info['size']:raise ValueError('Gist file size changed')
    for name in ('LICENSE','README.md','cvpce/planogram_adapters.py','cvpce/datautils.py','cvpce/defaults.py'):
        fetch(f'https://raw.githubusercontent.com/laitalaj/cvpce/{REVISION}/{name}','schema/'+name)
    fetch('https://alessiotonioni.github.io/publication/planogram','author-planogram.html')
    fetch('https://alessiotonioni.github.io/publication/DIHE','author-dihe.html')
    fetch(f'https://drive.usercontent.google.com/download?id={DRIVE_ID}&export=download','drive-download-notice.html')
    def probe(url):
        try:
            with requests.head(url,allow_redirects=True,timeout=(3,5)) as r:
                return {'url':url,'status':r.status_code,'final_url':r.url,'content_type':r.headers.get('Content-Type')}
        except requests.RequestException as error:return {'url':url,'error':type(error).__name__}
    with ThreadPoolExecutor(max_workers=2) as pool:probes=list(pool.map(probe,(AUTHOR_ARCHIVE,AUTHOR_ARCHIVE.replace('http:','https:'))))
    ranges=output/'ranges';ranges.mkdir()
    def record(item,payload):
        path=ranges/f'{item["start"]}-{item["end"]}.bin';path.write_bytes(payload)
        item['path']=str(path.relative_to(output)).replace('\\','/')
    remote=RangeFile(session,'https://drive.usercontent.google.com/download',
                     params={'id':DRIVE_ID,'export':'download','confirm':'t'},on_range=record)
    import py7zr
    with py7zr.SevenZipFile(remote,'r') as archive:
        members=[{'name':f.filename,'uncompressed':f.uncompressed,'compressed':f.compressed,
                  'directory':f.is_directory,'crc32':f.crc32} for f in archive.list()]
        # Index only. Do not decompress a solid 1.7GB payload just to acquire a few images.
        info={'member_count':len(members),'folders':len(archive.header.main_streams.unpackinfo.folders),
              'packed_blocks':archive.header.main_streams.packinfo.packsizes,
              'needs_password':archive.needs_password(),'py7zr_version':py7zr.__version__}
    save(output/'reference-archive-index.json',{'info':info,'members':members})
    save(output/'manifest.json',{'fetched_at_utc':datetime.now(timezone.utc).isoformat(),
                                'gist_revision':GIST_REVISION,'schema_revision':REVISION,'sources':sources,
                                'metadata_bytes':received,'archive_bytes':remote.total,
                                'archive_ranges':remote.requests,'downloaded_range_bytes':remote.downloaded,
                                'author_annotation_probes':probes,
                                'scope':'Two published corrected expected-layout graphs and original archive index; no shelf-image truth or neural accuracy claim',
                                'terms':'MIT applies to saved cvpce source; gist/dataset redistribution terms not established by that code license',
                                'whole_archive_sha256':None})
    print(json.dumps({'output':str(output),'metadata_bytes':received,'range_bytes':remote.downloaded,'archive':info},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',default='runs/gp180-source-v1')
    run(parser.parse_args().output)
