"""Acquire early original GP annotations from a solid archive; stop before image payloads."""
import argparse
import io
import json
from pathlib import Path
import zlib
import hashlib
import requests
import py7zr
from py7zr.io import Py7zIO, WriterFactory
from .range_file import RangeFile
from .fetch_gp180 import DRIVE_ID, save

TARGETS=('bb/s2_9.csv','bb/s4_46.csv','planos/s2_9.json','planos/s4_46.json','README.txt')


class Collected(Exception):pass


class CollectFactory(WriterFactory):
    def __init__(self,expected):
        self.expected=expected;self.products={};self.completed=set();self.root=Path.cwd().resolve()
    def create(self,name):
        # py7zr supplies an absolute destination even to an in-memory factory.
        path=Path(name)
        if path.is_absolute():
            try:name=path.resolve().relative_to(self.root).as_posix()
            except ValueError as error:raise ValueError('Unexpected extraction target') from error
        if name not in self.expected:raise ValueError('Unexpected extraction target')
        product=CollectFile(self,name);self.products[name]=product;return product


class CollectFile(Py7zIO):
    def __init__(self,factory,name):self.factory=factory;self.name=name;self.buffer=io.BytesIO()
    def write(self,data):
        if self.buffer.tell()+len(data)>self.factory.expected[self.name]['uncompressed']:raise ValueError('Oversized extracted member')
        return self.buffer.write(data)
    def read(self,size=None):return self.buffer.read(size)
    def seek(self,offset,whence=0):return self.buffer.seek(offset,whence)
    def flush(self):pass
    def size(self):return len(self.buffer.getvalue())
    def close(self):
        if self.name in self.factory.completed:return
        payload=self.buffer.getvalue();expected=self.factory.expected[self.name]
        if len(payload)!=expected['uncompressed'] or zlib.crc32(payload)!=expected['crc32']:raise ValueError('Extracted member size/CRC mismatch')
        self.factory.completed.add(self.name)
        if self.factory.completed==set(self.factory.expected):raise Collected('All requested original annotations verified')


def extract_members(remote,expected):
    if not isinstance(expected,dict) or not 1<=len(expected)<=64:raise ValueError('Bounded annotation targets required')
    for name,metadata in expected.items():
        if (not isinstance(name,str) or '\\' in name or ':' in name
                or any(p in ('','.', '..') for p in name.split('/'))
                or not isinstance(metadata,dict) or not isinstance(metadata.get('uncompressed'),int)
                or isinstance(metadata['uncompressed'],bool) or not 0<=metadata['uncompressed']<=65536):
            raise ValueError('Unsafe or oversized annotation target')
    if py7zr.__version__!='1.1.3':raise ValueError('Annotation prefix extraction requires tested py7zr==1.1.3')
    factory=CollectFactory(expected)
    # In 1.1.3 SevenZipFile.blocksize is not propagated to Folder's decoder.
    # Pin that implementation and bound its per-member read-ahead explicitly.
    with py7zr.SevenZipFile(remote,'r',blocksize=1024,max_extract_size=1024*1024) as archive:
        streams=archive.header.main_streams
        if len(streams.unpackinfo.folders)!=1 or len(streams.packinfo.packsizes)!=1:
            raise ValueError('Only the indexed single-solid-block archive is supported')
        streams.unpackinfo.folders[0].get_decompressor(streams.packinfo.packsizes[0]).block_size=1024
        for target in expected:
            found=archive.getinfo(target)
            if found.uncompressed!=expected[target]['uncompressed'] or found.crc32!=expected[target]['crc32']:
                raise ValueError('Archive member metadata changed')
        try:archive.extract(targets=list(expected),factory=factory)
        except Collected:pass
    if factory.completed!=set(expected):raise ValueError('Original annotation subset incomplete')
    return {name:factory.products[name].buffer.getvalue() for name in expected}


def run(source,output):
    source,output=Path(source),Path(output)
    if output.exists():raise ValueError('Preserve earlier annotation acquisition')
    output.mkdir(parents=True);ranges=output/'ranges';ranges.mkdir()
    source_manifest=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    index=json.loads((source/'reference-archive-index.json').read_text(encoding='utf-8'))
    expected={m['name']:m for m in index['members'] if m['name'] in TARGETS}
    if set(expected)!=set(TARGETS) or any(m['uncompressed']>65536 for m in expected.values()):raise ValueError('Bounded original annotation targets required')
    def record(item,payload):
        path=ranges/f'{item["start"]}-{item["end"]}.bin';path.write_bytes(payload)
        item['path']=str(path.relative_to(output)).replace('\\','/')
    remote=RangeFile(requests.Session(),'https://drive.usercontent.google.com/download',
                     params={'id':DRIVE_ID,'export':'download','confirm':'t'},budget=8*1024*1024,
                     block_size=1024*1024,on_range=record)
    if remote.total!=source_manifest['archive_bytes'] or remote.prefix!=(source/'ranges/0-31.bin').read_bytes():raise ValueError('Archive source/header changed')
    payloads=extract_members(remote,expected)
    members=[]
    for name in TARGETS:
        payload=payloads[name];path=output/'members'/name
        path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(payload)
        members.append({'path':str(path.relative_to(output)).replace('\\','/'),'name':name,
                        'bytes':len(payload),'crc32':zlib.crc32(payload),'sha256':hashlib.sha256(payload).hexdigest()})
    manifest={'source_manifest_sha256':hashlib.sha256((source/'manifest.json').read_bytes()).hexdigest(),
              'source_index_sha256':hashlib.sha256((source/'reference-archive-index.json').read_bytes()).hexdigest(),
              'members':members,'archive_ranges':remote.requests,'downloaded_bytes':remote.downloaded,
              'decoder':'py7zr==1.1.3; folder decoder read-ahead explicitly 1024 bytes; early-stop writer hook after all selected file CRCs pass',
              'scope':'Original annotations and reference graphs only; solid image/reference payloads not acquired',
              'whole_archive_verified':False}
    save(output/'manifest.json',manifest);print(json.dumps(manifest,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--source',default='runs/gp180-source-v1')
    parser.add_argument('--output',default='runs/gp180-annotations-v1');args=parser.parse_args();run(args.source,args.output)
