import io
import re
import unittest
from experiments.public_retail.range_file import RangeFile


class Response:
    def __init__(self,data,start,end,status=206,etag='v1',total=None,body=None):
        self.status_code=status;self.headers={'Content-Range':f'bytes {start}-{end}/{total or len(data)}','ETag':etag}
        self.data=data[start:end+1] if body is None else body;self.consumed=False
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def iter_content(self,size):self.consumed=True;yield self.data


class Session:
    def __init__(self,data):self.data=data;self.calls=[];self.transform=lambda r:r
    def get(self,url,**kwargs):
        start,end=map(int,re.fullmatch(r'bytes=(\d+)-(\d+)',kwargs['headers']['Range']).groups())
        r=self.transform(Response(self.data,start,end));self.calls.append(r);return r


class RangeTests(unittest.TestCase):
    def test_seek_cache_and_eof(self):
        data=bytes(range(128));s=Session(data);r=RangeFile(s,'public',budget=256,block_size=32)
        self.assertEqual(r.read(16),data[:16]);r.seek(30);self.assertEqual(r.read(40),data[30:70])
        calls=len(s.calls);r.seek(40);self.assertEqual(r.read(12),data[40:52]);self.assertEqual(len(s.calls),calls)
        r.seek(-4,2);self.assertEqual(r.read(12),data[-4:]);self.assertEqual(r.read(1),b'')

    def test_full_response_rejected_without_body(self):
        s=Session(bytes(range(128)));s.transform=lambda r:Response(s.data,0,31,status=200)
        with self.assertRaises(ValueError):RangeFile(s,'public')
        self.assertFalse(s.calls[0].consumed)

    def test_mismatched_range_body_and_source(self):
        data=bytes(range(128))
        for transform in (lambda r:Response(data,1,32),lambda r:Response(data,0,31,body=b'x'),
                          lambda r:Response(data,0,31,body=b'x'*33)):
            s=Session(data);s.transform=transform
            with self.assertRaises(ValueError):RangeFile(s,'public')
        for etag,total in [('v2',128),('v1',129)]:
            s=Session(data);r=RangeFile(s,'public',block_size=32)
            s.transform=lambda res:Response(data,32,63,etag=etag,total=total)
            r.seek(32)
            with self.assertRaises(ValueError):r.read(1)

    def test_budget_checked_before_request(self):
        s=Session(bytes(range(128)));r=RangeFile(s,'public',budget=32,block_size=32);r.seek(32)
        with self.assertRaises(ValueError):r.read(1)
        self.assertEqual(len(s.calls),1)
        for args in ({'budget':True},{'budget':31},{'block_size':0}):
            with self.assertRaises(ValueError):RangeFile(s,'public',**args)

    def test_solid_prefix_early_stop_and_crc(self):
        import os,zlib,py7zr
        from experiments.public_retail.fetch_gp180_annotations import extract_members
        archive=io.BytesIO();payload=b'annotation '*200
        with py7zr.SevenZipFile(archive,'w') as writer:
            writer.writestr(payload,'bb/s2_9.csv');writer.writestr(os.urandom(128*1024),'later-image.bin')
        data=archive.getvalue();session=Session(data)
        remote=RangeFile(session,'public',budget=64*1024,block_size=4096)
        expected={'bb/s2_9.csv':{'uncompressed':len(payload),'crc32':zlib.crc32(payload)}}
        self.assertEqual(extract_members(remote,expected),{'bb/s2_9.csv':payload})
        self.assertLess(remote.downloaded,64*1024)
        remote=RangeFile(Session(data),'public',budget=64*1024,block_size=4096)
        expected['bb/s2_9.csv']['crc32']=0
        with self.assertRaises(ValueError):extract_members(remote,expected)

    def test_extraction_targets_fail_before_decoder(self):
        from experiments.public_retail.fetch_gp180_annotations import extract_members
        for expected in ({},{'../escape.csv':{'uncompressed':1}},
                         {'/escape.csv':{'uncompressed':1}},
                         {'bb/a.csv':{'uncompressed':65537}}):
            with self.assertRaises(ValueError):extract_members(None,expected)
