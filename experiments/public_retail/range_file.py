"""Seekable, quota-bound HTTP206 reader for public research archive indexes."""
import hashlib
import io
import re


class RangeFile(io.RawIOBase):
    def __init__(self, session, url, params=None, budget=8*1024*1024, block_size=65536, on_range=None):
        super().__init__()
        if (isinstance(budget,bool) or not isinstance(budget,int) or budget<32
                or isinstance(block_size,bool) or not isinstance(block_size,int)
                or not 1<=block_size<=budget):raise ValueError('Positive bounded range reader sizes required')
        self.session,self.url,self.params=session,url,params
        self.budget,self.block_size,self.on_range=budget,block_size,on_range
        self.position=0;self.total=None;self.etag=None;self.downloaded=0;self.cache={};self.requests=[]
        self.prefix=self._fetch(0,31)

    def _fetch(self,start,end):
        size=end-start+1
        if size<=0 or self.downloaded+size>self.budget:raise ValueError('HTTP range byte budget exceeded')
        headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'}
        if self.etag:headers['If-Match']=self.etag
        with self.session.get(self.url,params=self.params,headers=headers,stream=True,timeout=(5,15)) as r:
            if r.status_code!=206:raise ValueError('Exact HTTP206 required; never read a full response')
            match=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',r.headers.get('Content-Range',''))
            if not match or tuple(map(int,match.groups()[:2]))!=(start,end):raise ValueError('HTTP range mismatch')
            total=int(match.group(3));etag=r.headers.get('ETag')
            if total<=end or (self.total is not None and total!=self.total):raise ValueError('Archive size changed')
            if self.etag is not None and etag!=self.etag:raise ValueError('Archive ETag changed')
            data=bytearray()
            for chunk in r.iter_content(min(size+1,65536)):
                data.extend(chunk)
                if len(data)>size:raise ValueError('Oversized range body')
            if len(data)!=size:raise ValueError('Truncated range body')
            self.total=total;self.etag=etag;self.downloaded+=size
        payload=bytes(data)
        record={'start':start,'end':end,'total':total,'etag':etag,'bytes':size,
                'sha256':hashlib.sha256(payload).hexdigest()}
        self.requests.append(record)
        if self.on_range:self.on_range(record,payload)
        return payload

    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.position
    def seek(self,offset,whence=0):
        target=offset if whence==0 else self.position+offset if whence==1 else self.total+offset if whence==2 else -1
        if target<0 or target>self.total:raise ValueError('Seek outside archive')
        self.position=target;return target
    def read(self,size=-1):
        if size is None or size<0:size=self.total-self.position
        size=min(size,self.total-self.position)
        if size>self.budget:raise ValueError('Read exceeds bounded archive budget')
        if not size:return b''
        if self.position+size<=len(self.prefix):
            data=self.prefix[self.position:self.position+size];self.position+=size;return data
        chunks=[];remaining=size
        while remaining:
            start=self.position//self.block_size*self.block_size
            if start not in self.cache:self.cache[start]=self._fetch(start,min(self.total-1,start+self.block_size-1))
            offset=self.position-start;n=min(remaining,len(self.cache[start])-offset)
            chunks.append(self.cache[start][offset:offset+n]);self.position+=n;remaining-=n
        return b''.join(chunks)
