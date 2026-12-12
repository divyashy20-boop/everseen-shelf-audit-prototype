"""Fetch one original MERL video with bounded HTTP ranges, not the 1.8GB bundle."""
import hashlib,io,json,re,zipfile
from pathlib import Path
import requests
BASE='https://www.merl.com/pub/tmarks/MERL_Shopping_Dataset/'
class RangeReader(io.RawIOBase):
 def __init__(self,url):
  self.url=url; self.position=0; self.transferred=0; self.requests=0
  with requests.get(url,headers={'Range':'bytes=0-0','Accept-Encoding':'identity'},stream=True,timeout=30) as response:
   if response.status_code!=206: raise ValueError('Server must support bounded range reads')
   match=re.fullmatch(r'bytes 0-0/(\d+)',response.headers.get('Content-Range',''))
   if not match: raise ValueError('Unexpected range header')
   self.length=int(match[1])
 def seekable(self): return True
 def readable(self): return True
 def tell(self): return self.position
 def seek(self,offset,whence=0):
  target=offset if whence==0 else self.position+offset if whence==1 else self.length+offset if whence==2 else -1
  if not 0<=target<=self.length: raise ValueError('Invalid range seek')
  self.position=target; return target
 def read(self,size=-1):
  size=self.length-self.position if size<0 else min(size,self.length-self.position)
  if size>64*2**20: raise ValueError('Range read exceeds64MB safety bound')
  if not size: return b''
  start=self.position; end=start+size-1
  with requests.get(self.url,headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'},stream=True,timeout=45) as response:
   if response.status_code!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{end}/{self.length}': raise ValueError('Server returned unexpected range')
   chunks=[]; count=0
   for chunk in response.iter_content(2**20):
    count+=len(chunk)
    if count>size: raise ValueError('Range response exceeds requested bytes')
    chunks.append(chunk)
   if count!=size: raise ValueError('Incomplete range')
  self.position+=count; self.transferred+=count; self.requests+=1
  return b''.join(chunks)

def run():
 out=Path('runs/video-source'); out.mkdir(exist_ok=True)
 readme=requests.get(BASE+'ReadMe.md',timeout=30); readme.raise_for_status()
 if 'research and educational purposes' not in readme.text: raise ValueError('Expected author research permission not found')
 (out/'MERL-ReadMe.md').write_bytes(readme.content)
 remote=RangeReader(BASE+'Videos_MERL_Shopping_Dataset.zip')
 with zipfile.ZipFile(remote) as archive:
  candidates=[i for i in archive.infolist() if Path(i.filename).name=='1_1_crop.mp4']
  if len(candidates)!=1 or candidates[0].file_size>64*2**20: raise ValueError('Expected one bounded video member')
  info=candidates[0]; payload=archive.read(info) # zipfile validates the member CRC.
  (out/'1_1_crop.mp4').write_bytes(payload)
 label_response=requests.get(BASE+'Labels_MERL_Shopping_Dataset.zip',timeout=30); label_response.raise_for_status()
 if len(label_response.content)>2**20: raise ValueError('Label archive unexpectedly large')
 (out/'Labels_MERL_Shopping_Dataset.zip').write_bytes(label_response.content)
 with zipfile.ZipFile(io.BytesIO(label_response.content)) as archive:
  matches=[n for n in archive.namelist() if Path(n).name=='1_1_label.mat']
  if len(matches)!=1: raise ValueError('Expected selected action-label member')
  (out/'1_1_label.mat').write_bytes(archive.read(matches[0]))
 import av
 with av.open(str(out/'1_1_crop.mp4')) as container:
  stream=container.streams.video[0]
  meta={'width':stream.codec_context.width,'height':stream.codec_context.height,'average_rate':str(stream.average_rate),'time_base':str(stream.time_base),'frames_metadata':stream.frames,'duration_seconds':float(stream.duration*stream.time_base) if stream.duration is not None else None}
  first=next(container.decode(stream)); first.to_image().save(out/'first_frame.jpg')
 record={'source_page':'https://www.merl.com/research/downloads/MERL_Shopping_Dataset','archive_url':remote.url,'archive_bytes':remote.length,'archive_member':info.filename,'member_crc32':f'{info.CRC:08x}','video_sha256':hashlib.sha256(payload).hexdigest(),'video_bytes':len(payload),'http_range_bytes_downloaded':remote.transferred,'range_requests':remote.requests,'label_archive_sha256':hashlib.sha256(label_response.content).hexdigest(),'label_member':matches[0],'label_sha256':hashlib.sha256((out/'1_1_label.mat').read_bytes()).hexdigest(),'readme_sha256':hashlib.sha256(readme.content).hexdigest(),'usage':'Author permits research/educational use; no commercial-use grant inferred.','scope':'Original authors archive member, CRC validated; full1.8GB archive hash not computed. Selected official training subject1/session1 before inspection, no SKU/action quality benchmark claimed.','video':meta,'pyav':av.__version__}
 (out/'source.json').write_text(json.dumps(record,indent=2)); print(json.dumps(record,indent=2))
if __name__=='__main__': run()
