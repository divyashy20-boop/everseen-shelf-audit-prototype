"""Acquire twenty author-labelled retail actions; qualify, never infer lifecycle labels from actions."""
import json,tarfile,hashlib
from pathlib import Path,PurePosixPath
import requests,av
from PIL import Image,ImageDraw
from experiments.public_retail.fetch_retailaction import BASE,REVISION,RangeReader
from experiments.end_to_end.photo_video import ROOT
OUT=ROOT/'runs/evidence-batch-v1/public-actions'
def main():
 if OUT.exists():raise ValueError('Preserve evidence')
 OUT.mkdir(parents=True)
 protocol={'dataset':BASE,'revision':REVISION,'selection':'First20 complete groups in original archive order, no model-based selection','max_network_bytes':128*1024**2,'lifecycle_qualification':'Need visible before stock, clear prolonged expected-SKU absence, same-SKU return, unchanged camera coordinates and independent count/visibility labels. Pick/put action alone cannot certify stockout.', 'new_physical_cycle_count':None}
 (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
 for name in ('README.md','LICENSE'):
  r=requests.get(f'{BASE}/raw/{REVISION}/{name}',timeout=30);r.raise_for_status();(OUT/name).write_bytes(r.content)
 reader=RangeReader(f'{BASE}/resolve/{REVISION}/data/test.tar',budget=128*1024**2)
 selected=[];members=[];offset=0
 while True:
  header=reader.read(offset,512)
  if not any(header):raise ValueError('Archive ended')
  entry=tarfile.TarInfo.frombuf(header,'utf-8','surrogateescape');name=PurePosixPath(entry.name)
  payload_at=offset+512;offset=payload_at+((entry.size+511)//512)*512
  if entry.isfile() and name.name in ('rank0_video.mp4','rank1_video.mp4','metadata.json'):
   if len(name.parts)!=3 or name.parts[0]!='test' or not name.parent.name.isdigit():raise ValueError('Unsafe archive path')
   sample=name.parent.name
   if sample not in selected and len(selected)<20:selected.append(sample)
   if sample in selected:
    data=reader.read(payload_at,entry.size);dest=OUT/'samples'/sample/name.name;dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():raise ValueError('Duplicate member')
    dest.write_bytes(data);members.append({'path':str(dest.relative_to(OUT)).replace('\\','/'),'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)})
  if len(selected)==20 and all(sum(PurePosixPath(m['path']).parent.name==s for m in members)==3 for s in selected):break
 rows=[];sheet=Image.new('RGB',(1200,20*190),'white');draw=ImageDraw.Draw(sheet)
 for i,s in enumerate(selected):
  metadata=json.loads((OUT/'samples'/s/'metadata.json').read_text());videos=[]
  for rank in (0,1):
   path=OUT/'samples'/s/f'rank{rank}_video.mp4'
   with av.open(str(path)) as c:
    frames=list(c.decode(video=0));duration=float(frames[-1].pts*frames[-1].time_base);videos.append({'rank':rank,'frames':len(frames),'duration_seconds':duration})
    if rank==0:
     for j,n in enumerate((0,len(frames)//2,len(frames)-1)):
      im=frames[n].to_image();im.thumbnail((360,160));sheet.paste(im,(10+j*390,i*190+25))
  draw.text((10,i*190+5),f'{s} | rank0 duration {videos[0]["duration_seconds"]:.2f}s',fill='black')
  rows.append({'sample':s,'videos':videos,'author_labels':metadata['content'].get('labels'),'segment_info':metadata['content'].get('segment_info'),'qualified_inventory_cycle':False,'reason':'Author action metadata does not supply per-zone inventory, expected-SKU gallery or clear visibility truth; no inventory-cycle scoring allowed without those labels.'})
 sheet.save(OUT/'contact-sheet.jpg',quality=85)
 report={'samples':selected,'action_events':20,'video_views':40,'independent_inventory_cycles_scored':0,'open_precision':None,'open_recall':None,'close_precision':None,'close_recall':None,'median_delay':None,'p95_delay':None,'false_alerts_per_hour':None,'qualification':rows,'scope':'Public action-data intake, not20 validated physical stockout cycles','members':members,'ranges':reader.requests,'network_bytes':reader.used}
 (OUT/'results.json').write_text(json.dumps(report,indent=2));print(json.dumps({'actions':20,'network_bytes':reader.used,'inventory_cycles':0}),flush=True)
if __name__=='__main__':main()
