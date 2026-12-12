"""Bounded acquisition of original public physical shelf-restocking episodes."""
import hashlib
import json
from pathlib import Path
import requests

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'runs/physical-restock-source-v1'
REPO='MINT-SJTU/RW-RL-Dataset'
REV='71790b3f47b2f4429c22b95b15e89d5b21ecd707'
TASK='r1lite_shelf_restock_from_cart'
CAM='observation.images.camera_top'

def fetch():
    if OUT.exists():raise ValueError('Preserve prior acquisition; use a fresh source version')
    OUT.mkdir(parents=True)
    records=[]
    api=f'https://huggingface.co/api/datasets/{REPO}/tree/{REV}/{TASK}/videos/{CAM}/chunk-000'
    listing=requests.get(api,params={'limit':5},timeout=30);listing.raise_for_status()
    files=listing.json()
    (OUT/'listing.json').write_text(json.dumps(files,indent=2),encoding='utf-8')
    for number in (0,1):
        path=f'{TASK}/videos/{CAM}/chunk-000/file-{number:03d}.mp4'
        info=next(f for f in files if f['path']==path)
        if info['size']>64*2**20:raise ValueError('Episode exceeds bounded download')
        url=f'https://huggingface.co/datasets/{REPO}/resolve/{REV}/{path}'
        dest=OUT/f'episode-{number:03d}.mp4';h=hashlib.sha256();size=0
        with requests.get(url,stream=True,timeout=(30,60)) as response:
            response.raise_for_status()
            with dest.open('xb') as output:
                for block in response.iter_content(2**20):
                    size+=len(block)
                    if size>info['size']:raise ValueError('Unexpected download size')
                    h.update(block);output.write(block)
        assert size==info['size'] and h.hexdigest()==info['lfs']['oid']
        records.append({'episode':number,'url':url,'path':path,'bytes':size,'sha256':h.hexdigest()})
        print('verified episode',number,size,flush=True)
    for name in ('README.md',f'{TASK}/meta/info.json'):
        response=requests.get(f'https://huggingface.co/datasets/{REPO}/resolve/{REV}/{name}',timeout=30)
        response.raise_for_status()
        if len(response.content)>2**20:raise ValueError('Metadata exceeds bound')
        (OUT/Path(name).name).write_bytes(response.content)
    record={'repository':REPO,'revision':REV,'files':records,
        'selection':'First two listed top-camera restock episodes, selected before visual inspection or model inference.',
        'scope':'Original physical robot video; suitability, catalog, geometry, event timing and fixed-camera coverage are not yet established.',
        'license':'Dataset card has no explicit license tag; no commercial-use grant inferred.'}
    (OUT/'source.json').write_text(json.dumps(record,indent=2),encoding='utf-8')

def inspect():
    import av
    from PIL import Image,ImageDraw
    metadata=[]
    for number in (0,1):
        folder=OUT/f'episode-{number:03d}-inspection'
        if folder.exists():raise ValueError('Preserve inspection')
        folder.mkdir()
        images=[];records=[];next_time=0.;count=0
        with av.open(str(OUT/f'episode-{number:03d}.mp4')) as container:
            stream=container.streams.video[0]
            for frame in container.decode(stream):
                count+=1;t=float(frame.pts*frame.time_base)
                if t+1e-6>=next_time:
                    image=frame.to_image().convert('RGB');path=folder/f'{t:07.3f}.jpg';image.save(path,quality=95)
                    thumbnail=image.copy();thumbnail.thumbnail((400,300))
                    tile=Image.new('RGB',(400,326),'white');tile.paste(thumbnail,(0,0))
                    ImageDraw.Draw(tile).text((8,304),f'episode {number} | source {t:.3f}s',fill='black')
                    images.append(tile);records.append({'timestamp':t,'file':path.name})
                    next_time+=5
            for start in range(0,len(images),12):
                sheet=Image.new('RGB',(1200,326*4),'#eeeeee')
                for k,tile in enumerate(images[start:start+12]):sheet.paste(tile,((k%3)*400,(k//3)*326))
                sheet.save(folder/f'contact-{start//12:02d}.jpg',quality=95)
            metadata.append({'episode':number,'frames':count,'last_timestamp':t,
                'width':stream.codec_context.width,'height':stream.codec_context.height,'fps':str(stream.average_rate),
                'snapshots':records})
    (OUT/'inspection.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(json.dumps([{k:v for k,v in x.items() if k!='snapshots'} for x in metadata],indent=2))

if __name__=='__main__':
    import sys
    {'fetch':fetch,'inspect':inspect}[sys.argv[1]]()
