"""Freeze new original-video samples and model-free review artifacts."""
import hashlib,json,sys,math,re
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import av,numpy as np
from PIL import Image,ImageDraw
from shelf_audit.sku_retrieval import file_sha
from shelf_audit.camera_geometry import CameraCalibration


def build_targets(p):
    groups=p.get('groups'); offsets=p.get('offset_seconds')
    if not isinstance(groups,list) or not groups or not isinstance(offsets,list) or not offsets or len(groups)*len(offsets)>500:
        raise ValueError('One to 500 review targets required')
    def valid_time(value):
        return not isinstance(value,bool) and isinstance(value,(int,float)) and math.isfinite(value) and value>=0
    if any(not valid_time(v) for v in offsets) or any(a>=b for a,b in zip(offsets,offsets[1:])):
        raise ValueError('Distinct increasing nonnegative offsets required')
    names=set(); targets=[]
    for group in groups:
        if not isinstance(group,dict) or not isinstance(group.get('id'),str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,80}',group['id']) or group['id'] in names:
            raise ValueError('Unique nonempty review group IDs required')
        if not isinstance(group.get('split'),str) or not group['split'] or not valid_time(group.get('start')):
            raise ValueError('Explicit split and finite nonnegative group start required')
        names.add(group['id'])
        for offset in offsets:
            target=group['start']+offset
            if not math.isfinite(target): raise ValueError('Nonfinite review target')
            targets.append(dict(group=group['id'],split=group['split'],target_timestamp=target))
    targets.sort(key=lambda row:row['target_timestamp'])
    if any(a['target_timestamp']>=b['target_timestamp'] for a,b in zip(targets,targets[1:])):
        raise ValueError('Review groups have duplicate target timestamps')
    return targets


def write_contact_sheets(group,images,output):
    # Each page contains up to six frames; never silently paste dense frames below the canvas.
    paths=[]
    for start in range(0,len(images),6):
        chunk=images[start:start+6]; columns=min(3,len(chunk)); row_count=math.ceil(len(chunk)/columns)
        width,height=chunk[0].size
        sheet=Image.new('RGB',(width*columns,height*row_count),(25,25,25))
        for j,image in enumerate(chunk): sheet.paste(image,(j%columns*width,j//columns*height))
        name=group+'.jpg' if len(images)<=6 else f'{group}_page_{start//6+1:02d}.jpg'
        sheet.save(output/name,quality=95); paths.append(name); sheet.close()
    return paths


def main(protocol_path,output):
    p=json.loads(protocol_path.read_text())
    targets=build_targets(p)
    output.mkdir(exist_ok=True)
    if (output/'manifest.json').exists(): raise ValueError('Preserve prepared review evidence; choose a new output')
    assert file_sha(p['source_video'])==p['source_video_sha256']
    assert file_sha(p['calibration'])==p['calibration_sha256']
    c=CameraCalibration.load(p['calibration'])
    rows=[]; group_images={}; index=0
    with av.open(p['source_video']) as container:
        initial=None
        for seq,f in enumerate(container.decode(video=0)):
            if initial is None: initial=f.pts*f.time_base
            t=float(f.pts*f.time_base-initial)
            if t+1e-12<targets[index]['target_timestamp']: continue
            if index+1<len(targets) and t+1e-12>=targets[index+1]['target_timestamp']:
                raise ValueError('Distinct review targets resolve to the same decoded frame; increase target spacing')
            image=f.to_image().convert('RGB'); path=output/f'frame_{seq:04d}.png'
            c.validate_size(image.width,image.height)
            image.save(path)
            preview=image.copy(); draw=ImageDraw.Draw(preview)
            for name,r in c.zones: draw.rectangle(r,outline='cyan',width=2); draw.text((r[0]+3,r[1]+3),name,fill='cyan')
            draw.rectangle((0,620,920,680),fill='black'); draw.text((12,635),f'Original frame {seq} | t={t:g}s | no predictions shown',fill='white')
            preview.save(output/f'review_{seq:04d}.jpg',quality=95)
            row=dict(targets[index],sequence=seq,timestamp=t,frame=path.name,frame_sha256=file_sha(path),
                     rgb_sha256=hashlib.sha256(np.asarray(image).tobytes()).hexdigest(),review_image=f'review_{seq:04d}.jpg')
            rows.append(row); group_images.setdefault(row['group'],[]).append(preview.copy())
            index+=1
            if index==len(targets): break
    assert len(rows)==len(targets)
    sheets={group:write_contact_sheets(group,images,output) for group,images in group_images.items()}
    manifest={'schema_version':1,'protocol':p,'protocol_sha256':file_sha(protocol_path),'calibration':c.manifest(),
              'calibration_id':c.context_id,'rows':rows,'prepare_source_sha256':file_sha(__file__),'contact_sheets':sheets}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    template={'schema_version':1,'label_schema':p['label_schema'],'manifest_sha256':file_sha(output/'manifest.json'),
              'reviewer':{'id':'unassigned','kind':'human','blinded_to_predictions':True,'independently_adjudicated':False},
              'rows':[{'sequence':r['sequence'],'zones':{name:{'visible':None,'occluder':'uncertain','note':''} for name,_ in c.zones}} for r in rows]}
    (output/'labels_template.json').write_text(json.dumps(template,indent=2),encoding='utf-8')
    print(json.dumps({'frames':len(rows),'zone_decisions':len(rows)*len(c.zones),'output':str(output.resolve()),'model_calls':0}))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',type=Path,default=Path('experiments/visibility_eval/protocol.json'))
    parser.add_argument('--output',type=Path,default=Path('runs/visibility-review'))
    args=parser.parse_args(); main(args.protocol,args.output)
