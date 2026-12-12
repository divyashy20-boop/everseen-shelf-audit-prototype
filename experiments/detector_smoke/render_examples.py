"""Human annotations versus saved model predictions; no new inference or edits to inputs."""
import json
from pathlib import Path
from PIL import Image, ImageDraw

root=Path('runs/detector-evaluation-final')
counts=json.loads((root/'count_errors.json').read_text())
predictions=json.loads((root/'predictions.json').read_text())
coco=json.loads(Path('runs/detector-smoke-v3/artifacts/test_annotations.coco.json').read_text())
chosen=[('first-photo',counts[0]),
        ('largest-overcount',max(counts,key=lambda x:x['predicted_at_0.3']-x['ground_truth'])),
        ('largest-undercount',max(counts,key=lambda x:x['ground_truth']-x['predicted_at_0.3']))]
for name,record in chosen:
    info=next(i for i in coco['images'] if i['file_name']==record['image'])
    original=Image.open(Path('runs/detector-evaluation-images')/record['image']).convert('RGB')
    panels=[]
    for kind,color,title in [('human','cyan',f'Human labels: {record["ground_truth"]}'),
                             ('model','lime',f'Model boxes: {record["predicted_at_0.3"]} (threshold .3)')]:
        photo=original.copy()
        photo.thumbnail((560,750))
        draw=ImageDraw.Draw(photo)
        boxes=([a['bbox'] for a in coco['annotations'] if a['image_id']==info['id']]
               if kind=='human' else [p['bbox'] for p in predictions if p['image_id']==info['id'] and p['score']>=.3])
        for x,y,w,h in boxes:
            sx,sy=photo.width/original.width,photo.height/original.height
            draw.rectangle((x*sx,y*sy,(x+w)*sx,(y+h)*sy),outline=color,width=2)
        panel=Image.new('RGB',(580,photo.height+45),'white')
        panel.paste(photo,(10,35))
        ImageDraw.Draw(panel).text((10,10),title,fill='black')
        panels.append(panel)
    canvas=Image.new('RGB',(1160,max(p.height for p in panels)+45),'white')
    canvas.paste(panels[0],(0,35)); canvas.paste(panels[1],(580,35))
    ImageDraw.Draw(canvas).text((10,10),f'{record["image"]} | {name} | 2-epoch research trial',fill='black')
    canvas.save(root/f'{name}.jpg')
