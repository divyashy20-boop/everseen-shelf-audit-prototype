"""Source-bound visual annotation review; raw truth remains untouched."""
import argparse
import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from .run_gp180 import pinned,sha
from .fetch_gp180 import save


def build(images,benchmark,output):
    images,benchmark,output=map(Path,(images,benchmark,output))
    if output.exists():raise ValueError('Preserve earlier image review')
    manifest=json.loads((images/'manifest.json').read_text(encoding='utf-8'))
    paths={m['name']:pinned(images,m) for m in manifest['images']}
    if len(paths)!=11:raise ValueError('Expected two shelves and nine references')
    output.mkdir(parents=True);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',19)
    palette=['#ff5151','#38db94','#66aaff','#ffd85e','#ee80ff','#ff973b','#76e7ee','#cccccc','#cba477']
    scenes=[]
    for case in ('s2_9','s4_46'):
        record=json.loads((benchmark/f'{case}.json').read_text(encoding='utf-8'))
        image=Image.open(paths[record['shelf_image']['archive_member']]).convert('RGB')
        image.save(output/f'{case}-original-preview.jpg',quality=90)
        scale=1100/image.width;thumb=image.resize((1100,round(image.height*scale)))
        canvas=Image.new('RGB',(1100,thumb.height+58),'#17212b');canvas.paste(thumb,(0,58));draw=ImageDraw.Draw(canvas)
        draw.text((12,10),f'{case}: ORIGINAL AUTHOR BOXES | not model predictions | {image.width}x{image.height}',font=font,fill='white')
        rows=[];classes=sorted({a['sku'] for a in record['annotations']})
        for ann in record['annotations']:
            b=ann['pixel_xyxy'];outside=not (0<=b[0]<b[2]<=image.width and 0<=b[1]<b[3]<=image.height)
            rect=[b[0]*scale,b[1]*scale+58,b[2]*scale,b[3]*scale+58];color=palette[classes.index(ann['sku'])]
            draw.rectangle(rect,outline=color,width=3)
            label=f"{ann['row']}:{Path(ann['reference']).stem}"+(' !' if outside else '')
            x=max(0,min(rect[0]+3,1000));y=max(58,rect[1]+2)
            draw.text((x,y),label,font=font,fill=color,stroke_width=1,stroke_fill='black')
            rows.append({**ann,'outside_image':outside,'oracle_query_eligible':not outside})
        path=output/f'{case}-author-boxes.png';canvas.save(path)
        scenes.append({'case':case,'source_image':str(paths[record['shelf_image']['archive_member']]),
                       'source_image_sha256':sha(paths[record['shelf_image']['archive_member']]),'size':list(image.size),
                       'annotations':rows,'original_comparison':record['comparison'],
                       'overlay':path.name,'overlay_sha256':sha(path),
                       'scope':'Original author annotations drawn without truth corrections; physical completeness needs review'})
    refs=[m for m in manifest['images'] if m['role']=='reference'];sheet=Image.new('RGB',(1080,1080),'#f1f3f5');draw=ImageDraw.Draw(sheet)
    for i,m in enumerate(sorted(refs,key=lambda r:r['name'])):
        image=Image.open(paths[m['name']]).convert('RGB');image.thumbnail((310,275))
        x=(i%3)*360;y=(i//3)*360;sheet.paste(image,(x+(360-image.width)//2,y+10))
        ref=m['name'].removeprefix('Training/');caption='/'.join(ref.split('/')[-2:])
        draw.text((x+14,y+300),caption,font=font,fill='#17212b')
    sheet.save(output/'references.png')
    save(output/'review.json',{'images_manifest_sha256':sha(images/'manifest.json'),
                              'benchmark_index_sha256':sha(benchmark/'evidence-index.json'),
                              'scenes':scenes,'references':refs,'annotation_changes':[],
                              'reviewer_status':'Prepared for visual inspection; no human ground-truth adjudication'})
    print(json.dumps({'output':str(output),'scenes':len(scenes),'references':len(refs),
                      'eligible_oracle_queries':sum(a['oracle_query_eligible'] for s in scenes for a in s['annotations']),
                      'excluded_outside_rows':[(s['case'],a['row']) for s in scenes for a in s['annotations'] if a['outside_image']]},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--images',default='runs/gp180-images-v1');p.add_argument('--benchmark',default='runs/gp180-benchmark-v3')
    p.add_argument('--output',default='runs/gp180-image-review-v1');a=p.parse_args();build(a.images,a.benchmark,a.output)
