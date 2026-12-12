"""Illustrate saved quality outputs without new inference or candidate tuning."""
from pathlib import Path
from PIL import Image,ImageDraw
from .run_tile_trial import read
from .fetch_gp180 import save

def render():
    run=Path('runs/crop-quality-trial-v1');data=Path('runs/crop-quality-holdout-v1');output=run/'saved-box-comparison.png'
    if output.exists():raise ValueError('Preserve illustration')
    records=[read(p) for p in sorted((run/'scores'/'quality').glob('*.json'))];base={r['name']:read(run/'scores'/'baseline'/(r['name']+'.json')) for r in records}
    dense=[r for r in records if r['stratum']=='dense'];sparse=[r for r in records if r['stratum']=='sparse']
    best=max(dense,key=lambda r:(r['matched']-base[r['name']]['matched'],r['name']))
    weakest=min((r for r in dense if r['name']!=best['name']),key=lambda r:(r['matched']/len(r['truth']),r['name']))
    examples=[best,weakest,next((r for r in sparse if not r['trace']['routing']['routed']),sparse[0])]
    canvas=Image.new('RGB',(1600,2550),'#102030');draw=ImageDraw.Draw(canvas)
    for row,c in enumerate(examples):
        for col,r in enumerate((base[c['name']],c)):
            with Image.open(data/'downloads'/r['name']) as im:picture=im.convert('RGB')
            picture.thumbnail((780,760));left=col*800+(800-picture.width)//2;top=row*850+65;canvas.paste(picture,(left,top))
            def box(b,color,width):draw.rectangle((left+b[0]*picture.width,top+b[1]*picture.height,left+b[2]*picture.width,top+b[3]*picture.height),outline=color,width=width)
            for t in r['truth']:box(t['bbox'],'#51d9ff',1)
            matches={m['prediction'] for m in r['matches'] if m['truth'] is not None}
            for i,p in enumerate(r['predictions']):box(p['bbox'],'#60ff90' if i in matches else '#ff9d3c',2)
            draw.text((col*800+14,row*850+12),f"{r['name']} | {r['variant']} | {r['matched']}/{len(r['truth'])} matches | {r['model_calls']} calls",fill='white')
            draw.text((col*800+14,row*850+34),'Cyan: author labels | Green: matched | Orange: unmatched relative to labels',fill='#d1deef')
    canvas.save(output);save(run/'illustration-selection.json',dict(rule='Post-score largest dense match gain, weakest other dense quality recall, first unzoomed sparse image',names=[r['name'] for r in examples],inference_calls=0))
    print(str(output.resolve()))

if __name__=='__main__':render()
