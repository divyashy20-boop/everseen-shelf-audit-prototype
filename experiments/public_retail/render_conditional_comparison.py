"""Post-score illustrations selected by a declared rule, never a new inference."""
import json
from pathlib import Path
from PIL import Image,ImageDraw

def render():
    run=Path('runs/conditional-trial-v1');data=Path('runs/conditional-holdout-v1')
    output=run/'saved-box-comparison.png'
    if output.exists():raise ValueError('Preserve prior render')
    records=[json.loads(p.read_text()) for p in sorted((run/'scores'/'conditional').glob('*.json'))]
    baseline={r['name']:json.loads((run/'scores'/'baseline'/(r['name']+'.json')).read_text()) for r in records}
    dense=[r for r in records if r['stratum']=='dense'];sparse=[r for r in records if r['stratum']=='sparse']
    best=max(dense,key=lambda r:(r['matched']-baseline[r['name']]['matched'],r['name']))
    weakest=min((r for r in dense if r['name']!=best['name']),key=lambda r:(r['matched']/len(r['truth']),r['name']))
    unchanged=next((r for r in sparse if not r['trace']['routing']['routed']),sparse[0])
    examples=[best,weakest,unchanged]
    canvas=Image.new('RGB',(1600,2550),'#102030');draw=ImageDraw.Draw(canvas)
    for row,selected in enumerate(examples):
        for col,variant in enumerate(('baseline','conditional')):
            r=baseline[selected['name']] if variant=='baseline' else selected
            with Image.open(data/'downloads'/r['name']) as source:im=source.convert('RGB')
            im.thumbnail((780,760));left=col*800+(800-im.width)//2;top=row*850+65;canvas.paste(im,(left,top))
            def box(b,color,width):draw.rectangle((left+b[0]*im.width,top+b[1]*im.height,left+b[2]*im.width,top+b[3]*im.height),outline=color,width=width)
            for truth in r['truth']:box(truth['bbox'],'#51d9ff',1)
            matched={m['prediction'] for m in r['matches'] if m['truth'] is not None}
            for i,p in enumerate(r['predictions']):box(p['bbox'],'#60ff90' if i in matched else '#ff9d3c',2)
            draw.text((col*800+14,row*850+12),f"{r['name']} | {variant} | {r['matched']}/{len(r['truth'])} matches | {r['model_calls']} calls",fill='white')
            draw.text((col*800+14,row*850+34),'Cyan: author labels | Green: matched | Orange: unmatched relative to labels',fill='#d1deef')
    canvas.save(output)
    (run/'illustration-selection.json').write_text(json.dumps(dict(rule='Post-score: largest dense match gain; other dense photo with lowest conditional recall; first unzoomed sparse photo in sorted order',names=[r['name'] for r in examples],inference_calls=0),indent=2)+'\n')
    print(str(output.resolve()))

if __name__=='__main__':render()
