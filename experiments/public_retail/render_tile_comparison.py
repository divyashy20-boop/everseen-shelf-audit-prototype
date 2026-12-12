"""Post-scoring review sheet from source photos and saved outputs; no inference."""
import json
from pathlib import Path
from PIL import Image,ImageDraw


def render():
    run=Path('runs/tile-trial-v1');data=Path('runs/tile-holdout-v1')
    output=run/'saved-box-comparison.png'
    if output.exists():raise ValueError('Preserve prior render')
    canvas=Image.new('RGB',(1600,1700),'#102030');draw=ImageDraw.Draw(canvas)
    for row,name in enumerate(('test_129.jpg','test_512.jpg')):
        for col,variant in enumerate(('baseline','tiled')):
            r=json.loads((run/'scores'/'evaluation'/variant/(name+'.json')).read_text())
            with Image.open(data/'downloads'/name) as source:im=source.convert('RGB')
            im.thumbnail((780,760));left=col*800+(800-im.width)//2;top=row*850+65
            canvas.paste(im,(left,top))
            def box(b,color,width):
                draw.rectangle((left+b[0]*im.width,top+b[1]*im.height,left+b[2]*im.width,top+b[3]*im.height),outline=color,width=width)
            for truth in r['truth']:box(truth['bbox'],'#51d9ff',1)
            matched={m['prediction'] for m in r['matches'] if m['truth'] is not None}
            for i,p in enumerate(r['predictions']):box(p['bbox'],'#60ff90' if i in matched else '#ff9d3c',2)
            draw.text((col*800+14,row*850+12),f"{r['stratum']} {name} | {variant} | matches {r['matched']}/{len(r['truth'])}, proposals {len(r['predictions'])}",fill='white')
            draw.text((col*800+14,row*850+34),'Cyan: author labels | Green: matched | Orange: unmatched relative to labels',fill='#d1deef')
    canvas.save(output);print(str(output.resolve()))


if __name__=='__main__':render()
