"""Post-scoring review visualization from saved boxes; never runs a model."""
import json
from pathlib import Path
from PIL import Image, ImageDraw


def render():
    run=Path('runs/hitl-detector-trial-v2/scoring-v2');data=Path('runs/hitl-shelves-prepared-v2')
    scenes=[('calibration','005.jpg'),('evaluation','014.jpg')]
    canvas=Image.new('RGB',(1600,1400),'#102030');draw=ImageDraw.Draw(canvas)
    for row,(part,name) in enumerate(scenes):
        for col,model in enumerate(('baseline','candidate')):
            r=json.loads((run/'scores'/part/model/(name+'.json')).read_text())
            im=Image.open(data/'source'/'images'/name).convert('RGB');im.thumbnail((780,610))
            left=col*800+(800-im.width)//2;top=row*700+65
            canvas.paste(im,(left,top))
            def box(b,color,width):
                draw.rectangle((left+b[0]*im.width,top+b[1]*im.height,left+b[2]*im.width,top+b[3]*im.height),outline=color,width=width)
            for truth in r['truth']:box(truth['bbox'],'#51d9ff',1)
            matched={m['prediction'] for m in r['matches'] if m['truth'] is not None}
            for i,prediction in enumerate(r['predictions']):box(prediction['bbox'],'#60ff90' if i in matched else '#ff9d3c',2)
            draw.text((col*800+14,row*700+12),f"{part} {name} | {model} | matched {r['matched']}/{len(r['truth'])}, proposals {len(r['predictions'])}",fill='white')
            draw.text((col*800+14,row*700+34),'Cyan: author Product | Green: matched prediction | Orange: unmatched prediction',fill='#d1deef')
    output=run/'saved-box-comparison.png'
    if output.exists():raise ValueError('Preserve rendering')
    canvas.save(output)
    print(str(output.resolve()))


if __name__=='__main__':render()
