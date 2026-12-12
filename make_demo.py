from pathlib import Path
import json
root = Path(__file__).resolve().parent
cola = [{"bbox":[.1,.2,.2,.55],"confidence":.95,"sku":"COLA"},{"bbox":[.3,.2,.4,.55],"confidence":.94,"sku":"COLA"}]
chips = {"bbox":[.76,.65,.88,.9],"confidence":.96,"sku":"CHIPS","angle":60}
frames=[]
for i in range(241):
    t=i/4
    motion = .2 if 5 <= t < 7 or 32 <= t < 34 else 0
    products = cola if t < 5 or t >= 32 else []
    if t >= 45:
        products = [dict(cola[0], angle=55),cola[1],{"bbox":[.45,.2,.55,.5],"confidence":.9,"sku":"JUICE"}]
    frames.append({"timestamp":t,"motion":motion,"valid":not 5 <= t < 7,"detections":products+[chips],"inventory":{"COLA":{"on_hand":12,"observed_at":0}}})
(root/'data/demo.jsonl').write_text('\n'.join(json.dumps(f) for f in frames)+'\n',encoding='utf-8')
