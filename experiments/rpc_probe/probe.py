import hashlib
import json
from pathlib import Path
import time

start=time.perf_counter()
base=Path('/kaggle/input')
roots=[]
for pattern in ('*/instances_train2019.json','datasets/*/*/instances_train2019.json'):
    roots.extend(p.parent for p in base.glob(pattern) if (p.parent/'retail_product_checkout/train2019').is_dir())
roots=sorted(set(roots)); print('ROOTS',roots,flush=True)
result={'status':'started','root_candidates':list(map(str,roots)),'input_children':[p.name for p in base.iterdir()]}
try:
    if len(roots)!=1: raise ValueError('Expected one RPC dataset root')
    root=roots[0]
    raw=(root/'instances_train2019.json').read_bytes(); train=json.loads(raw)
    exemplar=root/'retail_product_checkout/train2019'/train['images'][0]['file_name']
    payload=exemplar.read_bytes()
    result.update(status='completed',categories=len(train['categories']),train_images=len(train['images']),
                  train_annotation_sha256=hashlib.sha256(raw).hexdigest(),first_image=str(exemplar),
                  first_image_bytes=len(payload),first_image_sha256=hashlib.sha256(payload).hexdigest())
except Exception as error:
    result.update(status='failed',error=str(error))
result['seconds']=time.perf_counter()-start
Path('/kaggle/working/probe.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2),flush=True)
