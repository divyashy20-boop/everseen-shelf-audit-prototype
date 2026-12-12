import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for folder in ('sku-adaptation/artifacts', 'fresh-adaptive/artifacts', 'gp180-neural-v1', 'judge-fixes-v3', 'gp180-images-v1', 'public-retail-v1', 'retailaction-v1'):
    p=ROOT/'runs'/folder
    print('FOLDER', folder, [x.name for x in p.iterdir()] if p.exists() else 'missing')
for f in (ROOT/'runs').glob('*/artifacts/*.npz'):
    if f.parent.parent.name in ('fresh-adaptive','sku-adaptation','recognition-views','sku-retrieval'):
        with np.load(f,allow_pickle=False) as data: print('NPZ', str(f.relative_to(ROOT)), {k:list(data[k].shape) for k in data.files})
for rel in ('runs/sku-adaptation/artifacts/gallery_open/gallery.json','runs/sku-adaptation/artifacts/data_manifest.json','runs/fresh-adaptive/artifacts/test_scenes.json','runs/gp180-neural-v1/s4_46/result.json','runs/judge-fixes-v3/mask-observations.json'):
    p=ROOT/rel
    if not p.exists(): print('MISSING',rel);continue
    obj=json.loads(p.read_text())
    print('JSON',rel, list(obj)[:20] if isinstance(obj,dict) else ('rows',len(obj)))
    if isinstance(obj,list) and obj:print('FIRST',str(obj[0])[:1300])
    if 'gallery.json' in rel: print('GALLERY',str(obj)[:2000])
for f in (ROOT/'runs').glob('**/*.mp4'):
    print('VIDEO',str(f.relative_to(ROOT)),f.stat().st_size)
for f in (ROOT/'runs').glob('**/*.7z'):
    print('ARCHIVE',str(f.relative_to(ROOT)),f.stat().st_size)
import torch, av
print('CUDA',torch.__version__,torch.cuda.is_available(),torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
