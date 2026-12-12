"""Bounded first-party torchvision weight download and local immutable provenance."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import requests
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights


def main():
    out=Path('runs/person-mask-model'); out.mkdir(parents=True,exist_ok=True)
    path=out/'weights.pth'; metadata=out/'model.json'
    if path.exists() or metadata.exists(): raise ValueError('Preserve existing weight snapshot')
    weights=MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1; url=weights.url
    if not url.startswith('https://download.pytorch.org/models/'): raise ValueError('Expected first-party weight URL')
    expected=re.search(r'-([a-f0-9]{8})\.pth$',url).group(1); h=hashlib.sha256(); count=0
    with requests.get(url,stream=True,timeout=45) as response:
        response.raise_for_status()
        with path.open('xb') as f:
            for block in response.iter_content(2**20):
                count+=len(block)
                if count>210*2**20: raise ValueError('Weight download exceeds declared budget')
                f.write(block); h.update(block)
    if not h.hexdigest().startswith(expected): raise ValueError('Published weight hash prefix mismatch')
    value={'model':'maskrcnn_resnet50_fpn_v2','weight_enum':'COCO_V1','person_label':1,'source_url':url,
           'torchvision':importlib.metadata.version('torchvision'),'sha256':h.hexdigest(),'bytes':count,
           'published_sha256_prefix':expected,'categories':weights.meta['categories'],
           'inference':{'min_size':480,'max_size':800,'box_score_thresh':.5,'box_detections_per_img':30,'mask_threshold':.5},
           'scope':'Original torchvision COCO research person masks. Lower-resolution prototype profile; no shelf-hand/occlusion validation or automatic clear evidence.'}
    metadata.write_text(json.dumps(value,indent=2)); print(json.dumps({k:v for k,v in value.items() if k!='categories'},indent=2))


if __name__=='__main__': main()
