"""Pinned torchvision COCO person-mask adapter; no model download during construction."""
import json
from pathlib import Path
import time
from .sku_retrieval import file_sha


class PersonMaskModel:
    def __init__(self,weights,metadata,device='cuda'):
        import importlib.metadata
        import torch
        from torchvision.models.detection import maskrcnn_resnet50_fpn_v2
        info=json.loads(Path(metadata).read_text())
        if info.get('model')!='maskrcnn_resnet50_fpn_v2' or info.get('weight_enum')!='COCO_V1' or info.get('person_label')!=1:
            raise ValueError('Expected pinned COCO person-mask metadata')
        if info['torchvision']!=importlib.metadata.version('torchvision') or file_sha(weights)!=info['sha256']:
            raise ValueError('Person-mask weight/runtime provenance mismatch')
        if info['inference']!={'min_size':480,'max_size':800,'box_score_thresh':.5,'box_detections_per_img':30,'mask_threshold':.5}:
            raise ValueError('Unsupported person-mask inference profile')
        self.model=maskrcnn_resnet50_fpn_v2(weights=None,weights_backbone=None,min_size=480,max_size=800,box_score_thresh=.5,box_detections_per_img=30)
        self.model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True)
        self.model.to(device).eval(); self.device=device; self.model_id=info['sha256']; self.info=info

    def predict(self,image):
        import torch
        import numpy as np
        from torchvision.transforms.functional import pil_to_tensor
        tensor=pil_to_tensor(image.convert('RGB')).to(self.device,dtype=torch.float32)/255
        if self.device.startswith('cuda'): torch.cuda.synchronize()
        started=time.perf_counter()
        with torch.inference_mode(): output=self.model([tensor])[0]
        keep=(output['labels']==1)&(output['scores']>=.5)
        masks=(output['masks'][keep,0]>.5).cpu().numpy()
        union=masks.any(axis=0) if len(masks) else np.zeros((image.height,image.width),dtype=bool)
        scores=output['scores'][keep].cpu().tolist()
        if self.device.startswith('cuda'): torch.cuda.synchronize()
        return {'person_mask':union,'person_count':len(scores),'person_scores':scores,'model_id':self.model_id,
                'model_ms':(time.perf_counter()-started)*1000,'profile':self.info['inference']}
