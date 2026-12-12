"""Frozen DINOv2 crop encoder; verified local source/weights, no runtime downloads."""
import hashlib
import json
import os
from pathlib import Path
import zipfile


PREPROCESS={'name':'rgb-letterbox-imagenet-v1','size':224,'interpolation':'PIL bicubic',
            'padding':[255,255,255],'mean':[.485,.456,.406],'std':[.229,.224,.225]}


def encoder_fingerprint(meta):
    fields={k:meta[k] for k in ('model','commit','source_sha256','weights_sha256','preprocess')}
    return hashlib.sha256(json.dumps(fields,sort_keys=True).encode()).hexdigest()


def extract_verified_source(archive_path,cache):
    """Strip the archive wrapper folder to keep Windows paths short."""
    cache=Path(cache); cache.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        roots={Path(n).parts[0] for n in archive.namelist()}
        if len(roots)!=1 or next(iter(roots)) in ('..','/','\\'):
            raise ValueError('Invalid source archive structure')
        for info in archive.infolist():
            parts=Path(info.filename).parts
            target=cache.joinpath(*parts[1:]).resolve()
            if not target.is_relative_to(cache.resolve()): raise ValueError('Unsafe source archive member')
            if info.is_dir(): continue
            if len(parts)<2: raise ValueError('Invalid source archive member')
            payload=archive.read(info)
            if target.exists():
                if target.read_bytes()!=payload: raise ValueError('Cached source modified')
            else:
                target.parent.mkdir(parents=True,exist_ok=True); target.write_bytes(payload)
    return cache


class DINOEncoder:
    def __init__(self,bundle,device='cuda'):
        import torch
        bundle=Path(bundle)
        meta=json.loads((bundle/'encoder.json').read_text())
        if meta['model']!='dinov2_vits14' or meta['preprocess']!=PREPROCESS:
            raise ValueError('Unsupported encoder or preprocessing')
        if meta['encoder_id']!=encoder_fingerprint(meta): raise ValueError('Encoder metadata fingerprint differs')
        for name,key in [('dinov2-source.zip','source_sha256'),('dinov2.pth','weights_sha256')]:
            with (bundle/name).open('rb') as handle:
                if hashlib.file_digest(handle,'sha256').hexdigest()!=meta[key]:
                    raise ValueError('Encoder artifact checksum mismatch')
        repo=extract_verified_source(bundle/'dinov2-source.zip',bundle/'.source-cache')
        os.environ['XFORMERS_DISABLED']='1'
        model=torch.hub.load(str(repo),'dinov2_vits14',source='local',pretrained=False)
        model.load_state_dict(torch.load(bundle/'dinov2.pth',map_location='cpu',weights_only=True),strict=True)
        self.model=model.eval().to(device)
        self.device=device; self.encoder_id=meta['encoder_id']; self.metadata=meta

    @staticmethod
    def preprocess(image):
        import numpy as np
        import torch
        from PIL import Image
        image=image.convert('RGB')
        scale=224/max(image.size)
        size=(max(1,round(image.width*scale)),max(1,round(image.height*scale)))
        resized=image.resize(size,Image.Resampling.BICUBIC)
        padded=Image.new('RGB',(224,224),(255,255,255))
        padded.paste(resized,((224-size[0])//2,(224-size[1])//2))
        values=np.array(padded,dtype=np.float32)/255
        values=(values-np.asarray(PREPROCESS['mean'],dtype=np.float32))/np.asarray(PREPROCESS['std'],dtype=np.float32)
        return torch.from_numpy(values.transpose(2,0,1).copy())

    def encode(self,images):
        import torch
        if not images: raise ValueError('Empty image batch')
        batch=torch.stack([self.preprocess(i) for i in images]).to(self.device)
        with torch.inference_mode():
            vectors=torch.nn.functional.normalize(self.model(batch).float(),dim=1)
        return vectors.cpu().numpy()
