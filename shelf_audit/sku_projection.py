"""Train-only metric projection on frozen DINO features; verified offline inference."""
import hashlib
import json
from pathlib import Path

SPEC={'type':'mlp-cosine-v1','input':384,'hidden':256,'output':128,'activation':'GELU'}


def projection_fingerprint(meta):
    values={key:meta[key] for key in ('base_encoder_id','spec','weights_sha256')}
    return hashlib.sha256(json.dumps(values,sort_keys=True).encode()).hexdigest()


def build_projection(spec=SPEC):
    import torch
    if spec!=SPEC: raise ValueError('Unsupported projection architecture')
    return torch.nn.Sequential(torch.nn.Linear(384,256),torch.nn.GELU(),torch.nn.Linear(256,128))


def project_vectors(model,vectors,device='cuda',batch_size=512):
    import numpy as np
    import torch
    values=np.asarray(vectors,dtype=np.float32)
    if values.ndim!=2 or values.shape[1]!=384 or not len(values) or not np.isfinite(values).all():
        raise ValueError('Invalid base features')
    if (np.linalg.norm(values,axis=1)<=0).any(): raise ValueError('Zero base feature')
    pieces=[]
    with torch.inference_mode():
        for at in range(0,len(values),batch_size):
            batch=torch.from_numpy(values[at:at+batch_size]).to(device)
            result=torch.nn.functional.normalize(model(batch).float(),dim=1)
            if not torch.isfinite(result).all() or (result.norm(dim=1)<=0).any():
                raise ValueError('Invalid projected features')
            pieces.append(result.cpu().numpy())
    return np.concatenate(pieces)


def save_projection(path,state,base_encoder_id,trained_skus,training):
    import torch
    from .sku_retrieval import file_sha
    path=Path(path); path.mkdir(parents=True,exist_ok=True)
    torch.save(state,path/'projection.pth')
    meta={'schema_version':1,'base_encoder_id':base_encoder_id,'spec':SPEC,
          'weights_sha256':file_sha(path/'projection.pth'),'trained_skus':sorted(trained_skus),
          'training':training,'usage':'RPC-derived CC BY-NC-SA 4.0 research artifact'}
    meta['encoder_id']=projection_fingerprint(meta)
    (path/'adapter.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    return meta


def load_projection(path,base_encoder_id,device='cuda'):
    import torch
    from .sku_retrieval import file_sha
    path=Path(path); meta=json.loads((path/'adapter.json').read_text())
    if meta['schema_version']!=1 or meta['base_encoder_id']!=base_encoder_id:
        raise ValueError('Projection base encoder mismatch')
    if meta['encoder_id']!=projection_fingerprint(meta): raise ValueError('Projection fingerprint mismatch')
    if file_sha(path/'projection.pth')!=meta['weights_sha256']: raise ValueError('Projection checksum mismatch')
    model=build_projection(meta['spec'])
    state=torch.load(path/'projection.pth',map_location='cpu',weights_only=True)
    if any(not torch.isfinite(value).all() for value in state.values()): raise ValueError('Nonfinite projection weights')
    model.load_state_dict(state,strict=True)
    return model.eval().to(device),meta


class ProjectedSKUEncoder:
    def __init__(self,path,device='cuda'):
        from .sku_encoder import DINOEncoder
        self.base=DINOEncoder(Path(path)/'base',device)
        self.projection,self.metadata=load_projection(path,self.base.encoder_id,device)
        self.encoder_id=self.metadata['encoder_id']; self.device=device

    def encode(self,images):
        return project_vectors(self.projection,self.base.encode(images),self.device)


def load_sku_encoder(path,device='cuda'):
    from .sku_encoder import DINOEncoder
    return ProjectedSKUEncoder(path,device) if (Path(path)/'adapter.json').is_file() else DINOEncoder(path,device)


def supervised_contrastive_loss(features,labels,temperature=.07):
    import torch
    z=torch.nn.functional.normalize(features,dim=1)
    similarity=z@z.T/temperature
    off_diagonal=~torch.eye(len(z),dtype=torch.bool,device=z.device)
    logits=similarity.masked_fill(~off_diagonal,-1e9)
    log_probability=logits-torch.logsumexp(logits,dim=1,keepdim=True)
    positives=(labels[:,None]==labels[None,:])&off_diagonal
    counts=positives.sum(dim=1); valid=counts>0
    if not valid.any(): raise ValueError('Contrastive batch has no positive pairs')
    loss=-(log_probability*positives).sum(dim=1)/counts.clamp_min(1)
    return loss[valid].mean()


def train_projection(vectors,records,known,device='cuda',epochs=20,checkpoints=(5,10,20),seed=42):
    """Caller supplies only train exemplars from known classes; reject any leakage."""
    import numpy as np
    import torch
    import time
    known=set(known)
    if epochs<1 or not checkpoints or any(epoch<1 or epoch>epochs for epoch in checkpoints):
        raise ValueError('Invalid projection training schedule')
    if len(vectors)!=len(records) or not records: raise ValueError('Invalid training cohort')
    if any(r['split']!='train' or r['sku'] not in known for r in records):
        raise ValueError('Projection fitting must exclude validation/test and held-out SKUs')
    values=np.asarray(vectors,dtype=np.float32)
    if values.ndim!=2 or values.shape[1]!=384 or not np.isfinite(values).all(): raise ValueError('Invalid training vectors')
    classes=sorted({r['sku'] for r in records})
    if len(classes)<2 or set(classes)!=known: raise ValueError('Training classes differ from known catalog')
    groups=[np.asarray([i for i,r in enumerate(records) if r['sku']==sku]) for sku in classes]
    if any(len(group)<2 for group in groups): raise ValueError('Insufficient positive examples')
    torch.manual_seed(seed); rng=np.random.default_rng(seed)
    model=build_projection().to(device); classifier=torch.nn.Linear(128,len(classes),bias=False).to(device)
    optimizer=torch.optim.AdamW(list(model.parameters())+list(classifier.parameters()),lr=1e-3,weight_decay=1e-4)
    data=torch.from_numpy(values).to(device)
    per_step=min(16,len(classes)); per_class=8
    steps=max(1,len(values)//(per_step*per_class)); saved={}; history=[]; start=time.perf_counter()
    for epoch in range(1,epochs+1):
        total=0.; model.train()
        for _ in range(steps):
            selected=rng.choice(len(classes),per_step,replace=False)
            indices=np.concatenate([rng.choice(groups[c],per_class,replace=len(groups[c])<per_class) for c in selected])
            labels=torch.tensor(np.repeat(selected,per_class),device=device,dtype=torch.long)
            features=torch.nn.functional.normalize(model(data[indices]),dim=1)
            logits=20*(features@torch.nn.functional.normalize(classifier.weight,dim=1).T)
            loss=torch.nn.functional.cross_entropy(logits,labels)+.5*supervised_contrastive_loss(features,labels)
            if not torch.isfinite(loss): raise ValueError('Nonfinite projection loss')
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step(); total+=float(loss.detach())
        history.append({'epoch':epoch,'loss':total/steps})
        if epoch in checkpoints: saved[epoch]={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        print('HEAD_EPOCH',epoch,round(total/steps,4),flush=True)
    if device.startswith('cuda'): torch.cuda.synchronize()
    training={'classes':classes,'rows':len(records),'epochs':epochs,'steps_per_epoch':steps,'seed':seed,
        'optimizer':'AdamW','lr':1e-3,'weight_decay':1e-4,'loss':'cosine classifier CE + 0.5 supervised contrastive',
        'cosine_classifier_scale':20,'contrastive_temperature':.07,'class_balanced_batch':[per_step,per_class],
        'history':history,'seconds':time.perf_counter()-start,'frozen_base':True,'fit_split':'official training exemplars only'}
    return saved,training


def select_validation_candidate(rows,names):
    """Operating targets are mandatory; ties favor smaller unadapted galleries."""
    eligible=[]
    for name in names:
        row=rows[name]; calibration=row['calibration']; m=calibration['validation']; targets=calibration['targets']
        if not calibration['policy']['reject_all'] and (
                m['accepted_known_precision'] is None or
                m['accepted_known_precision']<targets['min_accepted_known_precision'] or
                m['unknown_false_accept']>targets['max_unknown_false_accept']):
            continue
        eligible.append(name)
    if not eligible: raise ValueError('No valid validation candidate')
    def objective(name):
        row=rows[name]; m=row['calibration']['validation']
        return (m['correct_known_coverage'] or 0,m['accepted_known_precision'] or 0,
                -row['open_references'],row['projection_epoch'] is None)
    return max(eligible,key=objective)
