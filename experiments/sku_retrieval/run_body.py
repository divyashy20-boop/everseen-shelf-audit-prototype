"""Kaggle frozen-encoder retrieval baseline, with oracle crops and separate unknown classes."""
import gc
import shutil
import time
import traceback
import urllib.request
import importlib.metadata
from collections import Counter

ROOT=Path('/kaggle/working'); ART=ROOT/'artifacts'; ART.mkdir(exist_ok=True)
os.environ['CUDA_VISIBLE_DEVICES']='0'
os.environ['TORCH_HOME']=str(ROOT/'torch-cache')


def save(name,value):
    (ART/name).write_text(json.dumps(value,indent=2),encoding='utf-8')


def run():
    import numpy as np
    import torch
    from PIL import Image
    if not torch.cuda.is_available(): raise RuntimeError('GPU required')
    roots=sorted({p.parent for pattern in ('*/instances_train2019.json','datasets/*/*/instances_train2019.json')
                  for p in Path('/kaggle/input').glob(pattern)
                  if (p.parent/'retail_product_checkout/train2019').is_dir()})
    if len(roots)!=1: raise ValueError(f'Expected one author-linked RPC dataset: {roots}')
    root=roots[0]
    manifest=prepare_rpc(root,PINS)
    save('data_manifest.json',manifest)
    save('protocol.json',{'encoder':'frozen DINOv2 ViT-S/14','input':224,'seed':42,
        'references_per_sku':5,'known_skus':160,'validation_unknown_skus':20,'test_unknown_skus':20,
        'scenes_per_level_per_split':60,'oracle_crop_evaluation':True,'fine_tuning':False,
        'selection':'validation only; maximize correct known coverage subject to precision>=.95 and unknown FAR<=.05; reject all if none',
        'preprocessing':PREPROCESS,'source_pin':SOURCE_PIN})
    print('RPC_READY',{k:len(manifest[k]) for k in ('gallery','validation','test')},flush=True)
    encoder_dir=ART/'encoder'; encoder_dir.mkdir()
    def download(url,target):
        with urllib.request.urlopen(url,timeout=60) as response, target.open('wb') as handle:
            shutil.copyfileobj(response,handle)
    download(f'https://codeload.github.com/facebookresearch/dinov2/zip/{SOURCE_PIN["commit"]}',encoder_dir/'dinov2-source.zip')
    download('https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth',encoder_dir/'dinov2.pth')
    meta={'model':'dinov2_vits14','commit':SOURCE_PIN['commit'],'source_sha256':file_sha(encoder_dir/'dinov2-source.zip'),
          'weights_sha256':file_sha(encoder_dir/'dinov2.pth'),'preprocess':PREPROCESS,'dimension':384,
          'code_and_weight_terms':'DINOv2 Apache-2.0; RPC gallery/data CC BY-NC-SA 4.0',
          'weight_url':'https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth'}
    meta['encoder_id']=encoder_fingerprint(meta)
    (encoder_dir/'encoder.json').write_text(json.dumps(meta,indent=2))
    torch.manual_seed(42); torch.cuda.reset_peak_memory_stats()
    encoder=DINOEncoder(encoder_dir,'cuda')
    cache={}; source_hashes={}; timings={}
    def crop(record):
        key=(record['split'],record['image'])
        path=root/'retail_product_checkout'/f'{record["split"]}2019'/record['image']
        if key not in cache:
            cache.clear()
            with Image.open(path) as handle:
                image=handle.convert('RGB')
            if image.size!=(record['width'],record['height']): raise ValueError('RPC image/annotation dimension mismatch')
            cache[key]=image
            source_hashes[f'{key[0]}/{key[1]}']=file_sha(path)
        return rpc_crop(cache[key],record['bbox'])[0]
    def encode(records,name):
        start=time.perf_counter(); parts=[]
        for at in range(0,len(records),32):
            parts.append(encoder.encode([crop(r) for r in records[at:at+32]]))
        torch.cuda.synchronize(); timings[name]=time.perf_counter()-start
        print('ENCODED',name,len(records),round(timings[name],2),flush=True)
        return np.concatenate(parts)
    reference_vectors=encode(manifest['gallery'],'gallery')
    full=SKUGallery(reference_vectors,[r['sku'] for r in manifest['gallery']],encoder.encoder_id)
    mask=np.asarray([r['sku'] in manifest['known'] for r in manifest['gallery']])
    open_records=[r for r in manifest['gallery'] if r['sku'] in manifest['known']]
    opened=SKUGallery(reference_vectors[mask],[r['sku'] for r in open_records],encoder.encoder_id)
    val_vectors=encode(manifest['validation'],'validation')
    val_labels=[r['sku'] for r in manifest['validation']]
    val_rank=opened.rank(val_vectors)
    calibration=calibrate_rejection(val_rank,val_labels,manifest['known'])
    save('calibration.json',calibration)  # Frozen before any test embedding or evaluation.
    print('CALIBRATION',json.dumps(calibration),flush=True)
    opened.save(ART/'gallery_open',open_records,calibration['policy'])
    full.save(ART/'gallery_closed',manifest['gallery'],{'reject_all':False,'threshold':-1,'margin':0})
    test_vectors=encode(manifest['test'],'test')
    test_labels=[r['sku'] for r in manifest['test']]
    test_rank=opened.rank(test_vectors)
    closed_val=full.rank(val_vectors); closed_test=full.rank(test_vectors)
    result={'status':'completed','oracle_boxes':True,'encoder_id':encoder.encoder_id,'gpu':torch.cuda.get_device_name(0),
            'torch':torch.__version__,'gallery_references':len(reference_vectors),'closed_skus':200,'open_skus':160,
            'closed_validation':retrieval_metrics(closed_val,val_labels,full.classes),
            'closed_test':retrieval_metrics(closed_test,test_labels,full.classes),
            'open_validation':retrieval_metrics(val_rank,val_labels,opened.classes,calibration['policy']),
            'open_test':retrieval_metrics(test_rank,test_labels,opened.classes,calibration['policy']),
            'encoding_wall_seconds':timings,'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
            'limitations':'Bounded oracle-crop checkout benchmark; not end-to-end shelf identity, hidden inventory or official full RPC benchmark.'}
    result['test_by_level']={}
    for level in ('easy','medium','hard'):
        indexes=[i for i,r in enumerate(manifest['test']) if r['level']==level]
        result['test_by_level'][level]=retrieval_metrics([test_rank[i] for i in indexes],[test_labels[i] for i in indexes],opened.classes,calibration['policy'])
    np.savez_compressed(ART/'embeddings.npz',gallery=reference_vectors,validation=val_vectors,test=test_vectors)
    decisions=[]
    for record,rank in zip(manifest['test'],test_rank):
        decisions.append({**record,'true_sku':record['sku'],**SKUGallery.decide(rank,calibration['policy'])})
    save('test_decisions.json',decisions)
    save('source_image_hashes.json',source_hashes)
    examples=ART/'examples'; examples.mkdir()
    sample=[]
    buckets={'accepted_correct':[],'wrong_nearest':[],'unknown':[]}
    for i,(r,rank,d) in enumerate(zip(manifest['test'],test_rank,decisions)):
        kind='unknown' if r['sku'] not in opened.classes else 'accepted_correct' if d['sku']==r['sku'] else 'wrong_nearest' if rank['ranking'][0]!=r['sku'] else None
        if kind and len(buckets[kind])<4: buckets[kind].append(i)
    for kind,indices in buckets.items():
        for i in indices:
            r=manifest['test'][i]; rank=test_rank[i]; filename=f'{kind}_{i}.png'
            query=crop(r); query.save(examples/filename)
            predicted=rank['ranking'][0]
            reference=next(x for x in manifest['gallery'] if x['sku']==predicted)
            crop(reference).save(examples/f'reference_{kind}_{i}.png')
            sample.append({'file':filename,'sha256':file_sha(examples/filename),'true_sku':r['sku'],
                           'nearest':predicted,'decision':SKUGallery.decide(rank,calibration['policy']),
                           'kind':kind,'query_record':r})
    save('examples.json',sample); save('results.json',result)
    print('EXPERIMENT_COMPLETE',json.dumps(result),flush=True)


try:
    run()
except Exception as error:
    save('failure.json',{'type':type(error).__name__,'message':str(error),'traceback':traceback.format_exc()})
    raise
