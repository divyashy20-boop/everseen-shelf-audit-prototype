"""Predeclared gallery/metric-head comparison, with validation-only selection."""
import shutil
import os
import time
import traceback

ROOT=Path('/kaggle/working'); ART=ROOT/'artifacts'; ART.mkdir(exist_ok=True)
os.environ['CUDA_VISIBLE_DEVICES']='0'


def save(name,value):
    path=ART/name; path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2),encoding='utf-8')


def copy_base(source,target):
    target.mkdir(parents=True,exist_ok=True)
    for name in ('encoder.json','dinov2-source.zip','dinov2.pth'): shutil.copyfile(source/name,target/name)


def run():
    import numpy as np
    import torch
    from PIL import Image
    if not torch.cuda.is_available(): raise RuntimeError('One GPU required')
    # Limit discovery depth: never walk the 80,000+ mounted JPEG files.
    data_roots=sorted({p.parent for pattern in ('*/instances_train2019.json','datasets/*/*/instances_train2019.json')
                      for p in Path('/kaggle/input').glob(pattern)
                      if (p.parent/'retail_product_checkout/train2019').is_dir()})
    old_roots=sorted({p.parent.parent for pattern in ('*/artifacts/encoder/encoder.json','notebooks/*/*/artifacts/encoder/encoder.json','kernels/*/*/artifacts/encoder/encoder.json')
                     for p in Path('/kaggle/input').glob(pattern)})
    print('INPUT_ROOTS',list(map(str,data_roots)),list(map(str,old_roots)),flush=True)
    if len(data_roots)!=1 or len(old_roots)!=1: raise ValueError('Expected one RPC dataset and one saved baseline')
    data_root=data_roots[0]; previous=old_roots[0]
    original=json.loads((previous/'data_manifest.json').read_text())
    old_image_hashes=json.loads((previous/'source_image_hashes.json').read_text())
    manifest=prepare_rpc(data_root,PINS,references=32)
    if any(manifest[k]!=original[k] for k in ('known','unknown_validation','unknown_test','validation','test')):
        raise ValueError('Frozen catalog/query membership changed')
    for sku in sorted(manifest['category_names']):
        first=[r for r in manifest['gallery'] if r['sku']==sku][:5]
        if first!=[r for r in original['gallery'] if r['sku']==sku]: raise ValueError('Five-reference baseline not nested in expanded gallery')
    known=set(manifest['known']); save('data_manifest.json',manifest)
    def verify_cached_images(key):
        for record in {r['image']:r for r in manifest[key]}.values():
            identity=f'{record["split"]}/{record["image"]}'
            path=data_root/'retail_product_checkout'/f'{record["split"]}2019'/record['image']
            if file_sha(path)!=old_image_hashes[identity]: raise ValueError('Cached-query source image changed')
    verify_cached_images('validation')
    protocol={'seed':42,'source':'official RPC splits and previous frozen query cohort',
        'candidates':['baseline_5','references_32','references_32_rotations','projection_epoch_5','projection_epoch_10','projection_epoch_20'],
        'reference_rotations':[0,90,180,270],'learned_head':SPEC,'head_epochs':[5,10,20],
        'training':'only official train exemplars of 160 known classes; CE + 0.5 supervised contrastive; frozen DINOv2',
        'fit_validation':False,'unknown_training_classes':0,'selection':'highest correct-known validation coverage under fixed precision>=.95 and unknown FAR<=.05; ties prefer precision, smaller gallery, no projection',
        'targets_are':'engineering operating targets, not business requirements',
        'test_rule':'one selected candidate only, after selection.json saved; cached test features remain unloaded until then',
        'limitations':'Bounded oracle-crop research; repeated public test cohort already used by baseline; not a new blind test or deployment validation'}
    save('protocol.json',protocol)
    working_base=ROOT/'base-encoder'; copy_base(previous/'encoder',working_base)
    encoder=DINOEncoder(working_base)
    expected=json.loads((previous/'encoder/encoder.json').read_text())
    if encoder.encoder_id!=expected['encoder_id']: raise ValueError('Base encoder fingerprint changed')
    with np.load(previous/'embeddings.npz',allow_pickle=False) as data:
        old_refs=data['gallery']; validation=data['validation']  # Test remains unloaded.
    gallery_records=[]; vectors=[]; source_hashes={}; cached_key=None; cached_image=None
    def crop(record):
        nonlocal cached_key,cached_image
        key=(record['split'],record['image'])
        path=data_root/'retail_product_checkout'/f'{record["split"]}2019'/record['image']
        if key!=cached_key:
            with Image.open(path) as handle: cached_image=handle.convert('RGB')
            if cached_image.size!=(record['width'],record['height']): raise ValueError('Crop source dimensions differ')
            cached_key=key; identity=f'{key[0]}/{key[1]}'; source_hashes[identity]=file_sha(path)
            if identity in old_image_hashes and source_hashes[identity]!=old_image_hashes[identity]:
                raise ValueError('Original image changed since baseline')
        return rpc_crop(cached_image,record['bbox'])[0]
    batch=[]; expanded_start=time.perf_counter()
    for index,record in enumerate(manifest['gallery']):
        image=crop(record)
        for degrees,transpose in [(0,None),(90,Image.Transpose.ROTATE_90),(180,Image.Transpose.ROTATE_180),(270,Image.Transpose.ROTATE_270)]:
            gallery_records.append(dict(record,rotation_degrees=degrees))
            batch.append(image if transpose is None else image.transpose(transpose))
            if len(batch)==32:
                vectors.append(encoder.encode(batch)); batch=[]
        if (index+1)%800==0: print('EXPANDED_REFERENCES',index+1,flush=True)
    if batch: vectors.append(encoder.encode(batch))
    reference_vectors=np.concatenate(vectors); encoding_seconds=time.perf_counter()-expanded_start
    plain=np.asarray([r['rotation_degrees']==0 for r in gallery_records])
    save('source_image_hashes.json',source_hashes)
    val_labels=[r['sku'] for r in manifest['validation']]
    candidates={}; details={}
    def evaluate(name,refs,records,queries,encoder_id,head=None):
        full=SKUGallery(refs,[r['sku'] for r in records],encoder_id)
        mask=np.asarray([r['sku'] in known for r in records])
        opened=SKUGallery(refs[mask],[r['sku'] for r in records if r['sku'] in known],encoder_id)
        ranked=opened.rank(queries)
        calibration=calibrate_rejection(ranked,val_labels,known)
        closed_metrics=retrieval_metrics(full.rank(queries),val_labels,full.classes)
        details[name]={'calibration':calibration,'closed_validation':closed_metrics,
                       'open_references':len(opened.skus),'closed_references':len(full.skus),
                       'dimension':refs.shape[1],'projection_epoch':head}
        candidates[name]=(opened,full,records,queries,encoder_id,head)
        print('CANDIDATE',name,json.dumps(details[name]),flush=True)
    evaluate('baseline_5',old_refs,original['gallery'],validation,encoder.encoder_id)
    old_calibration=json.loads((previous/'calibration.json').read_text())
    if details['baseline_5']['calibration']['policy']!=old_calibration['policy']:
        raise ValueError('Baseline operating policy cannot be reproduced')
    evaluate('references_32',reference_vectors[plain],[r for r,p in zip(gallery_records,plain) if p],validation,encoder.encoder_id)
    evaluate('references_32_rotations',reference_vectors,gallery_records,validation,encoder.encoder_id)
    fit_mask=np.asarray([r['sku'] in known for r in gallery_records])
    fitting=[r for r in gallery_records if r['sku'] in known]
    states,training=train_projection(reference_vectors[fit_mask],fitting,known)
    save('head_training.json',training)
    for epoch,state in states.items():
        head_folder=ART/'projections'/f'epoch_{epoch}'
        meta=save_projection(head_folder,state,encoder.encoder_id,known,dict(training,checkpoint_epoch=epoch))
        head,_=load_projection(head_folder,encoder.encoder_id)
        refs=project_vectors(head,reference_vectors); queries=project_vectors(head,validation)
        evaluate(f'projection_epoch_{epoch}',refs,gallery_records,queries,meta['encoder_id'],epoch)
    selected=select_validation_candidate(details,protocol['candidates'])
    save('validation_comparison.json',details)
    selection={'selected':selected,'selection_metrics':details[selected],
               'baseline_operating_point_reproduced':True,'rule':protocol['selection'],
               'selected_using':'validation only; no candidate test comparisons'}
    save('selection.json',selection); print('SELECTION_FROZEN',selected,flush=True)
    opened,closed,records,_,encoder_id,epoch=candidates[selected]
    policy=details[selected]['calibration']['policy']
    verify_cached_images('test')
    with np.load(previous/'embeddings.npz',allow_pickle=False) as data: test_base=data['test']
    test=test_base
    if epoch is not None:
        head,_=load_projection(ART/'projections'/f'epoch_{epoch}',encoder.encoder_id)
        test=project_vectors(head,test_base)
        encoder_folder=ART/'encoder'; shutil.copytree(ART/'projections'/f'epoch_{epoch}',encoder_folder)
        copy_base(working_base,encoder_folder/'base')
    else: copy_base(working_base,ART/'encoder')
    open_records=[r for r in records if r['sku'] in known]
    opened.save(ART/'gallery_open',open_records,policy)
    closed.save(ART/'gallery_closed',records,{'threshold':-1,'margin':0,'reject_all':False})
    test_labels=[r['sku'] for r in manifest['test']]; ranks=opened.rank(test)
    result={'status':'completed','selected':selected,'encoder_id':encoder_id,'gpu':torch.cuda.get_device_name(),
        'torch':torch.__version__,'open_validation':details[selected]['calibration']['validation'],
        'closed_validation':details[selected]['closed_validation'],
        'open_test':retrieval_metrics(ranks,test_labels,known,policy),
        'closed_test':retrieval_metrics(closed.rank(test),test_labels,closed.classes),
        'open_references':len(opened.skus),'closed_references':len(closed.skus),
        'dimension':opened.embeddings.shape[1],'expanded_encoding_seconds':encoding_seconds,
        'head_training_seconds':training['seconds'],'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
        'oracle_boxes':True,'preprocessing':PREPROCESS,'frozen_test_sha256':file_sha(previous/'embeddings.npz'),
        'limitations':protocol['limitations']}
    decisions=[dict(record,true_sku=record['sku'],**SKUGallery.decide(rank,policy)) for record,rank in zip(manifest['test'],ranks)]
    save('test_decisions.json',decisions)
    result['test_by_level']={level:retrieval_metrics([rank for rank,r in zip(ranks,manifest['test']) if r['level']==level],
        [r['sku'] for r in manifest['test'] if r['level']==level],known,policy) for level in ('easy','medium','hard')}
    examples=ART/'examples'; examples.mkdir(); samples=[]; counts={}
    for record,rank,decision in zip(manifest['test'],ranks,decisions):
        kind='unknown' if record['sku'] not in known else 'accepted_correct' if decision['sku']==record['sku'] else 'wrong_nearest' if rank['ranking'][0]!=record['sku'] else None
        if not kind or counts.get(kind,0)>=4: continue
        counts[kind]=counts.get(kind,0)+1
        name=f'{kind}_{record["annotation_id"]}.png'; crop(record).save(examples/name)
        samples.append({'file':name,'sha256':file_sha(examples/name),'true_sku':record['sku'],'kind':kind,
                        'decision':SKUGallery.decide(rank,policy),'query_record':record})
    np.savez_compressed(ART/'selected_embeddings.npz',validation=candidates[selected][3],test=test)
    save('source_image_hashes.json',source_hashes)
    save('cached_query_source_hashes.json',{k:v for k,v in old_image_hashes.items() if not k.startswith('train/')})
    save('examples.json',samples); save('results.json',result)
    print('EXPERIMENT_COMPLETE',json.dumps(result),flush=True)


try: run()
except Exception as error:
    save('failure.json',{'type':type(error).__name__,'message':str(error),'traceback':traceback.format_exc()})
    raise
