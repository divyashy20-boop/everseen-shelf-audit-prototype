"""Frozen detector-crop view comparison; export sufficient features for verification."""
import shutil
import time
import traceback

ROOT=Path('/kaggle/working'); ART=ROOT/'artifacts'; ART.mkdir(exist_ok=True)


def save(name,value):
    target=ART/name; target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')


def locate(name):
    return sorted({p.parent for prefix in ('*/','datasets/*/*/','notebooks/*/*/','kernels/*/*/')
                   for p in Path('/kaggle/input').glob(prefix+name)})


def normalized_mean(values):
    norms=np.linalg.norm(values,axis=-1,keepdims=True)
    if not np.isfinite(values).all() or (norms<=0).any(): raise ValueError('Invalid feature views')
    mean=(values/norms).mean(axis=1); length=np.linalg.norm(mean,axis=1,keepdims=True)
    if (length<=1e-8).any(): raise ValueError('Cancelling feature views')
    return mean/length


def pooled_views(features,method):
    # Feature slots: tight, context10, trim5, tight90, tight180, tight270.
    indexes={'tight':[0],'context10':[1],'rotations4':[0,3,4,5],'scales3':[0,1,2]}[method]
    return normalized_mean(features[:,indexes,:])


def run():
    global np
    import numpy as np
    import torch
    from PIL import Image
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    data=locate('instances_train2019.json'); sku=locate('artifacts/encoder/adapter.json')
    cached=locate('artifacts/validation_scenes.json')
    print('INPUT_ROOTS',list(map(str,data)),list(map(str,sku)),list(map(str,cached)),flush=True)
    if len(data)!=1 or len(sku)!=1 or len(cached)!=1: raise ValueError('Expected original dataset, adapted encoder, frozen scenes')
    dataset=data[0]; previous=sku[0].parent; source=cached[0]
    manifest=json.loads((source/'data_manifest.json').read_text())
    if manifest!=json.loads((previous/'data_manifest.json').read_text()): raise ValueError('Frozen catalog/scene membership differs')
    for split,pin in PINS.items():
        if file_sha(dataset/f'instances_{split}2019.json')!=pin: raise ValueError('Annotation source differs')
    original_result=json.loads((source/'results.json').read_text())
    if {k:original_result[k] for k in SOURCE_MODEL_PINS}!=SOURCE_MODEL_PINS: raise ValueError('Frozen model provenance differs')
    if file_sha(source/'validation_scenes.json')!=SOURCE_SCENE_PINS['validation']: raise ValueError('Validation scene cache differs')
    save('protocol.json',PROTOCOL); save('data_manifest.json',manifest)
    working_base=ROOT/'base-encoder'; working_base.mkdir(exist_ok=True)
    for name in ('encoder.json','dinov2-source.zip','dinov2.pth'):
        shutil.copyfile(previous/'encoder/base'/name,working_base/name)
    base=DINOEncoder(working_base); head,head_meta=load_projection(previous/'encoder',base.encoder_id)
    if head_meta['encoder_id']!=SOURCE_MODEL_PINS['sku_encoder_id']: raise ValueError('Frozen projection differs')
    torch.set_float32_matmul_precision('highest'); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    adapted,adapted_meta=SKUGallery.load(previous/'gallery_open',head_meta['encoder_id'])
    if adapted_meta['sha256']!=SOURCE_MODEL_PINS['gallery_sha256']: raise ValueError('Adapted gallery differs')
    known=set(manifest['known']); records=adapted_meta['records']
    if len(records)!=160*32*4 or any(r['split']!='train' or r['sku'] not in known for r in records):
        raise ValueError('Raw reference rows must be original known training exemplars only')
    previous_train_hashes=json.loads((previous/'source_image_hashes.json').read_text())
    gallery_features=[]; hashes={}; cached_name=None; cached_image=None; batch=[]; start=time.perf_counter()
    for index,record in enumerate(records):
        name=record['image']; path=dataset/'retail_product_checkout/train2019'/name
        if Path(name).name!=name: raise ValueError('Unsafe reference filename')
        if name!=cached_name:
            if file_sha(path)!=previous_train_hashes[f'train/{name}']: raise ValueError('Original reference photo differs')
            hashes[f'train/{name}']=file_sha(path)
            with Image.open(path) as handle: cached_image=handle.convert('RGB')
            if cached_image.size!=(record['width'],record['height']): raise ValueError('Original reference dimensions differ')
            cached_name=name
        crop=rpc_crop(cached_image,record['bbox'])[0]
        rotation=record['rotation_degrees']; transpose={0:None,90:Image.Transpose.ROTATE_90,180:Image.Transpose.ROTATE_180,270:Image.Transpose.ROTATE_270}[rotation]
        batch.append(crop if transpose is None else crop.transpose(transpose))
        if len(batch)==32: gallery_features.append(base.encode(batch)); batch=[]
        if (index+1)%4096==0: print('RAW_REFERENCE_ROWS',index+1,flush=True)
    if batch: gallery_features.append(base.encode(batch))
    references=np.concatenate(gallery_features); gallery_seconds=time.perf_counter()-start
    rebuilt_projection=project_vectors(head,references)
    gallery_drift=float(np.max(np.abs(rebuilt_projection-adapted.embeddings)))
    if gallery_drift>1e-4: raise ValueError('Regenerated reference/projected catalog numeric lineage differs')
    raw=SKUGallery(references,[r['sku'] for r in records],base.encoder_id)
    raw.save(ART/'gallery_base',records,{'threshold':-1,'margin':0,'reject_all':False})
    galleries={'base':raw,'adapted':adapted}
    def collect(split,all_views=True,method='tight',representation='adapted'):
        start=time.perf_counter()
        if file_sha(source/f'{split}_scenes.json')!=SOURCE_SCENE_PINS[split]: raise ValueError('Frozen scene predictions differ')
        scenes=json.loads((source/f'{split}_scenes.json').read_text()); features=[]; exported=[]
        for number,scene in enumerate(scenes):
            name=scene['image']; source_split='val' if split=='validation' else 'test'
            if Path(name).name!=name: raise ValueError('Unsafe scene filename')
            path=dataset/'retail_product_checkout'/f'{source_split}2019'/name
            if file_sha(path)!=scene['source_image_sha256']: raise ValueError('Original scene photo differs')
            hashes[f'{source_split}/{name}']=scene['source_image_sha256']
            with Image.open(path) as handle: image=handle.convert('RGB')
            if image.size!=(scene['width'],scene['height']): raise ValueError('Original scene dimensions differ')
            predictions,removed=suppress_predictions(scene['predictions'],PROTOCOL['geometry'])
            scene_features=[]; view_meta=[]
            for pred in predictions:
                if all_views:
                    tight,rotation_meta=query_views(image,pred['bbox'],'rotations4')
                    scales,scale_meta=query_views(image,pred['bbox'],'scales3')
                    views=[tight[0],scales[1],scales[2],tight[1],tight[2],tight[3]]
                    metadata=[rotation_meta[0],scale_meta[1],scale_meta[2],*rotation_meta[1:]]
                else: views,metadata=query_views(image,pred['bbox'],method)
                scene_features.extend(views); view_meta.append(metadata)
            if predictions:
                rows=np.concatenate([base.encode(scene_features[at:at+32]) for at in range(0,len(scene_features),32)])
                views_per_crop=6 if all_views else len(view_meta[0])
                if not all_views and representation=='adapted': rows=project_vectors(head,rows)
                shaped=rows.reshape(len(predictions),views_per_crop,-1)
                features.append(shaped if all_views else normalized_mean(shaped))
            for pred,metadata in zip(predictions,view_meta): pred['query_view_metadata']=metadata
            exported.append(dict(scene,predictions=predictions,suppressed_predictions=removed))
            if (number+1)%30==0: print('QUERY_SCENES',split,number+1,flush=True)
        if not features: raise ValueError('No query crops')
        return exported,np.concatenate(features),time.perf_counter()-start
    validation,base_features,validation_seconds=collect('validation')
    adapted_features=project_vectors(head,base_features.reshape(-1,384)).reshape(len(base_features),6,128)
    np.savez_compressed(ART/'validation_feature_views.npz',base=base_features)
    save('validation_geometry.json',validation)
    details={}; validation_candidates={}; calibrations={}
    def with_rankings(scenes,rankings):
        result=[]; at=0
        for scene in scenes:
            predictions=[]
            for pred in scene['predictions']:
                decision=SKUGallery.decide(rankings[at],{'threshold':-1,'margin':0,'reject_all':False}); at+=1
                predictions.append(dict(pred,**decision))
            result.append(dict(scene,predictions=predictions))
        if at!=len(rankings): raise ValueError('Feature/ranking geometry count differs')
        return result
    for candidate in CANDIDATES:
        name=candidate['name']; representation=candidate['representation']; method=candidate['query_method']
        features=pooled_views(adapted_features if representation=='adapted' else base_features,method)
        ranked=galleries[representation].rank(features)
        scenes=with_rankings(validation,ranked)
        view_indexes={'tight':[0],'context10':[1],'rotations4':[0,3,4,5],'scales3':[0,1,2]}[method]
        for scene in scenes:
            for pred in scene['predictions']:
                pred['query_view_metadata']=[pred['query_view_metadata'][i] for i in view_indexes]
        calibration=calibrate_scene_identity(scenes,known,manifest['unknown_validation'],IDENTITIES)
        details[name]={'split':'validation','view_count':candidate['view_count'],'candidate':candidate,'calibration':calibration}
        validation_candidates[name]=scenes
        print('CANDIDATE',name,json.dumps(calibration['winner']),flush=True)
    names=[r['name'] for r in CANDIDATES]; selected=choose_recognition_candidate(details,names)
    detail=details[selected]; candidate=detail['candidate']; identity=detail['calibration']['winner']['policy']
    selected_gallery=galleries[candidate['representation']]
    gallery_sha=adapted_meta['sha256'] if candidate['representation']=='adapted' else json.loads((ART/'gallery_base/gallery.json').read_text())['sha256']
    save('validation_comparison.json',details)
    selection={'schema_version':1,'selected':selected,'candidate':candidate,'geometry':PROTOCOL['geometry'],
        'query_method':candidate['query_method'],'identity':identity,'selected_before_test':True,
        'selected_at_utc':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
        'validation_result':detail['calibration']['validation_result'],'source_scene_sha256':SOURCE_SCENE_PINS,
        'source_pins':{'detector_sha256':SOURCE_MODEL_PINS['detector_sha256'],
            'sku_encoder_id':selected_gallery.encoder_id,'gallery_sha256':gallery_sha},
        'validation_comparison_sha256':file_sha(ART/'validation_comparison.json'),'protocol_sha256':file_sha(ART/'protocol.json')}
    save('selection.json',selection); print('SELECTION_FROZEN',selected,flush=True)
    selected_validation=[dict(s,predictions=[decide_identity(r,identity) for r in s['predictions']]) for s in validation_candidates[selected]]
    save('validation_scenes.json',selected_validation)
    # Only the selected representation/view strategy accesses test source photos/features.
    test,test_features,test_seconds=collect('test',False,candidate['query_method'],candidate['representation'])
    np.savez_compressed(ART/'selected_test_embeddings.npz',test=test_features)
    test=with_rankings(test,selected_gallery.rank(test_features))
    selected_test=[dict(s,predictions=[decide_identity(r,identity) for r in s['predictions']]) for s in test]
    save('test_scenes.json',selected_test); save('source_image_hashes.json',hashes)
    output={'status':'completed','selected':selected,'selection_sha256':file_sha(ART/'selection.json'),
        'validation':detail['calibration']['validation_result'],
        'test':evaluate_scenes(selected_test,known,manifest['unknown_test'],.2),
        'by_level':{level:evaluate_scenes([s for s in selected_test if s['level']==level],known,manifest['unknown_test'],.2) for level in ('easy','medium','hard')},
        'gpu':torch.cuda.get_device_name(),'torch':torch.__version__,'new_fitting':False,'detector_inference':False,
        'reference_rows':len(records),'base_encoder_id':base.encoder_id,'adapted_encoder_id':head_meta['encoder_id'],
        'regenerated_projected_gallery_max_abs_difference':gallery_drift,
        'gallery_encoding_seconds':gallery_seconds,'validation_view_encoding_seconds':validation_seconds,
        'selected_test_encoding_seconds':test_seconds,'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
        'precision':{'matmul':torch.get_float32_matmul_precision(),'matmul_tf32':torch.backends.cuda.matmul.allow_tf32,'cudnn_tf32':torch.backends.cudnn.allow_tf32},
        'operational_alerts':False,'scope':PROTOCOL['scope']}
    save('results.json',output); print('EXPERIMENT_COMPLETE',json.dumps(output),flush=True)


try: run()
except Exception as error:
    save('failure.json',{'type':type(error).__name__,'message':str(error),'traceback':traceback.format_exc()})
    raise
