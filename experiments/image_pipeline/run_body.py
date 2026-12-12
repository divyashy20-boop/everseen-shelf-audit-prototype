"""Frozen full-image inference; confidence selected before any test inference."""
import importlib.metadata
import os
import shutil
import subprocess
import sys
import time
import traceback

ROOT=Path('/kaggle/working'); ART=ROOT/'artifacts'; ART.mkdir(exist_ok=True)
os.environ['CUDA_VISIBLE_DEVICES']='0'; os.environ['RF_HOME']=str(ROOT/'model_cache')
THRESHOLDS=(.1,.2,.3,.4,.5,.6,.7,.8)


def save(name,value):
    target=ART/name; target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(value,indent=2),encoding='utf-8')


def locate(patterns):
    return sorted({path.parent for pattern in patterns for path in Path('/kaggle/input').glob(pattern)})


def run():
    import numpy as np
    import torch
    import torchvision
    from PIL import Image
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    data=locate(('*/instances_train2019.json','datasets/*/*/instances_train2019.json'))
    det=locate(('*/artifacts/checkpoint.json','notebooks/*/*/artifacts/checkpoint.json','kernels/*/*/artifacts/checkpoint.json'))
    sku=locate(('*/artifacts/encoder/adapter.json','notebooks/*/*/artifacts/encoder/adapter.json','kernels/*/*/artifacts/encoder/adapter.json'))
    print('INPUT_ROOTS',list(map(str,data)),list(map(str,det)),list(map(str,sku)),flush=True)
    if len(data)!=1 or len(det)!=1 or len(sku)!=1: raise ValueError('Expected dataset and two frozen model inputs')
    dataset=data[0]; detector_root=det[0]; previous=sku[0].parent
    manifest=json.loads((previous/'data_manifest.json').read_text())
    for split,pin in PINS.items():
        if file_sha(dataset/f'instances_{split}2019.json')!=pin: raise ValueError('RPC annotation source changed')
    detector_meta=json.loads((detector_root/'checkpoint.json').read_text())
    if detector_meta!=DETECTOR_META: raise ValueError('Frozen detector metadata changed')
    if file_sha(detector_root/'detector_research.pth')!=DETECTOR_META['sha256']:
        raise ValueError('Frozen detector weights changed')
    known=set(manifest['known']); hashes=json.loads((previous/'cached_query_source_hashes.json').read_text())
    gallery_meta=json.loads((previous/'gallery_open/gallery.json').read_text())
    save('protocol.json',{'thresholds':THRESHOLDS,'iou':.5,
        'selection':'maximum class-independent validation detection F1 at IoU .5; ties prefer higher confidence',
        'scenes_per_split':180,'scenes_per_level':60,'detector':DETECTOR_META,'sku_encoder_id':SKU_ENCODER_ID,
        'gallery_sha256':gallery_meta['sha256'],'sku_policy':gallery_meta['policy'],
        'fitting':False,'sku_recalibration':False,'matching':'score-order greedy one-to-one IoU, all 200-class ground-truth objects including both unknown pools; labels never influence geometry matching',
        'identity_success':'both IoU>=.5 match and correct known SKU; all accepted duplicate/background/unknown predictions reduce overall identity precision',
        'test_rule':'save confidence selection before loading cached oracle test features and running test images',
        'limitations':'Repeated public RPC cohort, oracle benchmark used previously; SKU110K-trained detector applied to checkout domain without adaptation; not shelf video or operational event validation'})
    save('data_manifest.json',manifest)
    constraints=ROOT/'constraints.txt'
    constraints.write_text(f'torch=={torch.__version__}\ntorchvision=={torchvision.__version__}\n')
    subprocess.run([sys.executable,'-m','pip','install','-q','-c',str(constraints),'rfdetr[train]==1.11.1'],check=True,timeout=900)
    print('DEPENDENCIES_READY',importlib.metadata.version('rfdetr'),flush=True)
    working_encoder=ROOT/'sku-encoder'
    shutil.copytree(previous/'encoder',working_encoder,ignore=shutil.ignore_patterns('.source-cache'))
    encoder=load_sku_encoder(working_encoder)
    if encoder.encoder_id!=SKU_ENCODER_ID: raise ValueError('Selected SKU fingerprint changed')
    gallery,meta=SKUGallery.load(previous/'gallery_open',encoder.encoder_id)
    detector=RFDETRDetector(detector_root/'detector_research.pth',detector_root/'checkpoint.json',min(THRESHOLDS))
    pipeline=ImagePipeline(detector,encoder,gallery,meta['policy'])
    original_hashes={}; examples=[]
    def load_image(scene,split):
        name=scene['file_name']; path=dataset/'retail_product_checkout'/f'{split}2019'/name
        identity=f'{split}/{name}'; sha=file_sha(path)
        if identity in hashes and sha!=hashes[identity]: raise ValueError('Frozen query photo changed')
        original_hashes[identity]={'sha256':sha,'verified_against_previous':identity in hashes}
        with Image.open(path) as handle: image=handle.convert('RGB')
        if image.size!=(scene['width'],scene['height']): raise ValueError('Original photo dimensions changed')
        return image,path
    def collect(key):
        split='val' if key=='validation' else 'test'
        raw=json.loads((dataset/f'instances_{split}2019.json').read_text())
        scenes=sorted(manifest[f'{key}_scenes'],key=lambda s:s['file_name'])
        if len(scenes)!=180 or any(sum(s['level']==level for s in scenes)!=60 for level in ('easy','medium','hard')):
            raise ValueError('Frozen scene counts changed')
        scene_ids={s['id'] for s in scenes}; grouped={sid:[] for sid in scene_ids}
        annotations={ann['id']:ann for ann in raw['annotations'] if ann['image_id'] in scene_ids}
        for record in manifest[key]:
            ann=annotations[record['annotation_id']]
            if ann['bbox']!=record['bbox'] or ann['image_id']!=record['image_id'] or f'rpc:{ann["category_id"]}'!=record['sku']:
                raise ValueError('Frozen query annotation changed')
        with np.load(previous/'selected_embeddings.npz',allow_pickle=False) as saved:
            features=saved[key]  # Test key is accessed only after selection is saved.
        oracle={record['annotation_id']:SKUGallery.decide(rank,meta['policy'])
                for record,rank in zip(manifest[key],gallery.rank(features))}
        for ann in annotations.values(): grouped[ann['image_id']].append(ann)
        evaluated=[]; exported=set()
        for index,scene in enumerate(scenes):
            image,path=load_image(scene,split)
            if key=='validation' and index==0:
                for _ in range(5): pipeline.predict(image)
            output=pipeline.predict(image)
            ground=[]
            for ann in grouped[scene['id']]:
                x,y,w,h=ann['bbox']; label=f'rpc:{ann["category_id"]}'
                ground.append({'annotation_id':ann['id'],'sku':label,'source_bbox_xywh':ann['bbox'],
                    'bbox':[x/image.width,y/image.height,(x+w)/image.width,(y+h)/image.height],
                    'oracle_sku':oracle.get(ann['id'],{}).get('sku'),
                    'oracle_reason':oracle.get(ann['id'],{}).get('reason'),'oracle_available':ann['id'] in oracle})
            record={'image':scene['file_name'],'image_id':scene['id'],'split':key,'level':scene['level'],
                    'width':image.width,'height':image.height,'source_image_sha256':file_sha(path),
                    'truth':ground,'predictions':output['predictions'],'timing':output['timing']}
            evaluated.append(record)
            if scene['level'] not in exported:
                exported.add(scene['level']); name=f'{key}_{scene["level"]}.jpg'
                target=ART/'examples'/name; target.parent.mkdir(exist_ok=True); shutil.copyfile(path,target)
                examples.append({'file':name,'sha256':file_sha(target),'scene':record})
            if (index+1)%30==0: print('SCENES_COMPLETE',key,index+1,'last_crops',len(output['predictions']),flush=True)
        save(f'{key}_scenes.json',evaluated)
        return evaluated
    validation=collect('validation')
    comparison=[{'split':'validation','threshold':t,'result':evaluate_scenes(validation,known,manifest['unknown_validation'],t)} for t in THRESHOLDS]
    winner=select_detector_threshold(comparison)
    save('validation_comparison.json',comparison)
    selection={'threshold':winner['threshold'],'rule':'validation detection F1@.5; exact ties higher threshold',
               'selected_before_test':True,'validation_result':winner['result'],
               'validation_comparison_sha256':file_sha(ART/'validation_comparison.json')}
    save('selection.json',selection); print('SELECTION_FROZEN',json.dumps(selection),flush=True)
    detector.threshold=winner['threshold']
    test=collect('test')
    selected_validation=winner['result']; selected_test=evaluate_scenes(test,known,manifest['unknown_test'],winner['threshold'])
    timing={}
    for key,scenes in [('validation_floor',validation),('selected_test',test)]:
        timing[key]={metric:{'p50':float(np.median([s['timing'][metric] for s in scenes])),
                            'p95':float(np.percentile([s['timing'][metric] for s in scenes],95))}
                     for metric in ('detector_ms','crop_recognition_ms','pipeline_ms','crop_count')}
    result={'status':'completed','threshold':winner['threshold'],'validation':selected_validation,'test':selected_test,
        'by_level':{key:{level:evaluate_scenes([s for s in scenes if s['level']==level],known,manifest['unknown_validation' if key=='validation' else 'unknown_test'],winner['threshold'])
                        for level in ('easy','medium','hard')} for key,scenes in [('validation',validation),('test',test)]},
        'runtime':timing,'gpu':torch.cuda.get_device_name(),'torch':torch.__version__,
        'rfdetr':importlib.metadata.version('rfdetr'),'sku_encoder_id':encoder.encoder_id,'gallery_sha256':meta['sha256'],
        'detector_sha256':DETECTOR_META['sha256'],'sku_policy':meta['policy'],
        'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
        'latency_includes':'RGB detector preprocessing/inference/output conversion; outward crop creation; PIL SKU preprocessing; encoder/projection/device transfer; exact retrieval/rejection. Excludes JPEG decode, model load and camera scheduling.',
        'validation_timing_floor':min(THRESHOLDS),'test_timing_threshold':winner['threshold'],
        'scene_hashes_verified_against_previous':sum(v['verified_against_previous'] for v in original_hashes.values()),
        'scene_count':len(original_hashes),'operational_alerts':False}
    save('source_image_hashes.json',original_hashes); save('examples.json',examples); save('results.json',result)
    with (ART/'requirements-frozen.txt').open('w') as handle:
        subprocess.run([sys.executable,'-m','pip','freeze'],stdout=handle,check=True)
    print('EXPERIMENT_COMPLETE',json.dumps({k:v for k,v in result.items() if k not in ('by_level','runtime')}),flush=True)


try: run()
except Exception as error:
    save('failure.json',{'type':type(error).__name__,'message':str(error),'traceback':traceback.format_exc()})
    raise
