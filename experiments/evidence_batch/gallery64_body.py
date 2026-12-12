"""Kaggle execution: add32 original training photos per known SKU to existing32x4 gallery."""
import shutil,time,traceback,os
import numpy as np,torch
from PIL import Image
ART=Path('/kaggle/working/artifacts');ART.mkdir(exist_ok=True)
def save(name,value):
 p=ART/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value,indent=2,allow_nan=False))
def locate(name):
 return sorted({p.parent for prefix in ('*/','datasets/*/*/','notebooks/*/*/','kernels/*/*/') for p in Path('/kaggle/input').glob(prefix+name)})
def run_gallery64():
 global KNOWN
 torch.set_num_threads(4)
 dataset=locate('instances_train2019.json');adapters=locate('artifacts/encoder/adapter.json');fresh=locate('artifacts/fresh_manifest.json')
 if any(len(x)!=1 for x in (dataset,adapters,fresh)):raise ValueError('Expected one pinned dataset, adapted encoder and query-feature source')
 dataset=dataset[0];previous=adapters[0].parent;fresh=fresh[0]
 old=json.loads((previous/'data_manifest.json').read_text());manifest=json.loads((fresh/'fresh_manifest.json').read_text());KNOWN=set(old['known'])
 if manifest['known']!=old['known']:raise ValueError('Catalogue split mismatch')
 new=prepare_rpc(dataset,PINS,references=64)
 if new['known']!=old['known']:raise ValueError('Training membership mismatch')
 records=[r for r in new['gallery'] if r['sku'] in KNOWN]
 original={(r['sku'],r['image']) for r in old['gallery'] if r['sku'] in KNOWN}
 extra=[r for r in records if (r['sku'],r['image']) not in original]
 if len(extra)!=160*32 or any(r['split']!='train' for r in extra):raise ValueError('Expected32 extra train photos per known SKU')
 save('protocol.json',{'claim':'Measured public-RPC gallery expansion on reused official validation/test feature cohort; not fresh blind test',
 'original_gallery_photos_per_sku':32,'expanded_photos_per_sku':64,'rotations_per_photo':4,'new_training_photos':5120,'encoder_retraining':False,
 'fit_data':'Official train exemplars only; held-out from query images/classes. Frozen projection retained.',
 'methods':['all32','all64','top3mean64'],'queries':['tight','rotations4'],'selection':'Validation maximum correct recall with overall name precision>=95% and unknown acceptance per truth<=5%; fewer gallery rows/views win exact ties.',
 'source_pins':{str(p):file_sha(p) for p in [previous/'gallery_open/gallery.npz',previous/'encoder/adapter.json',fresh/'validation_geometry.json',fresh/'test_geometry.json',fresh/'validation_feature_views.npz',fresh/'test_feature_views.npz']}})
 working=Path('/kaggle/working/encoder');shutil.copytree(previous/'encoder',working,ignore=shutil.ignore_patterns('.source-cache'))
 encoder=load_sku_encoder(working);gallery,meta=SKUGallery.load(previous/'gallery_open',encoder.encoder_id)
 batch=[];extra_records=[];vectors=[];hashes={};start=time.perf_counter()
 for index,r in enumerate(extra):
  path=dataset/'retail_product_checkout/train2019'/r['image'];hashes[r['image']]=file_sha(path)
  with Image.open(path) as im:
   if im.size!=(r['width'],r['height']):raise ValueError('Image dimension mismatch')
   crop=rpc_crop(im.convert('RGB'),r['bbox'])[0]
  for angle,transpose in [(0,None),(90,Image.Transpose.ROTATE_90),(180,Image.Transpose.ROTATE_180),(270,Image.Transpose.ROTATE_270)]:
   batch.append(crop if transpose is None else crop.transpose(transpose));extra_records.append(dict(r,rotation_degrees=angle))
   if len(batch)==64:vectors.append(encoder.encode(batch));batch=[]
  if (index+1)%320==0:print('NEW_GALLERY_PHOTOS',index+1,'of',len(extra),flush=True)
 if batch:vectors.append(encoder.encode(batch))
 expanded=SKUGallery(np.concatenate([gallery.embeddings,*vectors]),gallery.skus+[r['sku'] for r in extra_records],gallery.encoder_id)
 expanded.save(ART/'gallery64',meta['records']+extra_records,meta['policy']);save('new_source_image_hashes.json',hashes)
 val=json.loads((fresh/'validation_geometry.json').read_text())
 with np.load(fresh/'validation_feature_views.npz') as f:features=f['adapted']
 candidates=[];galleries={'all32':gallery,'all64':expanded,'top3mean64':expanded}
 for query in ('tight','rotations4'):
  q=features[:,0] if query=='tight' else np.stack([aggregate_features(row) for row in features])
  for method,g in galleries.items():
   sc=scores(q,g,'top3mean' if method=='top3mean64' else 'all32');order=np.argsort(-sc,axis=1,kind='stable');best=sc[np.arange(len(sc)),order[:,0]];margin=best-sc[np.arange(len(sc)),order[:,1]];names=np.asarray(g.classes)[order[:,0]]
   for conf in (.2,.3,.4):
    labels,kt,ut=targets(val,KNOWN,conf)
    for threshold in (.75,.8,.825,.85,.875,.9,.925):
     for gap in (0,.025,.05,.075,.1,.125):
      candidates.append(dict(query=query,gallery=method,confidence=conf,threshold=threshold,margin=gap,**gate_stats(best,margin,names,labels,kt,ut,threshold,gap)))
 save('validation_sweep.json',candidates)
 eligible=[r for r in candidates if r['precision']>=.95 and r['unknown_false_accept_per_truth']<=.05]
 if not eligible:raise ValueError('No95% operating point')
 winner=sorted(eligible,key=lambda r:(-r['recall'],-r['precision'],r['gallery']!='all32',r['query']!='tight',r['gallery'],r['confidence'],r['threshold'],r['margin']))[0]
 save('selection.json',{'winner':winner,'test_not_loaded_yet':True});print('SELECTION_FROZEN',winner,flush=True)
 test=json.loads((fresh/'test_geometry.json').read_text())
 with np.load(fresh/'test_feature_views.npz') as f:features=f['adapted']
 g=galleries[winner['gallery']];q=features[:,0] if winner['query']=='tight' else np.stack([aggregate_features(row) for row in features]);sc=scores(q,g,'top3mean' if winner['gallery']=='top3mean64' else 'all32');order=np.argsort(-sc,axis=1,kind='stable');at=0;scenes=[]
 for s in test:
  preds=[]
  for p in s['predictions']:
   values=sc[at];ids=order[at];best=float(values[ids[0]]);margin=best-float(values[ids[1]])
   preds.append(dict(p,sku=g.classes[ids[0]] if best>=winner['threshold'] and margin>=winner['margin'] else None,candidates=[(g.classes[i],float(values[i])) for i in ids[:5]],similarity=best,margin=margin));at+=1
  scenes.append(dict(s,predictions=preds))
 evaluation=evaluate_scenes(scenes,KNOWN,manifest['unknown_test'],winner['confidence'])
 save('test_scenes.json',scenes);save('results.json',{'winner':winner,'test':evaluation,'encoding_seconds':time.perf_counter()-start,'new_train_images':len(extra),'new_test_images':0,'test_precision_95_met':evaluation['metrics']['accepted_identity_precision']>=.95,'gpu':torch.cuda.get_device_name(),'scope':'Larger multi-view training gallery; query dataset reused, no deployment claim','gallery_sha256':file_sha(ART/'gallery64/gallery.npz')})
 print('DONE',json.dumps(evaluation),flush=True)
try:run_gallery64()
except Exception as error:
 save('failure.json',{'type':type(error).__name__,'error':str(error),'traceback':traceback.format_exc()});raise
