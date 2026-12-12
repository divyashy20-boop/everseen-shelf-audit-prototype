import os,sys,subprocess,shutil,time,traceback,importlib.metadata
from datetime import datetime,timezone
ROOT=Path('/kaggle/working'); ART=ROOT/'artifacts'; ART.mkdir(exist_ok=True)
os.environ['RF_HOME']=str(ROOT/'model-cache')
def save(name,value):
 target=ART/name; target.parent.mkdir(parents=True,exist_ok=True)
 target.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
def locate(name):
 return sorted({p.parent for prefix in ('*/','datasets/*/*/','notebooks/*/*/','kernels/*/*/') for p in Path('/kaggle/input').glob(prefix+name)})
def pooled(features):
 return np.stack([aggregate_features(row) for row in features])
def scenes_ranked(scenes,rankings,routes=None):
 result=[]; at=0
 for scene in scenes:
  rows=[]
  for pred in scene['predictions']:
   row=dict(pred,**SKUGallery.decide(rankings[at],{'threshold':-1,'margin':0}))
   if routes is not None: row['recognition_route']=routes[at]
   rows.append(row); at+=1
  result.append(dict(scene,predictions=rows))
 if at!=len(rankings): raise ValueError('Rank/geometry count mismatch')
 return result
def apply_gate(scenes,policy):
 return [dict(s,predictions=[decide_identity(r,policy) for r in s['predictions']]) for s in scenes]
def routed_scenes(scenes,tight,rotated,router):
 flat=[p for s in scenes_ranked(scenes,tight) for p in s['predictions']]
 routes=[route_record(p,router) for p in flat]
 ranks=[rotated[i] if route=='extra_rotations' else tight[i] for i,route in enumerate(routes)]
 return scenes_ranked(scenes,ranks,routes),1+3*routes.count('extra_rotations')/len(routes)
def dhash(image):
 gray=np.asarray(image.convert('L').resize((9,8),Image.Resampling.BILINEAR))
 return sum(int(bit)<<i for i,bit in enumerate((gray[:,1:]>gray[:,:-1]).flatten()))
def run():
 global np,Image
 import numpy as np,torch,torchvision
 from PIL import Image
 if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
 data=locate('instances_train2019.json'); det=locate('artifacts/checkpoint.json'); sku=locate('artifacts/encoder/adapter.json')
 if any(len(x)!=1 for x in (data,det,sku)): raise ValueError('Expected pinned dataset and model inputs')
 dataset=data[0]; detector_root=det[0]; previous=sku[0].parent
 for split,pin in PINS.items():
  if file_sha(dataset/f'instances_{split}2019.json')!=pin: raise ValueError('Annotation source mismatch')
 if file_sha(detector_root/'detector_research.pth')!=MODEL_PINS['detector_sha256']: raise ValueError('Detector mismatch')
 old=json.loads((previous/'data_manifest.json').read_text())
 if any(old[k]!=FRESH[k] for k in ('known','unknown_validation','unknown_test')): raise ValueError('Catalog split differs')
 save('fresh_manifest.json',FRESH); save('protocol.json',PROTOCOL)
 # Identity audit does not use test predictions or labels for selection.
 old_hashes=json.loads((previous/'cached_query_source_hashes.json').read_text())
 old_sha=set(old_hashes.values())|set(json.loads((previous/'source_image_hashes.json').read_text()).values())
 old_visual=[]; pixel_hashes=set()
 for split,key in [('val','validation'),('test','test')]:
  for scene in old[key+'_scenes']:
   path=dataset/'retail_product_checkout'/f'{split}2019'/scene['file_name']
   with Image.open(path) as handle: image=handle.convert('RGB')
   old_visual.append((split+'/'+scene['file_name'],dhash(image)))
   pixel_hashes.add(hashlib.sha256(image.tobytes()).hexdigest())
 audit={'exact_byte_overlap':[],'exact_pixel_overlap':[],'near_dhash_pairs':[],'scope':'360 fresh vs 360 previous scenes; within fresh exact/pixel overlap. dHash<=4 heuristic only, not a semantic/encoder-pretraining leakage guarantee.'}
 fresh_shas={}; fresh_pixels={}; original_hashes={}
 for split,key in [('val','validation'),('test','test')]:
  for scene in FRESH[key+'_scenes']:
   name=scene['file_name']; path=dataset/'retail_product_checkout'/f'{split}2019'/name
   sha=file_sha(path); identity=split+'/'+name
   if sha in old_sha or sha in fresh_shas: audit['exact_byte_overlap'].append(identity)
   fresh_shas[sha]=identity; original_hashes[identity]=sha
   with Image.open(path) as handle: image=handle.convert('RGB')
   pix=hashlib.sha256(image.tobytes()).hexdigest()
   if pix in pixel_hashes or pix in fresh_pixels: audit['exact_pixel_overlap'].append(identity)
   fresh_pixels[pix]=identity; h=dhash(image)
   near=[(previous_name,(h^previous_hash).bit_count()) for previous_name,previous_hash in old_visual if (h^previous_hash).bit_count()<=4]
   audit['near_dhash_pairs'].extend({'fresh':identity,'previous':n,'hamming':distance} for n,distance in near)
 save('leakage_audit.json',audit); save('source_image_hashes.json',original_hashes)
 if audit['exact_byte_overlap'] or audit['exact_pixel_overlap']: raise ValueError('Fresh cohort exact photo overlap; abort without test selection')
 print('COHORT_AUDIT_COMPLETE',json.dumps({k:len(v) for k,v in audit.items() if isinstance(v,list)}),flush=True)
 constraints=ROOT/'constraints.txt'; constraints.write_text(f'torch=={torch.__version__}\ntorchvision=={torchvision.__version__}\n')
 subprocess.run([sys.executable,'-m','pip','install','-q','-c',str(constraints),'rfdetr[train]==1.11.1'],check=True,timeout=900)
 working=ROOT/'encoder'; shutil.copytree(previous/'encoder',working,ignore=shutil.ignore_patterns('.source-cache'))
 encoder=load_sku_encoder(working); gallery,meta=SKUGallery.load(previous/'gallery_open',encoder.encoder_id)
 if encoder.encoder_id!=MODEL_PINS['sku_encoder_id'] or meta['sha256']!=MODEL_PINS['gallery_sha256']: raise ValueError('Encoder/gallery mismatch')
 detector=RFDETRDetector(detector_root/'detector_research.pth',detector_root/'checkpoint.json',.2)
 torch.set_float32_matmul_precision('highest'); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
 examples=[]
 def collect(key):
  split='val' if key=='validation' else 'test'; grouped={s['id']:[] for s in FRESH[key+'_scenes']}
  for ann in FRESH[key+'_annotations']: grouped[ann['image_id']].append(ann)
  scenes=[]; features=[]; exported=set(); started=time.perf_counter()
  for number,scene in enumerate(FRESH[key+'_scenes']):
   path=dataset/'retail_product_checkout'/f'{split}2019'/scene['file_name']
   with Image.open(path) as handle: image=handle.convert('RGB')
   if image.size!=(scene['width'],scene['height']): raise ValueError('Photo size differs')
   detections=detector.detect(np.array(image,copy=True)); boxes=[{'bbox':list(d.bbox),'confidence':d.confidence} for d in detections]
   preds,removed=suppress_predictions(boxes,PROTOCOL['geometry']); queries=[]
   for pred in preds:
    views,metadata=query_views(image,pred['bbox'],'rotations4'); queries.extend(views); pred['query_view_metadata']=metadata
   if queries:
    rows=np.concatenate([encoder.encode(queries[a:a+32]) for a in range(0,len(queries),32)])
    features.append(rows.reshape(len(preds),4,128))
   truth=[]
   for ann in grouped[scene['id']]:
    x,y,w,h=ann['bbox']; truth.append({'annotation_id':ann['id'],'sku':f'rpc:{ann["category_id"]}',
     'source_bbox_xywh':ann['bbox'],'bbox':[x/image.width,y/image.height,(x+w)/image.width,(y+h)/image.height]})
   record={'image':scene['file_name'],'image_id':scene['id'],'split':key,'level':scene['level'],'width':image.width,'height':image.height,
    'source_image_sha256':original_hashes[f'{split}/{scene["file_name"]}'],'truth':truth,'predictions':preds,'suppressed_predictions':removed,'raw_detector_predictions':boxes}
   scenes.append(record)
   if scene['level'] not in exported:
    exported.add(scene['level']); name=f'{key}_{scene["level"]}.jpg'; target=ART/'examples'/name; target.parent.mkdir(exist_ok=True); shutil.copyfile(path,target)
    examples.append({'file':name,'sha256':file_sha(target),'scene':record})
   if (number+1)%30==0: print('FRESH_SCENES',key,number+1,flush=True)
  values=np.concatenate(features); np.savez_compressed(ART/f'{key}_feature_views.npz',adapted=values)
  save(f'{key}_geometry.json',scenes)
  return scenes,values,time.perf_counter()-started
 validation,views,val_seconds=collect('validation'); tight=gallery.rank(views[:,0]); rotated=gallery.rank(pooled(views))
 comparisons={}; best=None
 for i,router in enumerate(ROUTERS):
  scenes,mean_views=routed_scenes(validation,tight,rotated,router)
  calibration=calibrate_scene_identity(scenes,FRESH['known'],FRESH['unknown_validation'],IDENTITIES)
  comparisons[str(i)]={'split':'validation','router':router,'mean_views':mean_views,'calibration':calibration}
  winner=calibration['winner']
  if winner and mean_views<=PROTOCOL['maximum_mean_views']:
   summary=winner['summary']; key=(summary['correct_known_identity_recall'],summary['accepted_identity_precision'],-mean_views,-i)
   if best is None or key>best[0]: best=(key,i,router,winner['policy'])
  print('ROUTER_CALIBRATED',i,'mean_views',round(mean_views,3),'winner',None if not winner else winner['summary'],flush=True)
 save('validation_comparison.json',comparisons)
 if best is None:
  index=0; router=ROUTERS[0]; identity={'min_detector_confidence':.3,'sku_policy':{'threshold':1,'margin':2,'reject_all':True}}
  status='No feasible validation router: reject-all research fallback'
 else: _,index,router,identity=best; status='Validation quality and view-budget targets satisfied'
 selection={'schema_version':1,'selected':f'adaptive_router_{index}','query_method':'adaptive_rotations','router':router,
  'identity':identity,'geometry':PROTOCOL['geometry'],'source_pins':MODEL_PINS,'selected_before_test':True,'status':status,
  'selected_at_utc':datetime.now(timezone.utc).isoformat(),'manifest_sha256':file_sha(ART/'fresh_manifest.json'),
  'protocol_sha256':file_sha(ART/'protocol.json'),'validation_comparison_sha256':file_sha(ART/'validation_comparison.json')}
 save('selection.json',selection); print('SELECTION_FROZEN',json.dumps(selection),flush=True)
 # Declared frozen baselines are controls; no candidate or policy changes after this point.
 test,test_views,test_seconds=collect('test')
 results={}
 for key,scenes,features in [('validation',validation,views),('test',test,test_views)]:
  tight=gallery.rank(features[:,0]); rotated=gallery.rank(pooled(features)); adaptive,mean_views=routed_scenes(scenes,tight,rotated,router)
  selected=apply_gate(adaptive,identity); save(f'{key}_scenes.json',selected)
  unknown=FRESH['unknown_validation' if key=='validation' else 'unknown_test']
  results[key]={'adaptive':evaluate_scenes(selected,FRESH['known'],unknown,.2),
   'frozen_tight':evaluate_scenes(apply_gate(scenes_ranked(scenes,tight),PROTOCOL['reference_policy']),FRESH['known'],unknown,.2),
   'frozen_rotations4':evaluate_scenes(apply_gate(scenes_ranked(scenes,rotated),PROTOCOL['reference_policy']),FRESH['known'],unknown,.2),
   'mean_encoder_views_per_product':mean_views,'encoder_work_reduction_vs_four_views':1-mean_views/4,
   'routed_products':sum(r['recognition_route']=='extra_rotations' for s in selected for r in s['predictions']),
   'by_level':{level:evaluate_scenes([s for s in selected if s['level']==level],FRESH['known'],unknown,.2) for level in ('easy','medium','hard')}}
 output={'status':'completed','selection_sha256':file_sha(ART/'selection.json'),'selection_status':status,'results':results,
  'gpu':torch.cuda.get_device_name(),'torch':torch.__version__,'rfdetr':importlib.metadata.version('rfdetr'),
  'collection_seconds':{'validation':val_seconds,'test':test_seconds},'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
  'latency_note':'Feature collection encodes all four views for auditable controls; routed mean views are work counts, not measured adaptive wall time. Separate runtime benchmark required.',
  'precision':{'matmul':torch.get_float32_matmul_precision(),'matmul_tf32':torch.backends.cuda.matmul.allow_tf32,'cudnn_tf32':torch.backends.cudnn.allow_tf32},
  'operational_alerts':False,'new_fitting':False,'scope':PROTOCOL['freshness']}
 save('results.json',output); save('examples.json',examples)
 print('EXPERIMENT_COMPLETE',json.dumps(output),flush=True)
try: run()
except Exception as error:
 save('failure.json',{'type':type(error).__name__,'message':str(error),'traceback':traceback.format_exc()}); raise
