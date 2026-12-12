"""Validation-selected sweep on pinned cached real detector crops. No new data claim."""
import os
os.environ['OPENBLAS_NUM_THREADS']='4'
os.environ['OMP_NUM_THREADS']='4'
import json, hashlib
from pathlib import Path
import numpy as np
from shelf_audit.sku_retrieval import SKUGallery, file_sha
from shelf_audit.image_evaluation import match_predictions, evaluate_scenes
from shelf_audit.sku_query import aggregate_features

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'runs/evidence-batch-v1/naming'
DATA=ROOT/'runs/fresh-adaptive/artifacts'
GALLERY=ROOT/'runs/sku-adaptation/artifacts/gallery_open'
def save(name,value):
 p=OUT/name
 if p.exists(): raise ValueError('Immutable evidence already exists')
 p.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
def read(p): return json.loads(p.read_text())
def scores(features,gallery,mode):
 q=features/np.linalg.norm(features,axis=1,keepdims=True)
 result=np.empty((len(q),len(gallery.classes)),np.float32)
 for c,g in enumerate(gallery.groups):
  refs=gallery.embeddings[g]
  if mode=='first8': refs=refs[:32]
  if mode=='first16': refs=refs[:64]
  values=q@refs.T
  result[:,c]=values.max(1) if mode!='top3mean' else np.partition(values,-3,axis=1)[:,-3:].mean(1)
 return result
def targets(scenes,known,confidence):
 labels=[]; known_truth=0;unknown_truth=0
 for s in scenes:
  known_truth+=sum(t['sku'] in known for t in s['truth'])
  unknown_truth+=sum(t['sku'] not in known for t in s['truth'])
  matches,_=match_predictions(s['predictions'],s['truth'],confidence,.5)
  by={m['prediction']:s['truth'][m['truth']]['sku'] if m['truth'] is not None else '!unmatched' for m in matches}
  labels.extend(by.get(i,'!below') for i in range(len(s['predictions'])))
 return np.asarray(labels),known_truth,unknown_truth
def gate_stats(best,margin,names,labels,kt,ut,threshold,gap):
 accept=(best>=threshold)&(margin>=gap)&(labels!='!below')
 correct=int(((names==labels)&accept).sum()); total=int(accept.sum())
 unknown=int((accept & ~np.isin(labels,list(KNOWN)) & (labels!='!unmatched')).sum())
 return {'correct':correct,'accepted':total,'known_truth':kt,'unknown_truth':ut,
         'precision':correct/total if total else 0.,'recall':correct/kt,
         'unknown_false_accept_per_truth':unknown/ut if ut else None}
def run():
 global KNOWN
 if OUT.exists(): raise ValueError('Fresh output required')
 OUT.mkdir(parents=True)
 manifest=read(DATA/'fresh_manifest.json');KNOWN=set(manifest['known'])
 meta=read(GALLERY/'gallery.json');gallery,_=SKUGallery.load(GALLERY,meta['encoder_id'])
 if not all(r['split']=='train' for r in meta['records']): raise ValueError('Gallery must use training data only')
 protocol={'claim':'Measured cached public-RPC evaluation; previously consumed test cohort, not a new blind benchmark',
 'gallery':'Existing 32 original train photos per SKU, each with 4 rotations; no new photos or encoder training in this sweep',
 'methods':['first8','first16','all32','top3mean'],'queries':['tight','rotations4'],
 'detector_confidences':[.2,.3,.4,.5], 'thresholds':[round(x,3) for x in np.arange(.70,.951,.025)],
 'margins':[0,.025,.05,.075,.1,.125,.15], 'selection':'Maximum validation recall with overall accepted-name precision >=95% and unknown acceptance <=5%; ties precision, fewer views, stable candidate ID. Test loaded only after selection saved.',
 'source_pins':{str(p.relative_to(ROOT)):file_sha(p) for p in [Path(__file__),GALLERY/'gallery.npz',GALLERY/'gallery.json',DATA/'fresh_manifest.json',DATA/'validation_geometry.json',DATA/'validation_feature_views.npz',DATA/'test_geometry.json',DATA/'test_feature_views.npz']}}
 save('protocol.json',protocol)
 val=read(DATA/'validation_geometry.json')
 with np.load(DATA/'validation_feature_views.npz') as f: features=f['adapted']
 all_rows=[]; choices={}
 for query in protocol['queries']:
  q=features[:,0] if query=='tight' else np.stack([aggregate_features(r) for r in features])
  for mode in protocol['methods']:
   sc=scores(q,gallery,mode); order=np.argsort(-sc,axis=1,kind='stable');best=sc[np.arange(len(sc)),order[:,0]]; margin=best-sc[np.arange(len(sc)),order[:,1]]
   names=np.asarray(gallery.classes)[order[:,0]]
   for conf in protocol['detector_confidences']:
    labels,kt,ut=targets(val,KNOWN,conf)
    for threshold in protocol['thresholds']:
     for gap in protocol['margins']:
      row=dict(query=query,gallery=mode,confidence=conf,threshold=threshold,margin=gap,**gate_stats(best,margin,names,labels,kt,ut,threshold,gap))
      all_rows.append(row)
   choices[(query,mode)]=(sc,order)
  print('VALIDATION_QUERY_COMPLETE',query,flush=True)
 eligible=[r for r in all_rows if r['precision']>=.95 and r['unknown_false_accept_per_truth']<=.05]
 if not eligible: save('validation_sweep.json',all_rows);raise ValueError('No >=95% operating point')
 winner=sorted(eligible,key=lambda r:(-r['recall'],-r['precision'],r['query']!='tight',r['gallery'],r['confidence'],r['threshold'],r['margin']))[0]
 save('validation_sweep.json',all_rows);save('selection.json',{'winner':winner,'selected_before_test_read':True,'protocol_sha256':file_sha(OUT/'protocol.json')})
 test=read(DATA/'test_geometry.json')
 with np.load(DATA/'test_feature_views.npz') as f: tf=f['adapted']
 def evaluate(query,mode,conf,threshold,gap):
  q=tf[:,0] if query=='tight' else np.stack([aggregate_features(r) for r in tf])
  sc=scores(q,gallery,mode);order=np.argsort(-sc,axis=1,kind='stable');scenes=[];at=0
  for s in test:
   preds=[]
   for original in s['predictions']:
    row=sc[at]; ids=order[at]; best=float(row[ids[0]]);margin=float(best-row[ids[1]])
    preds.append(dict(original,sku=gallery.classes[ids[0]] if best>=threshold and margin>=gap else None,candidates=[(gallery.classes[i],float(row[i])) for i in ids[:5]],similarity=best,margin=margin));at+=1
   scenes.append(dict(s,predictions=preds))
  return evaluate_scenes(scenes,KNOWN,manifest['unknown_test'],conf)
 selected=evaluate(winner['query'],winner['gallery'],winner['confidence'],winner['threshold'],winner['margin'])
 baseline=evaluate('tight','all32',.3,.85,.05)
 save('results.json',{'scope':protocol['claim'],'winner':winner,'test_selected':selected,'test_baseline':baseline,'test_precision_95_met':selected['metrics']['accepted_identity_precision']>=.95,'selection_sha256':file_sha(OUT/'selection.json'),'gallery_original_photos_per_sku':32,'independent_new_test_photos':0})
 print(json.dumps({'winner':winner,'test':selected['metrics'],'baseline':baseline['metrics']},indent=2),flush=True)
if __name__=='__main__':run()
