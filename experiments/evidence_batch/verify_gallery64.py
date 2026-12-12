"""Locally replay the selected larger-gallery result, without selecting on test."""
import json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from experiments.end_to_end.photo_video import ROOT,read,file_sha
from shelf_audit.image_evaluation import evaluate_scenes
OUT=ROOT/'runs/evidence-batch-v1/kaggle64-download/artifacts'
def main():
 results=read(OUT/'results.json');selection=read(OUT/'selection.json');meta=read(OUT/'gallery64/gallery.json')
 if file_sha(OUT/'gallery64/gallery.npz')!=results['gallery_sha256'] or meta['sha256']!=results['gallery_sha256']:raise ValueError('Gallery digest mismatch')
 old=read(ROOT/'runs/sku-adaptation/artifacts/gallery_open/gallery.json')
 if meta['encoder_id']!=old['encoder_id']:raise ValueError('Encoder changed')
 if meta['records'][:len(old['records'])]!=old['records']:raise ValueError('Original gallery no longer nested')
 originals=defaultdict(set);rotations=defaultdict(set)
 for r in meta['records']:
  if r['split']!='train':raise ValueError('Non-train reference')
  originals[r['sku']].add(r['image']);rotations[(r['sku'],r['image'])].add(r['rotation_degrees'])
 if len(originals)!=160 or set(map(len,originals.values()))!={64} or any(angles!={0,90,180,270} for angles in rotations.values()):raise ValueError('Expected64 original train photos x4 per known SKU')
 if len(read(OUT/'new_source_image_hashes.json'))!=5120:raise ValueError('New reference provenance missing')
 candidates=read(OUT/'validation_sweep.json');eligible=[r for r in candidates if r['precision']>=.95 and r['unknown_false_accept_per_truth']<=.05]
 winner=sorted(eligible,key=lambda r:(-r['recall'],-r['precision'],r['gallery']!='all32',r['query']!='tight',r['gallery'],r['confidence'],r['threshold'],r['margin']))[0]
 if winner!=selection['winner'] or winner!=results['winner'] or not selection['test_not_loaded_yet']:raise ValueError('Validation selection differs')
 with np.load(OUT/'gallery64/gallery.npz') as f:refs=f['embeddings'];skus=f['skus']
 if winner['gallery']=='all32':refs=refs[:20480];skus=skus[:20480]
 refs=refs/np.linalg.norm(refs,axis=1,keepdims=True);classes=sorted(set(skus))
 with np.load(ROOT/'runs/fresh-adaptive/artifacts/test_feature_views.npz') as f:views=f['adapted']
 q=views[:,0] if winner['query']=='tight' else (views/np.linalg.norm(views,axis=2,keepdims=True)).mean(1)
 q=q/np.linalg.norm(q,axis=1,keepdims=True);scores=np.empty((len(q),len(classes)),np.float32)
 for start in range(0,len(q),128):
  for i,c in enumerate(classes):
   dots=np.clip(q[start:start+128]@refs[skus==c].T,-1,1)
   scores[start:start+128,i]=np.sort(dots,axis=1)[:,-3:].mean(1) if winner['gallery']=='top3mean64' else dots.max(1)
 scenes=[];at=0;max_error=0.
 saved=read(OUT/'test_scenes.json');original=read(ROOT/'runs/fresh-adaptive/artifacts/test_geometry.json')
 for scene,expected in zip(original,saved):
  if scene['truth']!=expected['truth'] or scene['source_image_sha256']!=expected['source_image_sha256']:raise ValueError('Query source truth/hash changed')
  preds=[]
  for p,e in zip(scene['predictions'],expected['predictions']):
   values=scores[at];order=np.argsort(-values,kind='stable');best=float(values[order[0]]);gap=best-float(values[order[1]])
   decision=classes[order[0]] if best>=winner['threshold'] and gap>=winner['margin'] else None
   if decision!=e['sku']:raise ValueError('Accepted/rejected naming differs')
   max_error=max(max_error,abs(best-e['similarity']),abs(gap-e['margin']))
   preds.append(dict(p,sku=decision,candidates=[(classes[i],float(values[i])) for i in order[:5]],similarity=best,margin=gap));at+=1
  scenes.append(dict(scene,predictions=preds))
 if at!=len(q) or max_error>1e-5:raise ValueError('Feature length/score tolerance exceeded')
 manifest=read(ROOT/'runs/fresh-adaptive/artifacts/fresh_manifest.json');evaluation=evaluate_scenes(scenes,manifest['known'],manifest['unknown_test'],winner['confidence'])
 if evaluation['counts']!=results['test']['counts']:raise ValueError('Paired counts mismatch')
 report={'status':'PASS','validation_candidates':len(candidates),'original_photos_per_sku':64,'rotations_per_photo':4,'new_train_photos':5120,'new_query_photos':0,'gallery_rows':len(meta['records']),'recomputed_counts':evaluation['counts'],'max_score_replay_error':max_error,'precision_at_least_95':evaluation['metrics']['accepted_identity_precision']>=.95,'not_fresh_blind_test':True}
 (OUT/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
