"""Independent chunked per-class dot product/top3 replay of selected naming metrics."""
import json
from pathlib import Path
import numpy as np
from experiments.end_to_end.photo_video import ROOT,read,file_sha
from shelf_audit.image_evaluation import evaluate_scenes
OUT=ROOT/'runs/evidence-batch-v1/naming'
def main():
 protocol=read(OUT/'protocol.json');selection=read(OUT/'selection.json');results=read(OUT/'results.json')
 for name,pin in protocol['source_pins'].items():
  if file_sha(ROOT/name)!=pin:raise ValueError('Source changed: '+name)
 candidates=read(OUT/'validation_sweep.json');eligible=[r for r in candidates if r['precision']>=.95 and r['unknown_false_accept_per_truth']<=.05]
 winner=sorted(eligible,key=lambda r:(-r['recall'],-r['precision'],r['query']!='tight',r['gallery'],r['confidence'],r['threshold'],r['margin']))[0]
 if winner!=selection['winner']:raise ValueError('Selection mismatch')
 with np.load(ROOT/'runs/sku-adaptation/artifacts/gallery_open/gallery.npz') as f:refs=f['embeddings'];skus=f['skus']
 classes=sorted(set(skus));refs=refs/np.linalg.norm(refs,axis=1,keepdims=True)
 with np.load(ROOT/'runs/fresh-adaptive/artifacts/test_feature_views.npz') as f:views=f['adapted']
 if winner['query']=='tight':q=views[:,0]
 else:
  # Equivalent independent mean of individually normalized views then normalization.
  q=(views/np.linalg.norm(views,axis=2,keepdims=True)).mean(1)
 q=q/np.linalg.norm(q,axis=1,keepdims=True);score=np.empty((len(q),len(classes)),np.float32)
 for start in range(0,len(q),128):
  for i,c in enumerate(classes):
   r=refs[skus==c]
   if winner['gallery']=='first8':r=r[:32]
   if winner['gallery']=='first16':r=r[:64]
   dots=np.clip(q[start:start+128]@r.T,-1,1)
   score[start:start+128,i]=np.sort(dots,axis=1)[:,-3:].mean(1) if winner['gallery']=='top3mean' else dots.max(1)
 scenes=[];at=0
 for scene in read(ROOT/'runs/fresh-adaptive/artifacts/test_geometry.json'):
  preds=[]
  for original in scene['predictions']:
   values=score[at];order=sorted(range(len(classes)),key=lambda i:(-values[i],i));best=float(values[order[0]]);margin=best-float(values[order[1]])
   accepted=best>=winner['threshold'] and margin>=winner['margin']
   preds.append(dict(original,sku=classes[order[0]] if accepted else None,candidates=[(classes[i],float(values[i])) for i in order[:5]],similarity=best,margin=margin));at+=1
  scenes.append(dict(scene,predictions=preds))
 manifest=read(ROOT/'runs/fresh-adaptive/artifacts/fresh_manifest.json');metrics=evaluate_scenes(scenes,manifest['known'],manifest['unknown_test'],winner['confidence'])
 if metrics['counts']!=results['test_selected']['counts']:raise ValueError('Recomputed selected test counts differ')
 evidence={'status':'PASS','selected_test_counts_recomputed':True,'source_pins_verified':len(protocol['source_pins']),'validation_candidates':len(candidates),'selected_only_test_evaluation':True,'fresh_blind_test':False,'method':'Independent chunked class dot product, sorted top3 means, ordered candidate gate, original class-independent IoU matching.'}
 (OUT/'verification.json').write_text(json.dumps(evidence,indent=2));print(json.dumps(evidence))
if __name__=='__main__':main()
