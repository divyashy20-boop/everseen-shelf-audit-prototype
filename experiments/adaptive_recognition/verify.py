"""Replay every validation gate and selected test with pinned independent annotation archives."""
import json,zipfile
from pathlib import Path
import numpy as np
from PIL import Image
from shelf_audit.sku_retrieval import SKUGallery,file_sha
from shelf_audit.sku_query import aggregate_features,query_views
from shelf_audit.image_postprocess import suppress_predictions,decide_identity,load_postprocess_policy
from shelf_audit.image_evaluation import evaluate_scenes,match_predictions
from experiments.image_postprocess.protocol import IDENTITIES
from .protocol import PROTOCOL,ROUTERS
from experiments.image_pipeline.verify_results import compare
ORDER_DISCREPANCIES=[]

def compare_ranked_scenes(actual,expected,label):
 """Preserve strict top-five failures while separately verifying actual decisions."""
 if len(actual)!=len(expected): raise ValueError('Scene count differs')
 maximum=0.
 for a,b in zip(actual,expected):
  compare({k:v for k,v in a.items() if k!='predictions'},{k:v for k,v in b.items() if k!='predictions'},label)
  if len(a['predictions'])!=len(b['predictions']): raise ValueError('Prediction count differs')
  for index,(p,q) in enumerate(zip(a['predictions'],b['predictions'])):
   compare({k:v for k,v in p.items() if k not in ('similarity','margin','candidates')},
           {k:v for k,v in q.items() if k not in ('similarity','margin','candidates')},'exact decision and routing')
   if p['candidates'][0][0]!=q['candidates'][0][0]: raise ValueError('Top-one identity differs')
   if [c[0] for c in p['candidates']]!=[c[0] for c in q['candidates']]:
    ORDER_DISCREPANCIES.append({'split':label,'image':a['image'],'prediction_index':index,
      'local_candidates':p['candidates'],'cloud_candidates':q['candidates'],'sku':p['sku'],'route':p['recognition_route']})
   common=set(dict(p['candidates']))&set(dict(q['candidates']))
   differences=[abs(p[k]-q[k]) for k in ('similarity','margin')]+[abs(dict(p['candidates'])[k]-dict(q['candidates'])[k]) for k in common]
   maximum=max(maximum,*differences)
   if max(differences)>1e-5: raise ValueError('Predeclared numeric ranking tolerance exceeded')
 return maximum

def read(path): return json.loads(Path(path).read_text())
def scenes_ranked(scenes,ranks,routes=None):
 result=[]; at=0
 for scene in scenes:
  rows=[]
  for pred in scene['predictions']:
   row=dict(pred,**SKUGallery.decide(ranks[at],{'threshold':-1,'margin':0}))
   if routes is not None: row['recognition_route']=routes[at]
   rows.append(row); at+=1
  result.append(dict(scene,predictions=rows))
 if at!=len(ranks): raise ValueError('Rank/geometry mismatch')
 return result
def route(tight,rotated,scenes,router):
 # Independent replay of routing comparisons; no labels enter the decision.
 reasons=[]
 for scene in scenes_ranked(scenes,tight):
  for p in scene['predictions']:
   reason=('low_detector_confidence' if p['confidence']<router['min_detector_confidence'] else
           'low_similarity' if p['similarity']<router['low_similarity'] else
           'confident_tight' if p['similarity']>=router['exit_similarity'] and p['margin']>=router['exit_margin'] else 'extra_rotations')
   reasons.append(reason)
 ranks=[rotated[i] if reason=='extra_rotations' else tight[i] for i,reason in enumerate(reasons)]
 return scenes_ranked(scenes,ranks,reasons),1+3*reasons.count('extra_rotations')/len(reasons)
def gate(scenes,identity): return [dict(s,predictions=[decide_identity(p,identity) for p in s['predictions']]) for s in scenes]
def grid(scenes,known):
 # Recompute all grid counts independently of optimized calibration implementation.
 aligned=[]
 for scene in scenes:
  matches,_=match_predictions(scene['predictions'],scene['truth'],.2)
  for match in matches: aligned.append((scene['predictions'][match['prediction']],scene['truth'][match['truth']] if match['truth'] is not None else None))
 known_total=sum(t['sku'] in known for s in scenes for t in s['truth'])
 unknown_total=sum(t is not None and t['sku'] not in known for _,t in aligned)
 rows=[]
 for i,identity in enumerate(IDENTITIES):
  accepted=correct=wrong=unknown=unmatched=0
  for p,t in aligned:
   if p['confidence']<identity['min_detector_confidence'] or p['similarity']<identity['sku_policy']['threshold'] or p['margin']<identity['sku_policy']['margin']: continue
   accepted+=1
   if t is None: unmatched+=1
   elif t['sku'] not in known: unknown+=1
   elif p['candidates'][0][0]==t['sku']: correct+=1
   else: wrong+=1
  summary={'accepted':accepted,'known_correct':correct,'known_wrong':wrong,'unknown_accepted':unknown,'unmatched_accepted':unmatched,
   'correct_known_identity_recall':correct/known_total,'accepted_identity_precision':correct/accepted if accepted else None,
   'matched_all_unknown_false_accept':unknown/unknown_total}
  rows.append({'split':'validation','index':i,'policy':identity,'summary':summary})
 eligible=[r for r in rows if r['summary']['accepted_identity_precision'] is not None and r['summary']['accepted_identity_precision']>=.95 and r['summary']['matched_all_unknown_false_accept']<=.05]
 winner=max(eligible,key=lambda r:(r['summary']['correct_known_identity_recall'],r['summary']['accepted_identity_precision'],-r['index'])) if eligible else None
 return rows,winner

def run():
 root=Path('runs/fresh-adaptive/artifacts'); manifest=read(root/'fresh_manifest.json'); selection=read(root/'selection.json'); result=read(root/'results.json')
 compare(manifest,read('experiments/adaptive_recognition/fresh_manifest.json'),'pre-inference cohort')
 compare(read(root/'protocol.json'),PROTOCOL,'predeclared protocol')
 for filename,key in [('selection.json','selection_sha256')]:
  if file_sha(root/filename)!=result[key]: raise ValueError('Selection hash differs')
 for filename,key in [('fresh_manifest.json','manifest_sha256'),('protocol.json','protocol_sha256'),('validation_comparison.json','validation_comparison_sha256')]:
  if file_sha(root/filename)!=selection[key]: raise ValueError('Selection lineage differs')
 source=read('runs/image-pipeline/artifacts/results.json')
 gallery,meta=SKUGallery.load('runs/sku-adaptation/artifacts/gallery_open',source['sku_encoder_id'])
 load_postprocess_policy(root/'selection.json',source['detector_sha256'],gallery.encoder_id,meta['sha256'],.2)
 if set(gallery.classes)!=set(manifest['known']): raise ValueError('Catalog class pool differs')
 old_shas=set(read('runs/sku-adaptation/artifacts/cached_query_source_hashes.json').values())|set(read('runs/sku-adaptation/artifacts/source_image_hashes.json').values())
 hashes=read(root/'source_image_hashes.json')
 if len(hashes)!=360 or len(set(hashes.values()))!=360 or set(hashes.values())&old_shas: raise ValueError('Fresh exact bytes overlap')
 saved_comparison=read(root/'validation_comparison.json'); best=None; maximum_drift=0; products=0
 for split,key in [('val','validation'),('test','test')]:
  scenes=read(root/f'{key}_geometry.json'); ids={s['image_id'] for s in scenes}
  with zipfile.ZipFile(Path('runs/rpc-source')/f'instances_{split}2019.json.zip') as z: raw=z.read(z.namelist()[0])
  import hashlib
  if hashlib.sha256(raw).hexdigest()!=manifest['annotation_sha256'][split]: raise ValueError('Annotation archive mismatch')
  data=json.loads(raw); annotations=[a for a in data['annotations'] if a['image_id'] in ids]
  compare(annotations,manifest[key+'_annotations'],'all original annotations')
  compare([s['image_id'] for s in scenes],[s['id'] for s in manifest[key+'_scenes']],'ordered cohort')
  for scene,info in zip(scenes,manifest[key+'_scenes']):
   compare((scene['image'],scene['level'],scene['width'],scene['height']),(info['file_name'],info['level'],info['width'],info['height']),'scene metadata')
   if hashes[f'{split}/{scene["image"]}']!=scene['source_image_sha256']: raise ValueError('Original JPEG hash differs')
   truth=[]
   for ann in annotations:
    if ann['image_id']!=scene['image_id']: continue
    x,y,w,h=ann['bbox']; truth.append({'annotation_id':ann['id'],'sku':f'rpc:{ann["category_id"]}','source_bbox_xywh':ann['bbox'],
     'bbox':[x/scene['width'],y/scene['height'],(x+w)/scene['width'],(y+h)/scene['height']]})
   compare(truth,scene['truth'],'full original truth')
   kept,removed=suppress_predictions(scene['raw_detector_predictions'],selection['geometry'])
   compare(removed,scene['suppressed_predictions'],'removed geometry')
   blank=Image.new('RGB',(scene['width'],scene['height']))
   for pred in kept: pred['query_view_metadata']=query_views(blank,pred['bbox'],'rotations4')[1]
   compare(kept,scene['predictions'],'original-coordinate kept views'); products+=len(kept)
  with np.load(root/f'{key}_feature_views.npz',allow_pickle=False) as cache: features=cache['adapted']
  if features.shape!=(sum(len(s['predictions']) for s in scenes),4,128) or not np.isfinite(features).all(): raise ValueError('Feature geometry differs')
  tight=gallery.rank(features[:,0]); rotated=gallery.rank(np.stack([aggregate_features(row) for row in features]))
  if key=='validation':
   for i,router in enumerate(ROUTERS):
    routed,mean=route(tight,rotated,scenes,router); rows,winner=grid(routed,set(manifest['known']))
    detail=saved_comparison[str(i)]; compare(rows,detail['calibration']['rows'],'independent144-gate replay'); compare(winner,detail['calibration']['winner'],'gate winner'); compare(mean,detail['mean_views'],'view counts')
    if winner and mean<=2.5:
     s=winner['summary']; objective=(s['correct_known_identity_recall'],s['accepted_identity_precision'],-mean,-i)
     if best is None or objective>best[0]: best=(objective,i,router,winner['policy'])
   if best:
    compare(selection['router'],best[2],'validation router'); compare(selection['identity'],best[3],'validation gate')
    compare(selection['selected'],f'adaptive_router_{best[1]}','selected name')
   elif not selection['identity']['sku_policy'].get('reject_all'): raise ValueError('Invalid fallback')
  routed,mean=route(tight,rotated,scenes,selection['router']); selected=gate(routed,selection['identity'])
  maximum_drift=max(maximum_drift,compare_ranked_scenes(selected,read(root/f'{key}_scenes.json'),key))
  expected=result['results'][key]; unknown=manifest['unknown_validation' if key=='validation' else 'unknown_test']
  for name,outputs in [('adaptive',selected),('frozen_tight',gate(scenes_ranked(scenes,tight),PROTOCOL['reference_policy'])),('frozen_rotations4',gate(scenes_ranked(scenes,rotated),PROTOCOL['reference_policy']))]:
   compare(evaluate_scenes(outputs,manifest['known'],unknown,.2),expected[name],name+' metrics')
  compare(mean,expected['mean_encoder_views_per_product'],'mean views'); compare(1-mean/4,expected['encoder_work_reduction_vs_four_views'],'work reduction')
  compare(sum(p['recognition_route']=='extra_rotations' for s in selected for p in s['predictions']),expected['routed_products'],'routed products')
  for level in ('easy','medium','hard'): compare(evaluate_scenes([s for s in selected if s['level']==level],manifest['known'],unknown,.2),expected['by_level'][level],'clutter')
 if not selection['selected_before_test']: raise ValueError('Missing selection timing marker')
 for example in read(root/'examples.json'):
  if file_sha(root/'examples'/example['file'])!=example['sha256']: raise ValueError('Example JPEG altered')
 output={'passed':not ORDER_DISCREPANCIES,'functional_verification_passed':True,'strict_top5_ordering_passed':not ORDER_DISCREPANCIES,
  'top5_order_discrepancies':ORDER_DISCREPANCIES,'validation_routers':len(ROUTERS),'gates_per_router':len(IDENTITIES),'scene_truths_verified':360,'query_geometries_verified':products,'all_selected_and_frozen_control_metrics_verified':True,
  'ranking_abs_tolerance':1e-5,'ranking_max_abs_difference':maximum_drift,'exact_identity_rejection_and_route_decisions':True,'fresh_original_annotation_and_selection_pins_verified':True,
  'limitations':'Remote photo pixel/dHash audit is recorded by job; local verification checks byte-hash lineage, six originals and full independent annotation sources. Saved feature-view caches encode all four views for controls; runtime activates routed views only.'}
 (root.parent/'verification.json').write_text(json.dumps(output,indent=2)); print(json.dumps(output,indent=2))
if __name__=='__main__': run()
