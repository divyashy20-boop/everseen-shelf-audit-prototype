"""Actual adaptive view execution on fresh originals, cloud parity and matched timing."""
import json
from pathlib import Path
from statistics import median
import numpy as np,torch
from PIL import Image
from shelf_audit.image_pipeline import ImagePipeline
from shelf_audit.image_postprocess import load_postprocess_policy,decide_identity
from shelf_audit.adaptive_recognition import adaptive_rank
from shelf_audit.sku_projection import load_sku_encoder
from shelf_audit.sku_retrieval import SKUGallery,file_sha
from shelf_audit.vision import RFDETRDetector
from shelf_audit.domain import iou

def read(path): return json.loads(Path(path).read_text())
def run():
 root=Path('runs/fresh-adaptive/artifacts'); out=Path('runs/fresh-adaptive-local'); out.mkdir(exist_ok=True)
 selection=read(root/'selection.json'); encoder=load_sku_encoder('runs/sku-adaptation/artifacts/encoder','cuda')
 gallery,meta=SKUGallery.load('runs/sku-adaptation/artifacts/gallery_open',encoder.encoder_id)
 checkpoint=Path('runs/resolution-comparison/artifacts/detector_research.pth')
 load_postprocess_policy(root/'selection.json',file_sha(checkpoint),encoder.encoder_id,meta['sha256'],.2)
 detector=RFDETRDetector(checkpoint,'runs/resolution-comparison/artifacts/checkpoint.json',.2,'cuda')
 adaptive=ImagePipeline(detector,encoder,gallery,meta['policy'],postprocess=selection)
 control=dict(selection,query_method='rotations4',identity=read(root/'protocol.json')['reference_policy'])
 four=ImagePipeline(detector,encoder,gallery,meta['policy'],postprocess=control)
 tight=ImagePipeline(detector,encoder,gallery,meta['policy'],postprocess=dict(control,query_method='tight'))
 examples=read(root/'examples.json'); scenes=read(root/'test_scenes.json'); checks=[]; images={}
 for level in ('easy','medium','hard'):
  example=next(r for r in examples if r['file']==f'test_{level}.jpg'); scene=next(s for s in scenes if s['image_id']==example['scene']['image_id'])
  path=root/'examples'/example['file']
  if file_sha(path)!=scene['source_image_sha256']: raise ValueError('Original photo differs')
  with Image.open(path) as handle: image=handle.convert('RGB')
  images[level]=image; ranked,view_count=adaptive_rank(image,scene['predictions'],encoder,gallery,selection['router'])
  decisions=[decide_identity(p,selection['identity']) for p in ranked]
  drift=0
  for a,b in zip(decisions,scene['predictions']):
   if (a['sku'],a['reason'],a['recognition_route'])!=(b['sku'],b['reason'],b['recognition_route']): raise ValueError('Exact-crop adaptive parity differs')
   drift=max(drift,abs(a['similarity']-b['similarity']),abs(a['margin']-b['margin']))
   if drift>.001: raise ValueError('Ranking tolerance exceeded')
  actual=adaptive.predict(image); remaining=set(range(len(scene['predictions'])))
  for a in actual['predictions']:
   best=max(remaining,key=lambda i:iou(a['bbox'],scene['predictions'][i]['bbox'])) if remaining else None
   if best is None or iou(a['bbox'],scene['predictions'][best]['bbox'])<.999: raise ValueError('Local detector geometry differs')
   b=scene['predictions'][best]; remaining.remove(best)
   if (a['sku'],a['reason'],a['recognition_route'])!=(b['sku'],b['reason'],b['recognition_route']): raise ValueError('Full adaptive parity differs')
   # Cloud cache records four counterfactual views; actual runtime keeps just the scheduled metadata.
   expected=b['query_view_metadata'] if b['recognition_route']=='extra_rotations' else b['query_view_metadata'][:1]
   if a['query_view_metadata']!=expected: raise ValueError('Actual view geometry differs')
  if remaining: raise ValueError('Local missing boxes')
  expected_views=len(scene['predictions'])+3*sum(p['recognition_route']=='extra_rotations' for p in scene['predictions'])
  if actual['timing']['encoder_view_count']!=expected_views or view_count!=expected_views: raise ValueError('Actual encoder work differs')
  checks.append({'level':level,'boxes_and_decisions':len(decisions),'encoder_views':view_count,'accepted':sum(p['sku'] is not None for p in decisions),'max_ranking_drift':drift})
  (out/f'test_{level}-pipeline.json').write_text(json.dumps(actual,indent=2))
 image=images['hard']
 for _ in range(5): adaptive.predict(image); four.predict(image); tight.predict(image)
 samples={'adaptive':[],'frozen_rotations4':[],'frozen_tight':[]}; torch.cuda.reset_peak_memory_stats()
 for repeat in range(20):
  items=[('adaptive',adaptive),('frozen_rotations4',four),('frozen_tight',tight)]
  items=items[repeat%3:]+items[:repeat%3]
  if repeat%2: items.reverse()
  for name,pipeline in items: samples[name].append(pipeline.predict(image)['timing'])
 timing={name:{'median_pipeline_ms':median(s['pipeline_ms'] for s in values),'p95_pipeline_ms':float(np.percentile([s['pipeline_ms'] for s in values],95)),
  'crop_count':values[0]['crop_count'],'encoder_view_count':values[0]['encoder_view_count'],'samples':values} for name,values in samples.items()}
 result={'functional_parity_passed':True,'photos':checks,'paired_hard_photo':timing,'selection_sha256':file_sha(root/'selection.json'),
  'gpu':torch.cuda.get_device_name(),'torch':torch.__version__,'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
  'tolerances':{'ranking_abs':.001,'box_iou':.999,'identity_route_and_crop_pixels':'exact'},
  'scope':'Three fresh originals. Five warmups/20 alternating repeats on the same hard photo, FP32 TF32 disabled; excludes image decode/model loading/camera scheduling. No camera capacity guarantee.'}
 (out/'runtime.json').write_text(json.dumps(result,indent=2))
 print(json.dumps(dict(result,paired_hard_photo={k:{a:b for a,b in v.items() if a!='samples'} for k,v in timing.items()}),indent=2))
if __name__=='__main__': run()
