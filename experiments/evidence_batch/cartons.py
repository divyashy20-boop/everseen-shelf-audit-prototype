"""Experimental geometry-only vertical fragment merger; original boxes and failures retained."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from experiments.end_to_end.photo_video import ROOT,MODEL_PATHS,read,file_sha
from shelf_audit.domain import iou
from shelf_audit.image_evaluation import match_predictions
from shelf_audit.image_postprocess import suppress_predictions
OUT=ROOT/'runs/evidence-batch-v1/cartons'
NORMAL=ROOT/'runs/gp180-annotation-normalization-v3'
def save(name,value):
 p=OUT/name
 if p.exists():raise ValueError('Preserve immutable evidence')
 p.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
def merge(predictions,width,height,overlap,gap,protect_full_tall=False):
 records=[{'bbox':list(r['bbox']),'confidence':r['confidence'],'source_indices':[i]} for i,r in enumerate(predictions)]
 # Pixel aspect ratio is required: normalized aspect would distort portrait scenes.
 while True:
  candidates=[]
  for i,a in enumerate(records):
   for j,b in enumerate(records[i+1:],i+1):
    x=np.asarray(a['bbox'])*[width,height,width,height];y=np.asarray(b['bbox'])*[width,height,width,height]
    aw,ah=x[2]-x[0],x[3]-x[1];bw,bh=y[2]-y[0],y[3]-y[1]
    if protect_full_tall and (ah/aw>=1.5 or bh/bw>=1.5):continue
    horizontal=max(0,min(x[2],y[2])-max(x[0],y[0]))/min(aw,bw)
    if horizontal<overlap or min(aw,bw)/max(aw,bw)<.55 or abs((x[0]+x[2]-y[0]-y[2])/2)>.25*min(aw,bw):continue
    vertical=max(x[1],y[1])-min(x[3],y[3])
    if not -.15*min(ah,bh)<=vertical<=gap*min(ah,bh) or iou(a['bbox'],b['bbox'])>.2:continue
    box=[min(a['bbox'][0],b['bbox'][0]),min(a['bbox'][1],b['bbox'][1]),max(a['bbox'][2],b['bbox'][2]),max(a['bbox'][3],b['bbox'][3])]
    aspect=(box[3]-box[1])*height/((box[2]-box[0])*width)
    if not 1.5<=aspect<=6:continue
    if any(k not in (i,j) and iou(box,r['bbox'])>=.5 for k,r in enumerate(records)):continue
    candidates.append((horizontal,-abs(vertical)/min(ah,bh),-i,-j,box))
  if not candidates:break
  _,_,ni,nj,box=max(candidates);i,j=-ni,-nj;a,b=records[i],records[j]
  merged={'bbox':box,'confidence':min(a['confidence'],b['confidence']),'source_indices':a['source_indices']+b['source_indices']}
  records=[r for k,r in enumerate(records) if k not in (i,j)]+[merged]
 return records
def evaluate(preds,truth):
 matches,missed=match_predictions(preds,truth,.2,.5)
 return {'truth':len(truth),'predictions':len(preds),'matched':sum(m['truth'] is not None for m in matches),'missed':len(missed),'recall':sum(m['truth'] is not None for m in matches)/len(truth),'matches':matches}
def prepare():
 if OUT.exists():raise ValueError('Fresh output required')
 OUT.mkdir(parents=True)
 oldcases={'s2_9','s4_46','s3_76'}|{r['case'] for r in read(ROOT/'runs/gp180-cohort-v1/manifest.json')['records']}
 registry=read(NORMAL/'registry.json');eligible=[]
 for r in registry:
  if r['status']!='member_resolved' or r['store'] not in ('3','5') or r['case'] in oldcases:continue
  truth=read(NORMAL/r['truth_path']);tall=sum((a['pixel_xyxy'][3]-a['pixel_xyxy'][1])/(a['pixel_xyxy'][2]-a['pixel_xyxy'][0])>=1.5 for a in truth)
  if tall>=3:eligible.append(dict(r,tall=tall))
 selected=sorted(eligible,key=lambda r:hashlib.sha256(('PS1-carton-heldout-v1:'+r['case']).encode()).hexdigest())[:8]
 if len(selected)<8:raise ValueError('Eight new tall-label scenes needed')
 protocol={'claim':'Measured public-GP180 annotation-relative detection; geometry remedy tuned only on previously consumed s4_46, then frozen before8 new scenes',
 'candidates':[{'overlap':o,'gap':g} for o in (.6,.75,.85) for g in (.15,.35)],'test_cases':selected,'previously_consumed_excluded':sorted(oldcases),'selection':'Maximum IoU>=.5 matched labels on s4_46; ties fewer merged-source groups, stricter overlap, smaller gap',
 'no_neighbour_merge_claim':'Evaluate merged boxes containing multiple source boxes matched to different original labels; reject production promotion on any such merger. This annotation-relative check does not replace human adjudication.',
 'source_pins':{str(p.relative_to(ROOT)):file_sha(p) for p in [Path(__file__),NORMAL/'registry.json',ROOT/'runs/gp180-neural-v1/s4_46/pipeline.json',ROOT/'runs/gp180-neural-v1/s4_46/report.json']}}
 save('protocol.json',protocol)
 p=read(ROOT/'runs/gp180-neural-v1/s4_46/pipeline.json');t=read(ROOT/'runs/gp180-neural-v1/s4_46/report.json')['truth'];rows=[]
 for candidate in protocol['candidates']:
  merged=merge(p['predictions'],p['width'],p['height'],**candidate);m=evaluate(merged,t)
  rows.append(dict(candidate,metrics=m,merged_groups=sum(len(r['source_indices'])>1 for r in merged)))
 winner=sorted(rows,key=lambda r:(-r['metrics']['matched'],r['merged_groups'],-r['overlap'],r['gap']))[0]
 save('calibration.json',{'baseline':evaluate(p['predictions'],t),'candidates':rows})
 save('selection.json',{'selected':winner,'selected_before_new_photo_inference':True})
 # No new GPU workload during stream benchmark. Only source extraction here.
 from experiments.public_retail.fetch_gp180_images import extract_images
 index=read(ROOT/'runs/gp180-source-v1/reference-archive-index.json');members={m['name']:m for m in index['members']}
 archive=ROOT/'runs/gp180-images-v1/Grocery_products.7z'
 if file_sha(archive)!=read(ROOT/'runs/gp180-images-v1/manifest.json')['archive_sha256']:raise ValueError('Archive changed')
 payloads=extract_images(archive,{r['shelf_member']:members[r['shelf_member']] for r in selected},sum(m['uncompressed'] for m in members.values())+1024)
 images=[]
 for r in selected:
  dest=OUT/(r['case']+'.jpg');dest.write_bytes(payloads[r['shelf_member']]);images.append(dict(r,image=dest.name,image_sha256=file_sha(dest)))
 save('images.json',images);print('CARTON_PREPARED',[(r['case'],r['tall']) for r in images], 'selected',winner,flush=True)
def run():
 save('execution-code.json',{'sha256':file_sha(Path(__file__)),'change_after_preparation':'Corrected NMS API method name hard_nms to hard; merger, candidates, selection and image membership unchanged. Original preparation code preserved.'})
 from shelf_audit.vision import RFDETRDetector
 detector=RFDETRDetector(MODEL_PATHS['checkpoint'],MODEL_PATHS['metadata'],.2)
 selected=read(OUT/'selection.json')['selected'];policy={k:selected[k] for k in ('overlap','gap')};rows=[]
 if 'protect_full_tall' in selected:policy['protect_full_tall']=selected['protect_full_tall']
 for r in read(OUT/'images.json'):
  image=Image.open(OUT/r['image']).convert('RGB');w,h=image.size
  ds=detector.detect(np.asarray(image));raw=[{'bbox':list(d.bbox),'confidence':d.confidence} for d in ds]
  preds,_=suppress_predictions(raw,{'method':'hard','iou_threshold':.4,'score_floor':.2})
  truth=[{'annotation_id':a['row'],'sku':a['sku'],'bbox':[a['pixel_xyxy'][i]/(w if i%2==0 else h) for i in range(4)]} for a in read(NORMAL/r['truth_path'])]
  merged=merge(preds,w,h,**policy);before=evaluate(preds,truth);after=evaluate(merged,truth)
  matched={m['prediction']:m['truth'] for m in before['matches'] if m['truth'] is not None};bad=[m['source_indices'] for m in merged if len({matched[i] for i in m['source_indices'] if i in matched})>1]
  row={'case':r['case'],'before':before,'after':after,'neighbour_merge_groups':bad,'original_predictions':preds,'merged_predictions':merged,'truth':truth,'source_sha256':r['image_sha256']};rows.append(row)
  preview=image.copy();preview.thumbnail((1000,1000));draw=ImageDraw.Draw(preview)
  for p in merged:
   b=p['bbox'];draw.rectangle([b[i]*(preview.width if i%2==0 else preview.height) for i in range(4)],outline='lime' if len(p['source_indices'])>1 else 'orange',width=3)
  preview.save(OUT/(r['case']+'-merged.jpg'));print('CARTON_SCENE',r['case'],before['matched'],after['matched'],len(bad),flush=True)
 save('scenes.json',rows);total=sum(r['before']['truth'] for r in rows);before=sum(r['before']['matched'] for r in rows);after=sum(r['after']['matched'] for r in rows);bad=sum(len(r['neighbour_merge_groups']) for r in rows)
 result={'test_scenes':8,'test_truth':total,'before_matched':before,'after_matched':after,'before_recall':before/total,'after_recall':after/total,'neighbour_merge_groups':bad,'production_promoted':False,'scope':'New held-out scenes for this remedy, original partially out-of-image/nonexhaustive author labels retained; no SKU recognition or operational stockout claim','specific_ice_tea_holdout_present':any('SoftDrinks' in a['sku'] for r in rows for a in r['truth']),'selection_sha256':file_sha(OUT/'selection.json')}
 save('results.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','run']);a=p.parse_args();prepare() if a.phase=='prepare' else run()
