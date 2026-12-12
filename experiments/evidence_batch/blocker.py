"""Time-held-out ROI blocker classifier, not a trained hand bounding-box detector."""
import argparse,json,sys,hashlib
from pathlib import Path
import av,numpy as np
from PIL import ImageDraw,Image
from experiments.end_to_end.photo_video import ROOT,MODEL_PATHS,read,file_sha
OUT=ROOT/'runs/evidence-batch-v1/blocker-v2'
SOURCE=ROOT/'runs/physical-lifecycle-sources-v1/mart/original.mp4'
TRACE=ROOT/'runs/judge-fixes-v2/mask-trace.json'
REG=ROOT/'runs/physical-lifecycle-inspection-multi-v5/registration.json'
def save(name,value):
 p=OUT/name
 if p.exists():raise ValueError('Preserve immutable evidence')
 p.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
def prepare():
 if OUT.exists():raise ValueError('Fresh output required')
 OUT.mkdir(parents=True);(OUT/'roi').mkdir()
 trace=read(TRACE);regs={r['sequence']:r for r in read(REG)['frames']};wanted={r['sequence']:r for r in trace}
 save('protocol.json',{'scope':__doc__,'labels':'Existing developer visibility labels from one consumed physical recording; not new independent hand-box annotations',
 'split_seconds':{'train':[0,20],'validation':[23,33],'test':[46,64]},'guard_gaps_seconds_minimum':3,
 'model':'Frozen DINOv2 ViT-S/14 ROI embeddings + trained binary linear head; no bounding-box head training',
 'candidates_l2':[.001,.01,.1],'epochs':600,'thresholds':[.3,.4,.5,.6,.7,.8,.9],
 'selection':'Validation blocked recall maximum subject to zero validation false-blocks; then accuracy and stable parameter order. Freeze head and threshold before test scoring.',
 'baseline_full':'13/38 mask+registration blocked veto; no automatic-clear behavior',
 'production_auto_clear_enabled':False,'source_pins':{str(p.relative_to(ROOT)):file_sha(p) for p in [SOURCE,TRACE,REG,Path(__file__)]}})
 sys.path.insert(0,str(ROOT/'tools/registration-runtime'));import cv2
 rows=[]
 with av.open(str(SOURCE)) as c:
  for seq,frame in enumerate(c.decode(video=0)):
   if seq not in wanted:continue
   record=wanted[seq];t=record['timestamp'];r=regs[seq];valid=r['geometry']['valid'] is True
   split=next((s for s,(a,b) in {'train':(0,20),'validation':(23,33),'test':(46,64)}.items() if a<=t<b),'guard')
   image=frame.to_image().convert('RGB');rgb_sha=hashlib.sha256(image.tobytes()).hexdigest()
   if rgb_sha!=r['rgb_sha256']:raise ValueError('Registration pixel mismatch')
   path=None
   if valid:
    matrix=np.asarray(r['geometry']['original_to_reference']);aligned=Image.fromarray(cv2.warpPerspective(np.asarray(image),matrix,(478,850)))
    path=f'roi/{seq:04d}.png';aligned.crop((55,270,255,495)).save(OUT/path)
   rows.append({'sequence':seq,'timestamp':t,'split':split,'blocked':not record['supplied_truth'],'geometry_valid':valid,'baseline_blocked':record['model_only_visible'] is False,'roi':path,'source_rgb_sha256':rgb_sha})
 if len(rows)!=127:raise ValueError('Original127 sample denominator differs')
 save('samples.json',rows);print('BLOCKER_PREPARED',[(s,sum(r['split']==s for r in rows),sum(r['split']==s and r['blocked'] for r in rows)) for s in ('train','validation','test','guard')],flush=True)
def metrics(rows,flags):
 flags=list(map(bool,flags))
 tp=sum(r['blocked'] and flag for r,flag in zip(rows,flags));fp=sum(not r['blocked'] and flag for r,flag in zip(rows,flags));pos=sum(r['blocked'] for r in rows)
 return {'samples':len(rows),'blocked_truth':pos,'clear_truth':len(rows)-pos,'blocked_detected':tp,'false_blocks':fp,'blocked_missed':pos-tp,'blocked_recall':tp/pos if pos else None,'block_precision':tp/(tp+fp) if tp+fp else None,'accuracy':(tp+len(rows)-pos-fp)/len(rows),'registration_unknown':sum(not r['geometry_valid'] for r in rows)}
def train():
 import torch
 from shelf_audit.sku_encoder import DINOEncoder
 torch.manual_seed(42);torch.set_num_threads(4)
 rows=read(OUT/'samples.json');valid=[r for r in rows if r['geometry_valid'] and r['split']!='guard']
 for split in ('train','validation','test'):
  if {r['blocked'] for r in valid if r['split']==split}!={False,True}:raise ValueError('Both classes required in eligible '+split)
 save('training-source.json',{'sha256':file_sha(Path(__file__)),'repair':'Cast NumPy Boolean decisions to native Boolean before metric serialization. Initial attempt failed before selection/test scoring. Reuse exact saved frozen-encoder feature cache; selection/model/splits unchanged.'})
 encoder_id=read(MODEL_PATHS['encoder']/'base/encoder.json')['encoder_id']
 if (OUT/'features.npz').exists():
  with np.load(OUT/'features.npz') as cache:
   if cache['sequences'].tolist()!=[r['sequence'] for r in valid]:raise ValueError('Cached frame order mismatch')
   x=cache['embeddings']
 else:
  encoder=DINOEncoder(MODEL_PATHS['encoder']/'base','cuda');emb=[]
  for at in range(0,len(valid),16):emb.extend(encoder.encode([Image.open(OUT/r['roi']).convert('RGB') for r in valid[at:at+16]]))
  x=np.asarray(emb,np.float32);np.savez_compressed(OUT/'features.npz',embeddings=x,sequences=np.asarray([r['sequence'] for r in valid]))
 trainids=[i for i,r in enumerate(valid) if r['split']=='train'];validids=[i for i,r in enumerate(valid) if r['split']=='validation']
 mean=x[trainids].mean(0);std=np.maximum(x[trainids].std(0),.02);z=torch.tensor((x-mean)/std);y=torch.tensor([float(r['blocked']) for r in valid])
 weight=(1-y[trainids]).sum()/y[trainids].sum();choices=[];states={}
 for lam in (.001,.01,.1):
  torch.manual_seed(42);head=torch.nn.Linear(384,1);optimizer=torch.optim.Adam(head.parameters(),lr=.01)
  for epoch in range(600):
   optimizer.zero_grad();logits=head(z[trainids]).flatten();loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,y[trainids],pos_weight=weight)+lam*head.weight.square().sum();loss.backward();optimizer.step()
  with torch.no_grad():prob=torch.sigmoid(head(z)).flatten().numpy()
  vr=[valid[i] for i in validids]
  for threshold in (.3,.4,.5,.6,.7,.8,.9):choices.append({'l2':lam,'threshold':threshold,'metrics':metrics(vr,[prob[i]>=threshold for i in validids])})
  states[lam]={k:v.detach().clone() for k,v in head.state_dict().items()}
 eligible=[c for c in choices if c['metrics']['false_blocks']==0]
 if not eligible:save('validation.json',choices);raise ValueError('No safe validation operating point')
 selected=sorted(eligible,key=lambda c:(-c['metrics']['blocked_recall'],-c['metrics']['accuracy'],c['l2'],c['threshold']))[0]
 save('validation.json',choices);save('selection.json',{'selected':selected,'test_not_scored_yet':True})
 head.load_state_dict(states[selected['l2']]);torch.save({'state_dict':head.state_dict(),'mean':torch.from_numpy(mean),'std':torch.from_numpy(std),'encoder_id':encoder_id,'threshold':selected['threshold']},OUT/'head.pth')
 with torch.no_grad():prob=torch.sigmoid(head(z)).flatten().numpy()
 scores={r['sequence']:float(p) for r,p in zip(valid,prob)};test=[r for r in rows if r['split']=='test'];trained=[r['geometry_valid'] and scores[r['sequence']]>=selected['threshold'] for r in test]
 result={'scope':'Measured time-held-out classifier evaluation within ONE consumed physical recording; not store/subject-independent accuracy or production automatic clear',
 'selected':selected,'test_trained':metrics(test,trained),'test_baseline':metrics(test,[r['baseline_blocked'] for r in test]),'full_baseline':metrics(rows,[r['baseline_blocked'] for r in rows]),'heldout_seconds':[46,64],'test_predictions':[dict(r,probability_blocked=scores.get(r['sequence']),trained_blocked=flag) for r,flag in zip(test,trained)],'head_sha256':file_sha(OUT/'head.pth'),'selection_sha256':file_sha(OUT/'selection.json'),'production_auto_clear_enabled':False}
 save('results.json',result);print(json.dumps(result,indent=2),flush=True)
 sheet=Image.new('RGB',(1000,((len(test)+4)//5)*260),'white');draw=ImageDraw.Draw(sheet)
 for i,(r,flag) in enumerate(zip(test,trained)):
  if not r['roi']:continue
  im=Image.open(OUT/r['roi']);im.thumbnail((180,220));px=(i%5)*200;py=(i//5)*260;sheet.paste(im,(px,py+35));draw.text((px,py),f'{r["timestamp"]:.1f}s truth:{int(r["blocked"])}\npred:{int(flag)}',fill='black')
 sheet.save(OUT/'heldout-preview.jpg')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','train']);a=p.parse_args();prepare() if a.phase=='prepare' else train()
