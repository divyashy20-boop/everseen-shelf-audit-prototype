"""Verify paired counts, fitting boundaries and rejection of failed remedies."""
import json
import numpy as np,torch
from experiments.end_to_end.photo_video import ROOT,read,file_sha
from experiments.evidence_batch.blocker import metrics
from experiments.evidence_batch.cartons import evaluate,merge
OUT=ROOT/'runs/evidence-batch-v1'
def main():
 b=OUT/'blocker-v2';result=read(b/'results.json');samples=read(b/'samples.json');valid=[r for r in samples if r['geometry_valid'] and r['split']!='guard']
 with np.load(b/'features.npz') as cache:features=cache['embeddings'];sequences=cache['sequences'].tolist()
 if sequences!=[r['sequence'] for r in valid]:raise ValueError('Feature membership mismatch')
 trainids=[i for i,r in enumerate(valid) if r['split']=='train'];test=[r for r in samples if r['split']=='test'];ids={r['sequence']:i for i,r in enumerate(valid)}
 state=torch.load(b/'head.pth',weights_only=True,map_location='cpu')
 if not np.allclose(state['mean'].numpy(),features[trainids].mean(0),rtol=0,atol=1e-7):raise ValueError('Train-only normalization differs')
 expectedstd=np.maximum(features[trainids].std(0),.02)
 if not np.allclose(state['std'].numpy(),expectedstd,rtol=0,atol=1e-7):raise ValueError('Train-only scaling differs')
 head=torch.nn.Linear(384,1);head.load_state_dict(state['state_dict']);head.eval()
 with torch.no_grad():prob=torch.sigmoid(head((torch.from_numpy(features)-state['mean'])/state['std'])).flatten().numpy()
 predictions=result['test_predictions'];flags=[]
 for r,p in zip(test,predictions):
  if r['sequence']!=p['sequence']:raise ValueError('Heldout order mismatch')
  score=float(prob[ids[r['sequence']]]) if r['geometry_valid'] else None
  if score is not None and abs(score-p['probability_blocked'])>1e-6:raise ValueError('Head prediction replay differs')
  flag=bool(score is not None and score>=state['threshold']);flags.append(flag)
  if flag!=p['trained_blocked']:raise ValueError('Decision differs')
 if metrics(test,flags)!=result['test_trained']:raise ValueError('Heldout counts differ')
 selection=read(b/'selection.json')['selected'];eligible=[r for r in read(b/'validation.json') if r['metrics']['false_blocks']==0]
 if selection!=sorted(eligible,key=lambda c:(-c['metrics']['blocked_recall'],-c['metrics']['accuracy'],c['l2'],c['threshold']))[0]:raise ValueError('Validation selection mismatch')
 subset=[r for r in test if r['geometry_valid']];byseq={r['sequence']:flag for r,flag in zip(test,flags)}
 blocker={'status':'PASS','full_test_trained':result['test_trained'],'full_test_baseline':result['test_baseline'],
 'geometry_valid_test_trained':metrics(subset,[byseq[r['sequence']] for r in subset]),'geometry_valid_test_baseline':metrics(subset,[r['baseline_blocked'] for r in subset]),
 'training_samples':len(trainids),'validation_samples':sum(r['split']=='validation' for r in valid),'test_fit_overlap':0,
 'rejected':True,'reason':'Trained head worse than baseline on the same heldout subset. No automatic clear and no runtime integration.'}
 checks=[];seen=set(read(OUT/'cartons/protocol.json')['previously_consumed_excluded'])
 for name in ('cartons','cartons-v2'):
  folder=OUT/name;scenes=read(folder/'scenes.json');summary=read(folder/'results.json');selected=read(folder/'selection.json')['selected'];policy={k:selected[k] for k in ('overlap','gap')}
  if 'protect_full_tall' in selected:policy['protect_full_tall']=selected['protect_full_tall']
  cases={r['case'] for r in scenes}
  if cases & seen:raise ValueError('New cohort overlaps consumed scenes')
  seen.update(cases)
  for r in scenes:
   if evaluate(r['original_predictions'],r['truth'])!=r['before'] or evaluate(r['merged_predictions'],r['truth'])!=r['after']:raise ValueError('Carton metrics mismatch')
   record=next(i for i in read(folder/'images.json') if i['case']==r['case'])
   if file_sha(folder/record['image'])!=r['source_sha256']:raise ValueError('Image hash differs')
   from PIL import Image
   with Image.open(folder/record['image']) as image:w,h=image.size
   if merge(r['original_predictions'],w,h,**policy)!=r['merged_predictions']:raise ValueError('Merger replay differs')
  if summary['production_promoted']:raise ValueError('Failed remedy must not be promoted')
  checks.append({'trial':name,'cases':sorted(cases),'before_matched':summary['before_matched'],'after_matched':summary['after_matched'],'truth':summary['test_truth'],'neighbour_merge_groups':summary['neighbour_merge_groups'],'rejected':True})
 report={'status':'PASS','blocker':blocker,'carton_trials':checks,'verification_is':'Artifact/count/selection replay; not second GPU pass or new real-world validation'}
 (OUT/'perception-verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
