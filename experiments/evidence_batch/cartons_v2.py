"""One guarded merger revision, tested on another new cohort; no repeating consumed holdout."""
import time,hashlib,json
from pathlib import Path
from experiments.evidence_batch import cartons as c
from experiments.end_to_end.photo_video import ROOT,read,file_sha
deadline=time.monotonic()+600
while not (ROOT/'runs/evidence-batch-v1/streams/four_idle/results.json').exists():
 if time.monotonic()>deadline:raise TimeoutError('Idle GPU benchmark still active')
 time.sleep(3)
time.sleep(3)
c.OUT=ROOT/'runs/evidence-batch-v1/cartons-v2'
if c.OUT.exists() and any(c.OUT.iterdir()):raise ValueError('Preserve existing evidence')
c.OUT.mkdir(parents=True,exist_ok=True)
excluded={'s2_9','s4_46','s3_76'}|{r['case'] for r in read(ROOT/'runs/gp180-cohort-v1/manifest.json')['records']}|{r['case'] for r in read(ROOT/'runs/evidence-batch-v1/cartons/images.json')}
eligible=[]
for r in read(c.NORMAL/'registry.json'):
 if r['status']!='member_resolved' or r['store'] not in ('3','5') or r['case'] in excluded:continue
 truth=read(c.NORMAL/r['truth_path']);tall=sum((a['pixel_xyxy'][3]-a['pixel_xyxy'][1])/(a['pixel_xyxy'][2]-a['pixel_xyxy'][0])>=1.5 for a in truth)
 if tall>=3:eligible.append(dict(r,tall=tall))
selected=sorted(eligible,key=lambda r:hashlib.sha256(('PS1-carton-heldout-v2:'+r['case']).encode()).hexdigest())[:8]
if len(selected)!=8:raise ValueError('Need8 new tall-label scenes')
policy={'overlap':.85,'gap':.35,'protect_full_tall':True}
c.save('protocol.json',{'claim':'Measured second independent scene cohort for revised geometry remedy; all previous trial photos excluded',
 'reason':'First merger reduced heldout matches97->90; protect components whose pixel aspect>=1.5, reducing mergers of already complete tall products',
 'fixed_policy':policy,'parameters_selected_before_test':True,'test_cases':selected,'excluded':sorted(excluded),
 'scope':'Original carton photo is consumed calibration; fresh8 scenes are a general tall-label safety check, not same ice-tea class accuracy',
 'bootstrap_repair':'Convert Python module path strings to Path before hashing; initial bootstrap failed before protocol creation, source extraction or inference. Initial external log retained.',
 'code_pins':{str(p.relative_to(ROOT)):file_sha(p) for p in [Path(c.__file__),Path(__file__)]}})
p=read(ROOT/'runs/gp180-neural-v1/s4_46/pipeline.json');truth=read(ROOT/'runs/gp180-neural-v1/s4_46/report.json')['truth']
c.save('calibration.json',{'before':c.evaluate(p['predictions'],truth),'after':c.evaluate(c.merge(p['predictions'],p['width'],p['height'],**policy),truth)})
c.save('selection.json',{'selected':policy,'selected_before_new_photo_inference':True,'no_parameter_grid_in_v2':True})
from experiments.public_retail.fetch_gp180_images import extract_images
index=read(ROOT/'runs/gp180-source-v1/reference-archive-index.json');members={r['name']:r for r in index['members']};archive=ROOT/'runs/gp180-images-v1/Grocery_products.7z'
if file_sha(archive)!=read(ROOT/'runs/gp180-images-v1/manifest.json')['archive_sha256']:raise ValueError('Archive changed')
payloads=extract_images(archive,{r['shelf_member']:members[r['shelf_member']] for r in selected},sum(m['uncompressed'] for m in members.values())+1024)
images=[]
for r in selected:
 dest=c.OUT/(r['case']+'.jpg');dest.write_bytes(payloads[r['shelf_member']]);images.append(dict(r,image=dest.name,image_sha256=file_sha(dest)))
c.save('images.json',images);c.run()
