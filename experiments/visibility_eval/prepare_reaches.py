"""Separate action-stratified diagnostic supplement; never alter the fixed cohort."""
import json
from pathlib import Path
import scipy.io
from prepare import main

p=json.loads(Path('experiments/visibility_eval/protocol.json').read_text())
p['groups']=[]; p['offset_seconds']=[0]
rows=scipy.io.loadmat('runs/video-source/1_1_label.mat')['tlabs'].flatten()[0]
times=sorted((int(end)-3)/30 for start,end in rows if int(end)/30>=40)
for index,t in enumerate(times): p['groups'].append({'id':f'reach_{index:02d}','split':'diagnostic','start':t})
p['selection']='For every author Reach-to-Shelf interval ending at or after 40 seconds, sample end minus three 30-FPS frames; first original PTS at/after target. Action-stratified supplemental diagnostic cohort; not a natural-prevalence test.'
p['scope']='Separate action-stratified diagnostic supplement selected from author action intervals after fixed-cohort review revealed lower-shelf coverage gaps. Labels remain blinded provisional assistant review and require independent human adjudication. No threshold tuning, no automatic clear or deployment accuracy claim.'
p['author_label_sha256']=__import__('hashlib').sha256(Path('runs/video-source/1_1_label.mat').read_bytes()).hexdigest()
output=Path('runs/visibility-reach-review'); output.mkdir(exist_ok=True)
path=output/'protocol.json'
if path.exists(): raise ValueError('Preserve supplemental protocol')
path.write_text(json.dumps(p,indent=2))
main(path,output)
