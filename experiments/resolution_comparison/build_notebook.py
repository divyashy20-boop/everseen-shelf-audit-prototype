"""Freeze policy, audited hashes, code and selection rule before cloud execution."""
import json
from pathlib import Path

root=Path(__file__).resolve().parents[2]
folder=Path(__file__).resolve().parent
policy=json.loads((root/'configs/research_data_policy.json').read_text())
frozen=json.loads((root/'runs/label-audit/canonical-test/image_manifest.json').read_text())['files']
known=json.loads((root/'runs/label-audit/first-party-v2/artifacts/original_image_hashes.json').read_text())
definitions=(root/'shelf_audit/label_audit.py').read_text()+'\n'+(root/'shelf_audit/original_data.py').read_text().replace('from .label_audit import scan_csv, clip_xyxy','')+'\n'+(root/'shelf_audit/model_labels.py').read_text()
settings='POLICY = '+repr(policy)+'\nFROZEN_TEST = '+repr(frozen)+'\nKNOWN_HASHES = '+repr(known)+'\n'
sources=[definitions,settings,(folder/'run_body.py').read_text()]
cells=[{'cell_type':'markdown','id':'protocol','metadata':{},'source':['# PS1 controlled resolution comparison\n512 train / 64 validation / frozen 24 test. RF-DETR Nano at 384 and 640; ten epochs each; one seed. Select by validation AP50:95 maxDets300, exact ties prefer 384. No test inference or threshold selection in this notebook. Original evaluation coordinates retained. Research only.']}]
for index, source in enumerate(sources):
    cells.append({'cell_type':'code','id':f'stage-{index}','metadata':{},'execution_count':None,'outputs':[], 'source':source.splitlines(keepends=True)})
(folder/'trial.ipynb').write_text(json.dumps({'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},'cells':cells},indent=2),encoding='utf-8')
(folder/'kernel-metadata.json').write_text(json.dumps({'id':'divyashkigf/ps1-resolution-comparison-20261001','title':'PS1 resolution comparison 20261001','code_file':'trial.ipynb','language':'python','kernel_type':'notebook','is_private':True,'enable_gpu':True,'enable_internet':True,'dataset_sources':['lordrovks/sku110k-fixed'],'competition_sources':[],'kernel_sources':[]},indent=2),encoding='utf-8')
