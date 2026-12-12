import json
from pathlib import Path

root=Path(__file__).resolve().parents[2]; folder=Path(__file__).resolve().parent
pins=json.loads((root/'runs/rpc-source/annotation-pins.json').read_text())
sources=[]
for name in ('sku_retrieval','sku_encoder','rpc_data','sku_projection'):
    source=(root/f'shelf_audit/{name}.py').read_text()
    # Notebook embeds these dependencies in order in a single namespace.
    source='\n'.join(line for line in source.splitlines() if not line.strip().startswith('from .sku_'))
    sources.append(source)
sources.append('PINS = '+repr(pins)+'\n'+(folder/'run_body.py').read_text())
cells=[{'cell_type':'markdown','id':'protocol','metadata':{},'source':['# PS1 SKU adaptation\nValidation-only comparison: baseline five references; 32 references; 32 references plus quarter-turns; metric projection epochs 5/10/20 fitted on known training exemplars only. One validation-selected test evaluation. Research only.']}]
for i,source in enumerate(sources):
    cells.append({'cell_type':'code','id':f'stage-{i}','metadata':{},'execution_count':None,'outputs':[],
                  'source':source.splitlines(keepends=True)})
(folder/'trial.ipynb').write_text(json.dumps({'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},'cells':cells},indent=2),encoding='utf-8')
(folder/'kernel-metadata.json').write_text(json.dumps({'id':'divyashkigf/ps1-sku-adaptation-20261001','title':'PS1 SKU adaptation 20261001',
    'code_file':'trial.ipynb','language':'python','kernel_type':'notebook','is_private':True,'enable_gpu':True,
    'enable_internet':False,'dataset_sources':['diyer22/retail-product-checkout-dataset'],
    'competition_sources':[],'kernel_sources':['divyashkigf/ps1-real-sku-retrieval-20261001']},indent=2),encoding='utf-8')
