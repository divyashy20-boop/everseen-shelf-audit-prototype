import json,ast
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];folder=Path(__file__).resolve().parent/'kaggle64';folder.mkdir(exist_ok=True)
sources=['import os\nos.environ["OPENBLAS_NUM_THREADS"]="4"\nos.environ["OMP_NUM_THREADS"]="4"']
for name in ('domain','sku_retrieval','sku_encoder','rpc_data','sku_projection','sku_query','image_evaluation'):
 source=(ROOT/'shelf_audit'/f'{name}.py').read_text().split("\nif __name__=='__main__':")[0]
 sources.append('\n'.join(line for line in source.splitlines() if not line.strip().startswith('from .')))
text=(ROOT/'experiments/evidence_batch/naming.py').read_text();tree=ast.parse(text)
sources.append('\n\n'.join(ast.get_source_segment(text,node) for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in ('scores','targets','gate_stats')))
pins=json.loads((ROOT/'runs/rpc-source/annotation-pins.json').read_text());sources.append('PINS='+repr(pins)+'\n'+(ROOT/'experiments/evidence_batch/gallery64_body.py').read_text())
cells=[]
for i,source in enumerate(sources):
 compile(source,f'stage-{i}','exec');cells.append({'cell_type':'code','id':f'stage-{i}','metadata':{},'execution_count':None,'outputs':[],'source':source.splitlines(keepends=True)})
(folder/'trial.ipynb').write_text(json.dumps({'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python3','language':'python','name':'python3'}},'cells':cells},indent=2))
(folder/'kernel-metadata.json').write_text(json.dumps({'id':'divyashkigf/ps1-gallery64-evidence-20261010','title':'PS1 gallery64 evidence 20261010','code_file':'trial.ipynb','language':'python','kernel_type':'notebook','is_private':True,'enable_gpu':True,'enable_internet':False,'dataset_sources':['diyer22/retail-product-checkout-dataset'],'competition_sources':[],'kernel_sources':['divyashkigf/ps1-sku-adaptation-20261001','divyashkigf/ps1-fresh-adaptive-20261002']},indent=2))
print('BUILT',len(cells),'cells')
