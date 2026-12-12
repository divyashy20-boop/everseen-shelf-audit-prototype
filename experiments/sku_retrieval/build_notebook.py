import json
from pathlib import Path
root=Path(__file__).resolve().parents[2]; folder=Path(__file__).resolve().parent
pin=json.loads((root/'runs/rpc-source/dinov2-source-pin.json').read_text())
annotations=json.loads((root/'runs/rpc-source/annotation-pins.json').read_text())
sources=[(root/f'shelf_audit/{name}.py').read_text() for name in ('sku_retrieval','sku_encoder','rpc_data')]
sources.append('SOURCE_PIN = '+repr(pin)+'\nPINS = '+repr(annotations)+'\n'+(folder/'run_body.py').read_text())
cells=[{'cell_type':'markdown','id':'protocol','metadata':{},'source':['# PS1 real SKU retrieval baseline\nFrozen DINOv2 ViT-S/14, oracle RPC crops. Five exemplars per class. 160 known classes, 20 distinct validation-unknown and 20 test-unknown classes. Sixty scenes per clutter level per official query split. Calibrate validation before encoding test. Research only.']}]
for i,source in enumerate(sources): cells.append({'cell_type':'code','id':f'stage-{i}','metadata':{},'execution_count':None,'outputs':[],'source':source.splitlines(keepends=True)})
(folder/'trial.ipynb').write_text(json.dumps({'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},'cells':cells},indent=2),encoding='utf-8')
(folder/'kernel-metadata.json').write_text(json.dumps({'id':'divyashkigf/ps1-real-sku-retrieval-20261001','title':'PS1 real SKU retrieval 20261001','code_file':'trial.ipynb','language':'python','kernel_type':'notebook','is_private':True,'enable_gpu':True,'enable_internet':True,'dataset_sources':['diyer22/retail-product-checkout-dataset'],'competition_sources':[],'kernel_sources':[]},indent=2),encoding='utf-8')
