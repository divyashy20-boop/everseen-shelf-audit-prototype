"""Embed reusable pipeline code and pin the already selected model artifacts."""
import json
from pathlib import Path

root=Path(__file__).resolve().parents[2]; folder=Path(__file__).resolve().parent
pins=json.loads((root/'runs/rpc-source/annotation-pins.json').read_text())
detector=json.loads((root/'runs/resolution-comparison/artifacts/checkpoint.json').read_text())
sku=json.loads((root/'runs/sku-adaptation/artifacts/results.json').read_text())['encoder_id']
sources=[]
for name in ('domain','model_labels','sku_retrieval','image_postprocess','sku_encoder','rpc_data','sku_query','sku_projection','vision','image_pipeline','image_evaluation'):
    source=(root/f'shelf_audit/{name}.py').read_text()
    source=source.split("\nif __name__=='__main__':")[0]
    source='\n'.join(line for line in source.splitlines() if not line.strip().startswith('from .'))
    sources.append(source)
sources.append(f'PINS={pins!r}\nDETECTOR_META={detector!r}\nSKU_ENCODER_ID={sku!r}\n'+(folder/'run_body.py').read_text())
cells=[{'cell_type':'markdown','id':'protocol','metadata':{},'source':['# PS1 end-to-end image benchmark\nFrozen RF-DETR Nano 640 and adapted DINOv2/RPC catalog. 180 validation/180 test scenes; confidence selected by validation detection F1 at IoU .5. All products including both unknown pools remain in geometric matching. No model training, SKU recalibration or operational alerts. Research only.']}]
for index,source in enumerate(sources):
    compile(source,f'stage-{index}','exec')
    cells.append({'cell_type':'code','id':f'stage-{index}','metadata':{},'execution_count':None,'outputs':[], 'source':source.splitlines(keepends=True)})
(folder/'trial.ipynb').write_text(json.dumps({'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},'cells':cells},indent=2),encoding='utf-8')
(folder/'kernel-metadata.json').write_text(json.dumps({'id':'divyashkigf/ps1-image-pipeline-20261001','title':'PS1 image pipeline 20261001',
    'code_file':'trial.ipynb','language':'python','kernel_type':'notebook','is_private':True,'enable_gpu':True,
    'enable_internet':True,'dataset_sources':['diyer22/retail-product-checkout-dataset'],
    'competition_sources':[],'kernel_sources':['divyashkigf/ps1-resolution-comparison-20261001','divyashkigf/ps1-sku-adaptation-20261001']},indent=2),encoding='utf-8')
