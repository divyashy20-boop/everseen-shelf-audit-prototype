import json,hashlib,zlib,base64
from pathlib import Path
root=Path(__file__).resolve().parents[2]; folder=Path(__file__).resolve().parent
pins=json.loads((root/'runs/rpc-source/annotation-pins.json').read_text())
frozen=json.loads((root/'runs/image-pipeline/artifacts/results.json').read_text())
sources=[]
for name in ('domain','model_labels','sku_retrieval','image_postprocess','sku_encoder','rpc_data','sku_query','sku_projection','adaptive_recognition','vision','image_evaluation','recognition_selection'):
 source=(root/f'shelf_audit/{name}.py').read_text().split("\nif __name__=='__main__':")[0]
 sources.append('\n'.join(line for line in source.splitlines() if not line.strip().startswith('from .')))
identities=(root/'experiments/image_postprocess/protocol.py').read_text().split('PROTOCOL=')[0]
protocol='\n'.join(line for line in (folder/'protocol.py').read_text(encoding='utf-8-sig').splitlines() if not line.startswith('from experiments.'))
sources.append(identities+'\n'+protocol)
manifest_bytes=(folder/'fresh_manifest.json').read_bytes()
packed=base64.b64encode(zlib.compress(manifest_bytes)).decode('ascii')
sources.append(f'PINS={pins!r}\nMODEL_PINS='+repr({k:frozen[k] for k in ('detector_sha256','sku_encoder_id','gallery_sha256')})+
 '\nimport zlib,base64\n_manifest_bytes=zlib.decompress(base64.b64decode('+repr(packed)+'))\n'+
 'assert hashlib.sha256(_manifest_bytes).hexdigest()=='+repr(hashlib.sha256(manifest_bytes).hexdigest())+
 '\nFRESH=json.loads(_manifest_bytes)\n'+(folder/'run_body.py').read_text(encoding='utf-8-sig'))
cells=[{'cell_type':'markdown','id':'protocol','metadata':{},'source':['# PS1 fresh-cohort adaptive recognition\nFrozen models/catalog. 180 unused validation + 180 unused test photos. Validation-only routing and gates, 2.5 mean-view budget,95% overall precision/5% conditional unknown targets. Auditable frozen controls. Research only.']}]
for i,source in enumerate(sources):
 compile(source,f'stage-{i}','exec')
 cells.append({'cell_type':'code','id':f'stage-{i}','metadata':{},'execution_count':None,'outputs':[],'source':source.splitlines(keepends=True)})
(folder/'trial.ipynb').write_text(json.dumps({'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},'cells':cells},indent=2),encoding='utf-8')
(folder/'kernel-metadata.json').write_text(json.dumps({'id':'divyashkigf/ps1-fresh-adaptive-20261002','title':'PS1 fresh adaptive 20261002','code_file':'trial.ipynb','language':'python','kernel_type':'notebook','is_private':True,'enable_gpu':True,'enable_internet':True,'dataset_sources':['diyer22/retail-product-checkout-dataset'],'competition_sources':[],'kernel_sources':['divyashkigf/ps1-sku-adaptation-20261001','divyashkigf/ps1-resolution-comparison-20261001']},indent=2),encoding='utf-8')
print('Built',len(cells),'cells; manifest',hashlib.sha256((folder/'fresh_manifest.json').read_bytes()).hexdigest())
