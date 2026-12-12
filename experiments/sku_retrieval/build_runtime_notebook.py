import json
from pathlib import Path

root=Path(__file__).resolve().parents[2]
folder=root/'experiments/sku_runtime'; folder.mkdir(exist_ok=True)
sources=['\n'.join(line for line in (root/f'shelf_audit/{name}.py').read_text().splitlines()
                   if not line.strip().startswith('from .sku_'))
         for name in ('sku_retrieval','sku_encoder','sku_projection')]
verification=(root/'experiments/sku_retrieval/verify_runtime.py').read_text()
verification=verification.split("if __name__=='__main__':")[0]
verification='\n'.join(line for line in verification.splitlines() if not line.startswith('from shelf_audit.'))
sources.append(verification+"\nimport os\nimport shutil\nos.environ['CUDA_VISIBLE_DEVICES']='0'\npaths=sorted({p.parent for pattern in ('*/artifacts/examples.json','notebooks/*/*/artifacts/examples.json','kernels/*/*/artifacts/examples.json') for p in Path('/kaggle/input').glob(pattern)})\nif len(paths)!=1: raise ValueError(f'Expected one saved benchmark: {paths}')\nbundle=Path('/kaggle/working/encoder')\nshutil.copytree(paths[0]/'encoder',bundle,ignore=shutil.ignore_patterns('.source-cache'))\nrun(paths[0],'/kaggle/working/runtime.json',bundle=bundle)\n")
cells=[{'cell_type':'code','id':f'stage-{i}','metadata':{},'execution_count':None,'outputs':[],
         'source':source.splitlines(keepends=True)} for i,source in enumerate(sources)]
(folder/'trial.ipynb').write_text(json.dumps({'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},'cells':cells},indent=2),encoding='utf-8')
(folder/'kernel-metadata.json').write_text(json.dumps({'id':'divyashkigf/ps1-sku-runtime-20261001',
    'title':'PS1 SKU runtime 20261001','code_file':'trial.ipynb','language':'python','kernel_type':'notebook',
    'is_private':True,'enable_gpu':True,'enable_internet':False,'dataset_sources':[],
    'competition_sources':[],'kernel_sources':['divyashkigf/ps1-real-sku-retrieval-20261001']},indent=2),encoding='utf-8')
