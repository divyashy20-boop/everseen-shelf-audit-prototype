import json
from pathlib import Path

root=Path(__file__).resolve().parents[2]
folder=Path(__file__).resolve().parent
sources=[(root/'shelf_audit/public_data.py').read_text(encoding='utf-8-sig'),
         (root/'shelf_audit/model_labels.py').read_text(encoding='utf-8-sig'),
         (folder/'run_body.py').read_text(encoding='utf-8-sig')]
cells=[{'cell_type':'markdown','id':'protocol','metadata':{},'source':['# PS1 first real detector trial\nResearch-only SKU110K subset: 128 train / 24 validation / 24 test. Two epochs, RF-DETR Nano. Selection stays inside original splits; invalid labels are logged and excluded. Accuracy is exploratory.']}]
for index, source in enumerate(sources):
    cells.append({'cell_type':'code','id':f'stage-{index}','metadata':{},'execution_count':None,'outputs':[],
                  'source':source.splitlines(keepends=True)})
notebook={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},'cells':cells}
(folder/'trial.ipynb').write_text(json.dumps(notebook,indent=2),encoding='utf-8')
metadata={'id':'divyashkigf/ps1-first-detector-trial-20261001','title':'PS1 first detector trial 20261001',
          'code_file':'trial.ipynb','language':'python','kernel_type':'notebook','is_private':True,
          'enable_gpu':True,'enable_internet':True,'dataset_sources':['thedatasith/sku110k-annotations'],
          'competition_sources':[],'kernel_sources':[]}
(folder/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
