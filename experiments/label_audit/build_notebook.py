import json
from pathlib import Path

folder=Path(__file__).resolve().parent
root=folder.parents[1]
manifest=json.loads((root/'runs/detector-smoke-v3/artifacts/data_manifest.json').read_text())
sources=[(root/'shelf_audit/label_audit.py').read_text(),
         'MANIFEST = '+repr(manifest)+'\n',
         (folder/'cloud_body.py').read_text()]
cells=[{'cell_type':'markdown','id':'protocol','metadata':{},
        'source':['# First-party SKU110K label audit\nCPU only. Stream the author-linked archive, retain CSVs and hashes only. Compare 176 selected photos and 5 excluded training photos. No model training.']}]
for i, source in enumerate(sources):
    cells.append({'cell_type':'code','id':f'stage-{i}','metadata':{},'execution_count':None,
                  'outputs':[],'source':source.splitlines(keepends=True)})
notebook={'nbformat':4,'nbformat_minor':5,'cells':cells,
          'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}}}
(folder/'audit.ipynb').write_text(json.dumps(notebook,indent=2),encoding='utf-8')
metadata={'id':'divyashkigf/ps1-original-label-audit-20261001','title':'PS1 original label audit 20261001',
          'code_file':'audit.ipynb','language':'python','kernel_type':'notebook','is_private':True,
          'enable_gpu':False,'enable_internet':True,'dataset_sources':['thedatasith/sku110k-annotations'],
          'competition_sources':[],'kernel_sources':[]}
(folder/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
