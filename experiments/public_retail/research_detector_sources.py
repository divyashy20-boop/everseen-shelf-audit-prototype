"""Bounded public source intake; no forms, credentials or source-code execution."""
import hashlib
import json
from pathlib import Path
import requests


def run():
    output=Path('runs/detector-data-research-v1')
    if output.exists():raise ValueError('Preserve research snapshot')
    output.mkdir(parents=True);records=[]
    targets={
        'hitl.html':'https://humansintheloop.org/resources/datasets/supermarket-shelves-dataset/',
        'neurolabs-repo.json':'https://api.github.com/repos/neurolaboratories/reshelf-detection',
        'neurolabs-readme.md':'https://raw.githubusercontent.com/neurolaboratories/reshelf-detection/main/README.md',
        'neurolabs-license.md':'https://raw.githubusercontent.com/neurolaboratories/reshelf-detection/main/LICENSE.MD',
        'sku110k-readme.md':'https://raw.githubusercontent.com/eg4000/SKU110K_CVPR19/master/README.md',
        'rpc.html':'https://rpc-dataset.github.io/',
    }
    for name,url in targets.items():
        try:
            with requests.get(url,timeout=(15,30),stream=True) as response:
                response.raise_for_status();data=bytearray()
                for chunk in response.iter_content(65536):
                    data.extend(chunk)
                    if len(data)>2*1024*1024:raise ValueError('Source page exceeds bound')
            path=output/name;path.write_bytes(data)
            record={'path':name,'url':url,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),'status':'saved'}
        except (requests.RequestException,ValueError) as error:
            record={'path':name,'url':url,'status':'failed','reason':str(error)}
        records.append(record);print(json.dumps(record),flush=True)
    (output/'manifest.json').write_text(json.dumps({'sources':records,'scope':'Public metadata and license research only'},indent=2),encoding='utf-8')


if __name__=='__main__':run()
