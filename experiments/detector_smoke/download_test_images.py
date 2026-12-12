"""Download only the 24 held-out photos in a recorded research manifest."""
import concurrent.futures
import hashlib
import json
import zipfile
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

root=Path('runs/detector-smoke-v2/artifacts')
manifest=json.loads((root/'data_manifest.json').read_text())
destination=Path('runs/detector-evaluation-images')
destination.mkdir(parents=True,exist_ok=True)
records=manifest['splits']['test']['records']
api=KaggleApi()
api.authenticate()


def download(record):
    target=destination/record['file']
    if not target.exists():
        archive=destination/(record['file']+'.zip')
        if not archive.exists():
            api.dataset_download_file('thedatasith/sku110k-annotations',
                                      f'SKU110K_fixed/images/test/{record["file"]}',
                                      path=str(destination),quiet=True)
        if not target.exists() and archive.exists():
            with zipfile.ZipFile(archive) as package:
                members=[name for name in package.namelist() if Path(name).name==record['file']]
                if len(members)!=1:
                    raise ValueError(f'Unexpected download archive: {archive.name}')
                target.write_bytes(package.read(members[0]))
    if hashlib.sha256(target.read_bytes()).hexdigest()!=record['sha256']:
        raise ValueError(f'Image checksum mismatch: {target.name}')
    return target.name


with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    for name in pool.map(download, records):
        print('VERIFIED',name,flush=True)
print('Downloaded and verified',len(records),'held-out images',flush=True)
