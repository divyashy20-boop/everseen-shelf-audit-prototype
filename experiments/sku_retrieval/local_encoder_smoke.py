"""Download the pinned official encoder once and check actual local model execution."""
import json
from pathlib import Path
import shutil
import urllib.request

from PIL import Image

from shelf_audit.sku_encoder import DINOEncoder, PREPROCESS, encoder_fingerprint
from shelf_audit.sku_retrieval import file_sha


def main():
    root=Path(__file__).resolve().parents[2]
    pin=json.loads((root/'runs/rpc-source/dinov2-source-pin.json').read_text())
    folder=root/'runs/sku-encoder-local'; folder.mkdir(exist_ok=True)
    urls={'dinov2-source.zip':f'https://codeload.github.com/facebookresearch/dinov2/zip/{pin["commit"]}',
          'dinov2.pth':'https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth'}
    for name,url in urls.items():
        if not (folder/name).exists():
            print('DOWNLOADING',name,flush=True)
            temporary=folder/f'{name}.partial'
            with urllib.request.urlopen(url,timeout=45) as response, temporary.open('wb') as handle:
                shutil.copyfileobj(response,handle)
            temporary.replace(folder/name)
    meta={'model':'dinov2_vits14','commit':pin['commit'],'source_sha256':file_sha(folder/'dinov2-source.zip'),
          'weights_sha256':file_sha(folder/'dinov2.pth'),'preprocess':PREPROCESS,'dimension':384,
          'weight_url':urls['dinov2.pth'],'code_and_weight_terms':'DINOv2 Apache-2.0'}
    meta['encoder_id']=encoder_fingerprint(meta)
    (folder/'encoder.json').write_text(json.dumps(meta,indent=2))
    encoder=DINOEncoder(folder)
    with Image.open(root/'runs/label-audit/canonical-test/images/test_440.jpg') as image:
        vectors=encoder.encode([image.convert('RGB').crop((0,0,224,224))])
    result={'status':'local encoder startup completed','shape':list(vectors.shape),
            'encoder_id':encoder.encoder_id,'weights_sha256':meta['weights_sha256'],
            'scope':'execution smoke check on one arbitrary original-photo crop; no SKU accuracy claim'}
    (folder/'smoke.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
