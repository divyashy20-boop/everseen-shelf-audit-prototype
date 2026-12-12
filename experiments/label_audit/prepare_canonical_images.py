"""Materialize original test bytes using first-party fingerprints, preserving all 24 names."""
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

root=Path('runs/label-audit')
audit=json.loads((root/'first-party-v2/artifacts/audit.json').read_text())
original_hashes=json.loads((root/'first-party-v2/artifacts/original_image_hashes.json').read_text())
coco=json.loads((root/'canonical-test/test_annotations.coco.json').read_text())
download=root/'original-test-image'
with zipfile.ZipFile(download/'test_440.jpg.zip') as package:
    names=[n for n in package.namelist() if Path(n).name=='test_440.jpg']
    if len(names)!=1: raise ValueError('Unexpected test image archive')
    (download/'test_440.jpg').write_bytes(package.read(names[0]))
destination=root/'canonical-test/images'
destination.mkdir(exist_ok=True)
hashes={}
for image in coco['images']:
    name=image['file_name']
    if Path(name).name!=name: raise ValueError('Unsafe image name')
    expected=original_hashes[name]
    source=Path('runs/detector-evaluation-images')/name
    if not audit['pixel_checks'][name]['encoded_sha256_matches']:
        source=download/name
    if hashlib.sha256(source.read_bytes()).hexdigest()!=expected:
        raise ValueError(f'Original byte verification failed: {name}')
    shutil.copy2(source,destination/name)
    hashes[name]=expected
manifest={'schema_version':1,'source':audit['source'],
          'first_party_audit_sha256':hashlib.sha256((root/'first-party-v2/artifacts/audit.json').read_bytes()).hexdigest(),
          'files':hashes,'membership':'same 24 test images as the original trial; original JPEG bytes'}
(root/'canonical-test/image_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print('Verified original bytes for',len(hashes),'frozen test images')
