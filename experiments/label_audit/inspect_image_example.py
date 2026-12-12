"""Inspect the JPEG repair case identified by the first-party audit."""
import hashlib
import json
from pathlib import Path
import zipfile
from PIL import Image,ImageChops,ImageStat

root=Path('runs/label-audit/image-examples')
paths={}
metadata={}
for source in ('original-format','mirror'):
    folder=root/source
    path=folder/'train_7358.jpg'
    if not path.exists():
        with zipfile.ZipFile(folder/'train_7358.jpg.zip') as archive:
            names=[n for n in archive.namelist() if Path(n).name==path.name]
            if len(names)!=1: raise ValueError('Unexpected single-image archive')
            path.write_bytes(archive.read(names[0]))
    content=path.read_bytes()
    with Image.open(path) as image:
        metadata[source]={'sha256':hashlib.sha256(content).hexdigest(),'bytes':len(content),
                          'dimensions':list(image.size),'jpeg_end_marker_present':content[-2:]==b'\xff\xd9',
                          'exif_orientation':image.getexif().get(274)}
    paths[source]=path
with Image.open(paths['original-format']) as a, Image.open(paths['mirror']) as b:
    if a.size!=b.size: raise ValueError('Example dimensions differ')
    difference=ImageChops.difference(a.convert('RGB'),b.convert('RGB'))
    extrema=difference.getextrema()
    metadata['comparison']={'rgb_pixels_identical':all(v[1]==0 for v in extrema),
                            'mean_absolute_rgb_difference':sum(ImageStat.Stat(difference).mean)/3,
                            'max_rgb_difference':max(v[1] for v in extrema),
                            'interpretation':'Different pixels; encoding-repair hypothesis is supported by reference code, not proof of exact identity'}
(root/'comparison.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
print(json.dumps(metadata,indent=2))
