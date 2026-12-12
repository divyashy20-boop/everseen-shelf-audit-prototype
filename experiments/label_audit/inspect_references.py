"""Read reference code as text; never execute downloaded notebook cells."""
import json
from pathlib import Path
import tarfile
import zipfile

root=Path('runs/label-audit')
archive=root/'convert_yolov5.ipynb.zip'
with zipfile.ZipFile(archive) as package:
    names=[n for n in package.namelist() if Path(n).name=='convert_yolov5.ipynb']
    if len(names)!=1:
        raise ValueError('Unexpected reference notebook archive')
    notebook=json.loads(package.read(names[0]))
sources=[]
for cell in notebook['cells']:
    if cell['cell_type']=='code':
        source=''.join(cell['source'])
        sources.append(source)
(root/'mirror_conversion_reference.txt').write_text('\n\n'.join(sources),encoding='utf-8')
for source in sources:
    if any(s in source for s in ('annotation','to_csv','groupby','x_center')):
        print(source[:7500])
prefix=root/'original-prefix.tar.gz'
if prefix.exists():
    try:
        with tarfile.open(prefix,mode='r|gz') as package:
            for index, member in enumerate(package):
                print('ORIGINAL_MEMBER',member.name,member.size)
                if index>=12: break
    except (EOFError,tarfile.ReadError) as error:
        print('BOUNDED_PREFIX_END',type(error).__name__)
