"""Validate a human-exported review, copy and checksum it without replacing prior labels."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from shelf_audit.visibility_labels import validate_labels
from shelf_audit.sku_retrieval import file_sha

p=argparse.ArgumentParser(description=__doc__); p.add_argument('--review',type=Path,default=Path('runs/visibility-review'))
p.add_argument('--labels-file',type=Path,required=True); p.add_argument('--name',default='labels_human.json'); a=p.parse_args()
if Path(a.name).name!=a.name or not a.name.endswith('.json'): p.error('Use a simple JSON filename')
manifest=a.review/'manifest.json'; value=json.loads(a.labels_file.read_text(encoding='utf-8-sig'))
validate_labels(value,json.loads(manifest.read_text()),file_sha(manifest))
if value['reviewer']['kind']!='human': p.error('Human review import requires an explicitly human reviewer')
target=a.review/a.name; frozen=target.with_suffix('.sha256')
if target.exists() or frozen.exists(): raise ValueError('Preserve existing labels; choose a fresh --name')
target.write_text(json.dumps(value,indent=2),encoding='utf-8'); frozen.write_text(file_sha(target)+'\n')
print(json.dumps({'labels':str(target.resolve()),'sha256':file_sha(target),'independently_adjudicated':value['reviewer']['independently_adjudicated']}))
