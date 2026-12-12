"""Offline annotation inventory; preserve source bytes and previously consumed holdout."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import zlib
from shelf_audit.public_planogram import parse_annotations
from shelf_audit.public_members import resolve_reference_member
from .fetch_gp180 import save


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def baseline_parser(index_path):
    # Agent-owned frozen local parser, never the downloaded author's Python code.
    path=Path('runs/gp180-shapes-source-snapshot/shelf_audit/public_planogram.py')
    entry=next(r for r in read(index_path)['files'] if r['path']==path.as_posix())
    if sha(path)!=entry['sha256']:raise ValueError('Frozen original parser changed')
    spec=importlib.util.spec_from_file_location('gp180_frozen_parser',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.parse_annotations,entry['sha256']


def raw_rows(text):
    """Independent readback of four integer corner pairs, without importer helpers."""
    result=[]
    for line in text.splitlines():
        path,coords=line.split(',[',1)
        corners=re.findall(r'\[(-?\d+),\s*(-?\d+)\]','['+coords)
        if len(corners)!=4:raise ValueError('Independent corner readback failed')
        points=[list(map(int,p)) for p in corners]
        x1,y1=points[0];x2,y2=points[2]
        if points!=[[x1,y1],[x2,y1],[x2,y2],[x1,y2]]:raise ValueError('Corner order differs')
        # Exact strings deliberately independent of the active parser's constants.
        if path.startswith('X:/Grocery stores/Grocery_products/Training//'):
            ref=path[len('X:/Grocery stores/Grocery_products/Training//'):];kind='X_author'
        elif path.startswith('D:/Dataset/Grocery_products/Training/'):
            ref=path[len('D:/Dataset/Grocery_products/Training/'):];kind='D_author'
        else:ref=path;kind='relative'
        result.append({'reference':ref,'coordinates':[x1,y1,x2,y2],'prefix':kind})
    return result


def normalize(output):
    output=Path(output)
    if output.exists():raise ValueError('Preserve previous normalization run')
    cohort=Path('runs/gp180-cohort-v1');old_manifest=read(cohort/'manifest.json')
    index_path=Path('runs/gp180-source-v1/reference-archive-index.json')
    if sha(index_path)!=old_manifest['source_index_sha256']:raise ValueError('Source member index changed')
    registry_path=cohort/'registry.json'
    if sha(registry_path)!=old_manifest['registry_sha256']:raise ValueError('Frozen registry changed')
    indexed={r['name']:r for r in read(index_path)['members']}
    old_registry=read(registry_path)
    annotation_members={n for n in indexed if re.fullmatch(r'bb/s\d+_\d+\.csv',n)}
    if annotation_members!={r['annotation_member'] for r in old_registry}:raise ValueError('Incomplete annotation intake')
    evidence_index=Path('runs/gp180-shapes-evidence-index.json')
    old_parse,old_parser_sha=baseline_parser(evidence_index)
    output.mkdir(parents=True)
    (output/'truth').mkdir()
    records=[];prefixes=Counter();families=Counter();by_store=Counter();promoted=[]
    unchanged=0;selected_unchanged=0;negative=0;uppercase=set()
    for previous in old_registry:
        name=previous['annotation_member']
        # These are canonical local intake paths, never references from author CSVs.
        if previous['annotation_path']!='metadata/'+name:raise ValueError('Unexpected local annotation path')
        path=cohort/previous['annotation_path'];payload=path.read_bytes()
        if (sha(path)!=previous['annotation_sha256'] or len(payload)!=indexed[name]['uncompressed']
                or zlib.crc32(payload)!=indexed[name]['crc32']):raise ValueError('Original CSV bytes changed')
        text=payload.decode('utf-8-sig');rows=parse_annotations(text);raw=raw_rows(text)
        if len(raw)!=len(rows):raise ValueError('Original row count changed')
        for number,(a,b) in enumerate(zip(rows,raw),1):
            if (a['row']!=number or a['reference']!=b['reference'] or a['pixel_xyxy']!=b['coordinates']
                    or a['sku']!='gp180:'+b['reference']
                    or a['negative_coordinate']!=(min(b['coordinates'])<0)):
                raise ValueError('Original row identity/coordinates changed')
            prefixes[b['prefix']]+=1;families[a['reference'].split('/')[1]]+=1
            negative+=a['negative_coordinate']
        if previous['status']=='eligible':
            if rows!=old_parse(text) or len(rows)!=previous['annotations']:raise ValueError('Previously eligible truth changed')
            unchanged+=1
        else:
            try:old_parse(text)
            except ValueError:pass
            else:raise ValueError('Previous quarantine not reproduced')
            promoted.append(previous['case'])
        selected=next((s for s in old_manifest['records'] if s['case']==previous['case']),None)
        if selected:
            if rows!=[{k:v for k,v in a.items() if k!='outside_image'} for a in selected['truth']]:
                raise ValueError('Consumed cohort truth changed')
            selected_unchanged+=1
        store,image=re.fullmatch(r'bb/s(\d+)_(\d+)\.csv',name).groups()
        if previous['case']!=f's{store}_{image}' or previous['store']!=store:raise ValueError('Scene binding differs')
        shelf=f'Testing/store{store}/images/{image}.jpg'
        references=sorted({a['reference'] for a in rows})
        bindings=[resolve_reference_member(p,indexed) for p in references]
        missing=['Training/'+p for p,b in zip(references,bindings) if b is None]
        if shelf not in indexed:missing.append(shelf)
        bindings=[b|{'crc32':indexed[b['member']]['crc32'],'bytes':indexed[b['member']]['uncompressed']}
                  for b in bindings if b is not None]
        uppercase.update(b['reference'] for b in bindings if b['binding']=='uppercase_JPG_extension')
        record={'case':previous['case'],'store':store,'source_path':path.as_posix(),
                'source_sha256':sha(path),'source_crc32':zlib.crc32(payload),
                'previous_status':previous['status'],'annotations':len(rows),'references':references,
                'prefix_counts':dict(Counter(r['prefix'] for r in raw)),
                'reference_bindings':bindings,
                'shelf_member':shelf,'missing_members':missing,
                'status':'member_resolved' if not missing else 'missing_members',
                'truth_path':'truth/'+previous['case']+'.json'}
        save(output/record['truth_path'],rows);record['truth_sha256']=sha(output/record['truth_path'])
        records.append(record);by_store[store]+=len(rows)
    save(output/'registry.json',records)
    report={'scope':'Metadata parsing and indexed-member resolution only; no new image decode, neural inference or field validation',
            'annotation_files':len(records),'member_resolved_files':sum(not r['missing_members'] for r in records),
            'annotation_rows':sum(r['annotations'] for r in records),'unique_references':len({p for r in records for p in r['references']}),
            'previously_eligible_files_unchanged':unchanged,'consumed_cohort_scenes_unchanged':selected_unchanged,
            'newly_parseable_cases':promoted,'prefix_rows':dict(prefixes),'family_rows':dict(sorted(families.items())),
            'uppercase_extension_references':sorted(uppercase),
            'scenes_using_uppercase_extension':sum(any(b['binding']=='uppercase_JPG_extension' for b in r['reference_bindings']) for r in records),
            'rows_by_store':dict(sorted(by_store.items())),'negative_coordinate_rows':negative,
            'production_policy_changed':False,'operational_events':0,'soft_drinks_failure_solved':False,
            'holdout_policy':'Previous 16 scenes remain consumed; inventory expansion creates no new held-out test',
            'archive_terms':'Academic research only; no commercial use',
            'pins':{'source_member_index_sha256':sha(index_path),'original_registry_sha256':sha(registry_path),
                    'original_cohort_manifest_sha256':sha(cohort/'manifest.json'),
                    'frozen_parser_sha256':old_parser_sha,'frozen_parser_evidence_index_sha256':sha(evidence_index),
                    'active_parser_sha256':sha('shelf_audit/public_planogram.py'),'registry_sha256':sha(output/'registry.json')}}
    save(output/'summary.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',default='runs/gp180-annotation-normalization-v3')
    normalize(parser.parse_args().output)
