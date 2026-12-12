"""Executable independent expected-graph/label-count intake and controlled core checks."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from shelf_audit.public_planogram import import_graph,parse_annotations,compare_counts
from shelf_audit.domain import Detection,Zone
from shelf_audit.engine import audit
from .fetch_gp180 import save

CASES=('s2_9','s4_46')
CODE=('shelf_audit/public_planogram.py','shelf_audit/domain.py','shelf_audit/engine.py',
      'shelf_audit/planogram.py','experiments/public_retail/range_file.py',
      'experiments/public_retail/fetch_gp180.py','experiments/public_retail/fetch_gp180_annotations.py',
      'experiments/public_retail/run_gp180.py','experiments/public_retail/verify_gp180.py',
      'tests/test_public_planogram.py','tests/test_public_range.py','pyproject.toml')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pinned(root,item):
    root=Path(root).resolve();path=(root/item['path']).resolve()
    if (not path.is_relative_to(root) or not path.is_file() or sha(path)!=item['sha256']
            or ('bytes' in item and path.stat().st_size!=item['bytes'])):
        raise ValueError('Source file hash or containment mismatch')
    return path


def sources(source,annotations):
    source,annotations=Path(source),Path(annotations)
    sm=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    am=json.loads((annotations/'manifest.json').read_text(encoding='utf-8'))
    if sha(source/'manifest.json')!=am['source_manifest_sha256'] or sha(source/'reference-archive-index.json')!=am['source_index_sha256']:
        raise ValueError('Annotation intake source mismatch')
    for item in sm['sources']+sm['archive_ranges']:pinned(source,item)
    for item in am['members']+am['archive_ranges']:pinned(annotations,item)
    return sm,am,json.loads((source/'reference-archive-index.json').read_text(encoding='utf-8'))


def controlled(graph):
    chain=next(c for c in graph['horizontal_chains'] if len(c['sequence'])>1)
    z=Zone('injected-chain',(0,0,1,1),expected=chain['expected'],sequence=chain['sequence'],order_x_tolerance=0)
    skus=chain['skus'];swap=list(skus);j=next(i for i,s in enumerate(skus) if s!=skus[0]);swap[0],swap[j]=swap[j],swap[0]
    trials={'baseline':skus,'one_removed':skus[1:],'groups_swapped':swap,'one_unknown':[None]+skus[1:]}
    result=[]
    for name,labels in trials.items():
        ds=[Detection((.02+i*.9/len(skus),.4,.02+(i+.7)*.9/len(skus),.6),.9,s) for i,s in enumerate(labels)]
        issues,states=audit([z],ds,{},0)
        result.append({'case':name,'source_chain_root':chain['root'],'injected_skus':labels,
                       'issues':list(issues.values()),'state':states[0],
                       'scope':'Injected geometry/identities; software check, not a measured shelf scene'})
    assert not result[0]['issues']
    assert any(i['kind'] in ('LOW_FACINGS','SHELF_STOCKOUT') for i in result[1]['issues'])
    assert any(i['kind']=='PLANOGRAM_ORDER' for i in result[2]['issues'])
    assert result[3]['state']['uncertain'] and not any(i['kind'] in ('LOW_FACINGS','SHELF_STOCKOUT','PLANOGRAM_ORDER') for i in result[3]['issues'])
    return result


def run(source,annotations,output):
    source,annotations,output=map(Path,(source,annotations,output));sm,am,index=sources(source,annotations)
    if output.exists():raise ValueError('Preserve existing GP benchmark output')
    output.mkdir(parents=True);cases=[];archive={m['name']:m for m in index['members']}
    for name in CASES:
        graph=import_graph(json.loads((source/'graphs'/f'{name}.json').read_text(encoding='utf-8')))
        labels=parse_annotations((annotations/'members/bb'/f'{name}.csv').read_text(encoding='utf-8'))
        original=json.loads((annotations/'members/planos'/f'{name}.json').read_text(encoding='utf-8'))
        try:import_graph(original);original_status='valid_horizontal_graph'
        except ValueError as error:original_status=str(error)
        store,image=name[1:].split('_');photo=f'Testing/store{store}/images/{image}.jpg'
        refs=[{'reference':ref,'archive_member':'Training/'+ref,'crc32':archive['Training/'+ref]['crc32'],
               'bytes':archive['Training/'+ref]['uncompressed'],'acquired':False} for ref in graph['references']]
        record={'case':name,'graph':graph,'annotations':labels,'comparison':compare_counts(graph,labels),
                'original_graph_validation':original_status,'expected_graph_source':'Pinned published corrected gist, independently supplied',
                'shelf_image':{'archive_member':photo,'bytes':archive[photo]['uncompressed'],'crc32':archive[photo]['crc32'],'acquired':False},
                'reference_images':refs,'controlled_checks':controlled(graph)}
        save(output/f'{name}.json',record);cases.append(record)
    summary={'scope':'Research annotation accounting and controlled software checks only',
             'cases':[{'case':r['case'],**r['comparison']} for r in cases],
             'readiness':{'independent_expected_graphs':True,'original_labelled_boxes':True,
                          'matching_shelf_images':False,'matching_reference_images':False,
                          'camera_calibration':False,'gp_sku_gallery':False,'neural_evaluation':False,
                          'field_stockout_or_order_accuracy':False},
             'terms':'Dataset README: academic research only; commercial use prohibited; images copyright respective owners',
             'whole_archive_verified':False,'etag_available':any(r['etag'] for r in am['archive_ranges']),
             'downloaded_annotation_bytes':am['downloaded_bytes'],'controlled_checks':sum(len(r['controlled_checks']) for r in cases),
             'operational_events':0,
             'next_gate':'Acquire matching images/references and independently calibrate shelf zones; do not reuse RPC identity gallery as GP truth'}
    save(output/'summary.json',summary)
    provenance=[]
    for label,root in (('source',source),('annotations',annotations)):
        for p in sorted(root.rglob('*')):
            if p.is_file():provenance.append({'path':p.as_posix(),'bytes':p.stat().st_size,'sha256':sha(p),'role':label})
    snap=output/'source_snapshot'
    for name in CODE:
        target=snap/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(name,target)
    save(output/'provenance.json',provenance)
    files=[{'path':p.relative_to(output).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)}
           for p in sorted(output.rglob('*')) if p.is_file()]
    save(output/'evidence-index.json',{'source':source.as_posix(),'annotations':annotations.as_posix(),'files':files})
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',default='runs/gp180-source-v1')
    p.add_argument('--annotations',default='runs/gp180-annotations-v3');p.add_argument('--output',default='runs/gp180-benchmark-v1')
    a=p.parse_args();run(a.source,a.annotations,a.output)
