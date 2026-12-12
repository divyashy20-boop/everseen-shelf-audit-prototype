"""Read-only independent artifact accounting, without the active path/member helpers."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import zlib
from .fetch_gp180 import save


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(run,output):
    run,output=Path(run),Path(output)
    if output.exists():raise ValueError('Preserve previous verification')
    report=read(run/'summary.json');records=read(run/'registry.json');pins=report['pins']
    archive_index=Path('runs/gp180-source-v1/reference-archive-index.json')
    assert sha(archive_index)==pins['source_member_index_sha256']
    indexed={m['name']:m for m in read(archive_index)['members']}
    original_registry=Path('runs/gp180-cohort-v1/registry.json')
    assert sha(original_registry)==pins['original_registry_sha256']
    previous={r['case']:r for r in read(original_registry)}
    original_manifest=Path('runs/gp180-cohort-v1/manifest.json')
    assert sha(original_manifest)==pins['original_cohort_manifest_sha256']
    selected={r['case']:r for r in read(original_manifest)['records']}
    assert sha(run/'registry.json')==pins['registry_sha256']
    assert len(records)==len(previous)==len({r['case'] for r in records})
    count=0;prefixes=Counter();families=Counter();stores=Counter();negative=0;refs=set();upper=set()
    newly=[];unchanged=0;selected_count=0;uppercase_scenes=0
    for record in records:
        old=previous[record['case']]
        source=Path('runs/gp180-cohort-v1')/old['annotation_path']
        assert record['source_path']==source.as_posix()
        assert sha(source)==record['source_sha256']==old['annotation_sha256']
        payload=source.read_bytes();member=indexed[old['annotation_member']]
        assert len(payload)==member['uncompressed'] and zlib.crc32(payload)==member['crc32']==record['source_crc32']
        truth_path=run/'truth'/(record['case']+'.json')
        assert record['truth_path']==truth_path.relative_to(run).as_posix()
        assert sha(truth_path)==record['truth_sha256']
        truth=read(truth_path);lines=payload.decode('utf-8-sig').splitlines()
        assert len(truth)==record['annotations']==len(lines)
        scene_prefixes=Counter()
        for row,(line,annotation) in enumerate(zip(lines,truth),1):
            raw,coordinates=line.split(',[',1)
            match=re.fullmatch(r'\[(-?\d+),\s*(-?\d+)\],\[(-?\d+),\s*(-?\d+)\],\[(-?\d+),\s*(-?\d+)\],\[(-?\d+),\s*(-?\d+)\],?', '['+coordinates)
            assert match is not None
            values=list(map(int,match.groups()));x1,y1,x2,_,_,y2,_,_=values
            assert values==[x1,y1,x2,y1,x2,y2,x1,y2] and x1<x2 and y1<y2
            if raw.startswith('X:/Grocery stores/Grocery_products/Training//'):
                ref=raw.split('Training//',1)[1];kind='X_author'
            else:
                assert raw.startswith('D:/Dataset/Grocery_products/Training/')
                ref=raw.split('Training/',1)[1];kind='D_author'
            assert annotation=={'row':row,'sku':'gp180:'+ref,'reference':ref,
                                'pixel_xyxy':[x1,y1,x2,y2],'negative_coordinate':min(values)<0}
            scene_prefixes[kind]+=1;families[ref.split('/')[1]]+=1;negative+=min(values)<0
        assert dict(scene_prefixes)==record['prefix_counts'];prefixes.update(scene_prefixes)
        scene_refs=sorted({a['reference'] for a in truth});assert scene_refs==record['references']
        assert {b['reference'] for b in record['reference_bindings']}==set(scene_refs)
        assert len(record['reference_bindings'])==len(scene_refs)
        scene_upper=False
        for binding in record['reference_bindings']:
            expected='Training/'+binding['reference'];actual=binding['member']
            available=[p for p in (expected,expected[:-4]+'.JPG') if p in indexed]
            assert available==[actual]
            kind='exact' if actual==expected else 'uppercase_JPG_extension'
            assert binding=={'reference':binding['reference'],'member':actual,'binding':kind,
                             'crc32':indexed[actual]['crc32'],'bytes':indexed[actual]['uncompressed']}
            if kind!='exact':upper.add(binding['reference']);scene_upper=True
        assert record['shelf_member']==old['shelf_member'] and record['shelf_member'] in indexed
        assert record['status']=='member_resolved' and record['missing_members']==[]
        assert record['previous_status']==old['status'] and record['store']==old['store']
        if old['status']=='eligible':assert old['annotations']==len(truth);unchanged+=1
        else:newly.append(record['case'])
        if record['case'] in selected:
            assert truth==[{k:v for k,v in a.items() if k!='outside_image'} for a in selected[record['case']]['truth']]
            selected_count+=1
        count+=len(truth);stores[record['store']]+=len(truth);refs.update(scene_refs);uppercase_scenes+=scene_upper
    assert report['annotation_files']==report['member_resolved_files']==len(records)
    assert report['annotation_rows']==count and report['unique_references']==len(refs)
    assert report['prefix_rows']==dict(prefixes) and report['family_rows']==dict(families)
    assert report['rows_by_store']==dict(stores) and report['negative_coordinate_rows']==negative
    assert report['newly_parseable_cases']==newly and report['previously_eligible_files_unchanged']==unchanged
    assert report['consumed_cohort_scenes_unchanged']==selected_count
    assert report['uppercase_extension_references']==sorted(upper) and report['scenes_using_uppercase_extension']==uppercase_scenes
    assert report['operational_events']==0 and not report['production_policy_changed'] and not report['soft_drinks_failure_solved']
    result={'status':'PASS','run_summary_sha256':sha(run/'summary.json'),'files':len(records),
            'original_rows_preserved':count,'references_bound':len(refs),'consumed_scenes_preserved':selected_count,
            'uppercase_extension_references':len(upper),'scope':'Independent original-coordinate and canonical-identity readback; exact indexed-member bindings and saved count replay; no image/field accuracy'}
    save(output,result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',default='runs/gp180-annotation-normalization-v3')
    parser.add_argument('--output',default='runs/gp180-normalization-verification-v1.json');args=parser.parse_args()
    verify(args.run,args.output)
