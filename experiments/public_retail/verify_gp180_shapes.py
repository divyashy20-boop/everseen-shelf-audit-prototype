"""Independent offline cohort, raw inference, selection and holdout accounting."""
import argparse
import json
from pathlib import Path
import statistics
import zlib
from PIL import Image
from shelf_audit.public_planogram import parse_annotations
from shelf_audit.sku_retrieval import file_sha
from shelf_audit.image_postprocess import suppress_predictions
from .fetch_gp180 import save
from .run_gp180 import pinned,sha
from .prepare_gp180_cohort import choose,dhash
from .verify_gp180_baseline import overlap


def verify(cohort,trial,output):
    cohort,trial,output=map(Path,(cohort,trial,output))
    if output.exists():raise ValueError('Preserve previous verification')
    m=json.loads((cohort/'manifest.json').read_text(encoding='utf-8'))
    index_path=Path('runs/gp180-source-v1/reference-archive-index.json')
    assert sha(index_path)==m['source_index_sha256']
    indexed={r['name']:r for r in json.loads(index_path.read_text(encoding='utf-8'))['members']}
    summary=json.loads((trial/'summary.json').read_text(encoding='utf-8'))
    plan=json.loads((trial/'predeclared-plan.json').read_text(encoding='utf-8'))
    pins=summary['pins'];assert pins['cohort_manifest_sha256']==sha(cohort/'manifest.json')
    assert pins['plan_sha256']==sha(trial/'predeclared-plan.json') and pins['checkpoint_sha256']==file_sha(plan['checkpoint'])
    registry=json.loads((cohort/'registry.json').read_text(encoding='utf-8'))
    assert m['registry_sha256']==sha(cohort/'registry.json')
    selected=json.loads((cohort/'selected-before-image-decode.json').read_text(encoding='utf-8'))
    assert choose(registry,m['rules'])==selected and sha(cohort/'selected-before-image-decode.json')==m['selected_sha256']
    assert {r['case'] for r in selected}=={r['case'] for r in m['records']}
    assert not ({r['store'] for r in m['records'] if r['split']=='calibration'}&{r['store'] for r in m['records'] if r['split']=='evaluation'})
    for r in registry:
        p=pinned(cohort,{'path':r['annotation_path'],'sha256':r['annotation_sha256']})
        assert zlib.crc32(p.read_bytes())==indexed[r['annotation_member']]['crc32']
    for r in m['records']:
        path=pinned(cohort,{'path':r['image_path'],'sha256':r['image_sha256']})
        assert zlib.crc32(path.read_bytes())==r['image_crc32']
        annotations=parse_annotations((cohort/r['annotation_path']).read_text(encoding='utf-8-sig'))
        assert [{k:v for k,v in a.items() if k!='outside_image'} for a in r['truth']]==annotations
        with Image.open(path) as image:
            import hashlib
            assert list(image.size)==r['size'] and dhash(image)==r['dhash']
            assert hashlib.sha256(image.convert('RGB').tobytes()).hexdigest()==r['pixel_sha256']
    for a in m['records']:
        for b in m['records']:
            if a['split']=='calibration' and b['split']=='evaluation':
                assert a['image_sha256']!=b['image_sha256'] and a['pixel_sha256']!=b['pixel_sha256']
                assert (a['dhash']^b['dhash']).bit_count()>4
    records=[]
    for path in sorted(trial.glob('*/*/s*.json')):
        r=json.loads(path.read_text(encoding='utf-8'));scene=next(s for s in m['records'] if s['case']==r['case'])
        assert r['split']==scene['split'] and r['store']==scene['store'] and r['image_sha256']==scene['image_sha256']
        expected,_=suppress_predictions(r['raw_predictions'],plan['geometry']);assert expected==r['predictions']
        w,h=scene['size']
        assert r['truth']==[{'annotation_id':a['row'],'bbox':[a['pixel_xyxy'][0]/w,a['pixel_xyxy'][1]/h,a['pixel_xyxy'][2]/w,a['pixel_xyxy'][3]/h],'sku':a['sku']} for a in scene['truth']]
        remaining=set(range(len(r['truth'])));matches=[]
        for i in sorted(range(len(expected)),key=lambda i:(-expected[i]['confidence'],i)):
            j=max(remaining,key=lambda j:(overlap(expected[i]['bbox'],r['truth'][j]['bbox']),-j)) if remaining else None
            score=overlap(expected[i]['bbox'],r['truth'][j]['bbox']) if j is not None else 0
            if score>=plan['match_iou']:remaining.remove(j);target=j
            else:target=None
            matches.append({'prediction':i,'truth':target,'iou':score})
        assert matches==r['matches'] and sorted(remaining)==r['missed']
        assert r['matched']==sum(x['truth'] is not None for x in matches)
        records.append(r)
    groups=[]
    for split,rows in (('calibration',summary['calibration']),('evaluation',summary['evaluation'])):
        for row in rows:
            rs=[r for r in records if r['split']==split and r['candidate']==row['candidate']]
            truth=sum(len(r['truth']) for r in rs);matched=sum(r['matched'] for r in rs);predictions=sum(len(r['predictions']) for r in rs)
            assert row=={'candidate':row['candidate'],'split':split,'scenes':len(rs),'truth':truth,'matched':matched,'predictions':predictions,
                         'recall':matched/truth,'annotation_precision':matched/predictions if predictions else None,
                         'median_ms':statistics.median(r['inference_ms'] for r in rs)}
            groups.append(row)
    best=min(summary['calibration'],key=lambda r:(-r['matched'],r['predictions'],next(c['long_side'] for c in plan['candidates'] if c['id']==r['candidate']),r['candidate']))
    assert summary['selection']['chosen_candidate']==best['candidate']
    base=next(r for r in summary['calibration'] if r['candidate']=='square640')
    gain=best['recall']-base['recall'];ratio=best['median_ms']/base['median_ms']
    assert summary['selection']['calibration_recall_gain']==gain
    assert summary['selection']['calibration_median_time_ratio']==ratio
    assert summary['selection']['promotion_allowed']==(gain>=plan['promotion_gate']['minimum_absolute_recall_gain'] and ratio<=plan['promotion_gate']['max_calibration_median_time_ratio'])
    assert {r['candidate'] for r in summary['evaluation']}=={'square640',best['candidate']}
    selection_time=(trial/'selection.json').stat().st_mtime_ns
    assert all(p.stat().st_mtime_ns>=selection_time for p in (trial/'evaluation').glob('*/*.json'))
    assert summary['operational_events']==0 and not summary['production_policy_changed']
    assert summary['gpu_calls_scored']==len(records)
    report={'status':'PASS','scenes':len(m['records']),'original_annotation_files':len(registry),'scored_gpu_calls':len(records),
            'calibration':summary['calibration'],'evaluation':summary['evaluation'],'selected':best['candidate'],
            'promotion_allowed':summary['selection']['promotion_allowed'],
            'selection_precedes_evaluation_files':True,'scope':'Byte bindings, original truth, NMS replay, independent IoU/metric/selection accounting; file times supplement sequential runner code, not cryptographic execution attestations'}
    save(output,report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cohort',default='runs/gp180-cohort-v1');p.add_argument('--trial',default='runs/gp180-shapes-v1')
    p.add_argument('--output',default='runs/gp180-shapes-verification-v1.json');a=p.parse_args();verify(a.cohort,a.trial,a.output)
