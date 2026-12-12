"""Freeze the completed crop quality phase after checking all historical indexes."""
import json
from pathlib import Path
import shutil
from shelf_audit.sku_retrieval import file_sha
from .fetch_gp180 import save

SOURCES=['shelf_audit/crop_quality.py','tests/test_crop_quality.py',
    'experiments/public_retail/calibrate_crop_quality.py','experiments/public_retail/prepare_quality_holdout.py','experiments/public_retail/run_quality_trial.py',
    'experiments/public_retail/verify_quality_trial.py','experiments/public_retail/render_quality_comparison.py','experiments/public_retail/inspect_quality_trial.py','experiments/public_retail/freeze_quality_evidence.py',
    'shelf_audit/conditional_tiling.py','shelf_audit/tiled_detection.py','shelf_audit/image_postprocess.py','shelf_audit/domain.py','shelf_audit/vision.py',
    'shelf_audit/model_labels.py','shelf_audit/image_evaluation.py','shelf_audit/sku_retrieval.py','experiments/public_retail/run_tile_trial.py',
    'experiments/public_retail/run_conditional_trial.py','experiments/public_retail/verify_tile_trial.py','experiments/public_retail/verify_conditional_trial.py',
    'experiments/public_retail/verify_gp180_baseline.py','experiments/public_retail/prepare_tile_holdout.py','experiments/public_retail/prepare_conditional_holdout.py',
    'experiments/public_retail/prepare_gp180_cohort.py','experiments/public_retail/fetch_gp180.py']

def freeze():
    target=Path('runs/crop-quality-evidence-index.json');history=Path('runs/crop-quality-history-verification-v1.json');snapshot=Path('runs/crop-quality-source-snapshot')
    if any(p.exists() for p in (target,history,snapshot)):raise ValueError('Preserve existing freeze')
    for part in ('calibration','cohort','trial'):assert json.loads(Path(f'runs/crop-quality-{part}-verification-v1.json').read_text())['status']=='PASS'
    cache={};indexes=[];unique=set();entries=0
    def digest(path):
        key=path.as_posix()
        if key not in cache:cache[key]=file_sha(path)
        return cache[key]
    for index in sorted(Path('runs').glob('*evidence-index.json')):
        rows=json.loads(index.read_text(encoding='utf-8'))['files'];bad=[]
        for r in rows:
            path=Path(r['path']);unique.add(path.as_posix());entries+=1
            if not path.is_file() or path.stat().st_size!=r['bytes'] or digest(path)!=r['sha256']:bad.append(r['path'])
        indexes.append(dict(index=index.as_posix(),sha256=digest(index),entries=len(rows),mismatches=bad))
    result=dict(status='PASS' if not any(i['mismatches'] for i in indexes) else 'FAIL',indexed_entries_checked=entries,unique_paths_checked=len(unique),indexes=indexes)
    save(history,result)
    if result['status']!='PASS':raise ValueError('Historical evidence changed')
    for name in SOURCES:
        out=snapshot/name;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(name,out)
    paths={p for folder in ['runs/crop-quality-calibration-v1','runs/crop-quality-holdout-v1','runs/crop-quality-trial-v1',snapshot.as_posix()] for p in Path(folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    paths.update(p for p in Path('runs').glob('crop-quality-*') if p.is_file() and p!=target)
    paths.update(Path(p) for p in ['docs/CROP_QUALITY_REPORT.md','docs/AGENT_HANDOFF_2026_10_06_QUALITY.md','CURRENT_STATUS_2026_10_06_QUALITY.md',
        'runs/resolution-comparison/artifacts/detector_research.pth','runs/resolution-comparison/artifacts/checkpoint.json','runs/label-audit/original-format/annotations_test.csv',
        'runs/conditional-calibration-v1/policy.json'])
    for entry in json.loads(Path('runs/crop-quality-calibration-v1/plan.json').read_text())['sources']:
        paths.update(Path(entry[k]) for k in ('baseline','candidate'))
    paths.update(Path(i['index']) for i in indexes)
    save(target,dict(scope='Baseline-preserving crop-quality development and fresh small-cohort evaluation; no production-policy activation',files=[dict(path=p.as_posix(),bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(paths)]))
    print(json.dumps(dict(status='PASS',historical_unique_files=len(unique),phase_files=len(paths),source_files=len(SOURCES),index_sha256=file_sha(target)),indent=2))

if __name__=='__main__':freeze()
