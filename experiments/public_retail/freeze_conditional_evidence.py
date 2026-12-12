"""Verify historical evidence and freeze this conditional routing phase."""
import json
from pathlib import Path
import shutil
from shelf_audit.sku_retrieval import file_sha
from .fetch_gp180 import save

SOURCES=['shelf_audit/conditional_tiling.py','tests/test_conditional_tiling.py',
    'experiments/public_retail/calibrate_conditional_tiling.py','experiments/public_retail/prepare_conditional_holdout.py',
    'experiments/public_retail/run_conditional_trial.py','experiments/public_retail/verify_conditional_trial.py',
    'experiments/public_retail/render_conditional_comparison.py','experiments/public_retail/inspect_conditional_errors.py','experiments/public_retail/freeze_conditional_evidence.py',
    'shelf_audit/tiled_detection.py','shelf_audit/image_postprocess.py','shelf_audit/vision.py','shelf_audit/model_labels.py',
    'shelf_audit/domain.py','shelf_audit/image_evaluation.py','shelf_audit/sku_retrieval.py',
    'experiments/public_retail/fetch_gp180.py','experiments/public_retail/run_tile_trial.py','experiments/public_retail/verify_tile_trial.py',
    'experiments/public_retail/prepare_tile_holdout.py','experiments/public_retail/prepare_gp180_cohort.py','experiments/public_retail/verify_gp180_baseline.py']

def freeze():
    target=Path('runs/conditional-evidence-index.json');history=Path('runs/conditional-history-verification-v1.json');snapshot=Path('runs/conditional-source-snapshot')
    if any(p.exists() for p in (target,history,snapshot)):raise ValueError('Preserve existing freeze')
    for stage in ('calibration','cohort','trial'):assert json.loads(Path(f'runs/conditional-{stage}-verification-v1.json').read_text())['status']=='PASS'
    cache={};indexes=[];unique=set();entries=0
    def digest(path):
        key=path.as_posix()
        if key not in cache:cache[key]=file_sha(path)
        return cache[key]
    for index in sorted(Path('runs').glob('*evidence-index.json')):
        value=json.loads(index.read_text(encoding='utf-8'));mismatches=[]
        for row in value['files']:
            path=Path(row['path']);entries+=1;unique.add(path.as_posix())
            if not path.is_file() or path.stat().st_size!=row['bytes'] or digest(path)!=row['sha256']:mismatches.append(row['path'])
        indexes.append(dict(index=index.as_posix(),sha256=digest(index),entries=len(value['files']),mismatches=mismatches))
    result=dict(status='PASS' if not any(r['mismatches'] for r in indexes) else 'FAIL',indexed_entries_checked=entries,unique_paths_checked=len(unique),indexes=indexes)
    save(history,result)
    if result['status']!='PASS':raise ValueError('Historical indexed files changed')
    for name in SOURCES:
        dest=snapshot/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(name,dest)
    paths={p for folder in ['runs/conditional-calibration-v1','runs/conditional-holdout-v1','runs/conditional-trial-v1',snapshot.as_posix()] for p in Path(folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    paths.update(p for p in Path('runs').glob('conditional-*') if p.is_file() and p!=target)
    paths.update(Path(name) for name in ['docs/CONDITIONAL_TILING_REPORT.md','docs/AGENT_HANDOFF_2026_10_06_CONDITIONAL.md',
        'CURRENT_STATUS_2026_10_06_CONDITIONAL.md','runs/resolution-comparison/artifacts/detector_research.pth',
        'runs/resolution-comparison/artifacts/checkpoint.json','runs/label-audit/original-format/annotations_test.csv'])
    for source in json.loads(Path('runs/conditional-calibration-v1/plan.json').read_text())['development_sources']:paths.add(Path(source['path']))
    paths.update(Path(index['index']) for index in indexes)
    rows=[dict(path=p.as_posix(),bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(paths)]
    save(target,dict(scope='Conditional tiling with consumed-data fit and fresh public evaluation; active production baseline unchanged',files=rows))
    print(json.dumps(dict(status='PASS',historical_unique_files=len(unique),phase_files=len(rows),source_files=len(SOURCES),index_sha256=file_sha(target)),indent=2))

if __name__=='__main__':freeze()
