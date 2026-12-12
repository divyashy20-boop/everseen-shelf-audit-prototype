"""Preserve completed adaptation sources and check every historical evidence index."""
import json
from pathlib import Path
import shutil
from shelf_audit.sku_retrieval import file_sha
from .fetch_gp180 import save

SOURCES=['shelf_audit/public_shelf_data.py',
         'experiments/public_retail/research_detector_sources.py',
         'experiments/public_retail/prepare_hitl_shelves.py',
         'experiments/public_retail/verify_hitl_intake.py',
         'experiments/public_retail/hitl_detector_trial.py',
         'experiments/public_retail/verify_hitl_trial.py',
         'experiments/public_retail/render_hitl_comparison.py',
         'experiments/public_retail/freeze_hitl_evidence.py',
         'tests/test_public_shelf_data.py','tests/test_hitl_trial_gate.py',
         'experiments/public_retail/fetch_gp180.py','experiments/public_retail/prepare_gp180_cohort.py',
         'experiments/public_retail/verify_gp180_baseline.py',
         'shelf_audit/vision.py','shelf_audit/model_labels.py','shelf_audit/domain.py',
         'shelf_audit/image_postprocess.py','shelf_audit/image_evaluation.py','shelf_audit/sku_retrieval.py']


def freeze():
    target=Path('runs/hitl-adaptation-evidence-index.json')
    history=Path('runs/hitl-adaptation-history-verification-v1.json')
    snapshot=Path('runs/hitl-adaptation-source-snapshot')
    if any(p.exists() for p in (target,history,snapshot)):raise ValueError('Preserve previous freeze')
    cache={};indexes=[];unique=set();entries=0
    def digest(path):
        key=path.as_posix()
        if key not in cache:cache[key]=file_sha(path)
        return cache[key]
    for index in sorted(Path('runs').glob('*evidence-index.json')):
        value=json.loads(index.read_text(encoding='utf-8'));mismatches=[]
        for row in value['files']:
            path=Path(row['path']);unique.add(path.as_posix());entries+=1
            if not path.is_file() or path.stat().st_size!=row['bytes'] or digest(path)!=row['sha256']:
                mismatches.append(row['path'])
        indexes.append(dict(index=index.as_posix(),sha256=digest(index),entries=len(value['files']),mismatches=mismatches))
    result=dict(status='PASS' if not any(r['mismatches'] for r in indexes) else 'FAIL',
                indexed_entries_checked=entries,unique_paths_checked=len(unique),indexes=indexes)
    save(history,result)
    if result['status']!='PASS':raise ValueError('Historical evidence changed')
    for name in SOURCES:
        destination=snapshot/name;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(name,destination)
    directories=['runs/detector-data-research-v1','runs/hitl-shelves-source-v1',
                 'runs/hitl-shelves-prepared-v1','runs/hitl-shelves-prepared-v2',
                 'runs/hitl-intake-failed-v1-source','runs/hitl-detector-trial-v1',
                 'runs/hitl-detector-trial-v2',snapshot.as_posix()]
    paths={p for directory in directories for p in Path(directory).rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    paths.update(p for p in Path('runs').glob('hitl-*') if p.is_file() and p!=target)
    paths.update(Path(name) for name in ['docs/HITL_DETECTOR_ADAPTATION.md',
        'docs/AGENT_HANDOFF_2026_10_05_HITL.md','CURRENT_STATUS_2026_10_05_HITL.md',
        '.venv-detector-train/Lib/site-packages/ps1_shared_runtime.pth'])
    files=[dict(path=p.as_posix(),bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(paths)]
    save(target,dict(scope='Bounded public HITL adaptation, rejected candidate; original labels/attempts and source snapshots preserved; no production promotion',files=files))
    print(json.dumps(dict(status='PASS',historical_unique_files=len(unique),new_files=len(files),
                         source_files=len(SOURCES),index_sha256=file_sha(target)),indent=2))


if __name__=='__main__':freeze()
