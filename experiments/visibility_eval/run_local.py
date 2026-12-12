"""Frozen-label model-only audit and separate externally supplied clear-recovery replay."""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np,torch
from PIL import Image
from shelf_audit.camera_geometry import CameraCalibration
from shelf_audit.zone_visibility import ZoneVisibility
from shelf_audit.person_masks import PersonMaskModel
from shelf_audit.visibility_labels import load_labels,blocked_metrics
from shelf_audit.visibility_recovery import VisibilityRecovery
from shelf_audit.sku_retrieval import file_sha


def main(review,output,labels_name):
    manifest_path=review/'manifest.json'; labels_path=review/labels_name; freeze_path=labels_path.with_suffix('.sha256')
    labels,m=load_labels(labels_path,manifest_path,freeze_path); p=m['protocol']
    if (output/'summary.json').exists() or (output/'trace.json').exists(): raise ValueError('Preserve measured output')
    assert file_sha(p['source_video'])==p['source_video_sha256'] and file_sha(p['calibration'])==p['calibration_sha256']
    assert file_sha(p['person_mask_weights'])==p['person_mask_sha256']
    for row in m['rows']:
        if file_sha(review/row['frame'])!=row['frame_sha256']: raise ValueError('Original review frame changed')
    c=CameraCalibration.load(p['calibration']); output.mkdir(exist_ok=True)
    snapshot=output/'source_snapshot'; snapshot.mkdir(exist_ok=True); pins={}
    for name in ('visibility_recovery','visibility_labels','zone_visibility','person_masks','camera_geometry','video_monitor','domain','sku_retrieval'):
        path=Path('shelf_audit')/(name+'.py'); pins[name]=file_sha(path); (snapshot/path.name).write_bytes(path.read_bytes())
    for path in (Path(__file__),manifest_path,labels_path): (snapshot/path.name).write_bytes(path.read_bytes())
    (snapshot/'protocol.json').write_text(json.dumps(p,indent=2))
    torch.set_float32_matmul_precision('highest'); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    model=PersonMaskModel(p['person_mask_weights'],p['person_mask_metadata'])
    class Provider:
        def predict(self,image): self.last=model.predict(image); return self.last
    provider=Provider(); automatic=ZoneVisibility(c,provider,p['blocked_fraction'])
    class SavedMask:
        def predict(self,image): return provider.last
    external=ZoneVisibility(c,SavedMask(),p['blocked_fraction'])
    recovery=VisibilityRecovery([name for name,r in c.zones],**p['recovery'])
    with Image.open(review/m['rows'][0]['frame']) as image:
        for _ in range(2): model.predict(image)
    rows=[]; latencies=[]
    for sample,truth in zip(m['rows'],labels['rows']):
        with Image.open(review/sample['frame']) as f: image=f.convert('RGB')
        torch.cuda.synchronize(); started=time.perf_counter(); evidence=automatic.evaluate(image,None)
        elapsed=(time.perf_counter()-started)*1000; latencies.append(elapsed)
        if evidence['provider']['status']!='evaluated': raise RuntimeError('Person model failed; preserve diagnostics before claiming successful audit')
        mask=output/f"mask_{sample['sequence']:04d}.npz"; np.savez_compressed(mask,person_mask=provider.last['person_mask'])
        supplied={name:truth['zones'][name]['visible'] for name,r in c.zones}
        teacher=external.evaluate(image,supplied)
        recovered=recovery.update(sample['timestamp'],{name:z['visible'] for name,z in teacher['zones'].items()},c.context_id+':'+file_sha(manifest_path))
        rows.append({'sequence':sample['sequence'],'timestamp':sample['timestamp'],'split':sample['split'],'group':sample['group'],
                     'zone_visibility_model_only':evidence,'mask':mask.name,'mask_sha256':file_sha(mask),
                     'visibility_total_ms':elapsed,'external_clear_with_model_veto':teacher,'external_clear_recovery':recovered})
    metrics={}
    for split in sorted({r['split'] for r in rows}|{'all'}):
        targets=[(r,t) for r,t in zip(rows,labels['rows']) if split=='all' or r['split']==split]
        truth=[t['zones'][name]['visible'] for r,t in targets for name,_ in c.zones]
        predicted=[r['zone_visibility_model_only']['zones'][name]['visible'] for r,t in targets for name,_ in c.zones]
        metrics[split]=blocked_metrics(truth,predicted)
    confirmations=[{'sequence':r['sequence'],'timestamp':r['timestamp'],'zone':name,
                    'clear_since':z['clear_since'],'clear_observations':z['clear_observations']}
                   for r in rows for name,z in r['external_clear_recovery']['zones'].items() if z['visible'] is True]
    release_reasons=[]
    if not labels['reviewer']['independently_adjudicated'] or labels['reviewer']['kind']!='human': release_reasons.append('independent_human_adjudication_missing')
    if metrics['all']['labeled_blocked']==0: release_reasons.append('no_labeled_blocked_zone_examples')
    release_reasons+=['one_camera_one_subject_temporally_correlated_samples','automatic_clear_classifier_not_implemented']
    summary={'schema_version':1,'status':'completed','review_path':str(review.resolve()),'manifest_sha256':file_sha(manifest_path),
             'labels_file':labels_name,'labels_sha256':file_sha(labels_path),'reviewer':labels['reviewer'],
             'source_video_sha256':p['source_video_sha256'],'calibration_sha256':p['calibration_sha256'],'calibration_id':c.context_id,
             'person_mask_sha256':file_sha(p['person_mask_weights']),'person_metadata_sha256':file_sha(p['person_mask_metadata']),
             'source_code_sha256':pins,'samples':len(rows),'zone_snapshots':len(rows)*len(c.zones),'model_only_metrics':metrics,
             'visibility_total_ms':{'median':float(np.median(latencies)),'p95':float(np.percentile(latencies,95))},
             'person_model_median_ms':float(np.median([r['zone_visibility_model_only']['provider']['model_ms'] for r in rows])),
             'external_clear_recovery_confirmations':confirmations,
             'external_clear_global_confirmed_snapshots':sum(r['external_clear_recovery']['global_visibility'] is True for r in rows),
             'automatic_clear_or_deployment_gate_passed':False,'gate_reasons':release_reasons,'operational_alerts':False,
             'runtime':{'torch':torch.__version__,'torchvision':__import__('importlib.metadata',fromlist=['version']).version('torchvision'),
                        'gpu':torch.cuda.get_device_name(),'matmul_precision':torch.get_float32_matmul_precision(),
                        'cuda_matmul_tf32':torch.backends.cuda.matmul.allow_tf32,'cudnn_tf32':torch.backends.cudnn.allow_tf32},
             'scope':p['scope']+' External-clear replay consumes review labels as an explicit signal; its confirmations are software-behavior checks, not automatic recovery accuracy.'}
    (output/'trace.json').write_text(json.dumps(rows,indent=2),encoding='utf-8'); summary['trace_sha256']=file_sha(output/'trace.json')
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps({k:summary[k] for k in ('samples','zone_snapshots','model_only_metrics','visibility_total_ms','external_clear_global_confirmed_snapshots','gate_reasons')},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--review',type=Path,default=Path('runs/visibility-review'))
    p.add_argument('--output',type=Path,default=Path('runs/visibility-eval')); p.add_argument('--labels',default='labels_assistant.json')
    a=p.parse_args(); main(a.review,a.output,a.labels)
