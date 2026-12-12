"""Independent dense source/time/contact-sheet audit; actual unlabeled recovery stays unknown."""
import hashlib,json,math,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import av,numpy as np
from PIL import Image
from shelf_audit.visibility_recovery import VisibilityRecovery

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''): h.update(block)
    return h.hexdigest()

def main():
    root=Path('runs/visibility-dense-review'); m=json.loads((root/'manifest.json').read_text()); p=m['protocol']; rows=m['rows']
    template=json.loads((root/'labels_template.json').read_text()); errors=[]
    def check(ok,message):
        if not ok: errors.append(message)
    check(sha(p['source_video'])==p['source_video_sha256'],'original video source')
    check(sha(p['calibration'])==p['calibration_sha256']=='2c41e52b22925ce56704890b10692dd9c7d71620ed321d40b19a8ed290a6d591','fixed v2 calibration')
    check(sha('experiments/visibility_dense/protocol.json')==m['protocol_sha256'],'dense protocol')
    c=m['calibration']; check(all(json.loads(Path(p['calibration']).read_text())[k]==v for k,v in c.items()),'calibration manifest')
    check(hashlib.sha256(json.dumps(c,sort_keys=True,allow_nan=False).encode()).hexdigest()==m['calibration_id'],'camera context')
    check(sha(p['review_basis']['labels'])==p['review_basis']['sha256']==Path(p['review_basis']['labels']).with_suffix('.sha256').read_text().strip(),'prior human review selection basis')
    check(template['manifest_sha256']==sha(root/'manifest.json'),'new label binding')
    check(template['reviewer']['id']=='unassigned' and template['reviewer']['independently_adjudicated'] is False,'no completed human review invented')
    expected=[(f'window_{window+1}',start+i/4) for window,start in enumerate((42,74,90,107)) for i in range(33)]
    check(len(rows)==len(template['rows'])==len(expected)==132,'132 distinct targets')
    zone_names={z['id'] for z in c['zones']}; decisions=0
    for row,labels in zip(rows,template['rows']):
        check(labels['sequence']==row['sequence'] and set(labels['zones'])==zone_names,'five-zone ordered template')
        for record in labels['zones'].values():
            decisions+=1; check(record=={'visible':None,'occluder':'uncertain','note':''},'unknown unreviewed default')
    index=0; previous_seq=-1
    with av.open(p['source_video']) as container:
        first=None
        for seq,frame in enumerate(container.decode(video=0)):
            if first is None: first=frame.pts*frame.time_base
            timestamp=float(frame.pts*frame.time_base-first); group,target=expected[index]
            if timestamp+1e-12<target: continue
            row=rows[index]; rgb=np.asarray(frame.to_image().convert('RGB'))
            check(seq>previous_seq and seq==row['sequence'],'distinct first decoded sequence'); previous_seq=seq
            check(row['group']==group and row['target_timestamp']==target and math.isclose(timestamp,row['timestamp'],rel_tol=0,abs_tol=1e-9),'original target/PTS/group')
            check(sha(root/row['frame'])==row['frame_sha256'] and hashlib.sha256(rgb.tobytes()).hexdigest()==row['rgb_sha256'],'original source hashes')
            with Image.open(root/row['frame']) as saved: check(np.array_equal(rgb,np.asarray(saved)),'exact original pixels')
            index+=1
            if index==len(expected): break
    sheet_frames=0; max_sheet_error=0.
    for group in p['groups']:
        selected=[row for row in rows if row['group']==group['id']]; pages=m['contact_sheets'][group['id']]
        check(len(selected)==33 and len(pages)==6,'33 frames across six sheet pages per window')
        for page_index,name in enumerate(pages):
            chunk=selected[page_index*6:page_index*6+6]; columns=min(3,len(chunk))
            with Image.open(root/name) as sheet:
                check(sheet.size==(920*columns,680*math.ceil(len(chunk)/columns)),'sheet canvas contains every frame')
                for local,row in enumerate(chunk):
                    left=local%columns*920; top=local//columns*680
                    tile=np.asarray(sheet.crop((left,top,left+920,top+680)),np.float32)
                    with Image.open(root/row['review_image']) as image: reference=np.asarray(image,np.float32)
                    error=float(np.abs(tile-reference).mean()); max_sheet_error=max(max_sheet_error,error)
                    check(error<3,'sheet frame content/order within declared JPEG mean tolerance 3'); sheet_frames+=1
    recovery=VisibilityRecovery(sorted(zone_names),**p['recovery']); evidence=[]
    for row in rows:
        result=recovery.update(row['timestamp'],{name:None for name in zone_names},m['calibration_id']+':'+sha(root/'manifest.json'))
        check(result['global_visibility'] is None and all(z['visible'] is None for z in result['zones'].values()),'actual unlabeled recovery never creates clear')
        evidence.append({'sequence':row['sequence'],'timestamp':row['timestamp'],'global_visibility':result['global_visibility'],
                         'reset':next(iter(result['zones'].values()))['reset']})
    old=json.loads(Path('runs/visibility-v2-review/manifest.json').read_text()); old_sequences={row['sequence'] for row in old['rows']}
    overlap=[{'review_frame':i+1,'sequence':row['sequence'],'timestamp':row['timestamp']} for i,row in enumerate(rows) if row['sequence'] in old_sequences]
    snapshot=root/'source_snapshot'; snapshot.mkdir(exist_ok=True)
    for source in (Path('experiments/visibility_eval/prepare.py'),Path('experiments/visibility_eval/build_review_ui.py'),Path('experiments/visibility_dense/protocol.json')):
        saved=snapshot/source.name
        if not saved.exists(): saved.write_bytes(source.read_bytes())
    check(sha(snapshot/'prepare.py')==m['prepare_source_sha256'],'captured preparation source')
    (root/'unlabeled_recovery.json').write_text(json.dumps(evidence,indent=2))
    report={'passed':not errors,'errors':errors,'checked_original_frames':index,'checked_unknown_zone_decisions':decisions,
        'contact_sheet_pages':24,'contact_sheet_frames_checked':sheet_frames,'contact_sheet_max_mean_absolute_JPEG_difference':max_sheet_error,
        'overlap_with_previous_30_frame_review':overlap,'prior_review_exact_frame_overlap_count':len(overlap),
        'unlabeled_recovery_global_clear_snapshots':sum(row['global_visibility'] is True for row in evidence),
        'unlabeled_recovery_gap_resets':sum(row['reset']=='observation_gap' for row in evidence),
        'new_model_predictions':0,'human_labels_pending':True,'deployment_gate_passed':False,'verification_source_sha256':sha(__file__),
        'artifact_sha256':{name:sha(root/name) for name in ('manifest.json','labels_template.json','review.html','unlabeled_recovery.json')},
        'scope':'Original-source/time/pagination verification plus execution of recovery with every input unknown. No obstruction labels, model accuracy, clear-transition timing or operational recovery claim.'}
    (root/'verification.json').write_text(json.dumps(report,indent=2)); print(json.dumps({k:v for k,v in report.items() if k!='overlap_with_previous_30_frame_review'},indent=2)); return not errors

if __name__=='__main__': raise SystemExit(0 if main() else 1)
