"""Audit v2 review pixels, manifest binding and unknown defaults without model inference."""
import hashlib,json
from pathlib import Path
import av,numpy as np
from PIL import Image
from shelf_audit.visibility_labels import validate_labels

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    root=Path('runs/visibility-v2-review'); m=json.loads((root/'manifest.json').read_text()); template=json.loads((root/'labels_template.json').read_text())
    rows=m['rows']; p=m['protocol']; errors=[]; index=0
    def check(ok,message):
        if not ok: errors.append(message)
    check(sha(p['source_video'])==p['source_video_sha256'],'video source')
    check(sha(p['calibration'])==p['calibration_sha256']=='2c41e52b22925ce56704890b10692dd9c7d71620ed321d40b19a8ed290a6d591','new calibration')
    check(sha('experiments/camera_coverage/review_protocol.json')==m['protocol_sha256'],'review protocol')
    check(all(json.loads(Path(p['calibration']).read_text())[k]==v for k,v in m['calibration'].items()),'review calibration manifest')
    check(hashlib.sha256(json.dumps(m['calibration'],sort_keys=True,allow_nan=False).encode()).hexdigest()==m['calibration_id'],'review calibration context')
    check(template['manifest_sha256']==sha(root/'manifest.json'),'new labels manifest binding')
    check(template['reviewer']=={'id':'unassigned','kind':'human','blinded_to_predictions':True,'independently_adjudicated':False},'unassigned template only, not completed human review')
    zones={z['id'] for z in m['calibration']['zones']}; decisions=0
    for row in template['rows']:
        check(set(row['zones'])==zones and len(zones)==5,'complete five-zone template')
        for record in row['zones'].values():
            decisions+=1; check(record=={'visible':None,'occluder':'uncertain','note':''},'unknown unreviewed default')
    check([r['sequence'] for r in template['rows']]==[r['sequence'] for r in rows],'ordered label frames')
    old=json.loads(Path('runs/visibility-review/labels_assistant.json').read_text()); rejected=False
    try: validate_labels(old,m,sha(root/'manifest.json'))
    except ValueError as error: rejected='manifest mismatch' in str(error)
    check(rejected,'historical three-zone labels rejected')
    with av.open(p['source_video']) as container:
        first=None
        for seq,frame in enumerate(container.decode(video=0)):
            if first is None: first=frame.pts*frame.time_base
            t=float(frame.pts*frame.time_base-first)
            if t+1e-12<rows[index]['target_timestamp']: continue
            row=rows[index]; rgb=np.asarray(frame.to_image().convert('RGB'))
            check(row['sequence']==seq and abs(row['timestamp']-t)<1e-6,'first original PTS')
            check(sha(root/row['frame'])==row['frame_sha256'] and hashlib.sha256(rgb.tobytes()).hexdigest()==row['rgb_sha256'],'frame hashes')
            with Image.open(root/row['frame']) as stored: check(np.array_equal(np.asarray(stored),rgb),'original review pixels')
            index+=1
            if index==len(rows): break
    result={'passed':not errors,'errors':errors,'checked_original_frames':index,'unknown_label_decisions':decisions,
            'old_labels_rejected':rejected,'verification_source_sha256':sha(__file__),'scope':'Review preparation only; no annotation or accuracy evaluation performed.'}
    (root/'verification.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2)); return not errors

if __name__=='__main__': raise SystemExit(0 if main() else 1)
