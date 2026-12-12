"""Supplement the original-video audit with v2 worker geometry and visibility holds."""
import hashlib,json,math
from collections import Counter
from pathlib import Path

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    run=Path('runs/camera-coverage-v2-video'); s=json.loads((run/'summary.json').read_text()); config=Path('configs/merl_camera_research_v2.json')
    c=s['camera_calibration']; errors=[]; snapshots=run/'source_snapshot'; snapshots.mkdir(exist_ok=True)
    def check(ok,message):
        if not ok: errors.append(message)
    # Preserve only files matching the exact recorded runtime before later code changes.
    for name,digest in s['source_code_sha256'].items():
        saved=snapshots/(name+'.py'); source=Path('shelf_audit')/saved.name
        if not saved.exists() and sha(source)==digest: saved.write_bytes(source.read_bytes())
        check(saved.exists() and sha(saved)==digest,'worker runtime '+name)
    check(sha(config)==s['camera_calibration_sha256']=='2c41e52b22925ce56704890b10692dd9c7d71620ed321d40b19a8ed290a6d591','v2 config pin')
    check(all(json.loads(config.read_text())[k]==v for k,v in c.items()),'worker manifest')
    context=hashlib.sha256(json.dumps(c,sort_keys=True,allow_nan=False).encode()).hexdigest()
    check(sha('runs/person-mask-model/weights.pth')==s['person_mask_sha256'],'person weights pin')
    check(sha('runs/person-mask-model/model.json')=='ebc8db768390285608ef5afacc6ba4a50cf729b847b4f7bb708c1cd0dcaae19d','frozen local person metadata')
    W,H=c['width'],c['height']; x,y,right,bottom=c['inference_pixel_xyxy']; rw,rh=right-x,bottom-y
    boxes=0; results=0; counts=Counter(); lower_blocks=[]
    for line in (run/'hypotheses.jsonl').read_text().splitlines():
        record=json.loads(line); h=record['hypotheses']
        if h is None: continue
        results+=1
        check(h['calibration']==c and h['calibration_id']==context,'hypothesis calibration')
        for item in h['predictions']+h['suppressed_predictions']:
            boxes+=1; g=item['inference_geometry']; local=g['local_normalized_xyxy']
            expected=[(x+local[0]*rw)/W,(y+local[1]*rh)/H,(x+local[2]*rw)/W,(y+local[3]*rh)/H]
            check(g['calibration_id']==context and g['inference_pixel_xyxy']==c['inference_pixel_xyxy'],'bbox context')
            check(all(math.isclose(a,b,rel_tol=0,abs_tol=1e-6) for a,b in zip(item['bbox'],expected)),'original coordinate mapping')
            edge=local[0]*rw<=2 or local[1]*rh<=2 or (1-local[2])*rw<=2 or (1-local[3])*rh<=2
            check(g['boundary_uncertain']==edge,'boundary uncertainty')
        for item in h['predictions']:
            b=[v*(W if j%2==0 else H) for j,v in enumerate(item['bbox'])]; contained=[]; overlaps=[]
            for z in c['zones']:
                r=z['pixel_xyxy']; name=z['id']
                if min(b[2],r[2])>max(b[0],r[0]) and min(b[3],r[3])>max(b[1],r[1]): overlaps.append(name)
                if b[0]>=r[0]-1e-6 and b[1]>=r[1]-1e-6 and b[2]<=r[2]+1e-6 and b[3]<=r[3]+1e-6: contained.append(name)
            zone=contained[0] if len(contained)==len(overlaps)==1 else None
            reason=None if zone else 'ambiguous_zone' if len(contained)>1 or len(overlaps)>1 else 'partial_zone_coverage' if overlaps else 'outside_calibrated_zones'
            check(item['zone_id']==zone and item['zone_reason']==reason,'zone assignment')
        e=h['zone_visibility']; check(e['calibration_id']==context and set(e['zones'])=={z['id'] for z in c['zones']},'all five zones')
        flags=[]
        for z in c['zones']:
            v=e['zones'][z['id']]; visible=v['visible']; flags.append(visible)
            check(v['pixel_xyxy']==z['pixel_xyxy'] and visible is not True,'zone bounds/no auto clear')
            counts['zone_blocked_hypotheses']+=visible is False; counts['zone_unknown_hypotheses']+=visible is None
            if visible is False and v['reason']=='person_mask_overlap' and z['id'].endswith('_bottom'):
                lower_blocks.append({'sequence':record['completion']['sequence'],'zone':z['id'],'person_mask_fraction':v['person_mask_fraction']})
        check(e['global_visibility'] is (False if False in flags else None),'global hold')
        expected='result_visibility_blocked' if e['global_visibility'] is False else 'result_visibility_unknown'
        check(expected in record['completion']['held_reasons'] and record['completion']['audit_eligible'] is False and record['completion']['hypothesis_state_committed'] is False,'held/no commit')
        counts['person_mask_calls']+=e['provider']['status']=='evaluated'; counts['person_mask_failures']+=e['provider']['status']=='failed'
        if e['provider']['status']=='evaluated':
            check(e['provider']['model_id']==s['person_mask_sha256'],'recorded person model ID')
            check(e['provider']['profile']==json.loads(Path('runs/person-mask-model/model.json').read_text())['inference'],'recorded person profile')
    for name,value in counts.items(): check(s['counts'].get(name,0)==value,'worker count '+name)
    check(s['counts']['identity_cache_hits']==0,'no unsafe identity cache hits')
    result={'passed':not errors,'errors':errors,'checked_model_results':results,'checked_geometry_boxes_including_suppressed':boxes,
            'lower_zone_person_vetoes':lower_blocks,'verification_source_sha256':sha(__file__),
            'audited_artifact_sha256':{name:sha(run/name) for name in ('summary.json','hypotheses.jsonl','frames.jsonl')},
            'scope':'Integrated trace/context/geometry/hold accounting. Raw worker masks are not saved; no independent mask-pixel or obstruction accuracy validation here.'}
    (run/'geometry-verification.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2)); return not errors

if __name__=='__main__': raise SystemExit(0 if main() else 1)
