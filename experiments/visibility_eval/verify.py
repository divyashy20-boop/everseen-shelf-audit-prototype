"""Independent decoding, saved-mask metrics and clear-history replay; no neural rerun."""
import argparse,hashlib,json,math
from pathlib import Path
import av,numpy as np
from PIL import Image


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
    return h.hexdigest()


def main(run):
    s=json.loads((run/'summary.json').read_text()); snapshot=run/'source_snapshot'; m=json.loads((snapshot/'manifest.json').read_text())
    labels=json.loads((snapshot/s['labels_file']).read_text()); rows=json.loads((run/'trace.json').read_text()); p=m['protocol']; errors=[]
    def check(ok,message):
        if not ok: errors.append(message)
    def close(a,b): return math.isclose(a,b,rel_tol=0,abs_tol=1e-6)
    check(sha(snapshot/'manifest.json')==s['manifest_sha256']==labels['manifest_sha256'],'manifest pin')
    check(sha(snapshot/s['labels_file'])==s['labels_sha256'],'labels pin')
    check(sha(p['source_video'])==p['source_video_sha256']==s['source_video_sha256'],'video pin')
    check(sha(p['calibration'])==p['calibration_sha256']==s['calibration_sha256'],'camera pin')
    check(sha(p['person_mask_weights'])==p['person_mask_sha256']==s['person_mask_sha256'],'model pin')
    check(sha(p['person_mask_metadata'])==s['person_metadata_sha256'],'person metadata pin')
    check(sha(run/'trace.json')==s['trace_sha256'],'trace pin')
    for name,digest in s['source_code_sha256'].items(): check(sha(snapshot/(name+'.py'))==digest,'runtime '+name)
    check(s['runtime']['matmul_precision']=='highest' and s['runtime']['cuda_matmul_tf32'] is False and s['runtime']['cudnn_tf32'] is False,'precision policy')
    c=m['calibration']; check(hashlib.sha256(json.dumps(c,sort_keys=True,allow_nan=False).encode()).hexdigest()==m['calibration_id']==s['calibration_id'],'camera context ID')
    check(s['reviewer']==labels['reviewer'] and labels['reviewer']['blinded_to_predictions'] is True,'reviewer provenance')
    check(not s['automatic_clear_or_deployment_gate_passed'] and s['operational_alerts'] is False,'unvalidated deployment gate remains closed')
    if p.get('author_label_sha256'):
        import scipy.io
        label_path=Path('runs/video-source/1_1_label.mat'); check(sha(label_path)==p['author_label_sha256'],'supplement author label pin')
        intervals=scipy.io.loadmat(label_path)['tlabs'].flatten()[0]
        expected=sorted((int(end)-3)/30 for start,end in intervals if int(end)/30>=40)
        check(len(expected)==len(m['rows']) and all(close(t,r['target_timestamp']) for t,r in zip(expected,m['rows'])),'supplement action-stratified selection')
    previous={}; pending={}; last_t=None; index=0; confirmations=[]; auto_predictions=[]; teacher_raw=[]
    targets=sorted(g['start']+offset for g in p['groups'] for offset in p['offset_seconds'])
    with av.open(p['source_video']) as container:
        initial=None
        for seq,frame in enumerate(container.decode(video=0)):
            if initial is None: initial=frame.pts*frame.time_base
            t=float(frame.pts*frame.time_base-initial)
            if t+1e-12<targets[index]: continue
            sample=m['rows'][index]; row=rows[index]; truth=labels['rows'][index]; im=frame.to_image().convert('RGB'); rgb=np.asarray(im)
            check(seq==sample['sequence']==row['sequence']==truth['sequence'] and close(t,sample['timestamp']) and close(t,row['timestamp']),'original PTS/membership')
            stored=Path(s['review_path'])/sample['frame']; check(sha(stored)==sample['frame_sha256'],'original PNG pin')
            check(hashlib.sha256(rgb.tobytes()).hexdigest()==sample['rgb_sha256'],'original RGB hash')
            with Image.open(stored) as f: check(np.array_equal(rgb,np.asarray(f)),'original saved pixels')
            check(sha(run/row['mask'])==row['mask_sha256'],'saved-mask pin')
            with np.load(run/row['mask'],allow_pickle=False) as f: mask=f['person_mask']
            check(mask.shape==(c['height'],c['width']) and mask.dtype==bool,'mask original dimensions/type')
            check(row['zone_visibility_model_only']['provider']['status']=='evaluated','successful model-only call')
            reset='observation_gap' if last_t is not None and t-last_t>p['recovery']['max_gap'] else None
            if reset: pending.clear()
            zone_auto={}; external_values={}; recovered_values={}
            for zone in c['zones']:
                name=zone['id']; x,y,right,bottom=zone['pixel_xyxy']; fraction=float(mask[y:bottom,x:right].mean())
                z=row['zone_visibility_model_only']['zones'][name]; teacher=row['external_clear_with_model_veto']['zones'][name]
                normalized=[zone['pixel_xyxy'][j]/(c['width'] if j%2==0 else c['height']) for j in range(4)]
                px=[math.floor(normalized[0]*c['width']),math.floor(normalized[1]*c['height']),math.ceil(normalized[2]*c['width']),math.ceil(normalized[3]*c['height'])]
                gray=np.asarray(im.crop(px).convert('L').resize((160,90),Image.Resampling.BILINEAR),np.float32)
                lap=gray[:-2,1:-1]+gray[2:,1:-1]+gray[1:-1,:-2]+gray[1:-1,2:]-4*gray[1:-1,1:-1]
                focus=float(lap.var()); dark=float((gray<10).mean()); bright=float((gray>245).mean())
                motion=float((np.abs(gray-previous[name])>20).mean()) if name in previous else 0.; previous[name]=gray
                invalid=[]
                if dark>=.95: invalid.append('underexposed')
                if bright>=.95: invalid.append('overexposed')
                if focus<12: invalid.append('low_focus_or_texture')
                quality=z['quality']; check(quality['reasons']==invalid and quality['basic_valid']==(not invalid),'independent quality decision')
                for key,val in (('motion',motion),('laplacian_variance',focus),('dark_fraction',dark),('bright_fraction',bright)): check(close(quality[key],val),'quality '+key)
                automatic=None if invalid or fraction<p['blocked_fraction'] else False
                check(close(fraction,z['person_mask_fraction']) and z['visible'] is automatic and z['supplied_visibility'] is None,'model-only mask arithmetic; no label leakage')
                source=truth['zones'][name]['visible']
                external=False if source is False else None if invalid else False if fraction>=p['blocked_fraction'] else source
                check(teacher['visible'] is external and teacher['supplied_visibility'] is source,'separate external-clear evidence/veto')
                if external is not True: pending.pop(name,None); visible=external; since=None; count=0; reason='blocked' if external is False else 'unknown'
                else:
                    if name not in pending: pending[name]=[t,0]
                    pending[name][1]+=1; since,count=pending[name]
                    ready=t-since>=p['recovery']['clear_seconds'] and count>=p['recovery']['min_clear_observations']
                    visible=True if ready else None; reason='clear_confirmed' if ready else 'clear_settling'
                expected={'visible':visible,'raw_visibility':external,'reason':reason,'clear_observations':count,'clear_since':since,'reset':reset}
                check(row['external_clear_recovery']['zones'][name]==expected,'independent recovery history')
                if visible is True: confirmations.append({'sequence':seq,'timestamp':t,'zone':name,'clear_since':since,'clear_observations':count})
                zone_auto[name]=automatic; external_values[name]=external; recovered_values[name]=visible
            def aggregate(values): return False if any(v is False for v in values.values()) else True if all(v is True for v in values.values()) else None
            check(row['zone_visibility_model_only']['global_visibility'] is aggregate(zone_auto),'automatic aggregation')
            check(row['external_clear_recovery']['global_visibility'] is aggregate(recovered_values),'recovery aggregation')
            auto_predictions.append(zone_auto); teacher_raw.append(recovered_values); last_t=t; index+=1
            if index==len(targets): break
    check(index==len(rows)==len(labels['rows'])==s['samples'],'cohort completeness')
    # Counts reconstructed here without importing the production metric implementation.
    for split,metric in s['model_only_metrics'].items():
        pairs=[(truth['zones'][zone['id']]['visible'],pred[zone['id']]) for truth,pred,row in zip(labels['rows'],auto_predictions,m['rows'])
               for zone in c['zones'] if split=='all' or row['split']==split]
        known=[(t,v) for t,v in pairs if t is not None]; b=sum(t is False for t,v in known); clear=sum(t is True for t,v in known)
        tp=sum(t is False and v is False for t,v in known); fp=sum(t is True and v is False for t,v in known)
        expected={'total_snapshots':len(pairs),'excluded_unknown_truth':len(pairs)-len(known),'labeled_blocked':b,'labeled_clear':clear,
                  'blocked_true_positive':tp,'false_blocked':fp,'blocked_not_detected':b-tp,
                  'blocked_left_unknown':sum(t is False and v is None for t,v in known),'unsafe_clear':sum(t is False and v is True for t,v in known),
                  'clear_left_unknown':sum(t is True and v is None for t,v in known),'blocked_recall':tp/b if b else None,
                  'blocked_precision':tp/(tp+fp) if tp+fp else None,'false_blocked_rate':fp/clear if clear else None,
                  'automatic_clear_predictions':sum(v is True for t,v in pairs)}
        check(metric==expected,'independent metric counts '+split)
    check(confirmations==s['external_clear_recovery_confirmations'],'recovery confirmations')
    check(sum(all(v is True for v in row.values()) for row in teacher_raw)==s['external_clear_global_confirmed_snapshots'],'global confirmation count')
    for key,val in (('median',np.median([r['visibility_total_ms'] for r in rows])),('p95',np.percentile([r['visibility_total_ms'] for r in rows],95))): check(close(val,s['visibility_total_ms'][key]),'latency accounting '+key)
    report={'passed':not errors,'errors':errors,'checked_original_frames':index,'checked_mask_zone_snapshots':index*len(c['zones']),
            'independent_metric_and_recovery_replay':True,'deployment_gate_passed':False,'verification_source_sha256':sha(__file__),
            'artifact_pins':{name:sha(run/name) for name in ('summary.json','trace.json')},
            'scope':'Independent arithmetic/source/recovery verification, not independent human annotation or neural accuracy validation.'}
    (run/'verification.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2)); return not errors


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--run',type=Path,default=Path('runs/visibility-eval')); a=p.parse_args(); raise SystemExit(0 if main(a.run) else 1)
