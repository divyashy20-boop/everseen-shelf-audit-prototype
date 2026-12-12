"""Independent original-PTS, affine coordinate, zone and saved-mask evidence audit."""
import argparse, hashlib, json, math
from collections import Counter
from pathlib import Path
import av, numpy as np
from PIL import Image


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
    return h.hexdigest()


def main(run,video_run):
    summary=json.loads((run/'summary.json').read_text()); protocol=json.loads((run/'source_snapshot/protocol.json').read_text())
    rows=json.loads((run/'trace.json').read_text()); errors=[]; checked_boxes=0
    def check(ok,message):
        if not ok: errors.append(message)
    def close(a,b): return math.isclose(a,b,rel_tol=0,abs_tol=protocol['bbox_absolute_tolerance'])
    c=summary['calibration']; W,H=c['width'],c['height']; roi=c['inference_pixel_xyxy']; x,y,right,bottom=roi; rw,rh=right-x,bottom-y
    check(sha(protocol['source_video'])==summary['source_video_sha256']==protocol['source_video_sha256'],'source video pin')
    check(sha(run/'source_snapshot/protocol.json')==summary['protocol_sha256'],'captured protocol pin')
    check(sha(protocol['calibration'])==summary['calibration_file_sha256'],'calibration file pin')
    original_config=json.loads(Path(protocol['calibration']).read_text())
    check(all(original_config[k]==v for k,v in c.items()),'calibration manifest')
    check(hashlib.sha256(json.dumps(c,sort_keys=True,allow_nan=False).encode()).hexdigest()==summary['calibration_id'],'calibration context pin')
    for name,digest in summary['source_code_sha256'].items(): check(sha(run/'source_snapshot'/(name+'.py'))==digest,name+' captured runtime')
    model_paths={'checkpoint_sha256':'runs/resolution-comparison/artifacts/detector_research.pth',
                 'gallery_sha256':'runs/sku-adaptation/artifacts/gallery_open/gallery.npz',
                 'postprocess_sha256':'runs/image-postprocess/selection.json',
                 'person_mask_sha256':'runs/person-mask-model/weights.pth','person_metadata_sha256':'runs/person-mask-model/model.json'}
    for key,path in model_paths.items(): check(sha(path)==summary['model_pins'][key],key)
    bundle=Path('runs/sku-adaptation/artifacts/encoder'); adapter=json.loads((bundle/'adapter.json').read_text()); base=json.loads((bundle/'base/encoder.json').read_text())
    check(adapter['encoder_id']==summary['model_pins']['encoder_id'] and adapter['base_encoder_id']==base['encoder_id'],'encoder lineage')
    for path,digest in ((bundle/'projection.pth',adapter['weights_sha256']),(bundle/'base/dinov2.pth',base['weights_sha256']),(bundle/'base/dinov2-source.zip',base['source_sha256'])): check(sha(path)==digest,'encoder/source weights')
    runtime=summary['runtime']; check(runtime['matmul_precision']=='highest' and runtime['cuda_matmul_tf32'] is False and runtime['cudnn_tf32'] is False,'precision policy')
    policy=json.loads(Path(model_paths['postprocess_sha256']).read_text()); tolerance=protocol['bbox_absolute_tolerance']
    def geometry(products,removed):
        nonlocal checked_boxes
        for p in products+removed:
            checked_boxes+=1; g=p['inference_geometry']; local=g['local_normalized_xyxy']
            expected=[(x+local[0]*rw)/W,(y+local[1]*rh)/H,(x+local[2]*rw)/W,(y+local[3]*rh)/H]
            check(g['inference_pixel_xyxy']==roi and g['calibration_id']==summary['calibration_id'],'inference geometry pin')
            check(all(close(a,b) for a,b in zip(p['bbox'],expected)),'original-camera affine mapping')
            check(0<=local[0]<local[2]<=1 and 0<=local[1]<local[3]<=1,'valid crop coordinates')
            edge=local[0]*rw<=2 or local[1]*rh<=2 or (1-local[2])*rw<=2 or (1-local[3])*rh<=2
            check(edge==g['boundary_uncertain'],'two-pixel boundary uncertainty')
        for p in products:
            b=[v*(W if i%2==0 else H) for i,v in enumerate(p['bbox'])]; contains=[]; overlaps=[]
            for zone in c['zones']:
                r=zone['pixel_xyxy']; name=zone['id']
                if min(b[2],r[2])>max(b[0],r[0]) and min(b[3],r[3])>max(b[1],r[1]): overlaps.append(name)
                if b[0]>=r[0]-tolerance and b[1]>=r[1]-tolerance and b[2]<=r[2]+tolerance and b[3]<=r[3]+tolerance: contains.append(name)
            assigned=contains[0] if len(contains)==len(overlaps)==1 else None
            reason=None if assigned else 'ambiguous_zone' if len(contains)>1 or len(overlaps)>1 else 'partial_zone_coverage' if overlaps else 'outside_calibrated_zones'
            check(p['zone_id']==assigned and p['zone_reason']==reason,'independent zone assignment')
            sp=policy['identity']['sku_policy']; ip=policy['identity']; candidates=p['candidates']
            rejection='no_validation_operating_point' if sp.get('reject_all') else 'low_similarity' if p['similarity']<sp['threshold'] else 'ambiguous_skus' if p['margin']<sp['margin'] else None
            if p['confidence']<ip['min_detector_confidence']: rejection='low_detector_confidence'
            if rejection is None and p['inference_geometry']['boundary_uncertain']: rejection='roi_boundary_uncertain'
            check(p['reason']==rejection and p['sku']==(candidates[0][0] if rejection is None else None),'ROI identity rejection')
    previous={}; zone_counts=Counter(); sample_index=0
    with av.open(protocol['source_video']) as container:
        initial=None
        for seq,frame in enumerate(container.decode(video=0)):
            if initial is None: initial=frame.pts*frame.time_base
            t=float(frame.pts*frame.time_base-initial)
            if t+1e-12<protocol['sample_seconds'][sample_index]: continue
            row=rows[sample_index]; im=frame.to_image().convert('RGB'); rgb=np.asarray(im)
            check(row['sequence']==seq and close(row['timestamp'],t),'first original PTS at selected time')
            check(sha(run/row['frame'])==row['frame_sha256'] and hashlib.sha256(rgb.tobytes()).hexdigest()==row['rgb_sha256'],'original decoded frame hash')
            with Image.open(run/row['frame']) as stored: check(np.array_equal(np.asarray(stored),rgb),'saved original pixels')
            check(sha(run/row['mask'])==row['mask_sha256'],'saved mask hash')
            with np.load(run/row['mask'],allow_pickle=False) as f: mask=f['person_mask']
            check(mask.shape==(H,W) and mask.dtype==bool,'original-size boolean person mask')
            evidence=row['zone_visibility']; flags=[]
            for zone in c['zones']:
                name=zone['id']; r=zone['pixel_xyxy']; z=evidence['zones'][name]
                fraction=float(mask[r[1]:r[3],r[0]:r[2]].mean())
                check(math.isclose(fraction,z['person_mask_fraction'],rel_tol=0,abs_tol=protocol['mask_fraction_absolute_tolerance']),'independent person overlap fraction')
                normalized=[r[j]/(W if j%2==0 else H) for j in range(4)]
                px=[math.floor(normalized[0]*W),math.floor(normalized[1]*H),math.ceil(normalized[2]*W),math.ceil(normalized[3]*H)]
                gray=np.asarray(im.crop(px).convert('L').resize((160,90),Image.Resampling.BILINEAR),np.float32)
                lap=gray[:-2,1:-1]+gray[2:,1:-1]+gray[1:-1,:-2]+gray[1:-1,2:]-4*gray[1:-1,1:-1]
                focus=float(lap.var()); dark=float((gray<10).mean()); bright=float((gray>245).mean())
                motion=float((np.abs(gray-previous[name])>20).mean()) if name in previous else 0.; previous[name]=gray
                invalid=[]
                if dark>=.95: invalid.append('underexposed')
                if bright>=.95: invalid.append('overexposed')
                if focus<12: invalid.append('low_focus_or_texture')
                q=z['quality']; check(q['reasons']==invalid and q['basic_valid']==(not invalid),'independent zone quality decision')
                for key,val in [('motion',motion),('laplacian_variance',focus),('dark_fraction',dark),('bright_fraction',bright)]: check(close(q[key],val),'zone '+key)
                expected=None if invalid or fraction<evidence['blocked_fraction'] else False
                expected_reason='invalid_zone_image' if invalid else 'person_mask_overlap' if expected is False else 'no_clear_evidence'
                check(z['visible'] is expected and z['reason']==expected_reason and z['supplied_visibility'] is None,'mask only veto, never clear')
                flags.append(expected); zone_counts['blocked' if expected is False else 'unknown']+=1
            check(evidence['global_visibility'] is (False if False in flags else None),'conservative global visibility')
            geometry(row['cropped']['predictions'],row['cropped']['suppressed_predictions'])
            sample_index+=1
            if sample_index==len(protocol['sample_seconds']): break
    check(sample_index==summary['samples']==len(rows),'sample completeness')
    check(zone_counts['blocked']==summary['blocked_zone_snapshots'] and zone_counts['unknown']==summary['unknown_zone_snapshots'] and summary['automatic_clear_zone_snapshots']==0,'zone accounting')
    check(sha(run/'trace.json')==summary['trace_sha256'],'complete trace pin')
    for mode in ('full','cropped'):
        m=summary['measurements'][mode]; check(m['boxes']==sum(len(r[mode]['predictions']) for r in rows),'box count '+mode)
        check(m['encoder_views']==sum(r[mode]['timing']['encoder_view_count'] for r in rows),'encoder count '+mode)
        check(close(m['median_pipeline_ms'],float(np.median([r[mode]['timing']['pipeline_ms'] for r in rows]))),'timing median '+mode)
    video_results=0
    if video_run is not None:
        vs=json.loads((video_run/'summary.json').read_text()); check(vs['camera_calibration']==c and vs['camera_calibration_sha256']==summary['calibration_file_sha256'],'worker calibration pin')
        check(vs['person_mask_sha256']==summary['model_pins']['person_mask_sha256'],'worker person weights pin')
        snapshot=video_run/'source_snapshot'; snapshot.mkdir(exist_ok=True)
        for name,digest in vs['source_code_sha256'].items():
            p=Path('shelf_audit')/(name+'.py'); saved=snapshot/p.name
            check(sha(saved if saved.exists() else p)==digest,'worker runtime pin '+name)
            if not saved.exists() and sha(p)==digest: saved.write_bytes(p.read_bytes())
        counts=Counter()
        for line in (video_run/'hypotheses.jsonl').read_text().splitlines():
            value=json.loads(line); h=value['hypotheses']
            if h is None: continue
            video_results+=1; geometry(h['predictions'],h['suppressed_predictions']); e=h['zone_visibility']; visible=e['global_visibility']
            check(visible is not True and not value['completion']['hypothesis_state_committed'],'no unsafe cache commit')
            check(('result_visibility_blocked' if visible is False else 'result_visibility_unknown') in value['completion']['held_reasons'],'worker visibility veto')
            counts['person_mask_calls']+=int(e['provider']['status']=='evaluated'); counts['person_mask_failures']+=int(e['provider']['status']=='failed')
            counts['zone_blocked_hypotheses']+=sum(z['visible'] is False for z in e['zones'].values())
            counts['zone_unknown_hypotheses']+=sum(z['visible'] is None for z in e['zones'].values())
        for key,val in counts.items(): check(vs['counts'].get(key,0)==val,'worker zone accounting '+key)
    report={'passed':not errors,'errors':errors,'checked_original_samples':sample_index,'checked_geometry_boxes_including_suppressed':checked_boxes,
            'checked_zone_mask_snapshots':sum(zone_counts.values()),'checked_worker_results':video_results,
            'verification_source_sha256':sha(__file__),'scope':'Independent coordinate, source, quality and saved-mask arithmetic audit. Neural masks are artifacts, not ground truth; integrated-worker raw masks are not saved and only trace/pin/hold/accounting is checked.'}
    (run/'verification.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2)); return not errors


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--run',type=Path,default=Path('runs/camera-zones')); p.add_argument('--video-run',type=Path)
    a=p.parse_args(); raise SystemExit(0 if main(a.run,a.video_run) else 1)
