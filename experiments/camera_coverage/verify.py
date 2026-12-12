"""Independent original pixels, two affine transforms, mask arithmetic and coverage audit."""
import hashlib,json,math
from collections import Counter
from pathlib import Path
import av,numpy as np
from PIL import Image

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''): h.update(block)
    return h.hexdigest()

def main():
    run=Path('runs/camera-coverage-v2'); s=json.loads((run/'summary.json').read_text()); p=json.loads((run/'source_snapshot/protocol.json').read_text())
    rows=json.loads((run/'trace.json').read_text()); errors=[]; box_count=0; zone_count=0
    def check(ok,message):
        if not ok: errors.append(message)
    def close(a,b): return math.isclose(a,b,rel_tol=0,abs_tol=1e-6)
    check(sha(p['source_video'])==p['source_video_sha256']==s['source_video_sha256'],'source video')
    check(sha(run/'source_snapshot/protocol.json')==s['protocol_sha256'] and sha(run/'trace.json')==s['trace_sha256'],'protocol/trace pin')
    check(len(rows)==s['samples']==len(p['sample_seconds']),'sample count')
    for mode,key in (('v1','baseline_calibration'),('v2','calibration')):
        c=s['calibrations'][mode]; config=json.loads(Path(p[key]).read_text())
        check(sha(p[key])==p[key+'_sha256']==s['calibration_file_sha256'][mode],'calibration '+mode)
        check(sha(run/'source_snapshot'/Path(p[key]).name)==p[key+'_sha256'],'captured calibration '+mode)
        check(all(config[k]==v for k,v in c.items()),'calibration manifest '+mode)
        check(hashlib.sha256(json.dumps(c,sort_keys=True,allow_nan=False).encode()).hexdigest()==s['calibration_ids'][mode],'context ID '+mode)
    check(s['calibration_file_sha256']['v1']=='94473c40f001de537d974985f171f6b1460fd8ada4d412b27804653fd0c14466','v1 preserved')
    check(s['calibrations']['v2']['zones'][:3]==s['calibrations']['v1']['zones'],'old zones preserved')
    check(s['calibration_ids']['v1']!=s['calibration_ids']['v2'],'new context')
    for name,digest in s['source_code_sha256'].items(): check(sha(run/'source_snapshot'/(name+'.py'))==digest,'runtime '+name)
    paths={'checkpoint_sha256':'runs/resolution-comparison/artifacts/detector_research.pth',
        'gallery_sha256':'runs/sku-adaptation/artifacts/gallery_open/gallery.npz','postprocess_sha256':'runs/image-postprocess/selection.json',
        'person_mask_sha256':'runs/person-mask-model/weights.pth','person_metadata_sha256':'runs/person-mask-model/model.json'}
    for key,path in paths.items(): check(sha(path)==s['model_pins'][key],key)
    bundle=Path('runs/sku-adaptation/artifacts/encoder'); adapter=json.loads((bundle/'adapter.json').read_text()); base=json.loads((bundle/'base/encoder.json').read_text())
    check(adapter['encoder_id']==s['model_pins']['encoder_id'] and adapter['base_encoder_id']==base['encoder_id'],'encoder lineage')
    for path,digest in ((bundle/'projection.pth',adapter['weights_sha256']),(bundle/'base/dinov2.pth',base['weights_sha256']),(bundle/'base/dinov2-source.zip',base['source_sha256'])): check(sha(path)==digest,'encoder weights/source')
    runtime=s['runtime']; check(runtime['matmul_precision']=='highest' and runtime['cuda_matmul_tf32'] is False and runtime['cudnn_tf32'] is False,'precision')
    policy=json.loads(Path(paths['postprocess_sha256']).read_text())['identity']; previous={}; counts={name:Counter() for name in ('v1','v2')}; index=0
    with av.open(p['source_video']) as container:
        first=None
        for seq,f in enumerate(container.decode(video=0)):
            if first is None: first=f.pts*f.time_base
            t=float(f.pts*f.time_base-first)
            if t+1e-12<p['sample_seconds'][index]: continue
            row=rows[index]; rgb=np.asarray(f.to_image().convert('RGB'))
            check(seq==row['sequence'] and close(t,row['timestamp']),'original first PTS')
            check(sha(run/row['frame'])==row['frame_sha256'] and hashlib.sha256(rgb.tobytes()).hexdigest()==row['rgb_sha256'],'frame hash')
            with Image.open(run/row['frame']) as image: check(np.array_equal(np.asarray(image),rgb),'original saved pixels')
            check(sha(run/row['mask'])==row['mask_sha256'],'mask hash')
            with np.load(run/row['mask'],allow_pickle=False) as stored: mask=stored['person_mask']
            check(mask.shape==rgb.shape[:2] and mask.dtype==bool,'original boolean mask')
            for mode in ('v1','v2'):
                c=s['calibrations'][mode]; W,H=c['width'],c['height']; x,y,right,bottom=c['inference_pixel_xyxy']; rw,rh=right-x,bottom-y
                for item in row[mode]['predictions']+row[mode]['suppressed_predictions']:
                    box_count+=1; g=item['inference_geometry']; local=g['local_normalized_xyxy']
                    expected=[(x+local[0]*rw)/W,(y+local[1]*rh)/H,(x+local[2]*rw)/W,(y+local[3]*rh)/H]
                    check(all(close(a,b) for a,b in zip(item['bbox'],expected)),'affine '+mode)
                    check(g['calibration_id']==s['calibration_ids'][mode] and g['inference_pixel_xyxy']==c['inference_pixel_xyxy'],'bbox context')
                    check(0<=local[0]<local[2]<=1 and 0<=local[1]<local[3]<=1,'local bounds')
                    edge=local[0]*rw<=2 or local[1]*rh<=2 or (1-local[2])*rw<=2 or (1-local[3])*rh<=2
                    check(edge==g['boundary_uncertain'],'crop boundary guard')
                for item in row[mode]['predictions']:
                    b=[v*(W if j%2==0 else H) for j,v in enumerate(item['bbox'])]; contained=[]; overlaps=[]
                    for z in c['zones']:
                        r=z['pixel_xyxy']; name=z['id']
                        if min(b[2],r[2])>max(b[0],r[0]) and min(b[3],r[3])>max(b[1],r[1]): overlaps.append(name)
                        if b[0]>=r[0]-1e-6 and b[1]>=r[1]-1e-6 and b[2]<=r[2]+1e-6 and b[3]<=r[3]+1e-6: contained.append(name)
                    zone=contained[0] if len(contained)==len(overlaps)==1 else None
                    reason=None if zone else 'ambiguous_zone' if len(contained)>1 or len(overlaps)>1 else 'partial_zone_coverage' if overlaps else 'outside_calibrated_zones'
                    check(item['zone_id']==zone and item['zone_reason']==reason,'zone assignment')
                    sp=policy['sku_policy']; rejection='no_validation_operating_point' if sp.get('reject_all') else 'low_similarity' if item['similarity']<sp['threshold'] else 'ambiguous_skus' if item['margin']<sp['margin'] else None
                    if item['confidence']<policy['min_detector_confidence']: rejection='low_detector_confidence'
                    if rejection is None and item['inference_geometry']['boundary_uncertain']: rejection='roi_boundary_uncertain'
                    check(item['reason']==rejection and item['sku']==(item['candidates'][0][0] if rejection is None else None),'identity guard')
                e=row['visibility'][mode]; flags=[]
                check(e['calibration_id']==s['calibration_ids'][mode] and e['provider']['status']=='evaluated','visibility context/provider')
                for z in c['zones']:
                    zone_count+=1; name=z['id']; r=z['pixel_xyxy']; value=e['zones'][name]; fraction=float(mask[r[1]:r[3],r[0]:r[2]].mean())
                    check(math.isclose(fraction,value['person_mask_fraction'],rel_tol=0,abs_tol=1e-12),'person overlap')
                    norm=[r[j]/(W if j%2==0 else H) for j in range(4)]; px=[math.floor(norm[0]*W),math.floor(norm[1]*H),math.ceil(norm[2]*W),math.ceil(norm[3]*H)]
                    gray=np.asarray(Image.fromarray(rgb).crop(px).convert('L').resize((160,90),Image.Resampling.BILINEAR),np.float32)
                    lap=gray[:-2,1:-1]+gray[2:,1:-1]+gray[1:-1,:-2]+gray[1:-1,2:]-4*gray[1:-1,1:-1]
                    focus=float(lap.var()); dark=float((gray<10).mean()); bright=float((gray>245).mean()); key=(mode,name)
                    motion=float((np.abs(gray-previous[key])>20).mean()) if key in previous else 0.; previous[key]=gray
                    invalid=[]
                    if dark>=.95: invalid.append('underexposed')
                    if bright>=.95: invalid.append('overexposed')
                    if focus<12: invalid.append('low_focus_or_texture')
                    check(value['quality']['reasons']==invalid and value['quality']['basic_valid']==(not invalid),'quality reasons')
                    for k,v in [('motion',motion),('laplacian_variance',focus),('dark_fraction',dark),('bright_fraction',bright)]: check(close(value['quality'][k],v),'quality '+k)
                    visible=None if invalid or fraction<e['blocked_fraction'] else False
                    expected_reason='invalid_zone_image' if invalid else 'person_mask_overlap' if visible is False else 'no_clear_evidence'
                    check(value['visible'] is visible and value['reason']==expected_reason and value['supplied_visibility'] is None,'veto only')
                    flags.append(visible); counts[mode]['blocked_zone_snapshots' if visible is False else 'unknown_zone_snapshots']+=1
                check(e['global_visibility'] is (False if False in flags else None),'global veto')
            index+=1
            if index==len(rows): break
    for mode in ('v1','v2'):
        m=s['measurements'][mode]
        for key,val in counts[mode].items(): check(m[key]==val,'visibility totals')
        check(m['automatic_clear_zone_snapshots']==0 and s['operational_alerts'] is False,'no clear or alerts')
        check(m['boxes']==sum(len(r[mode]['predictions']) for r in rows),'box totals')
        check(m['encoder_views']==sum(r[mode]['timing']['encoder_view_count'] for r in rows),'view totals')
        check(m['unvalidated_sku_accepts']==sum(item['sku'] is not None for r in rows for item in r[mode]['predictions']),'accept totals')
        times=[r[mode]['timing']['pipeline_ms'] for r in rows]
        check(close(m['median_pipeline_ms'],float(np.median(times))) and close(m['p95_pipeline_ms'],float(np.percentile(times,95))),'timing totals')
    anchors=[]
    for a in p['anchors']:
        check(a['sequence'] in [r['sequence'] for r in rows],'anchor source sample')
        x,y=a['point_xy']; coverage={mode:[z['id'] for z in c['zones'] if z['pixel_xyxy'][0]<=x<z['pixel_xyxy'][2] and z['pixel_xyxy'][1]<=y<z['pixel_xyxy'][3]] for mode,c in s['calibrations'].items()}
        check(coverage['v1']==[] and coverage['v2']==[a['zone_id']],'lower anchor coverage')
        anchors.append(dict(a,coverage=coverage))
    result={'passed':not errors,'errors':errors,'checked_original_samples':index,'checked_geometry_boxes_including_suppressed':box_count,
        'checked_zone_mask_snapshots':zone_count,'anchors':anchors,'verification_source_sha256':sha(__file__),
        'scope':'Independent source/geometry/quality/mask arithmetic. Neural masks and two provisional points are not expert ground truth or obstruction accuracy.'}
    (run/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps(result,indent=2)); return not errors

if __name__=='__main__': raise SystemExit(0 if main() else 1)
