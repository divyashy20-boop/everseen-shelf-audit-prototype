"""Independent offline public-source, tile geometry, NMS and gate accounting."""
import argparse
from collections import defaultdict,Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import zlib
from PIL import Image
from shelf_audit.sku_retrieval import file_sha
from .fetch_gp180 import save
from .verify_gp180_baseline import overlap

DATA=Path('runs/tile-holdout-v1');RUN=Path('runs/tile-trial-v1')


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def fingerprint(path):
    with Image.open(path) as im:
        im.load();rgb=im.convert('RGB');small=rgb.convert('L').resize((9,8),Image.Resampling.BILINEAR)
        values=list(small.getdata());bits=0
        for y in range(8):
            for x in range(8):
                if values[y*9+x]>values[y*9+x+1]:bits|=1<<(y*8+x)
        return dict(sha256=file_sha(path),pixel_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),dhash=bits),list(im.size),im.format,im.getexif().get(274,1)


def cohort():
    p=read(DATA/'predeclared-selection.json');m=read(DATA/'manifest.json');d=read(DATA/'download-manifest.json')
    assert file_sha(p['csv_path'])==p['csv_sha256'] and file_sha('runs/label-audit/first-party-v2/artifacts/audit.json')==p['author_audit_sha256']
    assert m['selection_sha256']==d['selection_sha256']==file_sha(DATA/'predeclared-selection.json')
    assert m['download_manifest_sha256']==file_sha(DATA/'download-manifest.json')
    used=set();known=set()
    for entry in p['prior_manifests']:
        assert file_sha(entry['path'])==entry['sha256']
        for split in read(entry['path']).get('splits',{}).values():
            for r in split.get('records',[]):used.add(r.get('file',''));known.add(r.get('sha256',''))
    assert p['known_prior_image_sha256']==sorted(known-{''})
    assert p['previous_test_names']==sorted(n for n in used if n.startswith('test_'))
    original=defaultdict(list);sizes={}
    with Path(p['csv_path']).open(encoding='utf-8-sig',newline='') as f:
        for i,r in enumerate(csv.reader(f),1):
            assert len(r)==8 and r[5]=='object'
            original[r[0]].append(dict(annotation_id=i,pixel_xyxy=list(map(float,r[1:5]))));sizes[r[0]]=list(map(int,r[6:]))
    for stratum,rows in p['candidates'].items():
        available=[]
        for name,truth in original.items():
            w,h=sizes[name];count=len(truth)
            correct=(50<=count<=150) if stratum=='sparse' else (301<=count<=1000)
            if name in used or not correct or min(w,h)<32 or w*h>40_000_000:continue
            if any(not all(math.isfinite(n) for n in t['pixel_xyxy']) or t['pixel_xyxy'][0]>=t['pixel_xyxy'][2] or t['pixel_xyxy'][1]>=t['pixel_xyxy'][3] for t in truth):continue
            available.append(name)
        available.sort(key=lambda name:hashlib.sha256(('PS1-tile-holdout-v1:'+name).encode()).hexdigest())
        assert [r['name'] for r in rows]==available[:12]
        for r in rows:assert r['truth']==original[r['name']] and r['size']==sizes[r['name']]
    for r in d['records']:
        path=DATA/'downloads'/r['name']
        assert path.stat().st_size==r['bytes'] and file_sha(path)==r['sha256'] and zlib.crc32(path.read_bytes())==r['crc32']
    prior=[]
    for r in m['locally_screened_prior']:
        f,_,_,_=fingerprint(r['path']);assert all(f[k]==r[k] for k in f);prior.append(r)
    def near(a,b):return a['sha256']==b['sha256'] or a['pixel_sha256']==b['pixel_sha256'] or (a['dhash']^b['dhash']).bit_count()<=4
    selected=[];rejected=[]
    for stratum,rows in p['candidates'].items():
        count=0
        for r in rows:
            if count==8:break
            f,size,fmt,orientation=fingerprint(DATA/'downloads'/r['name']);reason=None
            if fmt!='JPEG' or size!=r['size'] or orientation!=1:reason='Source JPEG contract differs'
            elif f['sha256'] in known:reason='Known prior image byte match'
            else:
                close=next((a for a in prior+selected if near(f,a)),None)
                if close:reason='Prior/selected visual match: '+close.get('name',close.get('path',''))
            if reason:rejected.append(dict(name=r['name'],reason=reason));continue
            saved=next(a for a in m['records'] if a['name']==r['name'])
            assert saved['truth']==original[r['name']] and saved['size']==r['size'] and saved['stratum']==stratum
            assert all(saved[k]==f[k] for k in f)
            w,h=size;outside=sum(not(0<=t['pixel_xyxy'][0]<t['pixel_xyxy'][2]<=w and 0<=t['pixel_xyxy'][1]<t['pixel_xyxy'][3]<=h) for t in original[r['name']])
            assert saved['outside_rows']==outside and saved['image_path']==f"downloads/{r['name']}"
            selected.append(saved);count+=1
        assert count==8
    assert selected==m['records'] and rejected==m['rejected']
    assert m['stratum_counts']==dict(Counter(r['stratum'] for r in selected))=={'sparse':8,'dense':8}
    assert sum(len(r['truth']) for r in selected)==m['total_original_rows']==3935
    assert sum(r['outside_rows'] for r in selected)==m['out_of_image_rows']==33
    return dict(status='PASS',manifest_sha256=file_sha(DATA/'manifest.json'),images=16,download_candidates=24,
        original_rows=3935,outside_rows_retained=33,source_contract_rejected=len(rejected),locally_screened_prior_images=len(prior),
        known_prior_names=len(used),scope='Original author-bound CSV, deterministic selection, mirror bytes/pixels and local visual-screen replay; no author image-byte or store-independence claim')


def aggregate(rs,part):
    truth=sum(len(r['truth']) for r in rs);matched=sum(r['matched'] for r in rs);predictions=sum(len(r['predictions']) for r in rs)
    tall=sum(r['tall_truth'] for r in rs);tall_matched=sum(r['tall_matched'] for r in rs)
    result=dict(split=part,scenes=len(rs),truth=truth,matched=matched,predictions=predictions,recall=matched/truth,
        annotation_precision=matched/predictions if predictions else 0.,mean_scene_recall=statistics.mean(r['matched']/len(r['truth']) for r in rs),
        tall_truth=tall,tall_matched=tall_matched,tall_recall=tall_matched/tall if tall else None,
        median_ms=statistics.median(r['inference_ms'] for r in rs),model_calls=sum(r['model_calls'] for r in rs))
    if part=='evaluation':result['strata']={s:aggregate([r for r in rs if r['stratum']==s],s) for s in ('sparse','dense')}
    return result


def decision(b,c):
    gain=c['recall']-b['recall'];loss=b['annotation_precision']-c['annotation_precision']
    ratio=c['median_ms']/b['median_ms'];mean=c['mean_scene_recall']-b['mean_scene_recall']
    checks=dict(recall_gain=gain>=.05,precision_loss=loss<=.05,runtime=ratio<=6.,mean_scene_recall=mean>=0.);strata={}
    if b['split']=='evaluation':
        for s in ('sparse','dense'):
            rb,rc=b['strata'][s],c['strata'][s]
            strata[s]=dict(recall_gain=rc['recall']-rb['recall'],precision_loss=rb['annotation_precision']-rc['annotation_precision'])
            checks[s+'_recall']=strata[s]['recall_gain']>=(.05 if s=='dense' else -.02)
            checks[s+'_precision']=strata[s]['precision_loss']<=.05
    return dict(passed=all(checks.values()),checks=checks,recall_gain=gain,precision_loss=loss,median_time_ratio=ratio,mean_scene_recall_gain=mean,strata=strata)


def trial():
    cohort_result=cohort();p=read(RUN/'predeclared-plan.json');s=read(RUN/'summary.json');cal=read(RUN/'calibration-decision.json')
    assert p['holdout_manifest_sha256']==cohort_result['manifest_sha256']
    assert p['source_sha256']==file_sha('experiments/public_retail/run_tile_trial.py') and p['tile_source_sha256']==file_sha('shelf_audit/tiled_detection.py')
    assert p['checkpoint_sha256']==file_sha(p['checkpoint']) and p['metadata_sha256']==file_sha(p['metadata'])
    assert s['plan_sha256']==cal['plan_sha256']==read(RUN/'execution-start.json')['plan_sha256']==file_sha(RUN/'predeclared-plan.json')
    hitl=Path('runs/hitl-shelves-prepared-v2');assert file_sha(hitl/'manifest.json')==p['calibration_manifest_sha256']
    scenes={'calibration':{r['name']:r for r in read(hitl/'manifest.json')['records'] if r['name'] in p['calibration_names']},
            'evaluation':{r['name']:r for r in read(DATA/'manifest.json')['records']}}
    records=[]
    for part in ('calibration','evaluation'):
        for variant in ('baseline','tiled'):
            paths=sorted((RUN/'scores'/part/variant).glob('*.json'))
            assert len(paths)==len(scenes[part]) and {read(path)['name'] for path in paths}==set(scenes[part])
            for path in paths:
                r=read(path);source=scenes[part][r['name']];w,h=source['size'];trace=r['trace']
                assert r['split']==part and r['variant']==variant and r['image_sha256']==source['sha256']
                assert r['stratum']==('development' if part=='calibration' else source['stratum'])
                expected_truth=[dict(annotation_id=t['annotation_id'],bbox=[t['pixel_xyxy'][0]/w,t['pixel_xyxy'][1]/h,t['pixel_xyxy'][2]/w,t['pixel_xyxy'][3]/h],
                    tall=(t['pixel_xyxy'][3]-t['pixel_xyxy'][1])/(t['pixel_xyxy'][2]-t['pixel_xyxy'][0])>=1.5) for t in source['truth'] if t.get('class','Product')=='Product']
                assert expected_truth==r['truth'] and trace['size']==source['size']
                views=[dict(id='full',crop=[0,0,w,h],core=[0,0,w,h])]
                if variant=='tiled':
                    tw,th=math.ceil(w*.6),math.ceil(h*.6)
                    for row in range(2):
                        for col in range(2):
                            x,y=(w-tw)*col,(h-th)*row
                            views.append(dict(id=f'tile_{row}_{col}',crop=[x,y,x+tw,y+th],core=[col*w/2,row*h/2,(col+1)*w/2,(row+1)*h/2]))
                assert len(trace['calls'])==trace['model_calls']==r['model_calls']==len(views)
                raw=[]
                for view,call in zip(views,trace['calls']):
                    assert call['view']==view and len(call['outputs'])<=300
                    for i,o in enumerate(call['outputs']):
                        b=o['bbox'];assert o['index']==i and 0<=b[0]<b[2]<=1 and 0<=b[1]<b[3]<=1 and .2<=o['confidence']<=1
                        reason=None
                        if view['id']=='full':mapped=b
                        else:
                            x,y,x2,y2=view['crop'];tw,th=x2-x,y2-y
                            mapped=[(x+b[0]*tw)/w,(y+b[1]*th)/h,(x+b[2]*tw)/w,(y+b[3]*th)/h]
                            if (x>0 and b[0]<=.01) or (y>0 and b[1]<=.01) or (x2<w and b[2]>=.99) or (y2<h and b[3]>=.99):reason='artificial_crop_edge'
                            else:
                                cx,cy=(mapped[0]+mapped[2])*w/2,(mapped[1]+mapped[3])*h/2;a,c,d,e=view['core']
                                if not (a<=cx<d and c<=cy<e):reason='other_tile_owns_center'
                        assert o['mapped_bbox']==mapped and o['rejection']==reason
                        if reason is None:raw.append(dict(bbox=mapped,confidence=o['confidence'],sku=None,source_view=view['id'],source_detection=i))
                assert raw==trace['raw_mapped']
                pending=sorted(range(len(raw)),key=lambda i:(-raw[i]['confidence'],i));kept=[];removed=[]
                while pending:
                    winner=pending.pop(0);kept.append(winner);remaining=[]
                    for i in pending:
                        if overlap(raw[winner]['bbox'],raw[i]['bbox'])>.4:removed.append(i)
                        else:remaining.append(i)
                    pending=remaining
                expected=[dict(raw[i],source_prediction_index=i,raw_detector_confidence=raw[i]['confidence']) for i in kept]
                assert r['predictions']==trace['predictions']==expected
                assert {d['source_prediction_index'] for d in trace['suppressed']}==set(removed)
                remaining=set(range(len(r['truth'])));matches=[]
                for i,pred in enumerate(expected):
                    j=max(remaining,key=lambda j:(overlap(pred['bbox'],r['truth'][j]['bbox']),-j)) if remaining else None
                    value=overlap(pred['bbox'],r['truth'][j]['bbox']) if j is not None else 0.;target=j if value>=.5 else None
                    if target is not None:remaining.remove(target)
                    matches.append(dict(prediction=i,truth=target,iou=value))
                assert matches==r['matches'] and sorted(remaining)==r['missed']
                successful=[m for m in matches if m['truth'] is not None]
                assert r['matched']==len(successful) and r['tall_truth']==sum(t['tall'] for t in expected_truth)
                assert r['tall_matched']==sum(expected_truth[m['truth']]['tall'] for m in successful)
                assert r['inference_ms']>0 and math.isfinite(r['inference_ms'])
                if part=='evaluation':assert path.stat().st_mtime_ns>=(RUN/'calibration-decision.json').stat().st_mtime_ns
                records.append(r)
            assert aggregate(records[-len(paths):],part)==s[part][variant]
    assert cal['calibration']==s['calibration']
    for part in ('calibration','evaluation'):assert decision(s[part]['baseline'],s[part]['tiled'])==s[part+'_gate']
    assert cal['gate']==s['calibration_gate'] and cal['chosen']==('tiled' if cal['gate']['passed'] else 'baseline')
    assert s['research_candidate_accepted']==(s['calibration_gate']['passed'] and s['evaluation_gate']['passed'])
    assert len(records)==s['scored_photo_variants']==42 and sum(r['model_calls'] for r in records)==s['scored_model_calls']==126
    assert s['warmup_model_calls']==6 and not s['production_policy_changed'] and s['operational_events']==0
    return dict(status='PASS',photo_variants=42,scored_model_calls=126,holdout_images=16,original_holdout_rows=3935,
        source_to_tile_coordinates_replayed=True,ownership_and_edge_rejections_replayed=True,calibration_decision_precedes_holdout=True,
        summary_sha256=file_sha(RUN/'summary.json'),research_candidate_accepted=s['research_candidate_accepted'],
        scope='Offline source/geometry/count/gate replay, not a second GPU run or independent physical label validation')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['cohort','trial']);parser.add_argument('--output');args=parser.parse_args()
    output=Path(args.output or ('runs/tile-holdout-verification-v1.json' if args.stage=='cohort' else 'runs/tile-trial-verification-v1.json'))
    if output.exists():raise ValueError('Preserve prior verification')
    result={'cohort':cohort,'trial':trial}[args.stage]();save(output,result);print(json.dumps(result,indent=2))
