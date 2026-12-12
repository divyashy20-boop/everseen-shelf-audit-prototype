"""Offline independent cohort, development selection, routing and box accounting."""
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
from .verify_tile_trial import fingerprint,aggregate,decision
from .verify_gp180_baseline import overlap

DATA=Path('runs/conditional-holdout-v1');RUN=Path('runs/conditional-trial-v1');CAL=Path('runs/conditional-calibration-v1')
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def features(predictions):
    areas=[(r['bbox'][2]-r['bbox'][0])*(r['bbox'][3]-r['bbox'][1]) for r in predictions]
    return dict(count=len(areas),median_area=statistics.median(areas) if areas else None)

def route(predictions,policy):
    f=features(predictions)
    return f['count']>=policy['min_count'] and f['median_area'] is not None and f['median_area']<=policy['max_median_area']

def nms(raw):
    pending=sorted(range(len(raw)),key=lambda i:(-raw[i]['confidence'],i));kept=[];removed=[]
    while pending:
        winner=pending.pop(0);kept.append(winner);left=[]
        for i in pending:
            if overlap(raw[winner]['bbox'],raw[i]['bbox'])>.4:removed.append(i)
            else:left.append(i)
        pending=left
    return [dict(raw[i],source_prediction_index=i,raw_detector_confidence=raw[i]['confidence']) for i in kept],set(removed)

def cohort():
    p=read(DATA/'predeclared-selection.json');m=read(DATA/'manifest.json');d=read(DATA/'download-manifest.json')
    assert file_sha(p['csv_path'])==p['csv_sha256'] and file_sha('runs/label-audit/first-party-v2/artifacts/audit.json')==p['author_audit_sha256']
    assert m['selection_sha256']==d['selection_sha256']==file_sha(DATA/'predeclared-selection.json')
    assert m['download_manifest_sha256']==file_sha(DATA/'download-manifest.json')
    for binding in p['prior_bindings']+p['prior_paths']:assert file_sha(binding['path'])==binding['sha256']
    old=read('runs/tile-holdout-v1/predeclared-selection.json')
    excluded=set(old['previous_test_names'])|{r['name'] for rows in old['candidates'].values() for r in rows}
    assert p['excluded_names']==sorted(excluded)
    expected_paths={r['path'] for r in read('runs/tile-holdout-v1/manifest.json')['locally_screened_prior']}|{x.as_posix() for x in Path('runs/tile-holdout-v1/downloads').glob('*.jpg')}
    assert sorted(r['path'] for r in p['prior_paths'])==sorted(expected_paths)
    known=set(old['known_prior_image_sha256'])|{file_sha(path) for path in expected_paths}
    assert p['known_prior_image_sha256']==sorted(known)
    truth=defaultdict(list);sizes={}
    with Path(p['csv_path']).open(encoding='utf-8-sig',newline='') as f:
        for i,row in enumerate(csv.reader(f),1):
            assert len(row)==8 and row[5]=='object'
            truth[row[0]].append(dict(annotation_id=i,pixel_xyxy=list(map(float,row[1:5]))));sizes[row[0]]=list(map(int,row[6:]))
    for part,rows in p['candidates'].items():
        pool=[]
        for name,ts in truth.items():
            w,h=sizes[name];count=len(ts);correct=50<=count<=150 if part=='sparse' else 301<=count<=1000
            if name in excluded or not correct or min(w,h)<32 or w*h>40_000_000:continue
            if any(not all(math.isfinite(x) for x in t['pixel_xyxy']) or t['pixel_xyxy'][0]>=t['pixel_xyxy'][2] or t['pixel_xyxy'][1]>=t['pixel_xyxy'][3] for t in ts):continue
            pool.append(name)
        pool.sort(key=lambda n:hashlib.sha256(('PS1-conditional-holdout-v1:'+n).encode()).hexdigest())
        assert p['seed']=='PS1-conditional-holdout-v1' and len(pool)==p['pool_sizes'][part]
        assert [r['name'] for r in rows]==pool[:12]
        for r in rows:assert r['truth']==truth[r['name']] and r['size']==sizes[r['name']]
    for r in d['records']:
        path=DATA/'downloads'/r['name']
        assert path.stat().st_size==r['bytes'] and file_sha(path)==r['sha256'] and zlib.crc32(path.read_bytes())==r['crc32']
    assert {r['name'] for r in d['records']}=={r['name'] for rows in p['candidates'].values() for r in rows}
    prior=[]
    for entry in m['locally_screened_prior']:
        f,_,_,_=fingerprint(entry['path']);assert all(f[k]==entry[k] for k in f);prior.append(entry)
    assert [r['path'] for r in prior]==sorted(expected_paths)
    def near(a,b):return a['sha256']==b['sha256'] or a['pixel_sha256']==b['pixel_sha256'] or (a['dhash']^b['dhash']).bit_count()<=4
    selected=[];rejected=[]
    for part,rows in p['candidates'].items():
        count=0
        for r in rows:
            if count==8:break
            path=DATA/'downloads'/r['name']
            with Image.open(path) as im:assert im.width*im.height<=40_000_000
            f,size,fmt,orientation=fingerprint(path);reason=None
            if fmt!='JPEG' or size!=r['size'] or orientation!=1:reason='Source JPEG contract differs'
            elif f['sha256'] in known:reason='Known prior image byte match'
            else:
                close=next((a for a in prior+selected if near(f,a)),None)
                if close:reason='Prior/selected visual match: '+close.get('name',close.get('path',''))
            if reason:rejected.append(dict(name=r['name'],reason=reason));continue
            entry=next(a for a in m['records'] if a['name']==r['name']);w,h=size
            outside=sum(not(0<=t['pixel_xyxy'][0]<t['pixel_xyxy'][2]<=w and 0<=t['pixel_xyxy'][1]<t['pixel_xyxy'][3]<=h) for t in truth[r['name']])
            assert entry['truth']==truth[r['name']] and entry['size']==size and entry['stratum']==part
            assert all(entry[k]==f[k] for k in f) and entry['outside_rows']==outside and entry['image_path']==f"downloads/{r['name']}"
            assert entry['crc32']==zlib.crc32(path.read_bytes());selected.append(entry);count+=1
        assert count==8
    assert selected==m['records'] and rejected==m['rejected'] and m['stratum_counts']=={'sparse':8,'dense':8}
    assert sum(len(r['truth']) for r in selected)==m['total_original_rows'] and sum(r['outside_rows'] for r in selected)==m['out_of_image_rows']
    return dict(status='PASS',manifest_sha256=file_sha(DATA/'manifest.json'),images=16,original_rows=m['total_original_rows'],outside_rows_retained=m['out_of_image_rows'],
        excluded_prior_names=len(excluded),screened_prior_images=len(prior),rejected=len(rejected),scope='Independent deterministic source/duplicate replay, local screening only')

def calibration():
    p=read(CAL/'plan.json');g=read(CAL/'grid-results.json');chosen=read(CAL/'policy.json')
    assert g['plan_sha256']==chosen['plan_sha256']==file_sha(CAL/'plan.json') and chosen['grid_sha256']==file_sha(CAL/'grid-results.json')
    assert p['source_sha256']==file_sha('experiments/public_retail/calibrate_conditional_tiling.py') and p['router_source_sha256']==file_sha('shelf_audit/conditional_tiling.py')
    pairs={}
    for entry in p['development_sources']:
        assert file_sha(entry['path'])==entry['sha256'];r=read(entry['path']);pairs.setdefault((r['split'],r['name']),{})[r['variant']]=r
    ev=[v for (part,_),v in sorted(pairs.items()) if part=='evaluation'];aux=[v for (part,_),v in sorted(pairs.items()) if part=='calibration']
    expected=[]
    for count in p['grid']['min_count']:
        for area in p['grid']['max_median_area']:
            policy=dict(schema_version=1,min_count=count,max_median_area=area)
            b=aggregate([v['baseline'] for v in ev],'evaluation');c=aggregate([v['tiled' if route(v['baseline']['predictions'],policy) else 'baseline'] for v in ev],'evaluation')
            hb=aggregate([v['baseline'] for v in aux],'calibration');hc=aggregate([v['tiled' if route(v['baseline']['predictions'],policy) else 'baseline'] for v in aux],'calibration')
            sparse=[v for v in ev if v['baseline']['stratum']=='sparse'];fraction=sum(route(v['baseline']['predictions'],policy) for v in sparse)/len(sparse)
            d=decision(b,c);mean=c['model_calls']/len(ev)
            checks=dict(d['checks'],mean_calls=mean<=3.25,sparse_route_fraction=fraction<=.25,auxiliary_recall=hc['recall']>=hb['recall'],auxiliary_precision=hb['annotation_precision']-hc['annotation_precision']<=.05)
            expected.append(dict(policy=policy,passed=all(checks.values()),checks=checks,gate=d,mean_calls=mean,sparse_route_fraction=fraction,
                baseline=b,conditional=c,auxiliary_baseline=hb,auxiliary_conditional=hc,routed_names=[v['baseline']['name'] for v in ev+aux if route(v['baseline']['predictions'],policy)]))
    assert expected==g['candidates']
    passing=[r for r in expected if r['passed']];best=max(passing,key=lambda r:(r['gate']['recall_gain'],-r['mean_calls'],r['policy']['min_count'],-r['policy']['max_median_area'])) if passing else None
    assert chosen['passed']==(best is not None) and chosen['selected']==best and chosen['policy']==(best['policy'] if best else None)
    return dict(status='PASS',policy_sha256=file_sha(CAL/'policy.json'),grid_candidates=len(expected),consumed_development_images=len(pairs),independent_selection_replayed=True)

def trial():
    cv=cohort();calibration();p=read(RUN/'predeclared-plan.json');s=read(RUN/'summary.json');start=read(RUN/'execution-start.json')
    for binding in p['source_pins']:assert file_sha(binding['path'])==binding['sha256']
    assert p['policy']==read(CAL/'policy.json')['policy'] and cv['manifest_sha256']==file_sha(DATA/'manifest.json')
    assert s['plan_sha256']==start['plan_sha256']==file_sha(RUN/'predeclared-plan.json')
    assert (CAL/'policy.json').stat().st_mtime_ns<(RUN/'execution-start.json').stat().st_mtime_ns
    scenes={r['name']:r for r in read(DATA/'manifest.json')['records']};records=[]
    for variant in ('baseline','conditional'):
        paths=sorted((RUN/'scores'/variant).glob('*.json'));assert len(paths)==16
        assert {read(path)['name'] for path in paths}==set(scenes)
        for path in paths:
            r=read(path);scene=scenes[r['name']];w,h=scene['size'];trace=r['trace']
            assert r['variant']==variant and r['split']=='evaluation' and r['stratum']==scene['stratum'] and r['image_sha256']==scene['sha256']
            expected_truth=[dict(annotation_id=t['annotation_id'],bbox=[t['pixel_xyxy'][0]/w,t['pixel_xyxy'][1]/h,t['pixel_xyxy'][2]/w,t['pixel_xyxy'][3]/h],
                tall=(t['pixel_xyxy'][3]-t['pixel_xyxy'][1])/(t['pixel_xyxy'][2]-t['pixel_xyxy'][0])>=1.5) for t in scene['truth']]
            assert r['truth']==expected_truth and trace['size']==scene['size']
            full=[]
            for i,o in enumerate(trace['calls'][0]['outputs']):full.append(dict(bbox=o['bbox'],confidence=o['confidence'],sku=None,source_view='full',source_detection=i))
            base,_=nms(full);routed=variant=='conditional' and route(base,p['policy'])
            if variant=='conditional':
                assert trace['routing']==dict(policy=p['policy'],features=features(base),requested=routed,routed=routed,
                    reason='density_rule' if routed else 'density_rule_not_met',budget=5)
            views=[dict(id='full',crop=[0,0,w,h],core=[0,0,w,h])]
            if routed:
                tw,th=math.ceil(.6*w),math.ceil(.6*h)
                for row in range(2):
                    for col in range(2):
                        x,y=col*(w-tw),row*(h-th);views.append(dict(id=f'tile_{row}_{col}',crop=[x,y,x+tw,y+th],core=[col*w/2,row*h/2,(col+1)*w/2,(row+1)*h/2]))
            assert len(views)==len(trace['calls'])==trace['model_calls']==r['model_calls'];raw=[]
            for view,call in zip(views,trace['calls']):
                assert call['view']==view and len(call['outputs'])<=300
                for i,o in enumerate(call['outputs']):
                    b=o['bbox'];assert o['index']==i and 0<=b[0]<b[2]<=1 and 0<=b[1]<b[3]<=1 and .2<=o['confidence']<=1
                    reason=None
                    if view['id']=='full':mapped=b
                    else:
                        x,y,x2,y2=view['crop'];tw,th=x2-x,y2-y;mapped=[(x+b[0]*tw)/w,(y+b[1]*th)/h,(x+b[2]*tw)/w,(y+b[3]*th)/h]
                        if (x>0 and b[0]<=.01) or (y>0 and b[1]<=.01) or (x2<w and b[2]>=.99) or (y2<h and b[3]>=.99):reason='artificial_crop_edge'
                        else:
                            cx,cy=(mapped[0]+mapped[2])*w/2,(mapped[1]+mapped[3])*h/2;a,c,d,e=view['core']
                            if not(a<=cx<d and c<=cy<e):reason='other_tile_owns_center'
                    assert o['mapped_bbox']==mapped and o['rejection']==reason
                    if reason is None:raw.append(dict(bbox=mapped,confidence=o['confidence'],sku=None,source_view=view['id'],source_detection=i))
            assert trace['raw_mapped']==raw;expected,removed=nms(raw)
            assert trace['predictions']==r['predictions']==expected and {d['source_prediction_index'] for d in trace['suppressed']}==removed
            remaining=set(range(len(expected_truth)));matches=[]
            for i,pred in enumerate(expected):
                j=max(remaining,key=lambda j:(overlap(pred['bbox'],expected_truth[j]['bbox']),-j)) if remaining else None
                value=overlap(pred['bbox'],expected_truth[j]['bbox']) if j is not None else 0.;target=j if value>=.5 else None
                if target is not None:remaining.remove(target)
                matches.append(dict(prediction=i,truth=target,iou=value))
            assert matches==r['matches'] and sorted(remaining)==r['missed']
            successful=[m for m in matches if m['truth'] is not None]
            assert len(successful)==r['matched'] and r['tall_truth']==sum(t['tall'] for t in expected_truth)
            assert r['tall_matched']==sum(expected_truth[m['truth']]['tall'] for m in successful)
            assert math.isfinite(r['inference_ms']) and r['inference_ms']>0 and path.stat().st_mtime_ns>(RUN/'execution-start.json').stat().st_mtime_ns
            records.append(r)
        assert aggregate(records[-16:],'evaluation')==s['evaluation'][variant]
    conditional=[r for r in records if r['variant']=='conditional'];g=decision(s['evaluation']['baseline'],s['evaluation']['conditional'])
    sparse=[r for r in conditional if r['stratum']=='sparse'];mean=sum(r['model_calls'] for r in conditional)/16;fraction=sum(r['trace']['routing']['routed'] for r in sparse)/8
    g['checks'].update(mean_calls=mean<=3.25,sparse_route_fraction=fraction<=.25)
    g.update(passed=all(g['checks'].values()),routed_images=sum(r['trace']['routing']['routed'] for r in conditional),mean_calls=mean,sparse_route_fraction=fraction)
    assert g==s['evaluation_gate'] and s['research_candidate_accepted']==g['passed']
    assert s['scored_photo_variants']==32 and s['scored_model_calls']==sum(r['model_calls'] for r in records) and s['warmup_model_calls']==6
    assert not s['production_policy_changed'] and s['operational_events']==0
    return dict(status='PASS',summary_sha256=file_sha(RUN/'summary.json'),photo_variants=32,model_calls=s['scored_model_calls'],
        geometry_routing_nms_and_metrics_replayed=True,research_candidate_accepted=s['research_candidate_accepted'],scope='Offline replay, not second GPU run or semantic adjudication')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['cohort','calibration','trial']);parser.add_argument('--output');args=parser.parse_args()
    output=Path(args.output or f'runs/conditional-{args.stage}-verification-v1.json')
    if output.exists():raise ValueError('Preserve prior verification')
    result={'cohort':cohort,'calibration':calibration,'trial':trial}[args.stage]();save(output,result);print(json.dumps(result,indent=2))
