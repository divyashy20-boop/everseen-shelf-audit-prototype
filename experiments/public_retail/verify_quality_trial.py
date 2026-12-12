"""Independent quality-filter, source-selection and final metric replay."""
import argparse
from collections import defaultdict,Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import zlib
from PIL import Image
from shelf_audit.sku_retrieval import file_sha
from .fetch_gp180 import save
from .verify_tile_trial import fingerprint,aggregate,decision
from .verify_conditional_trial import features,route,nms
from .verify_gp180_baseline import overlap

DATA=Path('runs/crop-quality-holdout-v1');CAL=Path('runs/crop-quality-calibration-v1');RUN=Path('runs/crop-quality-trial-v1')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def quality(raw,policy):
    indices=[i for i,r in enumerate(raw) if r['source_view']=='full'];anchors,removed=nms([raw[i] for i in indices])
    def item(i):return dict(raw[i],sku=None,source_prediction_index=i,raw_detector_confidence=raw[i]['confidence'])
    kept=[item(indices[r['source_prediction_index']]) for r in anchors];reasons={indices[i]:('full_nms_overlap',None) for i in removed}
    for i in sorted((i for i,r in enumerate(raw) if r['source_view']!='full'),key=lambda i:(-raw[i]['confidence'],i)):
        r=raw[i];reason=None;against=None
        if r['confidence']<policy['min_crop_confidence']:reason='low_crop_confidence'
        else:
            for k in kept:
                a,b=r['bbox'],k['bbox']
                if overlap(a,b)>.4:reason='overlap_kept';against=k['source_prediction_index'];break
                intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
                smaller=min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1]))
                if policy['max_containment'] is not None and intersection/smaller>=policy['max_containment']:reason='contained_kept';against=k['source_prediction_index'];break
        if reason:reasons[i]=(reason,against)
        else:kept.append(item(i))
    return sorted(kept,key=lambda r:(-r['confidence'],r['source_prediction_index'])),reasons

def matched(predictions,truth):
    remaining=set(range(len(truth)));matches=[]
    for i,p in enumerate(predictions):
        j=max(remaining,key=lambda j:(overlap(p['bbox'],truth[j]['bbox']),-j)) if remaining else None
        value=overlap(p['bbox'],truth[j]['bbox']) if j is not None else 0.;target=j if value>=.5 else None
        if target is not None:remaining.remove(target)
        matches.append(dict(prediction=i,truth=target,iou=value))
    successful=[m for m in matches if m['truth'] is not None]
    return matches,sorted(remaining),len(successful),sum(truth[m['truth']]['tall'] for m in successful)

def calibration():
    p=read(CAL/'plan.json');g=read(CAL/'grid-results.json');chosen=read(CAL/'policy.json')
    assert p['source_sha256']==file_sha('experiments/public_retail/calibrate_crop_quality.py') and p['quality_source_sha256']==file_sha('shelf_audit/crop_quality.py')
    assert p['density_sha256']==file_sha('runs/conditional-calibration-v1/policy.json')
    assert g['plan_sha256']==chosen['plan_sha256']==file_sha(CAL/'plan.json') and chosen['grid_sha256']==file_sha(CAL/'grid-results.json')
    for entry in p['sources']:assert file_sha(entry['baseline'])==entry['baseline_sha256'] and file_sha(entry['candidate'])==entry['candidate_sha256']
    expected=[]
    for confidence in p['grid']['min_crop_confidence']:
        for bound in p['grid']['max_containment']:
            policy=dict(schema_version=1,min_crop_confidence=confidence,max_containment=bound);groups={};checks={};allbase=[];allquality=[]
            for group in ('old_sku','recent_sku','hitl'):
                sources=[s for s in p['sources'] if s['group']==group];part='calibration' if group=='hitl' else 'evaluation';bases=[];candidates=[]
                for source in sources:
                    b=read(source['baseline']);c=read(source['candidate']);routed=route(b['predictions'],p['density_policy']);assert not routed or c['model_calls']==5
                    predictions,_=quality(c['trace']['raw_mapped'] if routed else b['trace']['raw_mapped'],policy)
                    matches,missed,count,tall=matched(predictions,b['truth'])
                    bases.append(b);candidates.append(dict(b,predictions=predictions,matches=matches,missed=missed,matched=count,tall_matched=tall,model_calls=5 if routed else 1,inference_ms=c['inference_ms'] if routed else b['inference_ms']))
                base=aggregate(bases,part);candidate=aggregate(candidates,part)
                d=dict(passed=candidate['recall']>=base['recall'] and base['annotation_precision']-candidate['annotation_precision']<=.05) if group=='hitl' else decision(base,candidate)
                checks[group]=d['passed'];groups[group]=dict(baseline=base,quality=candidate,gate=d)
                if group!='hitl':allbase.extend(bases);allquality.extend(candidates)
            expected.append(dict(policy=policy,passed=all(checks.values()),checks=checks,groups=groups,combined_baseline=aggregate(allbase,'evaluation'),combined_quality=aggregate(allquality,'evaluation')))
    assert expected==g['candidates'];passing=[r for r in expected if r['passed']]
    best=max(passing,key=lambda c:(c['combined_quality']['strata']['dense']['recall'],c['combined_quality']['annotation_precision'],-c['combined_quality']['predictions'],c['policy']['min_crop_confidence'],-(c['policy']['max_containment'] or 2))) if passing else None
    assert chosen['selected']==best and chosen['passed']==(best is not None) and chosen['quality_policy']==(best['policy'] if best else None) and chosen['density_policy']==p['density_policy']
    return dict(status='PASS',policy_sha256=file_sha(CAL/'policy.json'),grid_candidates=len(expected),consumed_development_photos=len(p['sources']),independent_quality_selection_replayed=True)

def cohort():
    p=read(DATA/'predeclared-selection.json');m=read(DATA/'manifest.json');d=read(DATA/'download-manifest.json');old=read('runs/conditional-holdout-v1/predeclared-selection.json')
    assert file_sha(p['csv_path'])==p['csv_sha256'] and file_sha('runs/label-audit/first-party-v2/artifacts/audit.json')==p['author_audit_sha256']
    assert m['selection_sha256']==d['selection_sha256']==file_sha(DATA/'predeclared-selection.json') and m['download_manifest_sha256']==file_sha(DATA/'download-manifest.json')
    for entry in p['prior_bindings']+p['prior_paths']:assert file_sha(entry['path'])==entry['sha256']
    excluded=set(old['excluded_names'])|{r['name'] for rows in old['candidates'].values() for r in rows};assert p['excluded_names']==sorted(excluded)
    paths={r['path'] for r in old['prior_paths']}|{q.as_posix() for q in Path('runs/conditional-holdout-v1/downloads').glob('*.jpg')}
    assert sorted(r['path'] for r in p['prior_paths'])==sorted(paths)
    known=set(old['known_prior_image_sha256'])|{file_sha(path) for path in paths};assert p['known_prior_image_sha256']==sorted(known)
    original=defaultdict(list);sizes={}
    with Path(p['csv_path']).open(encoding='utf-8-sig',newline='') as f:
        for i,row in enumerate(csv.reader(f),1):
            assert len(row)==8 and row[5]=='object';sizes[row[0]]=list(map(int,row[6:]));original[row[0]].append(dict(annotation_id=i,pixel_xyxy=list(map(float,row[1:5]))))
    assert p['target_counts']=={'sparse':8,'dense':4} and p['seed']=='PS1-crop-quality-holdout-v1'
    for part,rows in p['candidates'].items():
        pool=[]
        for name,truth in original.items():
            w,h=sizes[name];correct=50<=len(truth)<=150 if part=='sparse' else 301<=len(truth)<=1000
            if name in excluded or not correct or min(w,h)<32 or w*h>40_000_000:continue
            if any(not all(math.isfinite(v) for v in t['pixel_xyxy']) or t['pixel_xyxy'][0]>=t['pixel_xyxy'][2] or t['pixel_xyxy'][1]>=t['pixel_xyxy'][3] for t in truth):continue
            pool.append(name)
        pool.sort(key=lambda name:hashlib.sha256(('PS1-crop-quality-holdout-v1:'+name).encode()).hexdigest())
        assert len(pool)==p['pool_sizes'][part] and [r['name'] for r in rows]==pool[:12 if part=='sparse' else 6]
        for r in rows:assert r['truth']==original[r['name']] and r['size']==sizes[r['name']]
    assert {r['name'] for r in d['records']}=={r['name'] for rows in p['candidates'].values() for r in rows}
    for r in d['records']:
        path=DATA/'downloads'/r['name'];assert path.stat().st_size==r['bytes'] and file_sha(path)==r['sha256'] and zlib.crc32(path.read_bytes())==r['crc32']
    prior=[]
    for entry in m['locally_screened_prior']:
        f,_,_,_=fingerprint(entry['path']);assert all(f[k]==entry[k] for k in f);prior.append(entry)
    assert sorted(r['path'] for r in prior)==sorted(paths)
    def near(a,b):return a['sha256']==b['sha256'] or a['pixel_sha256']==b['pixel_sha256'] or (a['dhash']^b['dhash']).bit_count()<=4
    selected=[];rejected=[]
    for part,rows in p['candidates'].items():
        count=0
        for r in rows:
            if count==p['target_counts'][part]:break
            path=DATA/'downloads'/r['name']
            with Image.open(path) as im:assert min(im.size)>=32 and im.width*im.height<=40_000_000
            f,size,fmt,orientation=fingerprint(path);reason=None
            if size!=r['size'] or fmt!='JPEG' or orientation!=1:reason='Source JPEG contract differs'
            elif f['sha256'] in known:reason='Known prior image byte match'
            else:
                close=next((a for a in prior+selected if near(f,a)),None)
                if close:reason='Prior/selected visual match: '+close.get('name',close.get('path',''))
            if reason:rejected.append(dict(name=r['name'],reason=reason));continue
            saved=next(a for a in m['records'] if a['name']==r['name']);w,h=size
            assert saved['truth']==original[r['name']] and saved['size']==size and saved['stratum']==part and all(saved[k]==f[k] for k in f)
            assert saved['outside_rows']==sum(not(0<=t['pixel_xyxy'][0]<t['pixel_xyxy'][2]<=w and 0<=t['pixel_xyxy'][1]<t['pixel_xyxy'][3]<=h) for t in original[r['name']])
            assert saved['image_path']==f"downloads/{r['name']}" and saved['crc32']==zlib.crc32(path.read_bytes());selected.append(saved);count+=1
        assert count==p['target_counts'][part]
    assert selected==m['records'] and rejected==m['rejected'] and m['stratum_counts']==dict(Counter(r['stratum'] for r in selected))==p['target_counts']
    assert m['total_original_rows']==sum(len(r['truth']) for r in selected) and m['out_of_image_rows']==sum(r['outside_rows'] for r in selected)
    return dict(status='PASS',manifest_sha256=file_sha(DATA/'manifest.json'),images=len(selected),original_rows=m['total_original_rows'],outside_rows_retained=m['out_of_image_rows'],screened_prior_photos=len(prior),excluded_prior_names=len(excluded),source_rejected=len(rejected))

def trial():
    p=read(RUN/'predeclared-plan.json');s=read(RUN/'summary.json');start=read(RUN/'execution-start.json')
    for entry in p['source_pins']:assert file_sha(entry['path'])==entry['sha256']
    assert p['density_policy']==read(CAL/'policy.json')['density_policy'] and p['quality_policy']==read(CAL/'policy.json')['quality_policy']
    assert s['plan_sha256']==start['plan_sha256']==file_sha(RUN/'predeclared-plan.json')
    assert read('runs/crop-quality-cohort-verification-v1.json')['manifest_sha256']==file_sha(DATA/'manifest.json')
    assert read('runs/crop-quality-calibration-verification-v1.json')['policy_sha256']==file_sha(CAL/'policy.json')
    assert (CAL/'policy.json').stat().st_mtime_ns<(RUN/'execution-start.json').stat().st_mtime_ns
    scenes={r['name']:r for r in read(DATA/'manifest.json')['records']};records=[]
    for variant in ('baseline','quality'):
        files=sorted((RUN/'scores'/variant).glob('*.json'));assert len(files)==12 and {read(path)['name'] for path in files}==set(scenes)
        for path in files:
            r=read(path);scene=scenes[r['name']];w,h=scene['size'];trace=r['trace']
            assert file_sha(DATA/scene['image_path'])==scene['sha256']==r['image_sha256'] and r['variant']==variant and r['stratum']==scene['stratum'] and r['split']=='evaluation'
            truth=[dict(annotation_id=t['annotation_id'],bbox=[t['pixel_xyxy'][0]/w,t['pixel_xyxy'][1]/h,t['pixel_xyxy'][2]/w,t['pixel_xyxy'][3]/h],tall=(t['pixel_xyxy'][3]-t['pixel_xyxy'][1])/(t['pixel_xyxy'][2]-t['pixel_xyxy'][0])>=1.5) for t in scene['truth']]
            assert truth==r['truth'] and trace['size']==scene['size']
            full=[dict(bbox=o['bbox'],confidence=o['confidence'],sku=None,source_view='full',source_detection=i) for i,o in enumerate(trace['calls'][0]['outputs'])];base,_=nms(full)
            routed=variant=='quality' and route(base,p['density_policy']);views=[dict(id='full',crop=[0,0,w,h],core=[0,0,w,h])]
            if variant=='quality':
                assert trace['routing']==dict(policy=p['density_policy'],features=features(base),requested=routed,routed=routed,reason='density_rule' if routed else 'density_rule_not_met',budget=5)
                assert trace['quality_policy']==p['quality_policy']
            if routed:
                tw,th=math.ceil(.6*w),math.ceil(.6*h)
                for row in range(2):
                    for col in range(2):
                        x,y=col*(w-tw),row*(h-th);views.append(dict(id=f'tile_{row}_{col}',crop=[x,y,x+tw,y+th],core=[col*w/2,row*h/2,(col+1)*w/2,(row+1)*h/2]))
            assert len(views)==len(trace['calls'])==trace['model_calls']==r['model_calls'];raw=[]
            for view,call in zip(views,trace['calls']):
                assert view==call['view'] and len(call['outputs'])<=300
                for i,o in enumerate(call['outputs']):
                    b=o['bbox'];assert o['index']==i and 0<=b[0]<b[2]<=1 and 0<=b[1]<b[3]<=1 and .2<=o['confidence']<=1;reason=None
                    if view['id']=='full':mapped=b
                    else:
                        x,y,x2,y2=view['crop'];tw,th=x2-x,y2-y;mapped=[(x+b[0]*tw)/w,(y+b[1]*th)/h,(x+b[2]*tw)/w,(y+b[3]*th)/h]
                        if (x>0 and b[0]<=.01) or (y>0 and b[1]<=.01) or (x2<w and b[2]>=.99) or (y2<h and b[3]>=.99):reason='artificial_crop_edge'
                        else:
                            cx,cy=(mapped[0]+mapped[2])*w/2,(mapped[1]+mapped[3])*h/2;a,c,d,e=view['core']
                            if not(a<=cx<d and c<=cy<e):reason='other_tile_owns_center'
                    assert o['mapped_bbox']==mapped and o['rejection']==reason
                    if reason is None:raw.append(dict(bbox=mapped,confidence=o['confidence'],sku=None,source_view=view['id'],source_detection=i))
            assert raw==trace['raw_mapped']
            if variant=='baseline':expected,removed=nms(raw);assert {d['source_prediction_index'] for d in trace['suppressed']}==removed
            else:
                unfiltered,removed=nms(raw);assert trace['unfiltered_predictions']==unfiltered and {d['source_prediction_index'] for d in trace['unfiltered_suppressed']}==removed
                expected,reasons=quality(raw,p['quality_policy']);assert {d['source_prediction_index']:(d['quality_reason'],d.get('rejected_by')) for d in trace['suppressed']}==reasons
                assert len(trace['suppressed'])==len(reasons)
            assert expected==r['predictions']==trace['predictions']
            matches,missed,count,tall=matched(expected,truth);assert matches==r['matches'] and missed==r['missed'] and count==r['matched'] and tall==r['tall_matched'] and sum(t['tall'] for t in truth)==r['tall_truth']
            assert math.isfinite(r['inference_ms']) and r['inference_ms']>0 and path.stat().st_mtime_ns>(RUN/'execution-start.json').stat().st_mtime_ns;records.append(r)
        assert aggregate(records[-12:],'evaluation')==s['evaluation'][variant]
    qs=[r for r in records if r['variant']=='quality'];d=decision(s['evaluation']['baseline'],s['evaluation']['quality']);sparse=[r for r in qs if r['stratum']=='sparse'];mean=sum(r['model_calls'] for r in qs)/len(qs);fraction=sum(r['trace']['routing']['routed'] for r in sparse)/len(sparse)
    d['checks'].update(mean_calls=mean<=3.25,sparse_route_fraction=fraction<=.25);d.update(passed=all(d['checks'].values()),routed_images=sum(r['trace']['routing']['routed'] for r in qs),mean_calls=mean,sparse_route_fraction=fraction)
    assert d==s['evaluation_gate'] and s['research_candidate_accepted']==d['passed'] and s['scored_photo_variants']==24 and s['scored_model_calls']==sum(r['model_calls'] for r in records)
    assert s['warmup_model_calls']==6 and not s['production_policy_changed'] and s['operational_events']==0
    return dict(status='PASS',summary_sha256=file_sha(RUN/'summary.json'),photo_variants=24,model_calls=s['scored_model_calls'],research_candidate_accepted=s['research_candidate_accepted'],independent_geometry_filter_matching_gate_replayed=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['calibration','cohort','trial']);parser.add_argument('--output');args=parser.parse_args()
    output=Path(args.output or f'runs/crop-quality-{args.stage}-verification-v1.json')
    if output.exists():raise ValueError('Preserve verification')
    result={'calibration':calibration,'cohort':cohort,'trial':trial}[args.stage]();save(output,result);print(json.dumps(result,indent=2))
