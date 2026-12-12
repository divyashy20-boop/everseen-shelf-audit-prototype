"""Fit crop-only quality thresholds on consumed raw traces, with cohort guards."""
import argparse
from pathlib import Path
from shelf_audit.crop_quality import filter_crop_predictions
from shelf_audit.conditional_tiling import density_features,wants_tiles
from shelf_audit.image_evaluation import match_predictions
from shelf_audit.sku_retrieval import file_sha
from .fetch_gp180 import save
from .run_tile_trial import read,aggregate,gate

OUT=Path('runs/crop-quality-calibration-v1');DENSITY=Path('runs/conditional-calibration-v1/policy.json')

def plan():
    if OUT.exists():raise ValueError('Preserve calibration')
    sources=[]
    for group,path,variant in [('old_sku','runs/tile-trial-v1/scores/evaluation','tiled'),('hitl','runs/tile-trial-v1/scores/calibration','tiled'),('recent_sku','runs/conditional-trial-v1/scores','conditional')]:
        for p in sorted((Path(path)/variant).glob('*.json')):
            b=Path(path)/'baseline'/p.name;sources.append(dict(group=group,candidate=p.as_posix(),baseline=b.as_posix(),candidate_sha256=file_sha(p),baseline_sha256=file_sha(b)))
    if len(sources)!=37:raise ValueError('Expected consumed 16+5+16 scenes')
    OUT.mkdir()
    save(OUT/'plan.json',dict(sources=sources,density_policy=read(DENSITY)['policy'],density_sha256=file_sha(DENSITY),
        source_sha256=file_sha(__file__),quality_source_sha256=file_sha('shelf_audit/crop_quality.py'),
        grid=dict(min_crop_confidence=[.3,.4,.5,.6,.7],max_containment=[None,.75,.9]),
        objective='Passing candidates must pass unchanged recall/precision/mean-scene gates separately on each consumed SKU cohort and HITL recall>=baseline/precision loss<=.05; tie highest combined dense recall, then combined precision, fewer added boxes, higher confidence, stronger containment.',
        scope='Consumed development only; no independent accuracy or measured quality-filter runtime. Density policy fixed, no filenames/labels in runtime.'))

def score(source,policy,density):
    b=read(source['baseline']);c=read(source['candidate'])
    routed=wants_tiles(density_features(b['predictions']),density)
    if routed and c['model_calls']!=5:raise ValueError('Missing routed development crops')
    raw=c['trace']['raw_mapped'] if routed else b['trace']['raw_mapped']
    predictions,rejected=filter_crop_predictions(raw,policy)
    matches,missed=match_predictions(predictions,b['truth'],.2,.5);successful=[m for m in matches if m['truth'] is not None]
    return dict(b,variant='quality',predictions=predictions,matches=matches,missed=missed,matched=len(successful),
        model_calls=5 if routed else 1,inference_ms=c['inference_ms'] if routed else b['inference_ms'],
        tall_matched=sum(b['truth'][m['truth']]['tall'] for m in successful),quality_rejections=len(rejected))

def fit():
    if (OUT/'policy.json').exists():raise ValueError('Preserve fit')
    p=read(OUT/'plan.json')
    for path,sha in [(__file__,p['source_sha256']),('shelf_audit/crop_quality.py',p['quality_source_sha256']),(DENSITY,p['density_sha256'])]:
        if file_sha(path)!=sha:raise ValueError('Frozen source changed')
    for s in p['sources']:
        if file_sha(s['baseline'])!=s['baseline_sha256'] or file_sha(s['candidate'])!=s['candidate_sha256']:raise ValueError('Development input changed')
    candidates=[]
    for confidence in p['grid']['min_crop_confidence']:
        for bound in p['grid']['max_containment']:
            policy=dict(schema_version=1,min_crop_confidence=confidence,max_containment=bound);groups={};checks={};allbase=[];allquality=[]
            for group in ('old_sku','recent_sku','hitl'):
                sources=[s for s in p['sources'] if s['group']==group];part='calibration' if group=='hitl' else 'evaluation'
                b=aggregate([read(s['baseline']) for s in sources],part);rs=[score(s,policy,p['density_policy']) for s in sources];c=aggregate(rs,part)
                if group=='hitl':g=dict(passed=c['recall']>=b['recall'] and b['annotation_precision']-c['annotation_precision']<=.05)
                else:
                    g=gate(b,c);checks[group]=g['passed'];allbase.extend(read(s['baseline']) for s in sources);allquality.extend(rs)
                checks[group]=g['passed'];groups[group]=dict(baseline=b,quality=c,gate=g)
            combined=aggregate(allquality,'evaluation');base=aggregate(allbase,'evaluation')
            result=dict(policy=policy,passed=all(checks.values()),checks=checks,groups=groups,combined_baseline=base,combined_quality=combined)
            candidates.append(result);print(dict(policy=policy,passed=result['passed'],dense_recall=combined['strata']['dense']['recall']),flush=True)
    passing=[c for c in candidates if c['passed']]
    best=max(passing,key=lambda c:(c['combined_quality']['strata']['dense']['recall'],c['combined_quality']['annotation_precision'],-c['combined_quality']['predictions'],c['policy']['min_crop_confidence'],-(c['policy']['max_containment'] or 2))) if passing else None
    save(OUT/'grid-results.json',dict(plan_sha256=file_sha(OUT/'plan.json'),candidates=candidates))
    save(OUT/'policy.json',dict(plan_sha256=file_sha(OUT/'plan.json'),grid_sha256=file_sha(OUT/'grid-results.json'),passed=best is not None,quality_policy=best['policy'] if best else None,
        density_policy=p['density_policy'],selected=best,production_policy_changed=False,operational_events=0))
    print(dict(passed=best is not None,policy=best['policy'] if best else None),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['plan','fit']);{'plan':plan,'fit':fit}[parser.parse_args().stage]()
