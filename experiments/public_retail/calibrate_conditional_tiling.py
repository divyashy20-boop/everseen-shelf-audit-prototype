"""Fit a small geometry-only router using consumed development outputs, no GPU."""
import argparse
import json
from pathlib import Path
from shelf_audit.conditional_tiling import density_features,wants_tiles
from shelf_audit.sku_retrieval import file_sha
from .fetch_gp180 import save
from .run_tile_trial import read,aggregate,gate

OUT=Path('runs/conditional-calibration-v1')
OLD=Path('runs/tile-trial-v1/scores')

def plan():
    if OUT.exists():raise ValueError('Preserve prior calibration')
    files=sorted(OLD.glob('*/*/*.json'))
    if len(files)!=42:raise ValueError('Expected 21 consumed photo pairs')
    OUT.mkdir()
    save(OUT/'plan.json',dict(schema_version=1,development_sources=[dict(path=p.as_posix(),sha256=file_sha(p)) for p in files],
        grid=dict(min_count=[100,125,150,175,200,225,250],max_median_area=[.001,.002,.003,.004,.005,.006,.008,.01]),
        router_source_sha256=file_sha('shelf_audit/conditional_tiling.py'),source_sha256=file_sha(__file__),
        gates=dict(overall_recall_gain=.05,dense_recall_gain=.05,max_each_precision_loss=.05,max_sparse_recall_loss=.02,
            max_median_time_ratio=6.,min_mean_scene_recall_gain=0.,max_mean_calls=3.25,max_sparse_route_fraction=.25,
            auxiliary_HITL_min_recall_gain=0.,auxiliary_HITL_max_precision_loss=.05),
        selection='Among passing grid policies: highest overall recall gain, then lower mean model calls, then higher count threshold and lower area threshold',
        timing='Offline replay reuses prior full/tiled timings; not measured conditional runtime. Fresh trial measures router and inference together.',
        scope='Previously evaluated 16 SKU110K + five HITL calibration photos are development now; labels only score utility, never enter runtime features. This fit is not independent evidence.'))

def fit():
    if (OUT/'policy.json').exists():raise ValueError('Preserve frozen policy')
    p=read(OUT/'plan.json')
    if file_sha(__file__)!=p['source_sha256'] or file_sha('shelf_audit/conditional_tiling.py')!=p['router_source_sha256']:raise ValueError('Source changed')
    pairs={}
    for f in p['development_sources']:
        if file_sha(f['path'])!=f['sha256']:raise ValueError('Development output changed')
        r=read(f['path']);pairs.setdefault((r['split'],r['name']),{})[r['variant']]=r
    evaluation=[v for (part,_),v in sorted(pairs.items()) if part=='evaluation']
    auxiliary=[v for (part,_),v in sorted(pairs.items()) if part=='calibration']
    candidates=[]
    for count in p['grid']['min_count']:
        for area in p['grid']['max_median_area']:
            policy=dict(schema_version=1,min_count=count,max_median_area=area)
            def routed(pair):return wants_tiles(density_features(pair['baseline']['predictions']),policy)
            chosen=[pair['tiled' if routed(pair) else 'baseline'] for pair in evaluation]
            b=aggregate([pair['baseline'] for pair in evaluation],'evaluation');c=aggregate(chosen,'evaluation');g=gate(b,c)
            hb=aggregate([pair['baseline'] for pair in auxiliary],'calibration')
            hc=aggregate([pair['tiled' if routed(pair) else 'baseline'] for pair in auxiliary],'calibration')
            sparse=[pair for pair in evaluation if pair['baseline']['stratum']=='sparse']
            mean_calls=c['model_calls']/len(evaluation);fraction=sum(routed(pair) for pair in sparse)/len(sparse)
            checks=dict(g['checks'],mean_calls=mean_calls<=p['gates']['max_mean_calls'],sparse_route_fraction=fraction<=p['gates']['max_sparse_route_fraction'],
                auxiliary_recall=hc['recall']>=hb['recall'],auxiliary_precision=hb['annotation_precision']-hc['annotation_precision']<=.05)
            candidates.append(dict(policy=policy,passed=all(checks.values()),checks=checks,gate=g,mean_calls=mean_calls,sparse_route_fraction=fraction,
                baseline=b,conditional=c,auxiliary_baseline=hb,auxiliary_conditional=hc,routed_names=[pair['baseline']['name'] for pair in evaluation+auxiliary if routed(pair)]))
    passing=[r for r in candidates if r['passed']]
    best=max(passing,key=lambda r:(r['gate']['recall_gain'],-r['mean_calls'],r['policy']['min_count'],-r['policy']['max_median_area'])) if passing else None
    save(OUT/'grid-results.json',dict(plan_sha256=file_sha(OUT/'plan.json'),candidates=candidates))
    result=dict(plan_sha256=file_sha(OUT/'plan.json'),grid_sha256=file_sha(OUT/'grid-results.json'),passed=best is not None,
        policy=best['policy'] if best else None,selected=best,production_policy_changed=False,operational_events=0)
    save(OUT/'policy.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['plan','fit']);{'plan':plan,'fit':fit}[parser.parse_args().stage]()
