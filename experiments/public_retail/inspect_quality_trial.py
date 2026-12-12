"""Post-score saved-trace comparison, no second policy selection or GPU inference."""
from pathlib import Path
from PIL import Image
from shelf_audit.image_evaluation import match_predictions
from shelf_audit.sku_retrieval import file_sha
from .run_tile_trial import read,aggregate
from .fetch_gp180 import save

def inspect():
    run=Path('runs/crop-quality-trial-v1');out=run/'postscore-diagnostic.json'
    if out.exists():raise ValueError('Preserve diagnosis')
    baseline=[];unfiltered=[];quality=[];rows=[]
    for path in sorted((run/'scores'/'quality').glob('*.json')):
        q=read(path);b=read(run/'scores'/'baseline'/path.name);predictions=q['trace']['unfiltered_predictions']
        matches,missed=match_predictions(predictions,q['truth'],.2,.5);successful=[m for m in matches if m['truth'] is not None]
        u=dict(q,variant='saved_unfiltered',predictions=predictions,matches=matches,missed=missed,matched=len(successful),tall_matched=sum(q['truth'][m['truth']]['tall'] for m in successful))
        baseline.append(b);unfiltered.append(u);quality.append(q)
        full=[r for r in q['predictions'] if r['source_view']=='full']
        assert {(tuple(r['bbox']),r['confidence']) for r in full}=={(tuple(r['bbox']),r['confidence']) for r in b['predictions']}
        rows.append(dict(name=q['name'],stratum=q['stratum'],quality_sha256=file_sha(path),full_anchors_preserved=True,
            baseline_precision=b['matched']/len(b['predictions']),quality_precision=q['matched']/len(q['predictions']),
            baseline_matches=b['matched'],quality_matches=q['matched'],truth=len(q['truth']),
            quality_rejection_reasons={reason:sum(r['quality_reason']==reason for r in q['trace']['suppressed']) for reason in sorted({r['quality_reason'] for r in q['trace']['suppressed']})}))
    metrics={v:aggregate(rs,'evaluation') for v,rs in [('baseline',baseline),('saved_unfiltered',unfiltered),('quality',quality)]}
    # No unfiltered-only execution exists: omit misleading reused timing/call claims.
    def trim(value):
        for key in ('median_ms','model_calls'):value.pop(key,None)
        for subgroup in value.get('strata',{}).values():trim(subgroup)
    trim(metrics['saved_unfiltered'])
    exclusions=[]
    for r in read('runs/crop-quality-holdout-v1/manifest.json')['rejected']:
        with Image.open(Path('runs/crop-quality-holdout-v1/downloads')/r['name']) as im:exclusions.append(dict(r,size=list(im.size),exif_orientation=im.getexif().get(274,1)))
    save(out,dict(metrics=metrics,photos=rows,source_exclusions=exclusions,inference_calls=0,
        scope='Descriptive post-holdout replay on saved raw outputs; not another candidate, selection or separately timed run. Current twelve images are now consumed development; unmatched is annotation-relative.'))
    print({k:dict(recall=v['recall'],precision=v['annotation_precision'],dense_recall=v['strata']['dense']['recall'],dense_precision=v['strata']['dense']['annotation_precision']) for k,v in metrics.items()})

if __name__=='__main__':inspect()
