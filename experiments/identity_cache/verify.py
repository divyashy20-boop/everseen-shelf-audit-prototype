"""Independent static-sequence reuse/expiry, paired metrics and negative-video audit."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from shelf_audit.sku_retrieval import file_sha
from experiments.video_monitor.verify import verify as verify_video


def main():
    root=Path('runs/identity-cache-controlled'); summary=json.loads((root/'summary.json').read_text())
    protocol=json.loads(Path('experiments/identity_cache/protocol.json').read_text())
    runs=json.loads((root/'trace.json').read_text()); errors=[]; compared=0; hits=0
    def check(ok,message):
        if not ok: errors.append(message)
    check(file_sha(root/'trace.json')==summary['trace_sha256'],'trace hash')
    check(file_sha('experiments/identity_cache/protocol.json')==summary['protocol_sha256'],'predeclared protocol hash')
    check(file_sha(protocol['source_image'])==summary['source_image_sha256'],'original repeat-image hash')
    for name,digest in summary['source_code_sha256'].items():
        check(file_sha(root/'source_snapshot'/(name+'.py'))==digest,name+' measured source snapshot')
    for key,path in [('checkpoint_sha256','runs/resolution-comparison/artifacts/detector_research.pth'),
                     ('gallery_sha256','runs/sku-adaptation/artifacts/gallery_open/gallery.npz'),
                     ('postprocess_sha256','runs/image-postprocess/selection.json')]:
        check(file_sha(path)==summary['model_pins'][key],key)
    expected_policy={'ttl':6.,'max_gap':4.,'match_iou':.7,'ambiguity_iou':.3,'appearance_mean':.01,
                     'appearance_changed_fraction':.01,'max_tracks':500}
    def overlap(a,b):
        area=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
        return area/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-area)
    drift=0.; bbox_drift=0.; top5=True
    check(len(runs)==protocol['paired_repetitions']*2,'paired run count')
    for repetition in range(protocol['paired_repetitions']):
        pair={r['mode']:r for r in runs if r['repetition']==repetition}
        baseline,cached=pair['baseline']['samples'],pair['cache']['samples']; state={}
        expected_sequences=list(range(0,240,30))
        check([s['sequence'] for s in baseline]==[s['sequence'] for s in cached]==expected_sequences,'same scheduled sequence')
        for before,after in zip(baseline,cached):
            t=after['timestamp']; result=after['hypotheses']; products=result['predictions']; original=before['hypotheses']['predictions']
            check(before['completion']['audit_eligible'] and after['completion']['audit_eligible'],'controlled eligibility')
            check(after['completion']['hypothesis_state_committed'] and not after['completion']['audit_committed'],'hypothesis-only state commit')
            check(result['tracking']['policy']==expected_policy,'frozen cache policy')
            check(len(products)==len(original),'same detected crop count')
            expected_hits=0
            check(all(overlap(products[i]['bbox'],products[j]['bbox'])<.3 for i in range(len(products)) for j in range(i+1,len(products))),'static example has unambiguous boxes')
            for index,(reference,product) in enumerate(zip(original,products)):
                compared+=1; old=state.get(index)
                hit=bool(old and old['sku'] is not None and old['confirmations']>=2 and t-old['verified_at']<6.)
                check(product['recognition_source']==('cache' if hit else 'fresh'),'independent two-confirmation/TTL reuse')
                check((reference['sku'],reference['reason'])==(product['sku'],product['reason']),'exact baseline identity/rejection')
                bbox_drift=max(bbox_drift,max(abs(x-y) for x,y in zip(reference['bbox'],product['bbox'])))
                drift=max(drift,abs(reference['similarity']-product['similarity']),abs(reference['margin']-product['margin']))
                top5 &= [c[0] for c in reference['candidates']]==[c[0] for c in product['candidates']]
                if old: check(old['track']==product['track_id'],'static association retains track')
                if hit:
                    expected_hits+=1; hits+=1
                    check(product['identity_verified_timestamp']==old['verified_at'] and product['identity_verified_sequence']==old['verified_sequence'],'original verification clock preserved')
                    check(product['candidates']==old['candidates'],'cached rank evidence unchanged')
                else:
                    confirmations=(old['confirmations']+1 if old and old['sku']==product['sku'] else 1) if product['sku'] else 0
                    state[index]={'sku':product['sku'],'confirmations':confirmations,'verified_at':t,
                                  'verified_sequence':after['sequence'],'track':product['track_id'],'candidates':product['candidates']}
            check(result['tracking']['cache_hits']==expected_hits,'per-frame hit count')
            check(result['tracking']['fresh_crops']==result['timing']['encoder_view_count']==len(products)-expected_hits,'actual encoded fresh crop count')
    check(bbox_drift<=protocol['bbox_absolute_tolerance'] and drift<=protocol['retrieval_score_absolute_tolerance'],'predeclared parity tolerances')
    check(top5==summary['strict_top5_ordering'] is True,'strict candidate ordering')
    check(compared==summary['compared_product_decisions'] and hits==summary['measurements']['cache']['cache_hits']>0,'total decision/hit accounting')
    for mode in ('baseline','cache'):
        group=[r for r in runs if r['mode']==mode]; samples=[s for r in group for s in r['samples']]
        values=[s['hypotheses']['timing']['pipeline_ms'] for s in samples]; observed=summary['measurements'][mode]
        check(observed['model_calls']==len(samples),'model calls '+mode)
        check(observed['encoder_views']==sum(s['hypotheses']['timing']['encoder_view_count'] for s in samples),'encoder views '+mode)
        check(abs(observed['median_pipeline_ms']-np.median(values))<1e-6 and abs(observed['p95_pipeline_ms']-np.percentile(values,95))<1e-6,'timing accounting '+mode)
        check(abs(observed['median_total_pair_pipeline_ms']-np.median([sum(s['hypotheses']['timing']['pipeline_ms'] for s in r['samples']) for r in group]))<1e-6,'pair timing '+mode)
    measured=1-summary['measurements']['cache']['encoder_views']/summary['measurements']['baseline']['encoder_views']
    check(abs(measured-summary['encoder_work_reduction'])<1e-12,'work reduction')
    public=Path('runs/identity-cache-merl'); check(verify_video(public,Path('runs/video-source')),'original-video trace audit')
    video_summary=json.loads((public/'summary.json').read_text())
    rows=[json.loads(line) for line in (public/'hypotheses.jsonl').read_text().splitlines()]
    check(video_summary['identity_cache_enabled'] is True,'public cache mode enabled')
    check(video_summary['counts'].get('identity_cache_hits',0)==0,'no public blocked/unknown reuse')
    check(all(not r['completion']['hypothesis_state_committed'] and not r['hypotheses']['tracking']['hypothesis_state_committed'] and r['hypotheses']['tracking']['cache_hits']==0 for r in rows),'no unsafe hypothesis cache commit')
    check(summary['operational_alerts'] is False and video_summary['operational_alerts'] is False,'no operational alerts')
    report={'passed':not errors,'errors':errors,'checked_controlled_product_decisions':compared,'independent_cache_hits':hits,
            'max_similarity_margin_drift':drift,'max_bbox_drift':bbox_drift,'strict_top5_ordering':top5,
            'original_video_negative_visibility_check':video_summary['counts'],
            'source_sha256':file_sha(__file__),'audited_summary_sha256':file_sha(root/'summary.json'),
            'scope':'Independent recorded static reuse/TTL/accounting and baseline decision audit plus original-video negative-visibility trace checks. No neural inference rerun, learned appearance/occlusion validation, or event/SKU accuracy estimate.'}
    (root/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2))
    return not errors


if __name__=='__main__': raise SystemExit(0 if main() else 1)
