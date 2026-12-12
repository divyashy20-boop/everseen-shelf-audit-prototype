"""Independent saved-output NMS, matching, denominator and gate audit; no GPU."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
from shelf_audit.sku_retrieval import file_sha
from .fetch_gp180 import save
from .verify_gp180_baseline import overlap


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def independent_gate(base,candidate):
    gain=candidate['recall']-base['recall'];loss=base['annotation_precision']-candidate['annotation_precision']
    group=candidate['group_mean_recall']-base['group_mean_recall']
    tall=None if base['tall_recall'] is None else candidate['tall_recall']-base['tall_recall']
    ratio=candidate['median_ms']/base['median_ms']
    checks={'recall_gain':gain>=.05,'precision_loss':loss<=.05,'group_recall':group>=0.,
            'tall_recall':tall is None or tall>=0.,'runtime':ratio<=2.}
    return dict(checks=checks,passed=all(checks.values()),recall_gain=gain,precision_loss=loss,
                group_recall_gain=group,tall_recall_gain=tall,median_time_ratio=ratio)


def verify(run,output):
    run,output=Path(run),Path(output)
    if output.exists():raise ValueError('Preserve verification')
    plan=read(run/'predeclared-plan.json');data=Path(plan['dataset'])
    scores=run/'scoring-v2'
    summary=read(scores/'summary.json');decision=read(scores/'calibration-decision.json')
    complete=read(run/'training-complete.json');started=read(run/'training-start.json')
    scoring=read(scores/'scoring-start.json');manifest=read(data/'manifest.json');split=read(data/'split.json')
    scoring_plan=read(scores/'scoring-plan.json')
    plan_sha=file_sha(run/'predeclared-plan.json')
    for record in (summary,decision,complete,started,scoring):assert record['plan_sha256']==plan_sha
    assert file_sha(data/'manifest.json')==plan['manifest_sha256'] and file_sha(data/'split.json')==plan['split_sha256']
    assert file_sha(plan['baseline'])==plan['baseline_sha256'] and file_sha(plan['metadata'])==plan['metadata_sha256']
    assert file_sha(complete['checkpoint'])==complete['sha256']==summary['candidate_sha256']==decision['candidate_sha256']==scoring['candidate_sha256']
    assert read(run/'candidate-metadata.json')['sha256']==complete['sha256']
    assert file_sha(run/'source-snapshot'/'hitl_detector_trial.py')==plan['source_sha256']
    assert file_sha('experiments/public_retail/hitl_detector_trial.py')==scoring_plan['execution_source_sha256']
    assert summary['scoring_plan_sha256']==file_sha(scores/'scoring-plan.json')
    assert scoring_plan['training_plan_sha256']==plan_sha and scoring_plan['candidate_sha256']==complete['sha256']
    assert scoring_plan['scoring_rules']==plan['scoring'] and scoring_plan['research_gate']==plan['research_gate']
    assert scoring_plan['previous_failed_calls']=={'warmup_calibration':1,'scored_calibration_output_not_saved':1,'heldout':0}
    assert not complete['run_test'] and not (data/'training-dataset'/'test').exists()
    assert plan['scoring']['geometry']=={'method':'hard','iou_threshold':.4,'score_floor':.2}
    assert plan['scoring']['threshold']==.2 and plan['scoring']['match_iou']==.5
    config=read(run/'training'/'training_config.json')
    assert config['train_config']==plan['resolved_training']
    rows=list(csv.DictReader((run/'training'/'metrics.csv').open(encoding='utf-8')))
    vals=[r for r in rows if r.get('val/mAP_50_95')]
    assert [int(r['epoch']) for r in vals]==list(range(5))
    import torch
    checkpoint=torch.load(complete['checkpoint'],map_location='cpu',weights_only=False)
    best=max(vals,key=lambda r:float(r['val/mAP_50_95']))
    assert checkpoint['epoch']==int(best['epoch'])
    records=[];groups={n:i for i,g in enumerate(split['groups']) for n in g['members']}
    for part in ('calibration','evaluation'):
        expected={r['name']:r for r in manifest['records'] if r['split']==part}
        for model in ('baseline','candidate'):
            paths=sorted((scores/'scores'/part/model).glob('*.json'))
            assert {read(p)['name'] for p in paths}==set(expected) and len(paths)==len(expected)
            for path in paths:
                r=read(path);scene=expected[r['name']];w,h=scene['size']
                assert r['model']==model and r['split']==part and r['group']==groups[r['name']]
                assert r['image_sha256']==scene['sha256']==file_sha(data/scene['image_path'])
                truth=[dict(annotation_id=a['annotation_id'],row=a['row'],
                       bbox=[a['pixel_xyxy'][0]/w,a['pixel_xyxy'][1]/h,a['pixel_xyxy'][2]/w,a['pixel_xyxy'][3]/h],
                       tall=(a['pixel_xyxy'][3]-a['pixel_xyxy'][1])/(a['pixel_xyxy'][2]-a['pixel_xyxy'][0])>=1.5)
                       for a in scene['truth'] if a['class']=='Product']
                assert truth==r['truth']
                raw=r['raw_predictions'];pending=sorted(range(len(raw)),key=lambda i:(-raw[i]['confidence'],i));kept=[];removed=[]
                for detection in raw:
                    assert .2<=detection['confidence']<=1 and math.isfinite(detection['confidence'])
                    b=detection['bbox'];assert len(b)==4 and all(math.isfinite(v) for v in b)
                    assert 0<=b[0]<b[2]<=1 and 0<=b[1]<b[3]<=1
                while pending:
                    winner=pending.pop(0);kept.append(winner);remaining=[]
                    for i in pending:
                        if overlap(raw[winner]['bbox'],raw[i]['bbox'])>.4:removed.append(i)
                        else:remaining.append(i)
                    pending=remaining
                assert len(kept)==len(r['predictions']) and {d['source_prediction_index'] for d in r['suppressed']}==set(removed)
                for i,d in zip(kept,r['predictions']):
                    assert d['source_prediction_index']==i and d['bbox']==raw[i]['bbox'] and d['confidence']==raw[i]['confidence']
                    assert d['sku'] is None
                remaining=set(range(len(truth)));matches=[]
                for i in sorted(range(len(kept)),key=lambda i:(-r['predictions'][i]['confidence'],i)):
                    j=max(remaining,key=lambda j:(overlap(r['predictions'][i]['bbox'],truth[j]['bbox']),-j)) if remaining else None
                    value=overlap(r['predictions'][i]['bbox'],truth[j]['bbox']) if j is not None else 0.
                    target=j if value>=.5 else None
                    if target is not None:remaining.remove(target)
                    matches.append({'prediction':i,'truth':target,'iou':value})
                assert matches==r['matches'] and sorted(remaining)==r['missed']
                successful=[m for m in matches if m['truth'] is not None]
                assert r['matched']==len(successful) and r['tall_truth']==sum(t['tall'] for t in truth)
                assert r['tall_matched']==sum(truth[m['truth']]['tall'] for m in successful)
                assert r['inference_ms']>0 and math.isfinite(r['inference_ms'])
                if part=='evaluation':assert path.stat().st_mtime_ns>=(scores/'calibration-decision.json').stat().st_mtime_ns
                records.append(r)
            rs=records[-len(paths):];groups_for_part={}
            for r in rs:groups_for_part.setdefault(r['group'],[]).append(r['matched']/len(r['truth']))
            truth=sum(len(r['truth']) for r in rs);matched=sum(r['matched'] for r in rs)
            predictions=sum(len(r['predictions']) for r in rs);tall=sum(r['tall_truth'] for r in rs)
            calculated=dict(split=part,scenes=len(rs),groups=len(groups_for_part),truth=truth,matched=matched,
                predictions=predictions,recall=matched/truth,annotation_precision=matched/predictions if predictions else 0.,
                group_mean_recall=statistics.mean(statistics.mean(v) for v in groups_for_part.values()),
                tall_truth=tall,tall_matched=sum(r['tall_matched'] for r in rs),
                tall_recall=sum(r['tall_matched'] for r in rs)/tall if tall else None,
                median_ms=statistics.median(r['inference_ms'] for r in (rs if part=='calibration' else rs[1:])))
            assert calculated==summary[part][model]
    assert len(records)==summary['scored_calls']==24 and summary['warmup_calls']==2
    assert summary['previous_failed_calibration_calls']==2
    assert decision['calibration']==summary['calibration']
    for part,label in [('calibration','calibration_gate'),('evaluation','evaluation_gate')]:
        assert independent_gate(summary[part]['baseline'],summary[part]['candidate'])==summary[label]
    assert decision['gate']==summary['calibration_gate']
    assert decision['chosen']==('candidate' if decision['gate']['passed'] else 'baseline')
    assert summary['research_candidate_accepted']==(summary['calibration_gate']['passed'] and summary['evaluation_gate']['passed'])
    assert not summary['production_policy_changed'] and summary['operational_events']==0
    assert (run/'predeclared-plan.json').stat().st_mtime_ns<=(run/'training-start.json').stat().st_mtime_ns
    result=dict(status='PASS',scored_images=24,original_calibration_rows=1153,original_evaluation_rows=1590,
                training_epochs_verified=5,selected_epoch_zero_based=checkpoint['epoch'],
                candidate_sha256=complete['sha256'],summary_sha256=file_sha(scores/'summary.json'),
                calibration_decision_precedes_final_scoring=True,production_policy_changed=False,
                scope='Source-bound saved geometry/gates and checkpoint/CSV audit; no second GPU run, independent annotation adjudication or cryptographic execution attestation')
    save(output,result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',default='runs/hitl-detector-trial-v2')
    p.add_argument('--output',default='runs/hitl-trial-verification-v1.json');a=p.parse_args();verify(a.run,a.output)
