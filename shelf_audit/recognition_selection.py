"""Calibrate full-scene identity gates without test inputs or known-only precision."""
from .image_evaluation import match_predictions,evaluate_scenes
from .image_postprocess import decide_identity
from .image_postprocess import validate_identity


def calibrate_scene_identity(scenes,known,unknown,policies,split='validation',min_precision=.95,max_unknown_accept=.05):
    if split!='validation' or not scenes or any(s.get('split')!='validation' for s in scenes):
        raise ValueError('Recognition calibration requires validation only')
    known=set(known); aligned=[]
    import math
    if known&set(unknown): raise ValueError('Known/unknown pools overlap')
    if not policies or any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<=v<=1
                           for v in (min_precision,max_unknown_accept)):
        raise ValueError('Invalid recognition calibration targets/grid')
    for policy in policies: validate_identity(policy)
    for scene in scenes:
        matches,_=match_predictions(scene['predictions'],scene['truth'],.2)
        for match in matches:
            pred=scene['predictions'][match['prediction']]
            # Validate candidate scores once before using the optimized grid accounting.
            decide_identity(pred,{'min_detector_confidence':0,'sku_policy':{'threshold':-1,'margin':0}})
            truth=scene['truth'][match['truth']] if match['truth'] is not None else None
            aligned.append((pred,truth))
    denominator=sum(t['sku'] in known for s in scenes for t in s['truth'])
    unknown_matched=sum(t is not None and t['sku'] not in known for _,t in aligned)
    if not denominator or not unknown_matched: raise ValueError('Calibration requires known and detected unknown products')
    rows=[]
    for index,policy in enumerate(policies):
        accepted=correct=accepted_unknown=wrong=unmatched=0
        for pred,truth in aligned:
            if policy['sku_policy'].get('reject_all'): continue
            if pred['confidence']<policy['min_detector_confidence'] or pred['similarity']<policy['sku_policy']['threshold'] or pred['margin']<policy['sku_policy']['margin']:
                continue
            accepted+=1
            if truth is None: unmatched+=1
            elif truth['sku'] not in known: accepted_unknown+=1
            elif pred['candidates'][0][0]==truth['sku']: correct+=1
            else: wrong+=1
        summary={'accepted':accepted,'known_correct':correct,'known_wrong':wrong,'unknown_accepted':accepted_unknown,
            'unmatched_accepted':unmatched,'correct_known_identity_recall':correct/denominator,
            'accepted_identity_precision':correct/accepted if accepted else None,
            'matched_all_unknown_false_accept':accepted_unknown/unknown_matched}
        rows.append({'split':'validation','index':index,'policy':policy,'summary':summary})
    feasible=[r for r in rows if r['summary']['accepted_identity_precision'] is not None
        and r['summary']['accepted_identity_precision']>=min_precision
        and r['summary']['matched_all_unknown_false_accept']<=max_unknown_accept]
    winner=max(feasible,key=lambda r:(r['summary']['correct_known_identity_recall'],
                                      r['summary']['accepted_identity_precision'],-r['index'])) if feasible else None
    if winner is None: return {'status':'no feasible validation identity gate','rows':rows,'winner':None}
    selected=[dict(s,predictions=[decide_identity(r,winner['policy']) for r in s['predictions']]) for s in scenes]
    result=evaluate_scenes(selected,known,unknown,.2)
    for key,value in winner['summary'].items():
        category='counts' if key in result['counts'] else 'metrics'
        if result[category][key]!=value: raise ValueError('Recognition calibration accounting differs')
    return {'status':'validation targets satisfied','rows':rows,'winner':winner,'validation_result':result}


def choose_recognition_candidate(details,names):
    if set(details)!=set(names) or any(r['split']!='validation' for r in details.values()):
        raise ValueError('Recognition candidate selection requires complete validation results')
    eligible=[n for n in names if details[n]['calibration']['winner'] is not None]
    if not eligible: raise ValueError('No feasible recognition candidate; no test evaluation permitted')
    return max(eligible,key=lambda n:(details[n]['calibration']['winner']['summary']['correct_known_identity_recall'],
        details[n]['calibration']['winner']['summary']['accepted_identity_precision'],
        -details[n]['view_count'],-names.index(n)))
