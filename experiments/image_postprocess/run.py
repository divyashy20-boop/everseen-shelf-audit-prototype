"""Select on validation, serialize the policy, then evaluate the frozen test."""
import json
from datetime import datetime,timezone
from pathlib import Path

from shelf_audit.image_evaluation import evaluate_scenes,match_predictions
from shelf_audit.image_postprocess import suppress_predictions,postprocess_scene
from shelf_audit.sku_retrieval import file_sha
from .protocol import PROTOCOL,GEOMETRIES,IDENTITIES

ROOT=Path('runs/image-postprocess'); SOURCE=Path('runs/image-pipeline/artifacts')


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def save(name,value):
    ROOT.mkdir(parents=True,exist_ok=True)
    (ROOT/name).write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')


def summarize_identity(aligned,denominators,policy):
    """Candidate accounting on fixed geometry; no expensive rematching per gate."""
    accepted=correct=unknown_accepted=known_accepted=wrong=unmatched=0
    gate=policy['sku_policy']
    for prediction,truth,is_known in aligned:
        if prediction['confidence']<policy['min_detector_confidence'] or prediction['similarity']<gate['threshold'] or prediction['margin']<gate['margin']:
            continue
        accepted+=1
        if truth is None: unmatched+=1
        elif is_known:
            known_accepted+=1
            if prediction['candidates'][0][0]==truth['sku']: correct+=1
            else: wrong+=1
        else: unknown_accepted+=1
    return {'accepted':accepted,'known_correct':correct,'known_accepted':known_accepted,
        'known_wrong':wrong,'unknown_accepted':unknown_accepted,'unmatched_accepted':unmatched,
        'correct_known_identity_recall':correct/denominators['known_truth'],
        'accepted_identity_precision':correct/accepted if accepted else None,
        'matched_all_unknown_false_accept':unknown_accepted/denominators['unknown_matched'] if denominators['unknown_matched'] else None}


def select_geometry(rows,baseline):
    if not rows or any(r['split']!='validation' for r in rows): raise ValueError('Selection requires validation only')
    minimum=baseline['metrics']['detection_recall']-PROTOCOL['targets']['max_detection_recall_loss']
    eligible=[r for r in rows if r['result']['metrics']['detection_recall']>=minimum]
    if not eligible: raise ValueError('No recall-preserving geometry policy')
    return max(eligible,key=lambda r:(r['result']['metrics']['detection_f1'],
        r['result']['metrics']['detection_recall'],-r['removed_predictions'],-r['index']))


def select_identity(rows):
    if not rows or any(r['split']!='validation' for r in rows): raise ValueError('Selection requires validation only')
    target=PROTOCOL['targets']
    eligible=[r for r in rows if r['summary']['accepted_identity_precision'] is not None
        and r['summary']['accepted_identity_precision']>=target['min_all_accepted_identity_precision']
        and r['summary']['matched_all_unknown_false_accept'] is not None
        and r['summary']['matched_all_unknown_false_accept']<=target['max_matched_unknown_false_accept']]
    return max(eligible,key=lambda r:(r['summary']['correct_known_identity_recall'],
        r['summary']['accepted_identity_precision'],-r['index'])) if eligible else None


def run():
    if (ROOT/'selection.json').exists(): raise ValueError('Frozen selection already exists; use verify, do not retune')
    save('protocol.json',PROTOCOL)
    if not read('runs/image-pipeline/verification.json')['passed']: raise ValueError('Prior source verification missing')
    manifest=read(SOURCE/'data_manifest.json'); known=set(manifest['known'])
    frozen=read(SOURCE/'results.json')
    baseline_identity={'min_detector_confidence':.2,'sku_policy':frozen['sku_policy']}
    validation=read(SOURCE/'validation_scenes.json')
    baseline=evaluate_scenes(validation,known,manifest['unknown_validation'],.2)
    geometry_rows=[]
    for index,policy in enumerate(GEOMETRIES):
        scenes=[postprocess_scene(s,policy,baseline_identity) for s in validation]
        geometry_rows.append({'split':'validation','index':index,'policy':policy,
            'removed_predictions':sum(len(s['predictions'])-len(t['predictions']) for s,t in zip(validation,scenes)),
            'result':evaluate_scenes(scenes,known,manifest['unknown_validation'],.2)})
    winner=select_geometry(geometry_rows,baseline)
    transformed=[dict(s,predictions=suppress_predictions(s['predictions'],winner['policy'])[0]) for s in validation]
    geometry_result=evaluate_scenes(transformed,known,manifest['unknown_validation'],.2)
    aligned=[]
    for scene in transformed:
        matches,_=match_predictions(scene['predictions'],scene['truth'],.2)
        for match in matches:
            truth=scene['truth'][match['truth']] if match['truth'] is not None else None
            aligned.append((scene['predictions'][match['prediction']],truth,truth is not None and truth['sku'] in known))
    identity_rows=[{'split':'validation','index':i,'policy':p,
                   'summary':summarize_identity(aligned,geometry_result['counts'],p)} for i,p in enumerate(IDENTITIES)]
    identity_winner=select_identity(identity_rows)
    identity=identity_winner['policy'] if identity_winner else baseline_identity
    selected_validation=[postprocess_scene(s,winner['policy'],identity) for s in validation]
    validation_result=evaluate_scenes(selected_validation,known,manifest['unknown_validation'],.2)
    if identity_winner:
        for key in ('accepted','known_correct','known_accepted','known_wrong','unknown_accepted','unmatched_accepted'):
            if validation_result['counts'][key]!=identity_winner['summary'][key]: raise ValueError('Fast calibration accounting differs')
    save('validation_geometry.json',geometry_rows); save('validation_identity.json',identity_rows)
    selection={'schema_version':1,'geometry':winner['policy'],'identity':identity,
        'status':'validation targets satisfied' if identity_winner else 'no feasible identity gate; frozen SKU policy retained',
        'selected_at_utc':datetime.now(timezone.utc).isoformat(),'selected_before_test':True,
        'validation_result':validation_result,'baseline_validation':baseline,
        'geometry_comparison_sha256':file_sha(ROOT/'validation_geometry.json'),
        'identity_comparison_sha256':file_sha(ROOT/'validation_identity.json'),
        'protocol_sha256':file_sha(ROOT/'protocol.json'),
        'source_pins':{name:frozen[name] for name in ('detector_sha256','sku_encoder_id','gallery_sha256')},
        'source_validation_sha256':file_sha(SOURCE/'validation_scenes.json')}
    save('selection.json',selection)
    print(json.dumps({'geometry':winner['policy'],'identity':identity,'validation':validation_result['metrics']},indent=2),flush=True)
    # The only read of full test scenes occurs after selected policy is on disk.
    test=read(SOURCE/'test_scenes.json')
    selected_test=[postprocess_scene(s,winner['policy'],identity) for s in test]
    save('validation_scenes.json',selected_validation); save('test_scenes.json',selected_test)
    result={'status':'completed','selection_sha256':file_sha(ROOT/'selection.json'),
        'source_test_sha256':file_sha(SOURCE/'test_scenes.json'),
        'baseline':{'validation':baseline,'test':evaluate_scenes(test,known,manifest['unknown_test'],.2)},
        'geometry_only':{key:evaluate_scenes([postprocess_scene(s,winner['policy'],baseline_identity) for s in scenes],
            known,manifest['unknown_validation' if key=='validation' else 'unknown_test'],.2)
            for key,scenes in [('validation',validation),('test',test)]},
        'selected':{'validation':validation_result,'test':evaluate_scenes(selected_test,known,manifest['unknown_test'],.2)},
        'by_level':{key:{level:evaluate_scenes([s for s in scenes if s['level']==level],known,
            manifest['unknown_validation' if key=='validation' else 'unknown_test'],.2) for level in ('easy','medium','hard')}
            for key,scenes in [('validation',selected_validation),('test',selected_test)]},
        'operational_alerts':False,'new_training':False,'scope':PROTOCOL['scope']}
    save('results.json',result)
    print(json.dumps({'test':result['selected']['test'],'output':str(ROOT.resolve())},indent=2))


if __name__=='__main__': run()
