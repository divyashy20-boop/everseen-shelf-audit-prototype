"""Recompute all policies and audit selected geometry against torchvision NMS."""
import json
from pathlib import Path

from shelf_audit.image_evaluation import evaluate_scenes,match_predictions
from shelf_audit.image_postprocess import postprocess_scene
from shelf_audit.sku_retrieval import file_sha
from experiments.image_pipeline.verify_results import compare
from .protocol import PROTOCOL,GEOMETRIES,IDENTITIES
from .run import select_geometry,select_identity,summarize_identity


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def run():
    import torch
    from torchvision.ops import nms
    root=Path('runs/image-postprocess'); source=Path('runs/image-pipeline/artifacts')
    protocol=read(root/'protocol.json'); selection=read(root/'selection.json'); results=read(root/'results.json')
    compare(protocol,PROTOCOL,'declared protocol')
    if not read('runs/image-pipeline/verification.json')['passed']: raise ValueError('Original source verification missing')
    for filename,key in [('selection.json','selection_sha256')]:
        if file_sha(root/filename)!=results[key]: raise ValueError('Frozen selection differs')
    for filename,key in [('protocol.json','protocol_sha256'),('validation_geometry.json','geometry_comparison_sha256'),
                         ('validation_identity.json','identity_comparison_sha256')]:
        if file_sha(root/filename)!=selection[key]: raise ValueError('Calibration table/protocol differs')
    frozen=read(source/'results.json')
    if selection['source_pins']!={name:frozen[name] for name in ('detector_sha256','sku_encoder_id','gallery_sha256')}:
        raise ValueError('Model lineage differs')
    if file_sha(source/'validation_scenes.json')!=selection['source_validation_sha256'] or file_sha(source/'test_scenes.json')!=results['source_test_sha256']:
        raise ValueError('Frozen source predictions differ')
    manifest=read(source/'data_manifest.json'); known=set(manifest['known'])
    baseline_identity={'min_detector_confidence':.2,'sku_policy':frozen['sku_policy']}
    validation=read(source/'validation_scenes.json'); geometry_rows=read(root/'validation_geometry.json')
    if [r['policy'] for r in geometry_rows]!=GEOMETRIES: raise ValueError('Geometry grid differs')
    for row in geometry_rows:
        transformed=[postprocess_scene(s,row['policy'],baseline_identity) for s in validation]
        compare(evaluate_scenes(transformed,known,manifest['unknown_validation'],.2),row['result'],'geometry metrics')
    winner=select_geometry(geometry_rows,results['baseline']['validation'])
    if selection['geometry']!=winner['policy']: raise ValueError('Geometry selection differs')
    aligned=[]; transformed=[postprocess_scene(s,winner['policy'],baseline_identity) for s in validation]
    denominators=evaluate_scenes(transformed,known,manifest['unknown_validation'],.2)['counts']
    for scene in transformed:
        matches,_=match_predictions(scene['predictions'],scene['truth'],.2)
        for match in matches:
            truth=scene['truth'][match['truth']] if match['truth'] is not None else None
            aligned.append((scene['predictions'][match['prediction']],truth,truth is not None and truth['sku'] in known))
    identity_rows=read(root/'validation_identity.json')
    if [r['policy'] for r in identity_rows]!=IDENTITIES: raise ValueError('Identity grid differs')
    for row in identity_rows:
        compare(summarize_identity(aligned,denominators,row['policy']),row['summary'],'identity candidate')
        # Cross-check the optimized calibration against full matching/accounting for every gate.
        evaluated=evaluate_scenes([postprocess_scene(s,selection['geometry'],row['policy']) for s in validation],
                                  known,manifest['unknown_validation'],.2)
        for key,value in row['summary'].items():
            compare(evaluated['counts' if key in evaluated['counts'] else 'metrics'][key],value,'full gate accounting')
    identity_winner=select_identity(identity_rows)
    expected=identity_winner['policy'] if identity_winner else baseline_identity
    if selection['identity']!=expected or not selection['selected_before_test']: raise ValueError('Identity selection differs')
    checked=0; dropped_counts={}; unmatched_diagnosis={}
    from shelf_audit.domain import iou
    for split in ('validation','test'):
        original=read(source/f'{split}_scenes.json'); saved=read(root/f'{split}_scenes.json')
        transformed=[postprocess_scene(s,selection['geometry'],selection['identity']) for s in original]
        compare(transformed,saved,'saved outputs and source truth')
        unknown=manifest['unknown_validation' if split=='validation' else 'unknown_test']
        compare(evaluate_scenes(original,known,unknown,.2),results['baseline'][split],'baseline')
        compare(evaluate_scenes(transformed,known,unknown,.2),results['selected'][split],'selected')
        compare(evaluate_scenes([postprocess_scene(s,selection['geometry'],baseline_identity) for s in original],known,unknown,.2),
                results['geometry_only'][split],'geometry only')
        for level in ('easy','medium','hard'):
            compare(evaluate_scenes([s for s in transformed if s['level']==level],known,unknown,.2),results['by_level'][split][level],'level')
        dropped={'known_matched_before_suppression':0,'unknown_matched_before_suppression':0,
                 'unmatched_before_suppression':0,'total_at_score_floor':0}
        diagnosis={'duplicate_like':0,'localization_below_iou_0_5':0,'background_like':0}
        for scene,new in zip(original,transformed):
            active=[i for i,r in enumerate(scene['predictions']) if r['confidence']>=.2]
            predictions=scene['predictions']
            boxes=torch.tensor([predictions[i]['bbox'] for i in active],dtype=torch.float64).reshape(-1,4)
            scores=torch.tensor([predictions[i]['confidence'] for i in active],dtype=torch.float64)
            reference=[active[i] for i in nms(boxes,scores,selection['geometry']['iou_threshold']).tolist()]
            actual=[r['source_prediction_index'] for r in new['predictions']]
            if reference!=actual: raise ValueError('Selected hard suppression differs from independent torchvision NMS')
            checked+=1
            prior,_=match_predictions(predictions,scene['truth'],.2)
            previous={r['prediction']:r['truth'] for r in prior}
            for removed in new['suppressed_predictions']:
                index=removed['source_prediction_index']
                if index not in previous: continue
                dropped['total_at_score_floor']+=1; truth_index=previous[index]
                key='unmatched_before_suppression' if truth_index is None else (
                    'known_matched_before_suppression' if scene['truth'][truth_index]['sku'] in known else 'unknown_matched_before_suppression')
                dropped[key]+=1
            current,_=match_predictions(new['predictions'],new['truth'],.2)
            for match in current:
                record=new['predictions'][match['prediction']]
                if match['truth'] is not None or record['sku'] is None: continue
                overlap=max((iou(record['bbox'],r['bbox']) for r in new['truth']),default=0)
                category='duplicate_like' if overlap>=.5 else 'localization_below_iou_0_5' if overlap>=.1 else 'background_like'
                diagnosis[category]+=1
        dropped_counts[split]=dropped; unmatched_diagnosis[split]=diagnosis
    compare(selection['validation_result'],results['selected']['validation'],'saved validation')
    output={'passed':True,'source_and_selection_hashes_verified':True,
        'geometry_candidates_recomputed':len(geometry_rows),'identity_candidates_full_matching_verified':len(identity_rows),
        'independent_torchvision_nms_scenes':checked,'all_saved_scene_truth_and_predictions_reproduced':True,
        'suppressed_prediction_attribution':dropped_counts,'remaining_unmatched_accept_diagnosis':unmatched_diagnosis,
        'scope':'Suppression attribution uses prior one-to-one matches, not independent duplicate labels; rematching can change assignments. Diagnostics do not retune policy. Previous full-source provenance audit remains the original-annotation authority.'}
    (root/'verification.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
    print(json.dumps(output,indent=2))


if __name__=='__main__': run()
