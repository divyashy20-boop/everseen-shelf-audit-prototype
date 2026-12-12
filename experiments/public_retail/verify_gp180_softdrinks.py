"""Offline JPEG, embedding and geometry accounting for the fixed diagnostic."""
import argparse
import json
from pathlib import Path
import zlib
import numpy as np
from PIL import Image
from shelf_audit.sku_retrieval import file_sha
from .fetch_gp180 import save
from .verify_gp180_baseline import rankings,overlap


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def verify(run,output):
    run,output=Path(run),Path(output)
    if output.exists():raise ValueError('Preserve verification')
    p=read(run/'predeclared-plan.json');images=read(run/'images.json');summary=read(run/'summary.json')
    result=read(run/'pipeline.json');raw=read(run/'raw-detections.json')
    index_path=Path('runs/gp180-source-v1/reference-archive-index.json')
    assert file_sha(index_path)==p['source_index_sha256']
    indexed={m['name']:m for m in read(index_path)['members']}
    assert p['case']=='s3_76' and p['input']=='square640' and p['detector_threshold']==.2 and p['match_iou']==.5
    assert p['geometry']=={'method':'hard','iou_threshold':.4,'score_floor':.2}
    assert p['sku_policy']=={'reject_all':True} and p['scored_detector_calls']==1 and p['warmup_detector_calls']==0
    normalized=Path('runs/gp180-annotation-normalization-v3')
    assert file_sha(normalized/'registry.json')==p['normalized_registry_sha256']
    assert file_sha(normalized/'summary.json')==p['normalized_summary_sha256']
    original=next(r for r in read(normalized/'registry.json') if r['case']==p['case'])
    assert original==p['record']
    assert file_sha(normalized/original['truth_path'])==original['truth_sha256']
    assert file_sha(original['source_path'])==original['source_sha256']
    assert file_sha('runs/gp180-images-v1/Grocery_products.7z')==p['archive_sha256']
    assert file_sha(p['checkpoint'])==p['checkpoint_sha256'] and file_sha(p['metadata'])==p['metadata_sha256']
    assert file_sha(Path(p['encoder_bundle'])/'encoder.json')==p['encoder_metadata_sha256']
    assert summary['pins']=={'plan_sha256':file_sha(run/'predeclared-plan.json'),'images_sha256':file_sha(run/'images.json'),
                             'gallery_sha256':file_sha(run/'gallery/gallery.npz'),'checkpoint_sha256':p['checkpoint_sha256'],'encoder_id':p['encoder_id']}
    assert images['plan_sha256']==file_sha(run/'predeclared-plan.json')
    expected_members={original['shelf_member'],*[b['member'] for b in original['reference_bindings']]}
    assert len(images['images'])==4 and {m['member'] for m in images['images']}==expected_members
    import hashlib
    for m in images['images']:
        path=run/'images'/m['member'];assert m['path']==path.relative_to(run).as_posix()
        assert file_sha(path)==m['sha256'] and zlib.crc32(path.read_bytes())==m['crc32']==indexed[m['member']]['crc32']
        assert path.stat().st_size==m['bytes']==indexed[m['member']]['uncompressed']
        with Image.open(path) as image:
            image.load();assert list(image.size)==m['size'] and image.getexif().get(274,1)==1
            assert hashlib.sha256(image.convert('RGB').tobytes()).hexdigest()==m['pixel_sha256']
    shelf=next(m for m in images['images'] if m['member']==original['shelf_member']);w,h=shelf['size']
    source_truth=read(normalized/original['truth_path'])
    annotations=[dict(a,outside_image=not(0<=a['pixel_xyxy'][0]<a['pixel_xyxy'][2]<=w and 0<=a['pixel_xyxy'][1]<a['pixel_xyxy'][3]<=h)) for a in source_truth]
    assert images['annotations']==annotations
    truth=[{'annotation_id':a['row'],'sku':a['sku'],'bbox':[a['pixel_xyxy'][0]/w,a['pixel_xyxy'][1]/h,a['pixel_xyxy'][2]/w,a['pixel_xyxy'][3]/h]} for a in annotations]
    assert summary['truth']==truth and summary['original_rows']==len(truth)==7
    # Independent hard suppression of the saved raw detections.
    pending=sorted(range(len(raw)),key=lambda i:(-raw[i]['confidence'],i));kept=[];removed=[]
    while pending:
        winner=pending.pop(0)
        if raw[winner]['confidence']<.2:removed.append(winner);continue
        kept.append(winner);remaining=[]
        for i in pending:
            if overlap(raw[winner]['bbox'],raw[i]['bbox'])>.4:removed.append(i)
            else:remaining.append(i)
        pending=remaining
    predictions=result['predictions']
    assert len(predictions)==len(kept) and len(result['suppressed_predictions'])==len(removed)
    assert {r['source_prediction_index'] for r in result['suppressed_predictions']}==set(removed)
    for index,record in zip(kept,predictions):
        assert record['source_prediction_index']==index and record['bbox']==raw[index]['bbox']
        assert record['confidence']==record['raw_detector_confidence']==raw[index]['confidence']
        assert record['sku'] is None
    with np.load(run/'gallery/gallery.npz',allow_pickle=False) as g:
        refs=g['embeddings'];labels=g['skus'].tolist()
    assert labels==['gp180:'+b['reference'] for b in original['reference_bindings']] and len(labels)==3
    original_refs=np.load(run/'reference_embeddings.npy',allow_pickle=False)
    assert np.allclose(refs,original_refs/np.linalg.norm(original_refs,axis=1,keepdims=True),rtol=0,atol=1e-6)
    detected=np.load(run/'detected_embeddings.npy',allow_pickle=False)
    ranks=rankings(detected,refs,labels) if len(detected) else []
    assert len(ranks)==len(predictions);max_drift=0
    for calculated,saved in zip(ranks,predictions):
        assert [c[0] for c in calculated['candidates']]==[c[0] for c in saved['candidates']]
        max_drift=max(max_drift,max(abs(a[1]-b[1]) for a,b in zip(calculated['candidates'],saved['candidates'])))
        assert abs(calculated['margin']-saved['margin'])<=1e-5
    remaining=set(range(len(truth)));matches=[]
    for i in sorted(range(len(predictions)),key=lambda i:(-predictions[i]['confidence'],i)):
        j=max(remaining,key=lambda j:(overlap(predictions[i]['bbox'],truth[j]['bbox']),-j)) if remaining else None
        score=overlap(predictions[i]['bbox'],truth[j]['bbox']) if j is not None else 0
        target=j if score>=.5 else None
        if target is not None:remaining.remove(target)
        matches.append({'prediction':i,'truth':target,'iou':score})
    assert matches==summary['matches'] and sorted(remaining)==summary['missed_truth']
    successful=[m for m in matches if m['truth'] is not None]
    correct=sum(ranks[m['prediction']]['ranking'][0]==truth[m['truth']]['sku'] for m in successful)
    assert summary['matched']==len(successful) and summary['matched_closed_top1_correct']==correct
    assert summary['annotation_recall']==len(successful)/len(truth)
    assert summary['annotation_precision']==(len(successful)/len(predictions) if predictions else None)
    eligible=[a for a in annotations if not a['outside_image']]
    oracle=np.load(run/'oracle_embeddings.npy',allow_pickle=False);saved_oracle=read(run/'oracle-rankings.json')
    oracle_ranks=rankings(oracle,refs,labels) if len(oracle) else []
    assert len(eligible)==len(oracle_ranks)==len(saved_oracle)==summary['oracle_eligible']
    for a,calculated,saved in zip(eligible,oracle_ranks,saved_oracle):
        assert saved['row']==a['row'] and saved['truth_sku']==a['sku'] and saved['rank']['ranking']==calculated['ranking']
        max_drift=max(max_drift,max(abs(a[1]-b[1]) for a,b in zip(calculated['candidates'],saved['rank']['candidates'])))
    assert summary['oracle_closed_top1_correct']==sum(r['ranking'][0]==a['sku'] for r,a in zip(oracle_ranks,eligible))
    assert summary['oracle_excluded_rows']==[a['row'] for a in annotations if a['outside_image']]
    # Recompute the visual heuristic as supplementary replay; independent IoU above is the match audit.
    from shelf_audit.research_box_diagnostics import box_diagnostics
    diagnostics=box_diagnostics(predictions,truth)
    assert diagnostics==read(run/'box-diagnostics.json')
    assert summary['fragmentation_candidate_rows']==[r['annotation_id'] for r in diagnostics if r['fragmentation_candidate']]
    assert summary['predictions']==len(predictions) and summary['raw_predictions']==len(raw)==result['raw_detector_count']
    assert summary['accepted_identities']==summary['operational_events']==0 and summary['scored_detector_calls']==1
    assert not summary['production_policy_changed'] and not summary['ice_tea_failure_solved'] and max_drift<=1e-5
    assert summary['timing']==result['timing']
    plan_before_images=(run/'predeclared-plan.json').stat().st_mtime_ns<=min((run/m['path']).stat().st_mtime_ns for m in images['images'])
    assert plan_before_images
    verification={'status':'PASS','case':p['case'],'jpegs_verified':4,'original_rows':len(truth),
                  'matched':len(successful),'matched_closed_top1_correct':correct,
                  'oracle_closed_top1_correct':summary['oracle_closed_top1_correct'],'oracle_eligible':len(eligible),
                  'maximum_ranking_score_drift':max_drift,'plan_precedes_image_files':plan_before_images,
                  'summary_sha256':file_sha(run/'summary.json'),
                  'scope':'Byte/geometry/embedding accounting; heuristic replay; no second GPU run, unknown test or physical accuracy. File times supplement sequential runner, not cryptographic execution attestation.'}
    save(output,verification);print(json.dumps(verification,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',default='runs/gp180-softdrinks-diagnostic-v1')
    parser.add_argument('--output',default='runs/gp180-softdrinks-verification-v1.json');args=parser.parse_args();verify(args.run,args.output)
