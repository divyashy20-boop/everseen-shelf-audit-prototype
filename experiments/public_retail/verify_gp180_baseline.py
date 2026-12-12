"""Offline image/embedding/matching audit, independent cosine and IoU arithmetic."""
import argparse
import json
from pathlib import Path
import zlib
import numpy as np
from PIL import Image
from shelf_audit.sku_retrieval import file_sha
from .run_gp180 import pinned,sha
from .fetch_gp180 import save


def rankings(queries,references,labels):
    queries=queries/np.linalg.norm(queries,axis=1,keepdims=True)
    references=references/np.linalg.norm(references,axis=1,keepdims=True)
    scores=np.clip(queries@references.T,-1,1);order=np.argsort(-scores,axis=1,kind='stable')
    return [{'ranking':[labels[i] for i in ids],
             'candidates':[(labels[i],float(row[i])) for i in ids[:5]],
             'best_score':float(row[ids[0]]),'margin':float(row[ids[0]]-row[ids[1]])}
            for row,ids in zip(scores,order)]


def overlap(a,b):
    area=lambda v:(v[2]-v[0])*(v[3]-v[1])
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return inter/(area(a)+area(b)-inter)


def verify(images,review,baseline,output):
    images,review,baseline,output=map(Path,(images,review,baseline,output))
    if output.exists():raise ValueError('Preserve prior verification')
    manifest=json.loads((images/'manifest.json').read_text(encoding='utf-8'))
    if file_sha(images/manifest['archive_path'])!=manifest['archive_sha256']:raise ValueError('Full archive changed')
    for chunk in manifest['chunks']:pinned(images,chunk)
    for member in manifest['images']:
        path=pinned(images,member)
        if zlib.crc32(path.read_bytes())!=member['crc32']:raise ValueError('Image CRC mismatch')
        with Image.open(path) as image:
            if list(image.size)!=member['size']:raise ValueError('Image dimensions differ')
            image.load()
    source=json.loads((review/'review.json').read_text(encoding='utf-8'))
    summary=json.loads((baseline/'summary.json').read_text(encoding='utf-8'))
    from .run_gp180_baseline import PLAN
    plan=json.loads((baseline/'predeclared-plan.json').read_text(encoding='utf-8'))
    assert plan==PLAN
    assert file_sha(plan['detector_checkpoint'])==summary['pins']['checkpoint_sha256']
    assert source['images_manifest_sha256']==sha(images/'manifest.json')==summary['pins']['images_manifest_sha256']
    assert sha(review/'review.json')==summary['pins']['review_manifest_sha256']
    with np.load(baseline/'gallery/gallery.npz',allow_pickle=False) as gallery:
        refs=gallery['embeddings'];labels=gallery['skus'].tolist()
    assert labels==sorted(labels) and len(set(labels))==9
    assert file_sha(baseline/'gallery/gallery.npz')==summary['pins']['gallery_sha256']
    results=[];max_drift=0
    for scene in source['scenes']:
        folder=baseline/scene['case'];report=json.loads((folder/'report.json').read_text(encoding='utf-8'))
        predictions=json.loads((folder/'pipeline.json').read_text(encoding='utf-8'))['predictions']
        oracle_saved=json.loads((folder/'oracle_rankings.json').read_text(encoding='utf-8'))
        detected=np.load(folder/'detected_embeddings.npy',allow_pickle=False)
        oracle=np.load(folder/'oracle_embeddings.npy',allow_pickle=False)
        ranks=rankings(detected,refs,labels) if len(detected) else []
        oracle_ranks=rankings(oracle,refs,labels)
        assert len(ranks)==len(predictions) and len(oracle_ranks)==len(oracle_saved)
        for calculated,saved in zip(ranks,predictions):
            assert [c[0] for c in calculated['candidates']]==[c[0] for c in saved['candidates']]
            max_drift=max(max_drift,max(abs(a[1]-b[1]) for a,b in zip(calculated['candidates'],saved['candidates'])))
            assert saved['sku'] is None
        for calculated,saved in zip(oracle_ranks,oracle_saved):
            assert calculated['ranking']==saved['rank']['ranking']
            max_drift=max(max_drift,abs(calculated['best_score']-saved['rank']['best_score']))
        w,h=scene['size'];truth=report['truth']
        for a,t in zip(scene['annotations'],truth):
            assert t['annotation_id']==a['row'] and t['sku']==a['sku']
            assert t['bbox']==[a['pixel_xyxy'][0]/w,a['pixel_xyxy'][1]/h,a['pixel_xyxy'][2]/w,a['pixel_xyxy'][3]/h]
        remaining=set(range(len(truth)));matches=[]
        for i in sorted(range(len(predictions)),key=lambda i:(-predictions[i]['confidence'],i)):
            j=max(remaining,key=lambda j:(overlap(predictions[i]['bbox'],truth[j]['bbox']),-j)) if remaining else None
            score=overlap(predictions[i]['bbox'],truth[j]['bbox']) if j is not None else 0
            if score>=.5:remaining.remove(j);matches.append({'prediction':i,'truth':j,'iou':score})
            else:matches.append({'prediction':i,'truth':None,'iou':score})
        assert report['matches']==matches and report['missed_truth']==sorted(remaining)
        matched=[m for m in matches if m['truth'] is not None]
        correct=sum(ranks[m['prediction']]['ranking'][0]==truth[m['truth']]['sku'] for m in matched)
        oracle_correct=sum(r['ranking'][0]==saved['truth_sku'] for r,saved in zip(oracle_ranks,oracle_saved))
        assert report['matched']==len(matched) and report['matched_closed_top1_correct']==correct
        assert report['oracle_closed_top1_correct']==oracle_correct and report['accepted_identities']==0
        assert report['detection_precision']==(len(matched)/len(predictions) if predictions else None)
        assert report['detection_recall']==len(matched)/len(truth)
        assert report['matched_closed_top1_accuracy']==(correct/len(matched) if matched else None)
        assert report['closed_correct_per_all_truth']==correct/len(truth)
        assert report['oracle_closed_top1_accuracy']==oracle_correct/len(oracle_saved)
        assert report['operational_events']==[]
        assert report['oracle_excluded_rows']==[a['row'] for a in scene['annotations'] if not a['oracle_query_eligible']]
        results.append({'case':scene['case'],'truth':len(truth),'predictions':len(predictions),'matched':len(matched),
                        'matched_closed_top1_correct':correct,'oracle_eligible':len(oracle_saved),'oracle_closed_top1_correct':oracle_correct})
    assert max_drift<=1e-5 and summary['accepted_identities']==0 and summary['operational_events']==0
    assert summary['truth_rows']==sum(r['truth'] for r in results)
    for field in ('predictions','matched','matched_closed_top1_correct','oracle_eligible','oracle_closed_top1_correct'):
        assert summary[field]==sum(r[field] for r in results)
    report={'status':'PASS','full_archive_sha256':manifest['archive_sha256'],'image_members':len(manifest['images']),
            'chunk_hashes':len(manifest['chunks']),'maximum_ranking_score_drift':max_drift,'cases':results,
            'accepted_identities':0,'operational_events':0,
            'scope':'Acquired image bytes, offline frozen embeddings, independent cosine rankings and original-box matching; no rerun model or field compliance claims'}
    save(output,report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--images',default='runs/gp180-images-v1');p.add_argument('--review',default='runs/gp180-image-review-v1')
    p.add_argument('--baseline',default='runs/gp180-neural-v1');p.add_argument('--output',default='runs/gp180-neural-verification-v1.json')
    a=p.parse_args();verify(a.images,a.review,a.baseline,a.output)
