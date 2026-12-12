"""Independent source/decoded-pixel/accounting verification; no models rerun."""
import hashlib
import json
from pathlib import Path
import sqlite3
import av
import numpy as np
from PIL import Image


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def overlap(a, b):
    cross = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return cross / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - cross)


def main():
    source = Path('runs/public-retailaction-source-v2')
    video = Path('runs/public-retailaction-inference-v2')
    rpc = Path('runs/public-rpc-audit')
    errors = []
    def check(condition, message):
        if not condition: errors.append(message)
    manifest = json.loads((source / 'manifest.json').read_text())
    for m in manifest['members']:
        check(sha(source / m['path']) == m['sha256'], 'member ' + m['path'])
        check((source / m['path']).stat().st_size == m['size'], 'member length')
    for name in ('README.md', 'LICENSE', 'NOTICE.txt'): check((source / name).is_file(), 'attribution ' + name)
    rows = json.loads((video / 'observations.json').read_text())
    summary = json.loads((video / 'summary.json').read_text())
    check(summary['source_manifest_sha256'] == sha(source / 'manifest.json'), 'source manifest')
    check(summary['source_code_sha256'] == sha('experiments/public_retail/run_retailaction.py'), 'video experiment source')
    masks, boxes = 0, 0
    for clip in summary['clips']:
        group = [r for r in rows if r['sample'] == clip['sample'] and r['rank'] == clip['rank']]
        path = source / 'samples' / clip['sample'] / (clip['rank'] + '_video.mp4')
        meta = json.loads((path.parent / 'metadata.json').read_text())['content']['action_cam'][clip['rank']]
        with av.open(str(path)) as c: frames = list(c.decode(video=0))
        check(clip['frames'] == len(frames), 'decoded count')
        check({r['frame_index'] for r in group} == {0, len(frames)//2, len(frames)-1}, 'fixed sampling')
        for r in group:
            image = frames[r['frame_index']].to_image().convert('RGB')
            check(hashlib.sha256(image.tobytes()).hexdigest() == r['raw_rgb_sha256'], 'original pixels')
            check(np.array_equal(np.asarray(image), np.asarray(Image.open(video / r['frame_path']))), 'saved pixels')
            check(r['source_video_sha256'] == sha(path), 'video pin')
            check(r['original_timestamp'] == (meta['frame_timestamps'][r['frame_index']] if meta['frame_timestamps'] else None), 'original timestamp mapping')
            check(abs(r['encoded_pts'] - float(frames[r['frame_index']].pts * frames[r['frame_index']].time_base)) < 1e-9, 'encoded PTS')
            mask = np.asarray(Image.open(video / r['mask_path']))
            check(mask.shape == (600, 600) and set(np.unique(mask)) <= {0, 255}, 'mask shape/type')
            check(abs(float((mask > 0).mean()) - r['person_mask_fraction']) < 1e-12, 'mask fraction')
            check(r['visibility'] is None and r['audit_eligible'] is False, 'visibility hold')
            check(all(p['sku'] is None for p in r['products']), 'unmatched catalogue not used')
            masks += r['person_count'] > 0; boxes += len(r['products'])
    check(len(rows) == summary['sampled_frames'] == 24, '24 fixed frames')
    check(boxes == summary['product_boxes'] and masks == summary['frames_with_person_mask'], 'inference accounting')
    for path, value in summary['model_pins'].items(): check(sha(path) == value, 'model pin')
    examples = json.loads(Path('runs/fresh-adaptive/artifacts/examples.json').read_text())
    totals = {'boxes': 0, 'accepted': 0, 'correct_at_iou_05': 0, 'truth_products': 0}
    rs = json.loads((rpc / 'summary.json').read_text())
    check(rs['source_code_sha256'] == sha('experiments/public_retail/run_rpc_audit.py'), 'RPC source')
    check(rs['audit_source_code_sha256'] == sha('shelf_audit/audit_session.py'), 'audit source')
    for item in examples:
        if item['scene']['split'] != 'test': continue
        folder = rpc / item['file'].removesuffix('.jpg')
        report = json.loads((folder / 'report.json').read_text())
        pipeline = json.loads((folder / 'pipeline.json').read_text())
        check(report['image_sha256'] == item['sha256'], 'RPC source binding')
        preds = sorted(pipeline['predictions'], key=lambda p: -p['confidence'])
        remaining = set(range(len(item['scene']['truth'])))
        correct = 0
        for p, match in zip(preds, report['matching']):
            scores = [(overlap(p['bbox'], item['scene']['truth'][i]['bbox']), i) for i in remaining]
            best, i = max(scores, default=(0, -1))
            truth = item['scene']['truth'][i]['sku'] if best >= .5 else None
            if best >= .5: remaining.remove(i)
            ok = p['sku'] is not None and p['sku'] == truth
            check(match['truth_sku_at_iou_05'] == truth and match['correct_identity'] == ok, 'independent identity matching')
            correct += ok
        check(len(preds) == len(report['matching']) == report['boxes'], 'RPC box accounting')
        check(correct == report['correct_at_iou_05'], 'RPC correct accounting')
        check(report['research_audit']['zones']['checkout']['status'] == 'held', 'RPC no shelf/clear assumption')
        check(not report['research_audit']['events'], 'RPC no unsupported events')
        totals['boxes'] += len(preds)
        totals['accepted'] += sum(p['sku'] is not None for p in preds)
        totals['correct_at_iou_05'] += correct
        totals['truth_products'] += len(item['scene']['truth'])
    check(all(rs[k] == v for k, v in totals.items()), 'RPC totals')
    with sqlite3.connect(rpc / 'audit.sqlite') as db:
        check(db.execute('SELECT count(*) FROM audit_receipts').fetchone()[0] == 3, 'durable receipt count')
        check(db.execute('SELECT count(*) FROM audit_outbox').fetchone()[0] == 0, 'no unsupported task events')
    check(summary['operational_alerts'] is False and rs['operational_alerts'] is False, 'research only')
    result = {'status': 'PASS' if not errors else 'FAIL', 'errors': errors, 'videos': 8,
              'frames': len(rows), 'public_products_proposed': boxes, 'rpc': totals,
              'inputs': {str(p): sha(p) for p in (source/'manifest.json', video/'observations.json',
                                                   video/'summary.json', rpc/'summary.json')},
              'verifier_sha256': sha(__file__),
              'scope': 'Artifact integrity and independent accounting; does not certify model accuracy on RetailAction.'}
    output = Path('runs/public-data-verification.json')
    output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
    if errors: raise SystemExit(1)


if __name__ == '__main__': main()
