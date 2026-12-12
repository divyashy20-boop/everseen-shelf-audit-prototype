"""Independent recorded-run accounting, original-PTS and gate audit; no ML accuracy claim."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import zlib

import av
import numpy as np
from PIL import Image, ImageDraw
import scipy.io


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def overlap(a, b):
    area = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    return area / ((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-area)


def verify(run, source):
    summary = json.loads((run/'summary.json').read_text())
    provenance = json.loads((source/'source.json').read_text())
    visibility = json.loads((source/'visibility.json').read_text())
    frames = [json.loads(line) for line in (run/'frames.jsonl').read_text().splitlines()]
    results = [json.loads(line) for line in (run/'hypotheses.jsonl').read_text().splitlines()]
    policy = json.loads(Path('runs/image-postprocess/selection.json').read_text())
    errors = []
    def check(ok, message):
        if not ok: errors.append(message)
    def close(a, b): return math.isclose(a, b, rel_tol=0, abs_tol=1e-6)
    # 1e-6 absolute gate/PTS comparison declared here; no neural scores are rerun.
    video = source/'1_1_crop.mp4'
    check(sha(video) == provenance['video_sha256'] == summary['source_video_sha256'], 'video hash')
    check(f'{zlib.crc32(video.read_bytes()):08x}' == provenance['member_crc32'], 'author archive member CRC')
    for filename, key in [('1_1_label.mat', 'label_sha256'), ('Labels_MERL_Shopping_Dataset.zip', 'label_archive_sha256'), ('MERL-ReadMe.md', 'readme_sha256')]:
        check(sha(source/filename) == provenance[key], filename+' hash')
    check(sha(source/'visibility.json') == summary['visibility_sha256'], 'visibility hash')
    spans = []
    for label, records in enumerate(scipy.io.loadmat(source/'1_1_label.mat')['tlabs'].flatten(), 1):
        for start, end in records:
            spans.append({'start': (int(start)-1)/30, 'end': int(end)/30, 'visible': False, 'classes': [label]})
    merged = []
    for span in sorted(spans, key=lambda s: s['start']):
        if merged and span['start'] <= merged[-1]['end']:
            merged[-1]['end'] = max(merged[-1]['end'], span['end'])
            merged[-1]['classes'] = sorted(set(merged[-1]['classes']+span['classes']))
        else: merged.append(span)
    check(merged == visibility['segments'], 'original author labels to explicit negative intervals')
    check(visibility['source_video_sha256'] == sha(video) and visibility['label_sha256'] == sha(source/'1_1_label.mat'), 'visibility lineage')
    for name, digest in summary['source_code_sha256'].items():
        snapshot=run/'source_snapshot'/(name+'.py')
        check(sha(snapshot if snapshot.is_file() else Path('shelf_audit')/(name+'.py')) == digest, name+' runtime code pin')
    pins = summary['model_pins']
    check(sha('runs/resolution-comparison/artifacts/detector_research.pth') == pins['checkpoint_sha256'], 'checkpoint pin')
    check(sha('runs/sku-adaptation/artifacts/gallery_open/gallery.npz') == pins['gallery_sha256'], 'gallery pin')
    check(sha('runs/image-postprocess/selection.json') == pins['postprocess_sha256'], 'postprocess pin')
    gallery = json.loads(Path('runs/sku-adaptation/artifacts/gallery_open/gallery.json').read_text())
    check(gallery['encoder_id'] == pins['encoder_id'], 'encoder/gallery ID pin')
    bundle = Path('runs/sku-adaptation/artifacts/encoder')
    adapter = json.loads((bundle/'adapter.json').read_text())
    base = json.loads((bundle/'base/encoder.json').read_text())
    check(adapter['encoder_id'] == pins['encoder_id'] and adapter['base_encoder_id'] == base['encoder_id'], 'encoder lineage')
    check(sha(bundle/'projection.pth') == adapter['weights_sha256'], 'projection weights')
    check(sha(bundle/'base/dinov2.pth') == base['weights_sha256'], 'base encoder weights')
    check(sha(bundle/'base/dinov2-source.zip') == base['source_sha256'], 'base encoder source')
    check(policy['source_pins'] == {'detector_sha256': pins['checkpoint_sha256'], 'sku_encoder_id': pins['encoder_id'], 'gallery_sha256': pins['gallery_sha256']}, 'policy model pins')
    check(pins['detector_threshold'] == policy['geometry']['score_floor'], 'detector floor')
    check(summary['runtime']['matmul_precision'] == 'highest' and summary['runtime']['cuda_matmul_tf32'] is False and summary['runtime']['cudnn_tf32'] is False, 'declared numerical runtime policy')
    roi = summary['roi']; previous = None; last_motion = last_infer = -math.inf
    mode = 'IDLE'; epoch = 0; unsafe_previous = None; frame_counts = Counter(); modes = Counter()
    expected_requests = {}; decoded_count = 0; first_pts = None; preview_image = None
    preview_sequence = results[0]['completion']['sequence'] if results else -1
    # Decode independently of read_video/VideoCoordinator and recompute cheap checks and schedule.
    with av.open(str(video)) as container:
        for sequence, decoded in enumerate(container.decode(video=0)):
            if first_pts is None: first_pts = decoded.pts*decoded.time_base
            t = float(decoded.pts*decoded.time_base-first_pts)
            if t >= summary['max_seconds'] or sequence >= summary['max_frames']: break
            check(sequence < len(frames), 'missing decoded trace frame')
            if sequence >= len(frames): break
            row = frames[sequence]; decoded_count += 1
            check(row['sequence'] == sequence and close(row['timestamp'], t), f'original PTS frame {sequence}')
            image = decoded.to_image().convert('RGB')
            if sequence == preview_sequence: preview_image = image.copy()
            crop = image.crop((math.floor(roi[0]*image.width), math.floor(roi[1]*image.height), math.ceil(roi[2]*image.width), math.ceil(roi[3]*image.height)))
            gray = np.asarray(crop.convert('L').resize((160, 90), Image.Resampling.BILINEAR), dtype=np.float32)
            motion = float((np.abs(gray-previous)>20).mean()) if previous is not None else 0.
            previous = gray
            lap = gray[:-2,1:-1]+gray[2:,1:-1]+gray[1:-1,:-2]+gray[1:-1,2:]-4*gray[1:-1,1:-1]
            focus = float(lap.var()); dark = float((gray<10).mean()); bright = float((gray>245).mean())
            reasons = []
            if dark >= .95: reasons.append('underexposed')
            if bright >= .95: reasons.append('overexposed')
            if focus < 12.: reasons.append('low_focus_or_texture')
            quality = {'motion': motion, 'laplacian_variance': focus, 'dark_fraction': dark, 'bright_fraction': bright, 'basic_valid': not reasons, 'reasons': reasons, 'roi': roi}
            check(all(close(quality[k], row['quality'][k]) for k in ('motion', 'laplacian_variance', 'dark_fraction', 'bright_fraction')), f'quality measurements {sequence}')
            check(all(quality[k] == row['quality'][k] for k in ('basic_valid', 'reasons', 'roi')), f'quality decision {sequence}')
            visible = False if any(s['start'] <= t < s['end'] for s in merged) else None
            check(row['visibility'] is visible, f'negative/unknown visibility {sequence}')
            unsafe = (tuple(reasons), visible)
            if motion >= .04 or (unsafe != unsafe_previous and (reasons or visible is not True)): epoch += 1
            unsafe_previous = unsafe
            if motion >= .04: last_motion, mode = t, 'BURST'
            settled = mode == 'BURST' and t-last_motion >= 2.
            due = settled or t-last_infer >= (.25 if mode == 'BURST' else 3.)
            if settled: mode = 'IDLE'
            if due: last_infer = t
            audit = due and t-last_motion >= 2.
            expected = {'epoch': epoch, 'infer': due, 'audit': audit, 'mode': mode, 'reason': 'settled' if settled else mode.lower(), 'audit_eligible_at_capture': False}
            check(all(row[k] == v for k,v in expected.items()), f'scheduler/epoch frame {sequence}')
            if due and not reasons: expected_requests[sequence] = row
            frame_counts['decoded_frames'] += 1; frame_counts['scheduled_inference'] += int(due)
            frame_counts['basic_invalid_frames'] += int(bool(reasons)); frame_counts['visibility_unknown_frames'] += int(visible is None)
            frame_counts['visibility_blocked_frames'] += int(visible is False); modes[mode] += 1
    check(decoded_count == len(frames), 'trace extra/missing frames')
    for k,v in frame_counts.items(): check(summary['counts'][k] == v, 'frame accounting '+k)
    check(dict(modes) == summary['mode_frame_counts'], 'mode accounting')
    held = Counter(); result_counts = Counter(); ages = []; last_sequence = -1
    for result in results:
        c = result['completion']; sequence = c['sequence']; ages.append(c['age_seconds'])
        check(sequence in expected_requests and sequence > last_sequence, 'consumed request membership/order')
        last_sequence = sequence; row = expected_requests[sequence]
        check(close(c['timestamp'], row['timestamp']), 'result media timestamp')
        reasons = c['held_reasons']; held.update(reasons)
        check(('stale_result' in reasons) == (c['age_seconds'] > summary['max_result_age_seconds']), 'TTL decision')
        check(('interaction_or_settling' in reasons) == (not row['audit']), 'capture settling decision')
        check(('visibility_unknown' if row['visibility'] is None else 'visibility_blocked') in reasons, 'result visibility hold')
        check(not c['audit_eligible'] and not c['audit_committed'] and c['audit_result'] is None, 'no operational audit/alert commit')
        result_counts['consumed_requests'] += 1; result_counts['model_calls'] += int(result['model_ran'])
        result_counts['result_held'] += int(not c['audit_eligible'])
        if not result['model_ran']: continue
        h = result['hypotheses']; kept = h['predictions']; removed = h['suppressed_predictions']
        check((h['width'],h['height']) == (920,680), 'original dimensions')
        raw = kept+removed
        check(len(raw) == h['raw_detector_count'] and sorted(p['source_prediction_index'] for p in raw) == list(range(len(raw))), 'NMS input completeness')
        pending = sorted(raw, key=lambda p: (-p['raw_detector_confidence'],p['source_prediction_index'])); reconstructed = []
        while pending:
            winner = pending.pop(0)
            if winner['raw_detector_confidence'] < policy['geometry']['score_floor']: continue
            reconstructed.append(winner['source_prediction_index'])
            pending = [p for p in pending if overlap(p['bbox'], winner['bbox']) <= policy['geometry']['iou_threshold']]
        check(reconstructed == [p['source_prediction_index'] for p in kept], 'independent hard NMS')
        for p in kept:
            x1,y1,x2,y2 = p['bbox']; candidates = p['candidates']
            check(0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1, 'normalized geometry')
            check(all(candidates[i][1] >= candidates[i+1][1] for i in range(len(candidates)-1)) and len({c[0] for c in candidates}) == len(candidates), 'unique ordered SKU candidates')
            check(close(p['similarity'], candidates[0][1]) and close(p['margin'], candidates[0][1]-candidates[1][1]), 'score/margin consistency')
            ip = policy['identity']; sp = ip['sku_policy']
            reason = 'no_validation_operating_point' if sp.get('reject_all') else 'low_similarity' if p['similarity'] < sp['threshold'] else 'ambiguous_skus' if p['margin'] < sp['margin'] else None
            if p['confidence'] < ip['min_detector_confidence']: reason = 'low_detector_confidence'
            if reason is None and p.get('inference_geometry',{}).get('boundary_uncertain'): reason = 'roi_boundary_uncertain'
            check(p['reason'] == reason and p['sku'] == (candidates[0][0] if reason is None else None), 'independent identity gate')
        result_counts['product_boxes'] += len(kept)
        result_counts['sku_model_accepts_unvalidated'] += sum(p['sku'] is not None for p in kept)
        result_counts['encoded_crop_views'] += h['timing']['encoder_view_count']
        check(h['timing']['encoder_view_count'] == len(kept), 'one-view work accounting')
    for k,v in result_counts.items(): check(summary['counts'][k] == v, 'result accounting '+k)
    check(dict(held) == summary['held_reasons'], 'held reason accounting')
    buffer = summary['buffer']
    check(buffer['published'] == len(expected_requests) and buffer['consumed'] == len(results), 'slot published/consumed')
    check(buffer['published'] == buffer['consumed']+buffer['replaced']+buffer['terminal_discarded'], 'bounded EOF accounting')
    check(buffer['max_pending'] == 1 and buffer['terminal_discarded'] == 0, 'latest-slot bound/normal EOF')
    for key, value in [('median', np.median(ages)*1000), ('p95',np.percentile(ages,95)*1000)]:
        check(close(summary['capture_to_result_ms'][key], value), key+' latency accounting')
    check(summary['status'] == 'completed' and not summary['errors'] and summary['operational_alerts'] is False, 'completed hypothesis-only run')
    check(summary['counts']['capture_audit_eligible_frames'] == summary['counts']['result_audit_eligible'] == 0, 'no trusted-clear view in this replay')
    if preview_image is not None:
        draw = ImageDraw.Draw(preview_image)
        for p in results[0]['hypotheses']['predictions']:
            bbox = [p['bbox'][i] * (preview_image.width if i%2 == 0 else preview_image.height) for i in range(4)]
            draw.rectangle(bbox, outline='#ffb347' if p['sku'] else '#40a4c8', width=2)
        draw.rectangle((0,0,preview_image.width,29),fill='black')
        draw.text((6,8),'Model hypotheses only | SKU catalog unvalidated | audit HELD',fill='white')
        preview_image.save(run/'preview.jpg',quality=92)
    report = {'passed': not errors, 'errors': errors, 'checked_original_frames': decoded_count,
              'checked_inference_results': len(results), 'checked_boxes': result_counts['product_boxes'],
              'visibility_intervals': len(merged), 'gate_pts_absolute_tolerance': 1e-6,
              'verification_source_sha256': sha(__file__),
              'audited_artifact_sha256': {name: sha(run/name) for name in ('summary.json','frames.jsonl','hypotheses.jsonl')},
              'scope': 'Independent decoding, cheap image measurements, scheduling, supplied-label visibility, NMS/gate and accounting replay plus artifact pins. No neural inference rerun, SKU/action/stockout accuracy evaluation, or independent completion-epoch timing reconstruction.'}
    (run/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
    return not errors


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=Path('runs/video-monitor-realtime-v2'))
    parser.add_argument('--source',type=Path,default=Path('runs/video-source'))
    args = parser.parse_args()
    raise SystemExit(0 if verify(args.run,args.source) else 1)
