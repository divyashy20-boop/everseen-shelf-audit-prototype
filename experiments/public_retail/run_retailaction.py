"""Frozen generic detection/person-mask smoke test on revision-pinned real clips."""
import argparse
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import time
import av
import numpy as np
from PIL import Image, ImageDraw
from shelf_audit.sku_retrieval import file_sha
from shelf_audit.vision import RFDETRDetector
from shelf_audit.person_masks import PersonMaskModel


def run(source, output):
    source, output = Path(source), Path(output)
    if output.exists():
        raise ValueError('Use a fresh experiment directory')
    manifest = json.loads((source / 'manifest.json').read_text())
    for member in manifest['members']:
        if file_sha(source / member['path']) != member['sha256']:
            raise ValueError('Source member checksum mismatch')
    output.mkdir(parents=True)
    detector = RFDETRDetector('runs/resolution-comparison/artifacts/detector_research.pth',
                              'runs/resolution-comparison/artifacts/checkpoint.json', .2, 'cuda')
    person = PersonMaskModel('runs/person-mask-model/weights.pth',
                             'runs/person-mask-model/model.json', 'cuda')
    import torch
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rows, clips = [], []
    contact = Image.new('RGB', (600 * 3, 600 * 8))
    started = time.perf_counter()
    for sample in manifest['samples']:
        meta = json.loads((source / 'samples' / sample / 'metadata.json').read_text())['content']
        for rank in ('rank0', 'rank1'):
            path = source / 'samples' / sample / (rank + '_video.mp4')
            with av.open(str(path)) as container:
                frames = list(container.decode(video=0))
            stamps = meta['action_cam'][rank]['frame_timestamps']
            if stamps is not None and len(stamps) != len(frames):
                raise ValueError('Metadata/frame count mismatch')
            original = [datetime.fromisoformat(v).timestamp() for v in stamps] if stamps else []
            if any(b <= a for a, b in zip(original, original[1:])):
                raise ValueError('Nonmonotonic original sampling timestamps')
            duration = (datetime.fromisoformat(meta['segment_info']['sampled_at_end']) -
                        datetime.fromisoformat(meta['segment_info']['sampled_at_start'])).total_seconds()
            clip = {'sample': sample, 'rank': rank, 'frames': len(frames),
                    'encoded_pts_span': float(frames[-1].pts * frames[-1].time_base - frames[0].pts * frames[0].time_base),
                    'original_sampled_span': original[-1] - original[0] if original else None, 'declared_segment_seconds': duration,
                    'timestamps_within_declared_segment': original[-1] - original[0] <= duration + .001 if original else None,
                    'author_action_labels': meta['labels']['action'],
                    'action_alignment_scored': False}
            clips.append(clip)
            for column, index in enumerate(sorted({0, len(frames) // 2, len(frames) - 1})):
                frame = frames[index]; image = frame.to_image().convert('RGB')
                torch.cuda.synchronize(); at = time.perf_counter()
                products = detector.detect(np.asarray(image).copy())
                torch.cuda.synchronize(); detector_ms = (time.perf_counter() - at) * 1000
                masks = person.predict(image)
                dest = output / 'frames' / sample / rank
                dest.mkdir(parents=True, exist_ok=True)
                image.save(dest / f'{index:03d}.png')
                Image.fromarray(masks['person_mask'].astype('uint8') * 255).save(dest / f'{index:03d}-mask.png')
                preview = image.copy(); draw = ImageDraw.Draw(preview)
                for d in products:
                    draw.rectangle(tuple(v * 600 for v in d.bbox), outline='orange', width=2)
                draw.text((8, 8), f'{sample} {rank} frame {index} | SKU/clear UNKNOWN', fill='yellow')
                contact.paste(preview, (column * 600, (len(clips) - 1) * 600))
                rows.append({'sample': sample, 'rank': rank, 'frame_index': index,
                             'encoded_pts': float(frame.pts * frame.time_base),
                             'original_timestamp': stamps[index] if stamps else None, 'source_video_sha256': file_sha(path),
                             'raw_rgb_sha256': __import__('hashlib').sha256(image.tobytes()).hexdigest(),
                             'frame_path': str((dest / f'{index:03d}.png').relative_to(output)),
                             'mask_path': str((dest / f'{index:03d}-mask.png').relative_to(output)),
                             'products': [asdict(d) for d in products], 'detector_ms': detector_ms,
                             'person_count': masks['person_count'], 'person_scores': masks['person_scores'],
                             'person_mask_fraction': float(masks['person_mask'].mean()),
                             'person_ms': masks['model_ms'], 'visibility': None, 'audit_eligible': False,
                             'hold_reasons': ['no_matching_sku_catalog', 'no_validated_clear_view',
                                              'motion_sampled_clip_not_continuous_monitoring']})
            print(sample, rank, 'done', flush=True)
    contact.thumbnail((1200, 3200)); contact.save(output / 'contact-sheet.jpg')
    (output / 'observations.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    summary = {'source_manifest_sha256': file_sha(source / 'manifest.json'), 'clips': clips,
               'sampled_frames': len(rows), 'product_boxes': sum(len(r['products']) for r in rows),
               'frames_with_person_mask': sum(r['person_count'] > 0 for r in rows),
               'mean_person_mask_fraction': float(np.mean([r['person_mask_fraction'] for r in rows])),
               'detector_ms_median': float(np.median([r['detector_ms'] for r in rows])),
               'person_ms_median': float(np.median([r['person_ms'] for r in rows])),
               'timestamp_bound_mismatch_clips': sum(c['timestamps_within_declared_segment'] is False for c in clips),
               'timestamp_metadata_missing_clips': sum(c['timestamps_within_declared_segment'] is None for c in clips),
               'operational_alerts': False, 'sku_recognition_run': False, 'action_accuracy_scored': False,
               'model_pins': {p: file_sha(p) for p in ('runs/resolution-comparison/artifacts/detector_research.pth',
                              'runs/person-mask-model/weights.pth')},
               'gpu': torch.cuda.get_device_name(), 'precision': 'FP32 highest; TF32 disabled',
               'source_code_sha256': file_sha(__file__), 'wall_seconds': time.perf_counter() - started,
               'scope': '24 fixed-position frames in 8 paired-view clips. Domain-shift smoke test, not detection/occlusion/action/stockout accuracy.'}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'clips'}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--source', required=True); p.add_argument('--output', required=True)
    a = p.parse_args(); run(a.source, a.output)
