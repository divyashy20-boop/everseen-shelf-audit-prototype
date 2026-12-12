"""Reproducible original-CSV research subset; never silently repair JPEGs or eval labels."""
import hashlib
import json
from pathlib import Path
import random
import shutil

from .label_audit import scan_csv, clip_xyxy


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def prepare_original_subset(source, output, policy, frozen_test, known_hashes=None,
                            train_count=512, valid_count=64, seed=42):
    from PIL import Image
    source, output = Path(source), Path(output)
    if output.exists():
        raise ValueError('Output must be new: existing subsets cannot be silently overwritten')
    if train_count <= 0 or valid_count <= 0 or not frozen_test:
        raise ValueError('Positive subset sizes and a frozen test set are required')
    known_hashes = dict(known_hashes or {})
    for name, value in frozen_test.items():
        if name in known_hashes and known_hashes[name] != value:
            raise ValueError('Frozen test hash conflicts with the audited original')
        known_hashes[name] = value
    hashes = {}
    for split in ('train', 'val', 'test'):
        path = source/'annotations'/f'annotations_{split}.csv'
        hashes[split] = digest(path)
        if hashes[split] != policy['csv_sha256'][split]:
            raise ValueError(f'Original CSV checksum mismatch: {split}')
    manifest = {'schema_version': 2, 'seed': seed, 'usage': 'academic/non-commercial research',
                'source': 'lordrovks/sku110k-fixed', 'csv_sha256': hashes,
                'image_lineage': 'Original-format mirror. Previously audited image hashes checked where available; '
                                 'new image hashes recorded, not independently verified against the source archive.',
                'training_boundary_policy': 'corner clip; quarantine entire image if retained area <0.90',
                'evaluation_geometry': 'untouched original CSV coordinates',
                'splits': {}, 'exclusions': []}
    output.mkdir(parents=True)
    all_hashes, corrections = {}, []
    for split, count, dest in [('train', train_count, 'train'), ('val', valid_count, 'valid'),
                               ('test', len(frozen_test), 'test')]:
        if split == 'test':
            candidates = list(frozen_test)
        else:
            candidates = sorted(p.name for p in (source/'images').glob(f'{split}_*.jpg'))
            random.Random(seed).shuffle(candidates)
        if any(Path(n).name != n or not n.startswith(split+'_') for n in candidates):
            raise ValueError('Unsafe or cross-split image name')
        rows, totals = scan_csv(source/'annotations'/f'annotations_{split}.csv', set(candidates))
        folder = output/dest
        folder.mkdir()
        coco = {'info': {'description': 'PS1 original-label bounded research subset'},
                'licenses': [], 'images': [], 'annotations': [],
                'categories': [{'id': 1, 'name': 'product', 'supercategory': 'product'}]}
        records = []
        for name in candidates:
            pending = []
            try:
                labels = rows.get(name)
                if not labels:
                    raise ValueError('Missing original annotations')
                path = source/'images'/name
                sha = digest(path)
                if name in known_hashes and sha != known_hashes[name]:
                    raise ValueError('Previously audited original image checksum mismatch')
                if sha in all_hashes:
                    raise ValueError(f'Exact duplicate image of {all_hashes[sha]}')
                with Image.open(path) as image:
                    image.load()  # Full decode, no truncated-image opt-in and no re-encoding.
                    width, height = image.size
                if any((r['width'], r['height']) != (width, height) for r in labels):
                    raise ValueError('Image dimensions differ from original CSV')
                boxes = []
                for index, row in enumerate(labels):
                    checked = clip_xyxy(row['xyxy'], width, height)
                    if split == 'train':
                        if checked['visible_area_fraction'] < .90:
                            raise ValueError(f'Box {index} retains <0.90 area; review required')
                        if checked['changed']:
                            pending.append({'image': name, 'box_index': index, **checked})
                        boxes.append(checked['clipped_xyxy'])
                    else:
                        boxes.append(list(row['xyxy']))
            except (ValueError, OSError) as error:
                manifest['exclusions'].append({'split': split, 'file': name, 'reason': str(error)})
                if split == 'test':
                    raise ValueError(f'Frozen test cannot be replaced: {name}: {error}') from error
                continue
            image_id = len(records)+1
            coco['images'].append({'id': image_id, 'file_name': name, 'width': width, 'height': height})
            for x1, y1, x2, y2 in boxes:
                coco['annotations'].append({'id': len(coco['annotations'])+1, 'image_id': image_id,
                                            'category_id': 1, 'bbox': [x1,y1,x2-x1,y2-y1],
                                            'area': (x2-x1)*(y2-y1), 'iscrowd': 0})
            shutil.copy2(path, folder/name)
            all_hashes[sha] = f'{split}/{name}'
            corrections.extend(pending)
            records.append({'file': name, 'sha256': sha, 'objects': len(boxes),
                            'source_archive_hash_verified': name in known_hashes})
            if len(records) == count:
                break
        if len(records) != count:
            raise ValueError(f'Insufficient valid images in {split}: {len(records)}/{count}')
        annotation_path = folder/'_annotations.coco.json'
        annotation_path.write_text(json.dumps(coco), encoding='utf-8')
        manifest['splits'][split] = {'images': len(records), 'objects': len(coco['annotations']),
                                    'records': records, 'annotations_sha256': digest(annotation_path),
                                    'original_csv_totals': totals}
        print('SUBSET_READY', split, len(records), len(coco['annotations']), flush=True)
    manifest['training_corrections'] = len(corrections)
    (output/'corrections.jsonl').write_text(''.join(json.dumps(c)+'\n' for c in corrections), encoding='utf-8')
    (output/'data_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest
