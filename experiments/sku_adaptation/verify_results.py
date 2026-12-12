"""Recompute the selected candidate's metrics and export an evidence report."""
import argparse
import json
import math
from pathlib import Path

from shelf_audit.sku_projection import select_validation_candidate
from shelf_audit.sku_retrieval import SKUGallery, calibrate_rejection, file_sha, retrieval_metrics


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def compare(actual, expected, label):
    if set(actual) != set(expected):
        raise ValueError(f'{label}: metric keys differ')
    for key, value in actual.items():
        saved = expected[key]
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if not math.isclose(value, saved, rel_tol=1e-8, abs_tol=1e-8):
                raise ValueError(f'{label}: {key} differs')
        elif value != saved:
            raise ValueError(f'{label}: {key} differs')


def verify(artifacts, baseline, output):
    import numpy as np
    artifacts, baseline, output = map(Path, (artifacts, baseline, output))
    result = read(artifacts/'results.json')
    manifest = read(artifacts/'data_manifest.json')
    original = read(baseline/'data_manifest.json')
    protocol = read(artifacts/'protocol.json')
    selection = read(artifacts/'selection.json')
    rows = read(artifacts/'validation_comparison.json')
    if result['status'] != 'completed':
        raise ValueError('Experiment did not complete')
    chosen = select_validation_candidate(rows, protocol['candidates'])
    if chosen != selection['selected'] or chosen != result['selected']:
        raise ValueError('Validation selection differs')
    for key in ('known', 'unknown_validation', 'unknown_test', 'validation', 'test'):
        if manifest[key] != original[key]:
            raise ValueError(f'Frozen {key} membership changed')
    if file_sha(baseline/'embeddings.npz') != result['frozen_test_sha256']:
        raise ValueError('Cached baseline embedding lineage changed')
    training = read(artifacts/'head_training.json')
    if set(training['classes']) != set(manifest['known']) or not training['frozen_base']:
        raise ValueError('Head training classes/base violate protocol')
    if any(r['split'] != 'train' for r in manifest['gallery']):
        raise ValueError('Reference gallery contains query data')
    expected_rows = sum(r['sku'] in manifest['known'] for r in manifest['gallery']) * 4
    if training['rows'] != expected_rows:
        raise ValueError('Head training row count differs')
    known = set(manifest['known'])
    opened, meta = SKUGallery.load(artifacts/'gallery_open', result['encoder_id'])
    closed, closed_meta = SKUGallery.load(artifacts/'gallery_closed', result['encoder_id'])
    if set(opened.classes) != known or len(closed.classes) != 200:
        raise ValueError('Selected catalog classes differ')
    allowed = {(r['image'], r['annotation_id'], r['sku']) for r in manifest['gallery']}
    for gallery, metadata in ((opened, meta), (closed, closed_meta)):
        for record, sku in zip(metadata['records'], gallery.skus):
            if record['split'] != 'train' or record['sku'] != sku or (
                    record['image'], record['annotation_id'], sku) not in allowed:
                raise ValueError('Selected reference provenance differs')
    cached = read(artifacts/'cached_query_source_hashes.json')
    old_hashes = read(baseline/'source_image_hashes.json')
    for split in ('validation', 'test'):
        for record in manifest[split]:
            key = f'{record["split"]}/{record["image"]}'
            if cached[key] != old_hashes[key]:
                raise ValueError('Cached query image lineage differs')
    with np.load(artifacts/'selected_embeddings.npz', allow_pickle=False) as values:
        queries = {key: values[key] for key in ('validation', 'test')}
    recomputed = {}
    test_ranks = None
    for split, vectors in queries.items():
        labels = [r['sku'] for r in manifest[split]]
        ranks = opened.rank(vectors)
        recomputed[f'open_{split}'] = retrieval_metrics(ranks, labels, known, meta['policy'])
        recomputed[f'closed_{split}'] = retrieval_metrics(closed.rank(vectors), labels, closed.classes)
        if split == 'validation':
            calibration = calibrate_rejection(ranks, labels, known)
            if calibration['policy'] != meta['policy'] or meta['policy'] != rows[chosen]['calibration']['policy']:
                raise ValueError('Selected validation policy does not reproduce')
        else:
            test_ranks = ranks
    for key, metrics in recomputed.items():
        compare(metrics, result[key], key)
    decisions = read(artifacts/'test_decisions.json')
    if len(decisions) != len(manifest['test']):
        raise ValueError('Decision count differs')
    counts = dict(accepted_known=0, correct_known=0, wrong_known=0, accepted_unknown=0)
    for record, rank, saved in zip(manifest['test'], test_ranks, decisions):
        if saved['true_sku'] != record['sku'] or saved['annotation_id'] != record['annotation_id']:
            raise ValueError('Decision ground truth differs')
        decision = SKUGallery.decide(rank, meta['policy'])
        if saved['sku'] != decision['sku'] or saved['reason'] != decision['reason']:
            raise ValueError('Saved test decision differs')
        if decision['sku'] is not None:
            if record['sku'] in known:
                counts['accepted_known'] += 1
                counts['correct_known' if decision['sku'] == record['sku'] else 'wrong_known'] += 1
            else:
                counts['accepted_unknown'] += 1
    checks = {'passed': True, 'selected': chosen, 'encoder_id': result['encoder_id'],
              'counts': counts, 'recomputed': recomputed,
              'scope': 'Selected full metrics/policy/decisions, candidate selection from saved validation rows, catalog and query lineage. All candidate embeddings are not exported.'}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(checks, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in checks.items() if k != 'recomputed'}, indent=2))
    return checks


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts', default='runs/sku-adaptation/artifacts')
    parser.add_argument('--baseline', default='runs/sku-retrieval/artifacts')
    parser.add_argument('--output', default='runs/sku-adaptation/verification.json')
    args = parser.parse_args()
    verify(args.artifacts, args.baseline, args.output)
