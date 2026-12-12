"""Offline detector coverage audit from already consumed labelled shelf outputs.

No new model calls, threshold selection, training or fresh-accuracy claims.
"""
from pathlib import Path
from collections import Counter
from experiments.end_to_end.photo_video import ROOT, read, save, file_sha
from shelf_audit.image_evaluation import match_predictions
from shelf_audit.research_box_diagnostics import box_diagnostics

OUT = ROOT / 'runs/perception-readiness-20261009'


def run():
    if OUT.exists():
        raise ValueError('Preserve previous audit')
    OUT.mkdir()
    scores = sorted((ROOT / 'runs/hitl-detector-trial-v2/scoring-v2/scores/evaluation/baseline').glob('*.json'))
    gp = [ROOT / 'runs/gp180-neural-v1' / case / 'report.json' for case in ('s2_9', 's4_46')]
    inputs = scores + gp
    assert len(scores) == 7 and all(path.is_file() for path in inputs)
    save(OUT / 'plan.json', {'inputs': {p.relative_to(ROOT).as_posix(): file_sha(p) for p in inputs},
        'harness_sha256': file_sha(Path(__file__)),
        'method': 'Replay fixed IoU .5 matching at existing detection floor .2 and existing audit confidence floor .5; keep all author rows. No new operating-point selection.',
        'scope': 'Descriptive audit of consumed outputs. GP labels are nonexhaustive; HITL final contains a duplicate visual group. Not a new benchmark.'})
    rows = []
    for path in inputs:
        value = read(path)
        if path in scores:
            truth, predictions = value['truth'], value['predictions']
            name = 'hitl:' + value['name']
            group = 'hitl:' + str(value['group'])
        else:
            truth = value['truth']
            pipeline = path.with_name('pipeline.json')
            predictions = read(pipeline)['predictions']
            name, group = 'gp180:' + value['case'], 'gp180:' + value['case']
        at_floor, missed_floor = match_predictions(predictions, truth, .2, .5)
        at_audit, missed_audit = match_predictions(predictions, truth, .5, .5)
        fragment = box_diagnostics(predictions, truth)
        categories = Counter()
        diagnostic_rows = []
        for i in missed_audit:
            item = fragment[i]
            if i not in missed_floor:
                reason = 'lost_at_existing_audit_confidence_floor'
            elif item['fragmentation_candidate']:
                reason = 'geometric_fragment_candidate'
            elif item['best_iou'] >= .1:
                reason = 'overlap_without_full_box_match'
            else:
                reason = 'no_meaningful_label_overlap'
            categories[reason] += 1
            diagnostic_rows.append({'truth_index': i, 'annotation_id': truth[i]['annotation_id'],
                'reason': reason, 'best_iou': item['best_iou'],
                'partial_pairs': item['disjoint_partial_pairs']})
        rows.append({'name': name, 'visual_group': group, 'truth': len(truth),
            'boxes_at_detection_floor': len(at_floor), 'matched_at_detection_floor': len(truth)-len(missed_floor),
            'boxes_at_audit_floor': len(at_audit), 'matched_at_audit_floor': len(truth)-len(missed_audit),
            'misses_at_audit_floor': dict(categories), 'missed_rows': diagnostic_rows,
            'scope': 'Box-only upper bound; SKU/zone/visibility/temporal gates can reject further.'})
    aggregates = {}
    for family in ('hitl', 'gp180'):
        selected = [r for r in rows if r['name'].startswith(family + ':')]
        denominator = sum(r['truth'] for r in selected)
        matched_floor = sum(r['matched_at_detection_floor'] for r in selected)
        matched_audit = sum(r['matched_at_audit_floor'] for r in selected)
        categories = Counter()
        for r in selected:
            categories.update(r['misses_at_audit_floor'])
        assert sum(categories.values()) == denominator-matched_audit
        aggregates[family] = {'photos': len(selected), 'visual_groups': len({r['visual_group'] for r in selected}),
            'author_rows': denominator, 'matched_at_detection_floor': matched_floor,
            'matched_at_audit_floor': matched_audit, 'recall_at_detection_floor': matched_floor/denominator,
            'box_only_recall_at_audit_floor': matched_audit/denominator,
            'miss_categories_at_audit_floor': dict(categories)}
    save(OUT / 'coverage.json', {'aggregates': aggregates, 'scenes': rows,
        'gpu_calls': 0, 'thresholds_changed': False,
        'decision': 'Keep confidence/coverage holds. Do not lower the .5 audit floor based on consumed outcomes. Make persistent camera-geometry holds actionable as separate review tasks; inventory remains untrusted.',
        'limits': 'Snapshot label recall is not physical inventory count or alert accuracy. No missing-package ground truth was invented from absent predictions.'})
    print(aggregates)


if __name__ == '__main__':
    run()
