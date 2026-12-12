"""Confirm the newly exported test has exactly the previous original-label targets."""
from collections import Counter
import json
from pathlib import Path
from shelf_audit.original_data import digest


def targets(path):
    coco=json.loads(path.read_text())
    names={image['id']:image['file_name'] for image in coco['images']}
    sizes=Counter((image['file_name'],image['width'],image['height']) for image in coco['images'])
    boxes=Counter((names[a['image_id']],a['category_id'],tuple(a['bbox']),a['area'],a.get('iscrowd',0)) for a in coco['annotations'])
    return sizes,boxes


if __name__=='__main__':
    root=Path(__file__).resolve().parents[2]
    baseline=root/'runs/label-audit/canonical-test/test_annotations.coco.json'
    candidate=root/'runs/resolution-comparison/artifacts/test_annotations.coco.json'
    original_sizes,original_boxes=targets(baseline)
    new_sizes,new_boxes=targets(candidate)
    result={'baseline_sha256':digest(baseline),'candidate_sha256':digest(candidate),
            'images_and_dimensions_match':original_sizes==new_sizes,'original_boxes_match':original_boxes==new_boxes,
            'images':sum(original_sizes.values()),'annotations':sum(original_boxes.values()),
            'missing_boxes':sum((original_boxes-new_boxes).values()),'extra_boxes':sum((new_boxes-original_boxes).values())}
    path=root/'runs/resolution-comparison/frozen-target-check.json'
    path.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
    if not all((result['images_and_dimensions_match'],result['original_boxes_match'])):
        raise SystemExit('New test geometry or membership differs; do not evaluate')
