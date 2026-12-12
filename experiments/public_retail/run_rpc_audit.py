"""Fresh frozen inference on three existing author-annotated public RPC test examples."""
import argparse
from collections import Counter
import json
from pathlib import Path
from PIL import Image
from shelf_audit.audit_session import DurableAuditSession
from shelf_audit.domain import iou
from shelf_audit.sku_projection import load_sku_encoder
from shelf_audit.sku_retrieval import SKUGallery, file_sha
from shelf_audit.image_postprocess import load_postprocess_policy
from shelf_audit.vision import RFDETRDetector
from shelf_audit.image_pipeline import ImagePipeline


def run(output):
    output = Path(output)
    if output.exists(): raise ValueError('Use fresh output')
    output.mkdir(parents=True)
    base = Path('runs/fresh-adaptive/artifacts')
    examples = json.loads((base / 'examples.json').read_text())
    checkpoint = 'runs/resolution-comparison/artifacts/detector_research.pth'
    post = 'runs/image-postprocess/selection.json'
    encoder = load_sku_encoder('runs/sku-adaptation/artifacts/encoder', 'cuda')
    gallery, meta = SKUGallery.load('runs/sku-adaptation/artifacts/gallery_open', encoder.encoder_id)
    policy = load_postprocess_policy(post, file_sha(checkpoint), encoder.encoder_id, meta['sha256'], .2)
    detector = RFDETRDetector(checkpoint, 'runs/resolution-comparison/artifacts/checkpoint.json', .2, 'cuda')
    pipeline = ImagePipeline(detector, encoder, gallery, meta['policy'], device='cuda', postprocess=policy)
    pins = {'checkpoint_sha256': file_sha(checkpoint), 'encoder_id': encoder.encoder_id,
            'gallery_sha256': meta['sha256'], 'postprocess_sha256': file_sha(post), 'detector_threshold': .2}
    reports = []
    for item in examples:
        if item['scene']['split'] != 'test': continue
        source = base / 'examples' / item['file']
        if file_sha(source) != item['sha256']: raise ValueError('Image checksum mismatch')
        image = Image.open(source).convert('RGB')
        result = pipeline.predict(image)
        config = {'scope': 'research', 'store_id': 'public-rpc', 'camera_id': item['file'],
                  'planogram_version': 'no-store-planogram', 'timeline_id': item['sha256'],
                  'catalog_binding': {'runtime_pins': pins, 'namespace': 'rpc', 'gallery_skus': gallery.classes,
                                      'evidence': {'dataset': 'RPC', 'gallery_metadata_sha256': file_sha('runs/sku-adaptation/artifacts/gallery_open/gallery.json'),
                                                   'image_manifest_sha256': file_sha(base / 'examples.json')}},
                  'zones': [{'id': 'checkout', 'kind': 'MISC', 'bbox': [0, 0, 1, 1], 'ordered': False}]}
        session = DurableAuditSession(output / 'audit.sqlite', config, pins)
        try:
            decision = session.process('static-photo', 0, result['predictions'], {'checkout': None}, pins)
        finally: session.close()
        candidates = sorted(result['predictions'], key=lambda p: -p['confidence'])
        remaining = set(range(len(item['scene']['truth'])))
        pairs = []
        for p in candidates:
            eligible = [(iou(p['bbox'], item['scene']['truth'][i]['bbox']), i) for i in remaining]
            overlap, idx = max(eligible, default=(0, -1))
            if overlap >= .5:
                remaining.remove(idx)
                truth = item['scene']['truth'][idx]['sku']
            else: truth = None
            pairs.append({'sku': p['sku'], 'truth_sku_at_iou_05': truth,
                          'iou': overlap, 'correct_identity': p['sku'] is not None and p['sku'] == truth})
        accepted = sum(p['sku'] is not None for p in pairs)
        correct = sum(p['correct_identity'] for p in pairs)
        report = {'image': item['file'], 'image_sha256': item['sha256'], 'truth_count': len(item['scene']['truth']),
                  'boxes': len(pairs), 'accepted': accepted, 'correct_at_iou_05': correct,
                  'accepted_precision_at_iou_05': correct / accepted if accepted else None,
                  'correct_identity_recall_all_truth': correct / len(item['scene']['truth']),
                  'accepted_sku_hypotheses': dict(Counter(p['sku'] for p in pairs if p['sku'] is not None)),
                  'matching': pairs, 'pipeline_ms': result['timing']['pipeline_ms'],
                  'research_audit': decision, 'model_pins': pins}
        folder = output / item['file'].removesuffix('.jpg'); folder.mkdir()
        (folder / 'pipeline.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        (folder / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
        (folder / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        reports.append(report)
        print(item['file'], accepted, correct, 'held visibility', flush=True)
    summary = {'images': len(reports), 'boxes': sum(r['boxes'] for r in reports),
               'accepted': sum(r['accepted'] for r in reports), 'correct_at_iou_05': sum(r['correct_at_iou_05'] for r in reports),
               'truth_products': sum(r['truth_count'] for r in reports),
               'source_manifest_sha256': file_sha(base / 'examples.json'),
               'model_pins': pins, 'source_code_sha256': file_sha(__file__),
               'audit_source_code_sha256': file_sha('shelf_audit/audit_session.py'),
               'operational_alerts': False, 'research_task_events': 0,
               'scope': 'Three previously used RPC test images; regression check, not new held-out accuracy. Checkout scenes without shelf planogram/clear evidence: all audit decisions held.'}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--output', required=True)
    a = p.parse_args(); run(a.output)
