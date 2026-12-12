"""Capture nonce-bound browser checks from the isolated local server log."""
import argparse
import json
import re
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shelf_audit.demo_dashboard import verify_bundle, sha, write


def main(bundle, log, records_name='capture-records.json', report_name='ui-verification.json'):
    manifest = verify_bundle(bundle)
    records = json.loads((bundle/records_name).read_text(encoding='utf-8-sig'))
    callbacks = []
    for url in re.findall(r'GET (/__dashboard_qa__\?[^\s]+) HTTP/', log.read_text()):
        query = parse_qs(urlsplit(url).query)
        callbacks.append((query['nonce'][0], json.loads(query['payload'][0])))
    reports = []
    for record in records:
        matches = [payload for nonce, payload in callbacks if nonce == record['nonce']]
        if len(matches) != 1:
            raise ValueError('Exactly one nonce-bound callback required: '+record['name'])
        payload = matches[0]
        image = bundle/(record['name']+'.png')
        expected = record.get('expected_checks',29)
        passed = record['exit_code'] == 0 and payload['passed'] is True and not payload['failures'] and len(payload['checks']) == expected and all(c['passed'] for c in payload['checks']) and image.is_file()
        reports.append({**record, 'passed': passed, 'browser_result': payload,
                        'screenshot_sha256': sha(image) if image.exists() else None})
    report = {'passed': all(r['passed'] for r in reports), 'captures': reports,
              'checks_per_capture': sorted({r.get('expected_checks',29) for r in records}), 'isolated_qa_manifest_sha256': sha(bundle/'manifest.json'),
              'parent_manifest_sha256': manifest['parent_manifest_sha256'],
              'smoke_source_sha256': sha(Path(__file__).with_name('ui_smoke.js')),
              'capture_source_sha256': sha(Path(__file__)),
              'scope': 'Synthetic browser controls, source-media loading and responsive layout; no human labels, operational alerts or inference accuracy claims. Log callback 404 is expected.'}
    write(bundle/report_name, report)
    print(json.dumps({'passed': report['passed'], 'captures': [{k:r[k] for k in ('name','passed')} for r in reports],
                      'checks_per_capture': report['checks_per_capture']}, indent=2))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=Path('runs/demo-dashboard-qa-v2'))
    parser.add_argument('--log', type=Path, default=Path('runs/demo-dashboard-qa-v2.server.stderr.log'))
    parser.add_argument('--records', default='capture-records.json')
    parser.add_argument('--report', default='ui-verification.json')
    args = parser.parse_args()
    if any(Path(name).name != name for name in (args.records, args.report)):
        raise ValueError('Local QA filenames required')
    main(args.bundle, args.log, args.records, args.report)
