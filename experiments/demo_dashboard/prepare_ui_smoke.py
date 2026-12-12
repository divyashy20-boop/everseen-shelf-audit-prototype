"""Create an isolated dashboard copy for programmatic browser QA."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shelf_audit.demo_dashboard import verify_bundle, sha, write


def main(source, output):
    manifest = verify_bundle(source)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Preserve existing QA evidence; choose a fresh folder')
    output.mkdir(parents=True, exist_ok=True)
    for name in manifest['files_sha256']:
        target = output/name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((source/name).read_bytes())
    page = output/'index.html'
    page.write_text(page.read_text(encoding='utf-8').replace('</body>', '<script src="assets/ui-smoke.js"></script></body>'), encoding='utf-8')
    (output/'assets/ui-smoke.js').write_bytes(Path(__file__).with_name('ui_smoke.js').read_bytes())
    manifest['files_sha256'] = {str(p.relative_to(output)).replace('\\','/'):sha(p) for p in output.rglob('*') if p.is_file()}
    manifest['scope'] = 'Isolated synthetic browser QA; same evidence, no real task changes or human labels'
    manifest['parent_manifest_sha256'] = sha(source/'manifest.json')
    write(output/'manifest.json', manifest)
    verify_bundle(output)
    print(json.dumps({'qa_bundle':str(output.resolve()),'parent_preserved':True}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('runs/demo-dashboard'))
    parser.add_argument('--output', type=Path, default=Path('runs/demo-dashboard-qa'))
    args = parser.parse_args()
    main(args.source, args.output)
