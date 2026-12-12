"""Exercise the real evaluator's rejection of an altered test membership, before model loading."""
import json
from pathlib import Path
import subprocess
import sys

root=Path('runs/label-audit')
manifest=json.loads((root/'canonical-test/image_manifest.json').read_text())
manifest['files'].pop(next(iter(manifest['files'])))
bad=root/'negative-membership-manifest.json'
bad.write_text(json.dumps(manifest),encoding='utf-8')
output=root/'negative-membership-check'
result=subprocess.run([sys.executable,'-m','experiments.detector_smoke.evaluate_checkpoint',
                       '--artifacts','runs/detector-smoke-v3/artifacts',
                       '--annotations',str(root/'canonical-test/test_annotations.coco.json'),
                       '--images',str(root/'canonical-test/images'),'--image-manifest',str(bad),
                       '--output',str(output)],capture_output=True,text=True,timeout=60)
expected='Alternate image manifest changes the fixed test membership'
if result.returncode==0 or expected not in result.stderr or (output/'results.json').exists():
    raise AssertionError('Evaluator did not reject altered membership as expected')
report={'status':'passed','check':'missing test photo rejected before model load',
        'return_code':result.returncode,'expected_error':expected,'successful_results_written':False}
(root/'membership-guard-check.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
