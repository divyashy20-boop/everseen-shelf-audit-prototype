"""Exercise the real evaluator with tampered ground truth; rejection must precede model loading."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parents[2]
output=root/'runs/resolution-comparison/annotation-guard'
output.mkdir(parents=True,exist_ok=True)
original=root/'runs/label-audit/canonical-test/test_annotations.coco.json'
manifest=json.loads((root/'runs/detector-smoke-v3/artifacts/data_manifest.json').read_text())
manifest['splits']['test']['annotations_sha256']=hashlib.sha256(original.read_bytes()).hexdigest()
(output/'data_manifest.json').write_text(json.dumps(manifest))
tampered=json.loads(original.read_text())
tampered['annotations'][0]['bbox'][0]+=1
(output/'test_annotations.coco.json').write_text(json.dumps(tampered))
result=subprocess.run([sys.executable,'-m','experiments.detector_smoke.evaluate_checkpoint',
                       '--artifacts',str(output),'--images',str(root/'runs/label-audit/canonical-test/images'),
                       '--output',str(output/'unexpected-results')],capture_output=True,text=True,cwd=root)
passed=result.returncode!=0 and 'Test annotation checksum differs' in result.stderr
report={'passed':passed,'returncode':result.returncode,'expected_failure':'Test annotation checksum differs',
        'failure_tail':result.stderr[-1200:],
        'model_weights_present':(output/'detector_research.pth').exists(),
        'results_created':(output/'unexpected-results/results.json').exists()}
(output/'guard_result.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
if not passed or report['results_created']: raise SystemExit('Annotation guard failed')
