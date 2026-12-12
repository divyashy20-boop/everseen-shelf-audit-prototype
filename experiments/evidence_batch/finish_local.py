"""Serialize local GPU jobs after the capacity benchmark has completed."""
import time,subprocess,sys,os
from experiments.end_to_end.photo_video import ROOT
deadline=time.monotonic()+1200
while not (ROOT/'runs/evidence-batch-v1/streams/four/results.json').exists():
 if time.monotonic()>deadline:raise TimeoutError('GPU capacity benchmark did not finish; no competing job launched')
 time.sleep(5)
time.sleep(3)
for module,phase in [('blocker','train'),('cartons','run')]:
 with (ROOT/f'runs/evidence-batch-{module}.log').open('w') as log:
  result=subprocess.run([sys.executable,'-m',f'experiments.evidence_batch.{module}',phase],cwd=ROOT,stdout=log,stderr=log)
 print('FINISHED',module,result.returncode,flush=True)
 if result.returncode:raise RuntimeError(module+' failed; preserve diagnostic log')
