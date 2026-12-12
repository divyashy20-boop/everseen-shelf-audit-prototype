"""Recompute trace metrics; replace invalid first-frame recovery timer with observed successful inference."""
import json
import numpy as np
from experiments.end_to_end.photo_video import ROOT,read
OUT=ROOT/'runs/evidence-batch-v1/streams'
def main():
 results={}
 for name in ('single','four','four_idle','four_gallery64'):
  folder=OUT/name
  if not (folder/'results.json').exists():continue
  report=read(folder/'results.json');trace=[json.loads(x) for x in (folder/'trace.jsonl').read_text().splitlines()]
  for metric in ('service_ms','decode_to_result_ms'):
   values=[r[metric] for r in trace]
   if len(values)!=report[metric]['n'] or abs(float(np.percentile(values,95))-report[metric]['p95'])>1e-6:raise ValueError('Trace metric mismatch')
  for row in report['per_stream']:
   if row['processed']!=sum(r['stream']==row['id'] for r in trace):raise ValueError('Per-stream count mismatch')
   if row['processed']+row['missed_deadlines']!=row['scheduled_deadlines']:raise ValueError('Scheduled deadline accounting mismatch')
  recovery=None
  if name=='single':
   restart=report['disconnect']['restart_seconds']
   candidates=[r for r in trace if r['seconds']-r['decode_to_result_ms']/1000>=restart]
   if not candidates:raise ValueError('No new frame processed after restart')
   first=min(candidates,key=lambda r:r['seconds']);recovery=first['seconds']-restart
   (folder/'RECOVERY_ACCOUNTING_INVALID.md').write_text('Original first-frame recovery timer is invalid: it compared a pre-restart loop timestamp and old buffered decode counter. Raw artifact preserved. Use verification.json successful inference recovery: a newly decoded frame received after publisher restart must have a completed model result. No capture-to-result claim.\n')
  measured_seconds=max(report['active_test_seconds'],max(r['seconds'] for r in trace))
  results[name]={'trace_rows':len(trace),'requested_seconds':report['active_test_seconds'],'observed_window_seconds':measured_seconds,'per_stream_fps':[r['processed']/measured_seconds for r in report['per_stream']],
   'scheduled_completion_fraction':[r['processed']/r['scheduled_deadlines'] for r in report['per_stream']],
   'decode_to_result_p95_ms':report['decode_to_result_ms']['p95'],'service_p95_ms':report['service_ms']['p95'],
   'successful_inference_after_restart_seconds':recovery,'raw_first_frame_recovery_timer_valid':False if name=='single' else None,
   'target_fps_met_95_percent':all(r['processed']/r['scheduled_deadlines']>=.95 for r in report['per_stream']),
   'engineering_latency_gate_p95_1000ms_met':report['decode_to_result_ms']['p95']<=1000,
   'gpu_util_p95_percent':report['gpu_util_percent']['p95'],'max_gpu_memory_mib':report['gpu_memory_mib']['max']}
 evidence={'status':'PASS','scope':'Measured receiver-to-result and GPU metrics under Simulated loopback recorded-video RTSP workload; intentional supersession is not network packet loss','results':results,'real_live_camera_test_completed':False,'twelve_camera_capacity_supported':False}
 (OUT/'verification.json').write_text(json.dumps(evidence,indent=2));print(json.dumps(evidence,indent=2))
if __name__=='__main__':main()
