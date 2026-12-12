"""Actual loopback RTSP + GPU inference; recorded-source load simulation, not live-camera proof."""
import argparse,json,time,subprocess,threading,sys,hashlib,zipfile,io
from pathlib import Path
from fractions import Fraction
import av,numpy as np
from experiments.end_to_end.photo_video import ROOT,MODEL_PATHS,read,file_sha
OUT=ROOT/'runs/evidence-batch-v1/streams'
URL='https://github.com/bluenviron/mediamtx/releases/download/v1.21.2/mediamtx_v1.21.2_windows_amd64.zip'
SHA='a84224f5a490855684e62ba6fb71e80ea2a5e16aed61883bb58380290e93e467'
def save(path,data):path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
def publisher(source,url):
 # PyAV sends actual H264/RTP over TCP to a loopback RTSP server.
 with av.open(str(source)) as c: first=next(c.decode(video=0))
 scale=min(1,640/max(first.width,first.height));w=int(first.width*scale)//2*2;h=int(first.height*scale)//2*2
 with av.open(url,'w',format='rtsp',options={'rtsp_transport':'tcp'}) as output:
  stream=output.add_stream('libx264',rate=15);stream.width=w;stream.height=h;stream.pix_fmt='yuv420p';stream.time_base=Fraction(1,15)
  stream.options={'preset':'ultrafast','tune':'zerolatency','crf':'23','g':'15'}
  start=time.perf_counter();seq=0
  while True:
   with av.open(str(source)) as c:
    next_pts=0.
    for frame in c.decode(video=0):
     t=float(frame.pts*frame.time_base)
     if t+1e-6<next_pts:continue
     next_pts+=1/15
     remaining=start+seq/15-time.perf_counter()
     if remaining>0:time.sleep(remaining)
     resized=frame.reformat(width=w,height=h,format='yuv420p');resized.pts=seq;resized.time_base=Fraction(1,15)
     for packet in stream.encode(resized):output.mux(packet)
     seq+=1
def setup():
 import requests
 tools=OUT/'tools';tools.mkdir(parents=True,exist_ok=True)
 archive=tools/'mediamtx.zip'
 if not archive.exists():
  response=requests.get(URL,timeout=120);response.raise_for_status();payload=response.content
  if hashlib.sha256(payload).hexdigest()!=SHA:raise ValueError('Release digest mismatch')
  archive.write_bytes(payload)
 if file_sha(archive)!=SHA:raise ValueError('Server archive changed')
 with zipfile.ZipFile(archive) as z:
  (tools/'mediamtx.exe').write_bytes(z.read('mediamtx.exe'))
 config=tools/'local.yml'
 config.write_text('logLevel: warn\nrtsp: yes\nrtspAddress: 127.0.0.1:8854\nrtspTransports: [tcp]\nrtmp: no\nhls: no\nwebrtc: no\nsrt: no\nmoq: no\napi: no\nmetrics: no\npprof: no\nplayback: no\npaths:\n  all_others:\n',encoding='utf-8')
 return tools/'mediamtx.exe',config
class Receiver:
 def __init__(self,url):
  self.url=url;self.lock=threading.Lock();self.latest=None;self.stop=threading.Event();self.decoded=0;self.errors=[];self.connections=[];self.connection_first_frames=[];self.consumed=0;self.superseded=0
  self.thread=threading.Thread(target=self.run,daemon=True);self.thread.start()
 def run(self):
  while not self.stop.is_set():
   try:
    with av.open(self.url,options={'rtsp_transport':'tcp','fflags':'nobuffer','flags':'low_delay'},timeout=(3,3)) as c:
     self.connections.append(time.perf_counter())
     first=True
     for frame in c.decode(video=0):
      if self.stop.is_set():return
      stamp=time.perf_counter();image=frame.to_image().convert('RGB')
      with self.lock:
       if first:self.connection_first_frames.append(stamp);first=False
       self.superseded+=self.latest is not None;self.decoded+=1;self.latest=(image,stamp,self.decoded)
   except Exception as e:
    self.errors.append({'time':time.perf_counter(),'error':str(e)[:180]});self.stop.wait(.25)
 def take(self):
  with self.lock:
   item=self.latest;self.latest=None
   if item:self.consumed+=1
   return item
def stats(values):
 return {'n':len(values),'median':float(np.median(values)) if values else None,'p95':float(np.percentile(values,95)) if values else None,'max':max(values) if values else None}
def bench(pipeline,sources,name,seconds,hz,disconnect=None):
 target=OUT/name;target.mkdir();hidden=getattr(subprocess,'CREATE_NO_WINDOW',0)
 logs=[];pub=[];receivers=[];samples=[];util=[];stop=threading.Event()
 def launch(i):
  f=(target/f'publisher-{i}-{len(logs)}.log').open('w');logs.append(f)
  return subprocess.Popen([sys.executable,'-m','experiments.evidence_batch.stream_test','--publish',str(sources[i]),'--url',f'rtsp://127.0.0.1:8854/{name}-{i}'],stdout=f,stderr=f,creationflags=hidden)
 def gpu_monitor():
  while not stop.is_set():
   r=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,creationflags=hidden)
   try:util.append({'time':time.perf_counter(),'values':[float(x) for x in r.stdout.strip().split(',')]})
   except ValueError:pass
   stop.wait(1)
 for i in range(len(sources)):pub.append(launch(i));receivers.append(Receiver(f'rtsp://127.0.0.1:8854/{name}-{i}'))
 time.sleep(3);start=time.perf_counter();end=start+seconds;due=[start]*len(sources);deadlines=[0]*len(sources);missed=[0]*len(sources);dis=None;restart=None;recovered=None;oldseq=None
 monitor=threading.Thread(target=gpu_monitor,daemon=True);monitor.start()
 try:
  with (target/'trace.jsonl').open('w') as trace:
   while time.perf_counter()<end:
    now=time.perf_counter()
    if disconnect and dis is None and now-start>=disconnect[0]:
     pub[0].terminate();pub[0].wait(timeout=10);oldseq=receivers[0].decoded;dis=time.perf_counter()
     with receivers[0].lock:receivers[0].latest=None
    if dis is not None and restart is None and now-dis>=disconnect[1]:pub[0]=launch(0);restart=time.perf_counter()
    if restart and recovered is None:
     fresh_connection_frames=[t for t in receivers[0].connection_first_frames if t>=restart]
     if fresh_connection_frames:recovered=min(fresh_connection_frames)
    worked=False
    for i,receiver in enumerate(receivers):
     now=time.perf_counter()
     if now<due[i]:continue
     slots=int((now-due[i])*hz)+1;deadlines[i]+=slots;missed[i]+=slots-1;due[i]+=slots/hz
     item=receiver.take()
     if not item:missed[i]+=1;continue
     image,decoded_at,seq=item
     if now-decoded_at>1.:missed[i]+=1;continue
     result=pipeline.predict(image);finished=time.perf_counter()
     row={'stream':i,'decode_sequence':seq,'seconds':finished-start,'decode_to_result_ms':(finished-decoded_at)*1000,'service_ms':(finished-now)*1000,'model':result['timing'],'products':len(result['predictions'])}
     samples.append(row);trace.write(json.dumps(row)+'\n');trace.flush();worked=True
    if not worked:time.sleep(.005)
    if int(time.perf_counter()-start)//30>getattr(bench,'progress',-1):
     bench.progress=int(time.perf_counter()-start)//30;print('STREAM_PROGRESS',name,round(time.perf_counter()-start),len(samples),flush=True)
 finally:
  stop.set();monitor.join(timeout=5)
  for r in receivers:r.stop.set()
  for p in pub:
   if p.poll() is None:p.terminate();p.wait(timeout=10)
  for r in receivers:r.thread.join(timeout=6)
  for f in logs:f.close()
 elapsed=time.perf_counter()-start
 summary={'claim':'Measured hardware/network metrics under Simulated recorded-source loopback RTSP workload; no real-camera live test or store capacity proof',
 'duration_requested_seconds':seconds,'active_test_seconds':seconds,'cleanup_inclusive_seconds':elapsed,'streams':len(sources),'decode_target_fps':15,'inference_target_fps_per_stream':hz,
 'service_ms':stats([r['service_ms'] for r in samples]),'decode_to_result_ms':stats([r['decode_to_result_ms'] for r in samples]),
 'gpu_util_percent':stats([r['values'][0] for r in util]),'gpu_memory_mib':stats([r['values'][1] for r in util]),
 'per_stream':[{'id':i,'processed':sum(x['stream']==i for x in samples),'decoded':r.decoded,'superseded_latest_frames':r.superseded,'scheduled_deadlines':deadlines[i],'missed_deadlines':missed[i],'connections':len(r.connections),'connection_first_frames':r.connection_first_frames,'errors':r.errors,'service_ms':stats([x['service_ms'] for x in samples if x['stream']==i]),'decode_to_result_ms':stats([x['decode_to_result_ms'] for x in samples if x['stream']==i])} for i,r in enumerate(receivers)],
 'disconnect':{'requested':disconnect,'started_seconds':dis-start if dis else None,'restart_seconds':restart-start if restart else None,'recovery_after_restart_seconds':recovered-restart if recovered else None},
 'transport_latency_from_camera':None,'network_packet_loss_rate':None,'real_camera_test':False,'twelve_camera_claim_supported':False,
 'dropped_frames_definition':'Superseded frames are intentional latest-frame replacement, not packet loss. Missed scheduled deadlines are reported separately; no stale frame older than1s inferred.'}
 save(target/'gpu-samples.json',util);save(target/'results.json',summary);print('STREAM_COMPLETE',name,json.dumps(summary),flush=True);bench.progress=-1
def run():
 if (OUT/'protocol.json').exists():raise ValueError('Fresh output required')
 OUT.mkdir(parents=True,exist_ok=True)
 sources=[ROOT/p for p in ['runs/physical-lifecycle-sources-v1/mart/original.mp4','runs/fixed-video-candidate-v1/source.mp4','runs/physical-restock-source-v1/episode-000.mp4','runs/video-source/1_1_crop.mp4']]
 save(OUT/'protocol.json',{'scope':__doc__,'single_stream':{'seconds':600,'infer_hz':.5,'disconnect_at':180,'outage_seconds':10},'four_stream':{'seconds':180,'infer_hz':2},'sources':{str(p.relative_to(ROOT)):file_sha(p) for p in sources},'code_sha256':file_sha(Path(__file__)),'server_release_sha256':SHA,'no_operational_alerts':True,'latency_origin':'receiver frame decode completion; no capture-to-network timestamp claim'})
 executable,config=setup();hidden=getattr(subprocess,'CREATE_NO_WINDOW',0)
 log=(OUT/'server.log').open('w');server=subprocess.Popen([str(executable),str(config)],stdout=log,stderr=log,creationflags=hidden)
 try:
  time.sleep(2)
  if server.poll() is not None:raise RuntimeError('RTSP server failed; inspect server.log')
  from shelf_audit.vision import RFDETRDetector
  from shelf_audit.sku_projection import load_sku_encoder
  from shelf_audit.sku_retrieval import SKUGallery
  from shelf_audit.image_pipeline import ImagePipeline
  encoder=load_sku_encoder(MODEL_PATHS['encoder']);gallery,meta=SKUGallery.load(MODEL_PATHS['gallery'],encoder.encoder_id)
  detector=RFDETRDetector(MODEL_PATHS['checkpoint'],MODEL_PATHS['metadata'],.2)
  pipeline=ImagePipeline(detector,encoder,gallery,meta['policy'],postprocess=read(MODEL_PATHS['postprocess']))
  from PIL import Image
  pipeline.predict(Image.open(ROOT/'runs/fresh-adaptive/artifacts/examples/test_easy.jpg'))
  bench(pipeline,sources[:1],'single',600,.5,(180,10));bench(pipeline,sources,'four',180,2)
 finally:
  if server.poll() is None:server.terminate();server.wait(timeout=10)
  log.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--publish');p.add_argument('--url');a=p.parse_args()
 if a.publish:publisher(Path(a.publish),a.url)
 else:run()
