import importlib.util,json,tempfile,threading,time,unittest
from pathlib import Path
from fractions import Fraction
from shelf_audit.video_monitor import VideoFrame,LatestSlot,BasicFrameGate,VideoCoordinator
from shelf_audit.video_runner import VisibilityTimeline

def quality(motion=0): return {'motion':motion,'basic_valid':True,'reasons':[]}
class Gate:
 def measure(self,image): return image

def frame(sequence,timestamp,visible_motion=0): return VideoFrame(sequence,timestamp,100+timestamp,quality(visible_motion))

class VideoGuardTests(unittest.TestCase):
 def test_latest_slot_replaces_pending_and_drains_normal_eof(self):
  slot=LatestSlot(); slot.publish('old'); slot.publish('new'); slot.close()
  self.assertEqual(slot.take(),'new'); self.assertIsNone(slot.take())
  self.assertEqual(slot.stats(),{'published':2,'replaced':1,'consumed':1,'terminal_discarded':0,'max_pending':1})
  with self.assertRaises(RuntimeError): slot.publish('later')
 def test_decode_error_discards_pending_instead_of_treating_it_as_empty_shelf(self):
  slot=LatestSlot(); slot.publish('nottrusted'); slot.close(ValueError('bad codec'))
  with self.assertRaisesRegex(RuntimeError,'producer failed'): slot.take()
  self.assertEqual(slot.stats()['terminal_discarded'],1)
 def test_visibility_is_unknown_by_default_and_absent_predictions_cannot_audit(self):
  c=VideoCoordinator(gate=Gate()); _,job=c.observe(frame(0,0))
  self.assertIn('visibility_unknown',c.complete(job,[],100.1)['held_reasons'])
  c=VideoCoordinator(gate=Gate()); _,job=c.observe(frame(0,0),True)
  with self.assertRaisesRegex(ValueError,'explicit predictions'): c.complete(job,None,100.1,on_audit=lambda *a:None)
 def test_interaction_during_inference_rejects_old_stable_result(self):
  c=VideoCoordinator(gate=Gate()); _,job=c.observe(frame(0,0),True)
  c.observe(frame(1,.1,.2),True); calls=[]
  result=c.complete(job,[],100.2,on_audit=lambda *a:calls.append(a))
  self.assertIn('stream_changed_during_inference',result['held_reasons']); self.assertFalse(calls)
 def test_age_and_source_failure_block_commit_and_duplicate_completion(self):
  c=VideoCoordinator(gate=Gate(),max_result_age=.2); _,job=c.observe(frame(0,0),True)
  self.assertIn('stale_result',c.complete(job,[],100.3)['held_reasons'])
  with self.assertRaises(ValueError): c.complete(job,[],100.4)
  c=VideoCoordinator(gate=Gate()); _,job=c.observe(frame(0,0),True); c.fail(.1)
  self.assertIn('source_failed',c.complete(job,[],100.2)['held_reasons'])
  with self.assertRaises(RuntimeError): c.observe(frame(1,.2),True)
 def test_frame_gap_requires_settling_and_reordered_frames_are_rejected(self):
  c=VideoCoordinator(gate=Gate()); c.observe(frame(0,0),True)
  row,job=c.observe(frame(1,2),True)
  self.assertFalse(row['audit_eligible_at_capture']); self.assertIn('frame_gap',row['quality']['reasons']); self.assertIsNone(job)
  with self.assertRaises(ValueError): c.observe(frame(1,3),True)
 def test_motion_and_occlusion_reset_pending_but_preserve_active_alert(self):
  from shelf_audit.engine import TemporalValidator
  temporal=TemporalValidator(); c=VideoCoordinator(gate=Gate(),max_frame_gap=10,on_invalidate=lambda t:temporal.update(t,None))
  issue={'missing':{'priority':30,'kind':'SHELF_STOCKOUT'}}; events=[]
  def audit_job(sequence,t,issues):
   _,job=c.observe(frame(sequence,t),True); self.assertIsNotNone(job)
   value=c.complete(job,[],100+t+.1,on_audit=lambda packet,predictions:temporal.update(packet.timestamp,issues))
   events.extend(value['audit_result'] or [])
  audit_job(0,0,issue); audit_job(1,3,issue); c.observe(frame(2,4,.2),True)
  self.assertFalse(temporal.pending)
  audit_job(3,6,issue); audit_job(4,9,issue); self.assertFalse(temporal.active)
  audit_job(5,12,issue); self.assertEqual(events[-1]['status'],'OPEN')
  c.observe(frame(6,13),False); self.assertTrue(temporal.active)
  row,job=c.observe(frame(7,15),True); self.assertFalse(row['audit_eligible_at_capture'])
  self.assertIn('interaction_or_settling',c.complete(job,[],115.1)['held_reasons'])
  audit_job(8,17,{}); self.assertTrue(temporal.active)
  audit_job(9,20,{}); self.assertEqual(events[-1]['status'],'RESOLVED')
 def test_results_from_another_video_session_cannot_commit(self):
  first=VideoCoordinator(gate=Gate()); _,job=first.observe(frame(0,0),True)
  second=VideoCoordinator(gate=Gate()); second.observe(frame(0,0),True)
  with self.assertRaisesRegex(ValueError,'another video session'): second.complete(job,[],100.1)
 def test_visibility_intervals_never_infer_clear_from_missing_annotation(self):
  timeline=VisibilityTimeline([{'start':1,'end':2,'visible':False}])
  self.assertIsNone(timeline.at(0)); self.assertFalse(timeline.at(1)); self.assertIsNone(timeline.at(2))
  for rows in ([{'start':0,'end':2,'visible':True},{'start':1,'end':3,'visible':False}],
               [{'start':0,'end':1,'visible':'yes'}]):
   with self.assertRaises(ValueError): VisibilityTimeline(rows)
 @unittest.skipUnless(importlib.util.find_spec('numpy') and importlib.util.find_spec('PIL'),'Optional image dependencies required')
 def test_frame_quality_motion_exposure_and_resolution_change(self):
  import numpy as np
  from PIL import Image
  pattern=np.indices((90,160)).sum(axis=0)%2*80+80
  image=Image.fromarray(pattern.astype('uint8')).convert('RGB'); gate=BasicFrameGate()
  first=gate.measure(image); self.assertTrue(first['basic_valid']); self.assertEqual(first['motion'],0)
  dark=gate.measure(Image.new('RGB',image.size)); self.assertFalse(dark['basic_valid']); self.assertGreater(dark['motion'],.5)
  self.assertIn('resolution_changed_recalibrate',gate.measure(image.resize((320,180)))['reasons'])
 def test_constructor_bounds_and_invalid_clocks(self):
  for values in ((True,0,0),(0,float('nan'),0),(0,0,-1)):
   with self.assertRaises(ValueError): VideoFrame(*values,None)
  for value in (float('nan'),True,0):
   with self.assertRaises(ValueError): VideoCoordinator(max_result_age=value)

@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ('av','numpy','PIL')),'Optional video dependencies required')
class VideoDecodeTests(unittest.TestCase):
 def fixture(self,path,frames=10):
  import av,numpy as np
  with av.open(str(path),'w') as container:
   stream=container.add_stream('ffv1',rate=10); stream.width=160; stream.height=90; stream.pix_fmt='bgr0'; stream.time_base=Fraction(1,10)
   for index in range(frames):
    pattern=(np.indices((90,160)).sum(axis=0)%2*80+80).astype('uint8')
    if index>=3: pattern=255-pattern
    rgb=np.repeat(pattern[:,:,None],3,axis=2); video_frame=av.VideoFrame.from_ndarray(rgb,format='rgb24'); video_frame.pts=index; video_frame.time_base=Fraction(1,10)
    for packet in stream.encode(video_frame): container.mux(packet)
   for packet in stream.encode(): container.mux(packet)
 def test_actual_decode_uses_pts_and_enforces_duration_frames_pixels(self):
  from shelf_audit.video_monitor import read_video
  with tempfile.TemporaryDirectory() as folder:
   path=Path(folder)/'sample.mkv'; self.fixture(path)
   decoded=list(read_video(path,max_seconds=.5,max_frames=100))
   self.assertEqual(len(decoded),5); self.assertEqual([round(f.timestamp,3) for f in decoded],[0,.1,.2,.3,.4])
   self.assertEqual(len(list(read_video(path,max_frames=2))),2)
   with self.assertRaises(ValueError): list(read_video(path,max_pixels=100))
 def test_early_wait_return_cannot_release_frame_before_capture_deadline(self):
  from shelf_audit.video_monitor import read_video
  class EarlyWait:
   now=100.
   def is_set(self): return False
   def wait(self,duration): self.now+=max(.001,duration/2); return False
  with tempfile.TemporaryDirectory() as folder:
   path=Path(folder)/'sample.mkv'; self.fixture(path); early=EarlyWait()
   for frame in read_video(path,max_seconds=.5,realtime=True,stop=early,clock=lambda:early.now):
    self.assertLessEqual(frame.captured_at,early.now)
 def test_real_threads_bound_backlog_under_slow_inference(self):
  from shelf_audit.video_runner import monitor_video
  class Slow:
   def predict(self,image): time.sleep(.7); return {'predictions':[],'timing':{'pipeline_ms':700}}
  with tempfile.TemporaryDirectory() as folder:
   path=Path(folder)/'sample.mkv'; self.fixture(path)
   result=monitor_video(path,Path(folder)/'run',Slow(),realtime=True,max_seconds=1.,max_result_age=.2,
                        visibility=VisibilityTimeline([{'start':0,'end':2,'visible':True}]))
   self.assertEqual(result['counts']['decoded_frames'],10); self.assertEqual(result['buffer']['max_pending'],1)
   self.assertGreater(result['buffer']['replaced'],0); self.assertGreater(result['held_reasons']['stale_result'],0)
   self.assertFalse(result['operational_alerts'])
 def test_corrupt_file_fails_closed_and_worker_is_joined(self):
  from shelf_audit.video_runner import monitor_video
  with tempfile.TemporaryDirectory() as folder:
   path=Path(folder)/'bad.mp4'; path.write_bytes(b'not a video')
   with self.assertRaises(RuntimeError): monitor_video(path,Path(folder)/'run')
   summary=json.loads((Path(folder)/'run/summary.json').read_text()); self.assertEqual(summary['status'],'failed')
   self.assertFalse(any(t.name=='ps1-video-decode' for t in threading.enumerate()))
if __name__=='__main__': unittest.main()
