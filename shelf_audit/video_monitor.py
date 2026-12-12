"""Bounded latest-frame inference and fail-closed audit eligibility for video."""
from dataclasses import dataclass
import math
import threading
import time
from .domain import box
from .scheduler import Scheduler

_UNSET_VISIBILITY=object()


@dataclass(frozen=True)
class VideoFrame:
    sequence: int
    timestamp: float
    captured_at: float
    image: object

    def __post_init__(self):
        if isinstance(self.sequence,bool) or not isinstance(self.sequence,int) or self.sequence<0:
            raise ValueError('Invalid frame sequence')
        if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<0
               for v in (self.timestamp,self.captured_at)):
            raise ValueError('Invalid frame clock')


class LatestSlot:
    """One pending request; active inference is owned by the consumer."""
    def __init__(self):
        self.condition=threading.Condition(); self.pending=None; self.closed=False; self.error=None
        self.published=self.replaced=self.consumed=self.terminal_discarded=self.max_pending=0

    def publish(self,value):
        if value is None: raise ValueError('None is reserved for no request')
        with self.condition:
            if self.closed: raise RuntimeError('Slot is closed')
            self.replaced+=int(self.pending is not None); self.pending=value
            self.published+=1; self.max_pending=1; self.condition.notify_all()

    def take(self,timeout=None):
        with self.condition:
            self.condition.wait_for(lambda:self.pending is not None or self.closed,timeout)
            if self.error is not None: raise RuntimeError('Video producer failed') from self.error
            value=self.pending; self.pending=None
            self.consumed+=int(value is not None)
            return value

    def close(self,error=None):
        with self.condition:
            self.closed=True; self.error=error
            if error is not None:
                self.terminal_discarded+=int(self.pending is not None); self.pending=None
            self.condition.notify_all()

    def stats(self):
        with self.condition:
            return {k:getattr(self,k) for k in ('published','replaced','consumed','terminal_discarded','max_pending')}


class BasicFrameGate:
    """Cheap exposure/focus/motion heuristics; not an occlusion/person detector."""
    def __init__(self,roi=(0,0,1,1),pixel_delta=20,min_laplacian_variance=12.,max_clipped_fraction=.95):
        self.roi=box(roi)
        if not isinstance(pixel_delta,int) or isinstance(pixel_delta,bool) or not 0<pixel_delta<256:
            raise ValueError('Invalid motion pixel delta')
        if not math.isfinite(min_laplacian_variance) or min_laplacian_variance<0:
            raise ValueError('Invalid focus threshold')
        if not math.isfinite(max_clipped_fraction) or not 0<max_clipped_fraction<=1:
            raise ValueError('Invalid exposure threshold')
        self.pixel_delta=pixel_delta; self.min_focus=min_laplacian_variance
        self.max_clipped=max_clipped_fraction; self.previous=None; self.original_size=None

    def measure(self,image):
        import numpy as np
        from PIL import Image
        if image.width<3 or image.height<3: raise ValueError('Video image too small')
        if self.original_size is None: self.original_size=image.size
        x1,y1,x2,y2=self.roi
        crop=image.crop((math.floor(x1*image.width),math.floor(y1*image.height),
                         math.ceil(x2*image.width),math.ceil(y2*image.height)))
        gray=np.asarray(crop.convert('L').resize((160,90),Image.Resampling.BILINEAR),dtype=np.float32)
        motion=float((np.abs(gray-self.previous)>self.pixel_delta).mean()) if self.previous is not None else 0.
        self.previous=gray
        lap=gray[:-2,1:-1]+gray[2:,1:-1]+gray[1:-1,:-2]+gray[1:-1,2:]-4*gray[1:-1,1:-1]
        focus=float(lap.var()); dark=float((gray<10).mean()); bright=float((gray>245).mean())
        reasons=[]
        if dark>=self.max_clipped: reasons.append('underexposed')
        if bright>=self.max_clipped: reasons.append('overexposed')
        if focus<self.min_focus: reasons.append('low_focus_or_texture')
        if image.size!=self.original_size: reasons.append('resolution_changed_recalibrate')
        return {'motion':motion,'laplacian_variance':focus,'dark_fraction':dark,'bright_fraction':bright,
                'basic_valid':not reasons,'reasons':reasons,'roi':list(self.roi)}


@dataclass(frozen=True)
class ZoneCapture:
    id: str
    epoch: int
    visibility: bool | None
    quality_valid: bool
    settled: bool


@dataclass(frozen=True)
class InferenceRequest:
    frame: VideoFrame
    epoch: int
    decision: dict
    quality: dict
    visibility: bool | None
    owner: object = None
    zones: tuple = ()


class VideoCoordinator:
    """Every decoded frame checks motion/validity, even during heavy inference.

    Completion and an optional audit callback share the same state lock. An
    observed interaction, invalid view, gap or source failure invalidates any
    earlier in-flight audit. Visibility must be explicitly supplied as True.
    """
    def __init__(self,scheduler=None,gate=None,max_result_age=1.,max_frame_gap=.5,on_invalidate=None,
                 zone_gates=None,on_zone_invalidate=None):
        for value in (max_result_age,max_frame_gap):
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
                raise ValueError('Invalid video freshness budget')
        self.scheduler=scheduler or Scheduler(); self.gate=gate or BasicFrameGate()
        self.max_result_age=max_result_age; self.max_frame_gap=max_frame_gap
        self.on_invalidate=on_invalidate; self.lock=threading.Lock()
        self.epoch=0; self.last_sequence=-1; self.last_timestamp=None; self.last_unsafe=None
        self.last_completed=-1; self.failed=False
        self._request_owner=object()
        self.zone_gates=dict(zone_gates or {})
        if len(self.zone_gates)>64 or any(not isinstance(k,str) or not k for k in self.zone_gates):
            raise ValueError('One to64 uniquely named zone gates required')
        self.zone_schedulers={name:Scheduler() for name in self.zone_gates}
        self.zone_epochs={name:0 for name in self.zone_gates}
        self.zone_unsafe={name:None for name in self.zone_gates}
        self.on_zone_invalidate=on_zone_invalidate

    def observe(self,frame,visibility=None,zone_visibility=None):
        if visibility is not None and type(visibility) is not bool: raise ValueError('Visibility must be true/false/unknown')
        if zone_visibility is not None:
            if (not isinstance(zone_visibility,dict) or set(zone_visibility)!=set(self.zone_gates) or not self.zone_gates
                    or any(v is not None and type(v) is not bool for v in zone_visibility.values())):
                raise ValueError('Per-zone visibility requires exact configured zones')
            zone_visibility=dict(zone_visibility)
            values=list(zone_visibility.values())
            visibility=False if False in values else True if all(v is True for v in values) else None
        else: zone_visibility={name:visibility for name in self.zone_gates}
        with self.lock:
            if self.failed: raise RuntimeError('Source failed; create a new coordinator on reconnection')
            if frame.sequence<=self.last_sequence or (self.last_timestamp is not None and frame.timestamp<=self.last_timestamp):
                raise ValueError('Video frames must increase')
            quality=self.gate.measure(frame.image)
            gap=self.last_timestamp is not None and frame.timestamp-self.last_timestamp>self.max_frame_gap
            if gap:
                # A gap does not establish that the shelf stayed quiet; require a new settling interval.
                self.scheduler.last_motion=frame.timestamp; self.scheduler.mode='BURST'
                quality=dict(quality,reasons=quality['reasons']+['frame_gap'],basic_valid=False)
            recovered=(quality['basic_valid'] and visibility is True and self.last_unsafe is not None
                       and (self.last_unsafe[0] or self.last_unsafe[1] is not True))
            if recovered:
                # A newly clear view starts a new settling interval, even if pixel motion missed the occluder.
                self.scheduler.last_motion=frame.timestamp; self.scheduler.mode='BURST'
            decision=self.scheduler.tick(frame.timestamp,quality['motion'])
            captures=[]; zone_rows={}; invalid_zones=[]
            for name,zone_gate in self.zone_gates.items():
                q=zone_gate.measure(frame.image); supplied=zone_visibility[name]
                scheduler=self.zone_schedulers[name]; previous=self.zone_unsafe[name]
                unsafe=(tuple(q['reasons']),supplied)
                recovered_zone=(q['basic_valid'] and supplied is True and previous is not None
                                and (previous[0] or previous[1] is not True))
                if gap or recovered_zone:
                    scheduler.last_motion=frame.timestamp; scheduler.mode='BURST'
                tick=scheduler.tick(frame.timestamp,q['motion'])
                if (gap or not quality['basic_valid'] or q['motion']>=scheduler.motion_threshold
                        or (unsafe!=previous and (not q['basic_valid'] or supplied is not True))):
                    self.zone_epochs[name]+=1; invalid_zones.append(name)
                self.zone_unsafe[name]=unsafe
                valid=q['basic_valid'] and quality['basic_valid'] and not gap
                # A fresh inference scheduled by another busy zone may also audit
                # this unchanged, settled zone. Not being independently due is
                # neither missing evidence nor a reason to reset its window.
                settled=frame.timestamp-scheduler.last_motion>=scheduler.settle_seconds
                capture=ZoneCapture(name,self.zone_epochs[name],supplied,valid,settled)
                captures.append(capture)
                zone_rows[name]={'epoch':capture.epoch,'visibility':supplied,'quality':q,**tick,
                                 'audit_eligible_at_capture':valid and supplied is True and settled}
            if invalid_zones and self.on_zone_invalidate is not None:
                self.on_zone_invalidate(frame.timestamp,tuple(invalid_zones))
            unsafe=(tuple(quality['reasons']),visibility)
            motion=quality['motion']>=self.scheduler.motion_threshold
            invalidate=motion or gap or (unsafe!=self.last_unsafe and (not quality['basic_valid'] or visibility is not True))
            if invalidate:
                self.epoch+=1
                if (not self.zone_gates or self.on_zone_invalidate is None) and self.on_invalidate is not None:
                    self.on_invalidate(frame.timestamp)
            self.last_sequence=frame.sequence; self.last_timestamp=frame.timestamp; self.last_unsafe=unsafe
            row={'sequence':frame.sequence,'timestamp':frame.timestamp,'epoch':self.epoch,**decision,
                 'quality':quality,'visibility':visibility,
                 'audit_eligible_at_capture':decision['audit'] and quality['basic_valid'] and visibility is True}
            if self.zone_gates: row['zones']=zone_rows
            due=decision['infer'] or any(z['infer'] for z in zone_rows.values())
            row['infer']=due
            request=InferenceRequest(frame,self.epoch,decision,quality,visibility,self._request_owner,tuple(captures)) if due and quality['basic_valid'] else None
            return row,request

    def fail(self,timestamp):
        with self.lock:
            self.failed=True; self.epoch+=1
            if self.on_invalidate is not None and (self.last_timestamp is None or timestamp>self.last_timestamp):
                self.on_invalidate(timestamp)

    def complete(self,request,predictions,completed_at=None,on_audit=None,on_valid_result=None,result_visibility=_UNSET_VISIBILITY,
                 on_zone_audit=None,result_zone_visibility=None):
        if result_visibility is not _UNSET_VISIBILITY and result_visibility is not None and type(result_visibility) is not bool:
            raise ValueError('Invalid supplemental result visibility')
        if on_audit is not None and on_zone_audit is not None: raise ValueError('Choose one audit callback')
        if on_zone_audit is not None and not self.zone_gates: raise ValueError('Zone audit requires capture-time zone gates')
        if result_zone_visibility is not None:
            if (not isinstance(result_zone_visibility,dict) or not self.zone_gates or set(result_zone_visibility)!=set(self.zone_gates)
                    or any(v is not None and type(v) is not bool for v in result_zone_visibility.values())):
                raise ValueError('Result visibility requires exact configured zones')
            values=list(result_zone_visibility.values())
            aggregate=False if False in values else True if all(v is True for v in values) else None
            if result_visibility is not _UNSET_VISIBILITY and result_visibility is not aggregate:
                raise ValueError('Global/zone result visibility mismatch')
            result_visibility=aggregate
        now=time.monotonic() if completed_at is None else completed_at
        if not math.isfinite(now) or now<request.frame.captured_at: raise ValueError('Invalid completion clock')
        with self.lock:
            if request.owner is not self._request_owner: raise ValueError('Result belongs to another video session')
            if request.frame.sequence<=self.last_completed: raise ValueError('Results must complete once in increasing order')
            if request.frame.sequence>self.last_sequence: raise ValueError('Unobserved frame result')
            self.last_completed=request.frame.sequence
            reasons=[]; age=now-request.frame.captured_at
            if self.failed: reasons.append('source_failed')
            if age>self.max_result_age: reasons.append('stale_result')
            if request.epoch!=self.epoch: reasons.append('stream_changed_during_inference')
            if not request.quality['basic_valid']: reasons.append('invalid_image')
            if request.visibility is not True: reasons.append('visibility_unknown' if request.visibility is None else 'visibility_blocked')
            if result_visibility is not _UNSET_VISIBILITY and result_visibility is not True:
                reasons.append('result_visibility_unknown' if result_visibility is None else 'result_visibility_blocked')
            if not request.decision['audit']: reasons.append('interaction_or_settling')
            eligible=not reasons; committed=False; audit_result=None; state_committed=False
            zone_reasons={}; zone_eligible={}; effective_zones={}
            common=[]
            if self.failed: common.append('source_failed')
            if age>self.max_result_age: common.append('stale_result')
            if not request.quality['basic_valid']: common.append('invalid_image')
            for capture in request.zones:
                why=list(common); reported=(result_zone_visibility or {}).get(capture.id)
                if capture.epoch!=self.zone_epochs[capture.id]: why.append('zone_changed_during_inference')
                if not capture.quality_valid: why.append('invalid_zone_image')
                if capture.visibility is not True: why.append('capture_zone_not_clear')
                if not capture.settled: why.append('zone_interaction_or_settling')
                if reported is not True: why.append('result_zone_not_clear')
                zone_reasons[capture.id]=why; zone_eligible[capture.id]=not why
                effective_zones[capture.id]=True if not why else False if reported is False else None
            zone_commit=on_zone_audit is not None and any(zone_eligible.values())
            if (eligible and (on_valid_result is not None or on_audit is not None)) or zone_commit:
                if predictions is None or not isinstance(predictions,list): raise ValueError('Commit callback requires explicit predictions')
            if on_zone_audit is not None and self.on_zone_invalidate is not None:
                rejected=tuple(name for name,allowed in zone_eligible.items() if not allowed)
                if rejected: self.on_zone_invalidate(request.frame.timestamp,rejected)
            if zone_commit:
                audit_result=on_zone_audit(request.frame,predictions,effective_zones); committed=True
            if eligible and on_audit is not None:
                audit_result=on_audit(request.frame,predictions); committed=True
            if eligible and on_valid_result is not None:
                state_committed=on_valid_result(request.frame,predictions) is not False
            return {'sequence':request.frame.sequence,'timestamp':request.frame.timestamp,'age_seconds':age,
                    'audit_eligible':eligible,'audit_committed':committed,'held_reasons':reasons,'audit_result':audit_result,
                    'hypothesis_state_committed':state_committed,
                    'zone_audit_eligible':zone_eligible,'zone_held_reasons':zone_reasons,
                    'partial_audit_committed':bool(zone_commit and not all(zone_eligible.values()))}


def read_video(path,max_seconds=120.,max_frames=10000,max_pixels=3840*2160,realtime=False,stop=None,clock=time.monotonic):
    """Local PyAV source; original PTS only, bounded dimensions/duration/workers."""
    import av
    from pathlib import Path
    if not Path(path).is_file(): raise ValueError('A local recorded-video file is required')
    if not isinstance(max_frames,int) or isinstance(max_frames,bool) or max_frames<1 or not isinstance(max_pixels,int) or isinstance(max_pixels,bool) or max_pixels<1:
        raise ValueError('Invalid decode resource bound')
    if not math.isfinite(max_seconds) or max_seconds<=0: raise ValueError('Invalid video duration bound')
    stop=stop or threading.Event(); wall_start=clock(); first_pts=None; previous=-1.
    with av.open(str(path),timeout=(5.,5.)) as container:
        if not container.streams.video: raise ValueError('No video stream')
        stream=container.streams.video[0]; stream.codec_context.thread_count=2; stream.thread_type='SLICE'
        if stream.codec_context.width*stream.codec_context.height>max_pixels: raise ValueError('Video dimensions exceed budget')
        for sequence,frame in enumerate(container.decode(stream)):
            if stop.is_set() or sequence>=max_frames: break
            if frame.width*frame.height>max_pixels: raise ValueError('Decoded frame exceeds pixel budget')
            if frame.pts is None or frame.time_base is None: raise ValueError('Original video timestamp is missing')
            pts=float(frame.pts*frame.time_base)
            if not math.isfinite(pts): raise ValueError('Non-finite video timestamp')
            if first_pts is None: first_pts=pts
            timestamp=pts-first_pts
            if timestamp<=previous: raise ValueError('Video timestamps must increase; no FPS fallback is invented')
            previous=timestamp
            if timestamp>=max_seconds: break
            if realtime:
                deadline=wall_start+timestamp
                # Native waits can return early after clock/timer rounding. Recheck
                # the deadline rather than emitting a future capture timestamp.
                while clock()<deadline:
                    if stop.wait(max(.001,deadline-clock())): return
            captured_at=wall_start+timestamp if realtime else clock()
            yield VideoFrame(sequence,timestamp,captured_at,frame.to_image().convert('RGB'))
