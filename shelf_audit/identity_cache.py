"""Conservative shelf associations and accepted-identity reuse; hypothesis state only."""
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math

from .domain import box, iou


@dataclass(frozen=True)
class CachePlan:
    owner: object
    revision: int
    timestamp: float
    sequence: int
    safe: bool
    tracks: tuple
    signatures: tuple
    fresh_indices: tuple
    reused: dict
    reasons: tuple


class IdentityCache:
    """Consumer-owned state. A plan may commit only after coordinator eligibility.

    No bridging missing detections or ambiguous matches. Appearance is compared
    to the last detection AND the last freshly encoded identity, so incremental
    changes cannot indefinitely drift a cached identity. Thresholds are heuristic.
    """
    def __init__(self,ttl=6.,max_gap=4.,match_iou=.7,ambiguity_iou=.3,
                 appearance_mean=.01,appearance_changed_fraction=.01,max_tracks=500):
        for key,value in [('ttl',ttl),('max_gap',max_gap),('match_iou',match_iou),('ambiguity_iou',ambiguity_iou),
                          ('appearance_mean',appearance_mean),('appearance_changed_fraction',appearance_changed_fraction)]:
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
                raise ValueError('Invalid cache '+key)
        if not 0<ambiguity_iou<=match_iou<=1 or appearance_mean>1 or appearance_changed_fraction>1:
            raise ValueError('Invalid cache association/appearance bounds')
        if isinstance(max_tracks,bool) or not isinstance(max_tracks,int) or max_tracks<1: raise ValueError('Invalid track bound')
        self.config=dict(ttl=ttl,max_gap=max_gap,match_iou=match_iou,ambiguity_iou=ambiguity_iou,
                         appearance_mean=appearance_mean,appearance_changed_fraction=appearance_changed_fraction,max_tracks=max_tracks)
        self.tracks={}; self.next_id=1; self.revision=0; self.last_time=None; self.last_sequence=-1
        self.epoch=None; self.namespace=None; self.size=None; self.owner=object(); self.counts=Counter()

    @staticmethod
    def signature(image,record):
        import numpy as np
        from PIL import Image
        crop=image.crop(tuple(record['crop_pixel_xyxy'])).convert('RGB')
        return np.asarray(crop.resize((32,32),Image.Resampling.BILINEAR),dtype=np.uint8).copy()

    def appearance_same(self,a,b):
        import numpy as np
        delta=np.abs(a.astype(np.float32)-b.astype(np.float32))/255.
        return float(delta.mean())<=self.config['appearance_mean'] and float((delta>20/255.).mean())<=self.config['appearance_changed_fraction']

    def invalidate(self,reason):
        self.tracks.clear(); self.revision+=1; self.counts['invalidations']+=1
        self.counts['invalidate_'+reason]+=1

    def prepare(self,image,records,timestamp,sequence,epoch,safe,namespace,min_detector_confidence):
        if isinstance(timestamp,bool) or not isinstance(timestamp,(int,float)) or not math.isfinite(timestamp) or timestamp<0:
            raise ValueError('Invalid cache timestamp')
        if isinstance(sequence,bool) or not isinstance(sequence,int) or sequence<=self.last_sequence:
            raise ValueError('Cache sequences must increase')
        if self.last_time is not None and timestamp<=self.last_time: raise ValueError('Cache timestamps must increase')
        if isinstance(epoch,bool) or not isinstance(epoch,int) or epoch<0 or type(safe) is not bool:
            raise ValueError('Invalid cache context')
        if not isinstance(namespace,str) or not namespace: raise ValueError('Explicit cache namespace required')
        if isinstance(min_detector_confidence,bool) or not isinstance(min_detector_confidence,(int,float)) or not 0<=min_detector_confidence<=1:
            raise ValueError('Invalid cache detector gate')
        for r in records:
            box(r['bbox']); confidence=r['confidence']; pixels=r['crop_pixel_xyxy']
            if isinstance(confidence,bool) or not isinstance(confidence,(int,float)) or not math.isfinite(confidence) or not 0<=confidence<=1:
                raise ValueError('Invalid cache detection confidence')
            if len(pixels)!=4 or any(isinstance(v,bool) or not isinstance(v,int) for v in pixels) or not 0<=pixels[0]<pixels[2]<=image.width or not 0<=pixels[1]<pixels[3]<=image.height:
                raise ValueError('Invalid cache crop pixels')
        resets=[]
        if self.namespace is not None and self.namespace!=namespace: resets.append('model_catalog_policy_changed')
        if self.epoch is not None and self.epoch!=epoch: resets.append('stream_epoch_changed')
        if self.last_time is not None and timestamp-self.last_time>self.config['max_gap']: resets.append('observation_gap')
        if self.size is not None and image.size!=self.size: resets.append('resolution_changed')
        if not safe: resets.append('unsafe_capture')
        if len(records)>self.config['max_tracks']: resets.append('capacity_bypass')
        for reason in resets: self.invalidate(reason)
        self.namespace=namespace; self.epoch=epoch; self.size=image.size
        self.last_time=timestamp; self.last_sequence=sequence; self.revision+=1
        if 'capacity_bypass' in resets:
            self.counts['fresh']+=len(records)
            return CachePlan(self.owner,self.revision,timestamp,sequence,False,tuple(None for _ in records),(),tuple(range(len(records))),{},tuple(resets))
        signatures=[self.signature(image,r) for r in records]
        old=list(self.tracks.values()); old_edges=[[] for _ in old]; edges=[]
        for index,r in enumerate(records):
            candidates=[]
            for previous,track in enumerate(old):
                overlap=iou(r['bbox'],track['bbox'])
                if overlap>=self.config['ambiguity_iou']:
                    candidates.append((previous,overlap)); old_edges[previous].append(index)
            edges.append(candidates)
        current={}; ids=[]; reused={}; fresh=[]; reasons=[]
        for index,record in enumerate(records):
            candidates=edges[index]; track=None; reason='new_track'
            if len(candidates)==1:
                previous,overlap=candidates[0]
                if len(old_edges[previous])==1 and overlap>=self.config['match_iou']:
                    candidate=old[previous]
                    if self.appearance_same(signatures[index],candidate['signature']): track=candidate
                    else: reason='appearance_changed'
                else: reason='ambiguous_or_weak_match'
            elif candidates: reason='ambiguous_match'
            if track is None:
                identity=self.next_id; self.next_id+=1
                track={'id':identity,'bbox':record['bbox'],'signature':signatures[index],
                       'payload':None,'confirmations':0,'verified_at':None,'verified_sequence':None,'anchor':None}
                self.counts['new_tracks']+=1
            else:
                track=dict(track)
                payload=track['payload']
                if not safe: reason='unsafe_capture'
                elif record.get('inference_geometry',{}).get('boundary_uncertain'): reason='roi_boundary_uncertain'
                elif record['confidence']<min_detector_confidence: reason='low_detector_confidence'
                elif payload is None or track['confirmations']<2: reason='needs_two_fresh_confirmations'
                elif timestamp-track['verified_at']>=self.config['ttl']: reason='verification_expired'
                elif not self.appearance_same(signatures[index],track['anchor']): reason='identity_anchor_changed'
                else:
                    reason='cache_hit'
                    reused[index]=dict(deepcopy(payload),identity_verified_timestamp=track['verified_at'],
                                       identity_verified_sequence=track['verified_sequence'])
            track.update(bbox=record['bbox'],signature=signatures[index])
            current[track['id']]=track; ids.append(track['id']); reasons.append(reason)
            if index not in reused: fresh.append(index)
        self.counts['lost_tracks']+=len(set(self.tracks)-set(current))
        self.tracks=current; self.counts['hits']+=len(reused); self.counts['fresh']+=len(fresh)
        for reason in reasons: self.counts['decision_'+reason]+=1
        return CachePlan(self.owner,self.revision,timestamp,sequence,safe,tuple(ids),tuple(signatures),tuple(fresh),reused,tuple(reasons))

    def commit(self,plan,products):
        if plan.owner is not self.owner or plan.revision!=self.revision: raise ValueError('Expired/foreign cache plan')
        if not plan.safe: raise ValueError('Unsafe cache plan cannot commit')
        if len(products)!=len(plan.tracks): raise ValueError('Cache product count differs')
        for index in plan.fresh_indices:
            track=self.tracks[plan.tracks[index]]; product=products[index]
            if product.get('sku') is None or product.get('reason') is not None:
                track.update(payload=None,confirmations=0,verified_at=None,verified_sequence=None,anchor=None)
                continue
            old=track['payload']; confirmations=track['confirmations']+1 if old and old['sku']==product['sku'] else 1
            track.update(payload=deepcopy({k:product[k] for k in ('sku','reason','candidates','similarity','margin')}),
                         confirmations=confirmations,verified_at=plan.timestamp,verified_sequence=plan.sequence,anchor=plan.signatures[index])
        self.counts['committed_frames']+=1
        self.revision+=1  # One fresh observation can confirm identity only once.

    def discard(self,plan):
        if plan.owner is not self.owner or plan.revision!=self.revision: raise ValueError('Expired/foreign cache plan')
        self.invalidate('result_not_eligible')


class TrackedImagePipeline:
    """Wrap frozen ImagePipeline. Explicit frame context and two-phase commit required."""
    def __init__(self,pipeline,source_pins,cache=None):
        if pipeline.query_method!='tight': raise ValueError('Identity cache currently requires frozen tight recognition')
        if pipeline.postprocess is None: raise ValueError('Identity cache requires an explicit quality policy')
        if not source_pins or not all(isinstance(v,(str,int,float)) for v in source_pins.values()):
            raise ValueError('Explicit model/catalog provenance required')
        self.pipeline=pipeline; self.source_pins=dict(source_pins); self.cache=cache or IdentityCache()
        self.pending=None

    def namespace(self):
        # Loaded model objects are immutable. Replacing any model/gallery object resets reuse.
        p=self.pipeline
        value={'pins':self.source_pins,'encoder_id':p.encoder.encoder_id,'gallery_encoder_id':p.gallery.encoder_id,
               'objects':[id(p.detector),id(p.encoder),id(p.gallery)],'postprocess':p.postprocess,'policy':p.policy,
               'query_method':p.query_method,'camera_context':getattr(p.detector,'context_id',None)}
        return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()

    def predict_request(self,request):
        from .image_postprocess import decide_identity
        if self.pending is not None: raise RuntimeError('Previous cache result must commit or discard first')
        image=request.frame.image.convert('RGB'); p=self.pipeline
        records,removed,raw_count,clocks=p.prepare_image(image)
        safe=request.decision['audit'] and request.quality['basic_valid'] and request.visibility is True
        plan=self.cache.prepare(image,records,request.frame.timestamp,request.frame.sequence,request.epoch,
                                safe,self.namespace(),p.postprocess['identity']['min_detector_confidence'])
        self.pending=(request,plan)
        try:
            fresh,views=p.recognize_records(image,[records[i] for i in plan.fresh_indices])
            products=[None]*len(records)
            for index,record in zip(plan.fresh_indices,fresh):
                products[index]=dict(record,recognition_source='fresh',identity_verified_timestamp=None,identity_verified_sequence=None)
            for index,rank in plan.reused.items():
                products[index]=dict(decide_identity(dict(records[index],**rank),p.postprocess['identity']),recognition_source='cache')
            for index,product in enumerate(products):
                product.update(track_id=plan.tracks[index],cache_decision=plan.reasons[index] if len(plan.reasons)==len(records) else 'capacity_bypass')
            return p.result(image,products,removed,raw_count,clocks,views,
                            tracking={'cache_hits':len(plan.reused),'fresh_crops':len(plan.fresh_indices),
                                      'hypothesis_state_committed':False,'safe_at_capture':safe,
                                      'policy':dict(self.cache.config),'scope':'Heuristic associations; cached scores retain their original verification time; no operational alerts.'})
        except Exception:
            self.cache.discard(plan); self.pending=None; raise

    def commit_result(self,request,result):
        if self.pending is None or self.pending[0] is not request: raise ValueError('No matching pending cache request')
        if not self.pending[1].safe:
            self.cache.discard(self.pending[1]); self.pending=None
            return False  # Capacity bypass can return hypotheses without committing identity state.
        self.cache.commit(self.pending[1],result['predictions']); self.pending=None
        result['tracking']['hypothesis_state_committed']=True

    def discard_result(self):
        if self.pending is not None:
            self.cache.discard(self.pending[1]); self.pending=None
        else: self.cache.invalidate('skipped_or_failed_request')
