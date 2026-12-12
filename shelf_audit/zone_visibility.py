"""Per-zone quality/person-mask evidence. Absence of a person never implies clear."""
from dataclasses import replace
import math
import time
from .video_monitor import BasicFrameGate


class ZoneVisibility:
    def __init__(self,calibration,provider=None,blocked_fraction=.02):
        if isinstance(blocked_fraction,bool) or not isinstance(blocked_fraction,(int,float)) or not math.isfinite(blocked_fraction) or not 0<blocked_fraction<=1:
            raise ValueError('Invalid person-mask overlap threshold')
        self.calibration=calibration; self.provider=provider; self.blocked_fraction=blocked_fraction
        self.gates={name:BasicFrameGate(calibration.normalized(r)) for name,r in calibration.zones}

    def evaluate(self,image,supplied=None):
        import numpy as np
        self.calibration.validate_size(image.width,image.height)
        names=set(self.gates)
        if isinstance(supplied,dict):
            if set(supplied)-names or any(v is not None and type(v) is not bool for v in supplied.values()): raise ValueError('Invalid per-zone supplied visibility')
            source={name:supplied.get(name) for name in names}
        elif supplied is None or type(supplied) is bool: source={name:supplied for name in names}
        else: raise ValueError('Invalid supplied visibility')
        mask=np.zeros((image.height,image.width),dtype=bool); error=None; provider_info={'status':'unconfigured'}
        # Already-blocked supplied views need no additional heavy model.
        if self.provider is not None and not all(v is False for v in source.values()):
            try:
                value=self.provider.predict(image); mask=value['person_mask']
                if not isinstance(mask,np.ndarray) or mask.dtype!=np.bool_ or mask.shape!=(image.height,image.width):
                    raise ValueError('Person mask must be boolean in original camera dimensions')
                provider_info={k:v for k,v in value.items() if k!='person_mask'}
                provider_info['status']='evaluated'
            except Exception as failure:
                error={'type':type(failure).__name__,'message':str(failure)}; provider_info={'status':'failed','error':error}
                mask=np.zeros((image.height,image.width),dtype=bool)
        elif self.provider is not None: provider_info={'status':'skipped_supplied_blocked'}
        zones={}
        for name,r in self.calibration.zones:
            quality=self.gates[name].measure(image); x,y,right,bottom=r
            fraction=float(mask[y:bottom,x:right].mean())
            if source[name] is False: visible,reason=False,'supplied_blocked'
            elif error is not None: visible,reason=None,'person_model_failed'
            elif not quality['basic_valid']: visible,reason=None,'invalid_zone_image'
            elif fraction>=self.blocked_fraction: visible,reason=False,'person_mask_overlap'
            elif source[name] is True: visible,reason=True,'supplied_clear_no_veto'
            else: visible,reason=None,'no_clear_evidence'
            zones[name]={'visible':visible,'reason':reason,'supplied_visibility':source[name],
                         'person_mask_fraction':fraction,'quality':quality,'pixel_xyxy':list(r)}
        values=[z['visible'] for z in zones.values()]
        aggregate=False if any(v is False for v in values) else True if all(v is True for v in values) else None
        return {'global_visibility':aggregate,'zones':zones,'provider':provider_info,'blocked_fraction':self.blocked_fraction,
                'calibration_id':self.calibration.context_id,
                'scope':'Snapshot person-mask/quality evidence. Automatic masks only veto clear evidence; no automatic clear view, standalone-hand validation, or occlusion accuracy claim.'}


class CalibratedPipeline:
    """Original-geometry hypotheses with per-zone evidence and optional cached inner pipeline."""
    def __init__(self,pipeline,calibration,visibility):
        if visibility.calibration.context_id!=calibration.context_id: raise ValueError('Visibility/calibration mismatch')
        base=pipeline.pipeline if hasattr(pipeline,'pipeline') else pipeline
        if getattr(base.detector,'context_id',None)!=calibration.context_id: raise ValueError('Product detector/calibration mismatch')
        self.pipeline=pipeline; self.calibration=calibration; self.visibility=visibility; self.pending=None

    @property
    def cache(self): return self.pipeline.cache

    def predict_request(self,request):
        if self.pending is not None: raise RuntimeError('Previous calibrated result must complete first')
        base=self.pipeline.pipeline if hasattr(self.pipeline,'pipeline') else self.pipeline
        base.synchronize()
        supplied={z.id:z.visibility for z in request.zones} if request.zones else request.visibility
        started=time.perf_counter(); evidence=self.visibility.evaluate(request.frame.image,supplied)
        visibility_finished=time.perf_counter()
        effective=replace(request,visibility=evidence['global_visibility'])
        try:
            result=(self.pipeline.predict_request(effective) if hasattr(self.pipeline,'predict_request') else self.pipeline.predict(request.frame.image))
            for product in result['predictions']: product.update(self.calibration.assignment(product['bbox']))
            result.update(calibration=self.calibration.manifest(),calibration_id=self.calibration.context_id,zone_visibility=evidence)
            result['timing']['visibility_ms']=(visibility_finished-started)*1000
            result['timing']['calibrated_total_ms']=(time.perf_counter()-started)*1000
            self.pending=(request,effective)
            return result
        except Exception:
            self.discard_result(); raise

    def commit_result(self,request,result):
        if self.pending is None or self.pending[0] is not request: raise ValueError('No matching calibrated request')
        effective=self.pending[1]; self.pending=None
        if hasattr(self.pipeline,'commit_result'): return self.pipeline.commit_result(effective,result)
        return False

    def discard_result(self):
        if hasattr(self.pipeline,'discard_result'): self.pipeline.discard_result()
        self.pending=None
