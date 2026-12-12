"""Per-zone clear-evidence hysteresis. Never invent clear evidence from unknown."""
import math


class VisibilityRecovery:
    def __init__(self,zones,clear_seconds=2.,min_clear_observations=3,max_gap=4.):
        if not isinstance(zones,(list,tuple)) or not 1<=len(zones)<=64 or any(not isinstance(z,str) or not z for z in zones) or len(set(zones))!=len(zones):
            raise ValueError('Unique nonempty zone IDs required')
        for value in (clear_seconds,max_gap):
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
                raise ValueError('Finite positive recovery duration/gap required')
        if isinstance(min_clear_observations,bool) or not isinstance(min_clear_observations,int) or min_clear_observations<2:
            raise ValueError('At least two distinct clear observations required')
        self.zones=tuple(zones); self.clear_seconds=clear_seconds; self.min_clear_observations=min_clear_observations
        self.max_gap=max_gap; self.last_timestamp=None; self.context_id=None; self.pending={}

    def update(self,timestamp,visibility,context_id):
        if isinstance(timestamp,bool) or not isinstance(timestamp,(int,float)) or not math.isfinite(timestamp) or timestamp<0:
            raise ValueError('Finite nonnegative visibility timestamp required')
        if self.last_timestamp is not None and timestamp<=self.last_timestamp: raise ValueError('Distinct increasing observations required')
        if not isinstance(context_id,str) or not context_id: raise ValueError('Camera/session/calibration context required')
        if not isinstance(visibility,dict) or set(visibility)-set(self.zones) or any(v is not None and type(v) is not bool for v in visibility.values()):
            raise ValueError('Boolean/unknown visibility by known zone required')
        # Validate before mutation; absent zones are explicitly unknown.
        reset=('context_changed' if self.context_id is not None and context_id!=self.context_id else
               'observation_gap' if self.last_timestamp is not None and timestamp-self.last_timestamp>self.max_gap else None)
        if reset: self.pending.clear()
        self.context_id=context_id; self.last_timestamp=timestamp; result={}
        for zone in self.zones:
            raw=visibility.get(zone)
            if raw is not True:
                self.pending.pop(zone,None)
                result[zone]={'visible':raw,'raw_visibility':raw,'reason':'blocked' if raw is False else 'unknown',
                              'clear_observations':0,'clear_since':None,'reset':reset}
                continue
            pending=self.pending.setdefault(zone,{'since':timestamp,'observations':0})
            pending['observations']+=1
            ready=timestamp-pending['since']>=self.clear_seconds and pending['observations']>=self.min_clear_observations
            result[zone]={'visible':True if ready else None,'raw_visibility':True,'reason':'clear_confirmed' if ready else 'clear_settling',
                          'clear_observations':pending['observations'],'clear_since':pending['since'],'reset':reset}
        values=[v['visible'] for v in result.values()]
        return {'timestamp':timestamp,'context_id':context_id,'zones':result,
                'global_visibility':False if any(v is False for v in values) else True if all(v is True for v in values) else None,
                'policy':{'clear_seconds':self.clear_seconds,'min_clear_observations':self.min_clear_observations,'max_gap':self.max_gap},
                'scope':'External clear evidence required. Snapshot hysteresis, not an automatic visibility classifier or operational alert.'}
