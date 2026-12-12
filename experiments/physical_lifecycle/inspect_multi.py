"""Two explicitly manually calibrated stations of the same physical left slot."""
import hashlib
import sys
import av
import numpy as np
from experiments.end_to_end.photo_video import ROOT,read,save,file_sha
from .inspect_v2 import assess, project, ZONE

OUT=ROOT/'runs/physical-lifecycle-inspection-multi-v4'
SOURCE=ROOT/'runs/physical-lifecycle-sources-v1/mart/original.mp4'
NEW_ZONE=(30,200,255,470)
NEW_ANCHORS=((0,0,478,205),(0,465,75,840),(310,470,478,840),(0,700,478,845))


def run():
    if OUT.exists(): raise ValueError('Keep previous geometry station evidence')
    OUT.mkdir()
    save(OUT/'plan.json',{'source_sha256':file_sha(SOURCE),'source_video':str(SOURCE),
        'original_frames':1899,'reference_station_0':{'source_sequence':0,'zone':ZONE},
        'reference_station_1':{'source_sequence':1020,'zone':NEW_ZONE,'anchors':NEW_ANCHORS},
        'station_transfer':'Manual recalibration of the same left facing region from untouched original frame1020; rectangular affine coordinate transfer, not inferred 3D correspondence. Product counts and event outputs are never supplied by this transfer.',
        'scope':'Supplied piecewise camera calibration, offline static-anchor pose matching. Not automatic live recalibration or independent camera ground truth.',
        'harness_sha256':file_sha(__file__),'matcher_sha256':file_sha(ROOT/'experiments/physical_lifecycle/matcher.py'),
        'prior_prefix_registration_sha256':file_sha(ROOT/'runs/physical-lifecycle-inspection-v2/registration.json')})
    sys.path.insert(0,str(ROOT/'tools/registration-runtime'))
    from .matcher import SIFTMatcher
    with av.open(SOURCE) as source:
        reference=None
        for sequence,frame in enumerate(source.decode(video=0)):
            if sequence==1020:
                reference=frame.to_image().convert('RGB'); timestamp=float(frame.pts*frame.time_base); break
    assert reference is not None
    reference.save(OUT/'reference-station-1.png')
    matcher=SIFTMatcher(reference,NEW_ANCHORS)
    old=read(ROOT/'runs/physical-lifecycle-inspection-full-v3/registration.json')
    x,y,right,bottom=ZONE; a,b,c,d=NEW_ZONE
    sx,sy=(c-a)/(right-x),(d-b)/(bottom-y)
    transfer=np.array([[sx,0,a-sx*x],[0,sy,b-sy*y],[0,0,1.]])
    rows=[]
    with av.open(SOURCE) as source:
        for sequence,frame in enumerate(source.decode(video=0)):
            t=float(frame.pts*frame.time_base); image=frame.to_image().convert('RGB')
            if sequence<1020:
                row=old['frames'][sequence]
                row['geometry']['reference_station']=0
            else:
                h,src,dst=matcher.estimate(image)
                geometry=assess(h,src,dst,image.size)
                if geometry['valid']:
                    local=h.copy(); combined=h@transfer
                    current=project(combined,np.array(((x,y),(right,y),(right,bottom),(x,bottom))))
                    covered=bool((current[:,0]>=4).all() and (current[:,0]<474).all()
                                 and (current[:,1]>=4).all() and (current[:,1]<846).all())
                    geometry.update(valid=covered,reason=None if covered else 'recalibrated_zone_capture_partial',
                        station_local_reference_to_original=local.tolist(), reference_to_original=combined.tolist(),
                        original_to_reference=np.linalg.inv(combined).tolist(),zone_current_corners=current.tolist())
                geometry['reference_station']=1
                row={'sequence':sequence,'timestamp':t,'rgb_sha256':hashlib.sha256(image.tobytes()).hexdigest(),'geometry':geometry}
            rows.append(row)
    data={'source_sha256':file_sha(SOURCE),'reference_rgb_sha256':old['reference_rgb_sha256'],
          'reference_stations':[{'sequence':0,'rgb_sha256':old['reference_rgb_sha256'],'zone':ZONE},
                                {'sequence':1020,'timestamp':timestamp,'rgb_sha256':hashlib.sha256(reference.tobytes()).hexdigest(),
                                 'zone':NEW_ZONE,'canonical_to_station':transfer.tolist()}],
          'manual_recalibration':True,'plan_sha256':file_sha(OUT/'plan.json'),'frames':rows,
          'scope':read(OUT/'plan.json')['scope']}
    save(OUT/'registration.json',data)
    from collections import Counter
    print('Full original-source station geometry:',len(rows),Counter('registered' if r['geometry']['valid'] else r['geometry']['reason'] for r in rows),flush=True)


if __name__=='__main__':run()
