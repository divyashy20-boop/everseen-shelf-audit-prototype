"""One prespecified motion preprocessing check; no neural inference or sweep."""
import sys
from collections import Counter
import av
from experiments.end_to_end.photo_video import ROOT, read, save, file_sha

OUT = ROOT / 'runs/physical-lifecycle-motion-v1'


def run():
    if OUT.exists():
        raise ValueError('Keep previous motion check')
    OUT.mkdir()
    sys.path.insert(0,str(ROOT/'tools/registration-runtime'))
    from shelf_audit.camera_geometry import CameraCalibration
    from .registered import RegistrationIndex
    from .motion import RegisteredMotionGate,POLICY
    source = ROOT/'runs/physical-lifecycle-sources-v1/mart/original.mp4'
    labels = read(ROOT/'runs/physical-lifecycle-labels-v1/labels.json')
    save(OUT/'plan.json',{'policy':POLICY,'source_sha256':file_sha(source),
         'motion_harness_sha256':file_sha(ROOT/'experiments/physical_lifecycle/motion.py'),
         'selection':'Single fixed Gaussian9/sigma2 and median additive brightness compensation, declared before reading candidate outcomes. Same 20 intensity and .04 motion limits. No threshold search.',
         'acceptance':'Original removal and return interactions must still trigger motion; manually blocked visibility independently vetoes all interaction intervals. Check safe settling availability before another GPU execution.',
         'scope':'Consumed-source engineering diagnostic, not held-out motion accuracy or automatic hand visibility.'})
    cal=CameraCalibration('motion-check','left-v1',478,850,(0,0,478,850),
                         (('left_slot',tuple(labels['zone_reference_xyxy'])),),labels['source_sha256'])
    index=RegistrationIndex(ROOT/'runs/physical-lifecycle-inspection-v2/registration.json',cal)
    gate=RegisteredMotionGate(index)
    frames=[]
    with av.open(source) as video:
        for seq,f in enumerate(video.decode(video=0)):
            t=float(f.pts*f.time_base)
            if t>33:break
            q=gate.measure(f.to_image().convert('RGB'))
            frames.append({'sequence':seq,'timestamp':t,'motion':q['motion'],
                           'motion_uncompensated':q['motion_uncompensated'],
                           'brightness_offset':q['motion_brightness_offset']})
    windows=[]
    for start,end,label in ((0,3.2,'baseline'),(3.2,5.5,'bottle_removal'),(14.7,23,'clear_shortage'),
                            (23,25.3,'bottle_return'),(25.3,29.3,'clear_return')):
        rows=[r for r in frames if start<=r['timestamp']<end]
        windows.append({'start':start,'end':end,'label':label,
             'motion_flags':sum(r['motion']>=.04 for r in rows),
             'original_motion_flags':sum(r['motion_uncompensated']>=.04 for r in rows),
             'max_motion':max(r['motion'] for r in rows)})
    assert all(r['motion_flags']>0 for r in windows if r['label'] in ('bottle_removal','bottle_return'))
    save(OUT/'result.json',{'windows':windows,'frames':frames,'neural_calls':0,
         'detector_identity_temporal_thresholds_changed':False,'no_independent_accuracy_claim':True})
    print(windows,flush=True)


if __name__=='__main__':
    run()
