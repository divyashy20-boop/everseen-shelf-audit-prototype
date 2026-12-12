"""Freeze lower-row geometry and source-point diagnostics before GPU evaluation."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from shelf_audit.sku_retrieval import file_sha

def main():
    folder=Path('experiments/camera_coverage')
    for name in ('protocol.json','review_protocol.json'):
        if (folder/name).exists(): raise ValueError('Preserve frozen protocol; use a new version')
    video='runs/video-source/1_1_crop.mp4'; old='configs/merl_camera_research.json'; new='configs/merl_camera_research_v2.json'
    assert file_sha(old)=='94473c40f001de537d974985f171f6b1460fd8ada4d412b27804653fd0c14466'
    p={'schema_version':1,'source_video':video,'source_video_sha256':file_sha(video),
       'calibration':new,'calibration_sha256':file_sha(new),'baseline_calibration':old,'baseline_calibration_sha256':file_sha(old),
       'sample_seconds':[44,60,76,77.7,81.06666666666666,109.4,113.7,120.06666666666666],
       'warmups':2,'bbox_absolute_tolerance':1e-6,'mask_fraction_absolute_tolerance':1e-12,
       'anchors':[{'sequence':2331,'point_xy':[420,292],'zone_id':'shelf_left_bottom','note':'Approximate visible hand/lower-product-row overlap in original t=77.7 frame.'},
                  {'sequence':3282,'point_xy':[724,307],'zone_id':'shelf_right_bottom','note':'Approximate visible hand/lower-shelf-lip interaction in original t=109.4 frame.'}],
       'scope':'Paired geometry/compute diagnostic on previously reviewed original frames. Anchors are two provisional assistant-selected points, not masks, product boxes, expert labels or heldout accuracy. Same detector/encoder/gallery/thresholds; alternating inference order. Original full-frame person mask computed once per sample then evaluated in both geometries. No labels supplied, automatic clear or operational alerts.'}
    (folder/'protocol.json').write_text(json.dumps(p,indent=2),encoding='utf-8')
    review=json.loads(Path('experiments/visibility_eval/protocol.json').read_text())
    review.update(calibration=new,calibration_sha256=file_sha(new),scope='Version 2 model-free review of the same six historical temporal groups. All five zones require new labels. These are reused frames, not unseen heldout validation. Independent human adjudication and balanced blocked/clear truth remain pending; no model predictions or automatic labels shown.')
    for group in review['groups']: group['split']='historical-review'
    (folder/'review_protocol.json').write_text(json.dumps(review,indent=2),encoding='utf-8')
    print(json.dumps({'protocol':str(folder/'protocol.json'),'new_calibration_sha256':p['calibration_sha256']}))

if __name__=='__main__': main()
