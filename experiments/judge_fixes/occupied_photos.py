"""Cached public-photo evidence to per-product annotation-zone shortage probes.

Ground-truth boxes define artificial occupied ROIs, not real retail bin rules.
No new neural run or identity edits. Unmatched/misnamed products can still
produce false SKU-absence candidates when no uncertainty object covers a ROI.
Report that risk separately from detected-unknown holds.
"""
import json
from collections import Counter
from pathlib import Path
from experiments.end_to_end.photo_video import ROOT,read,save,file_sha
from shelf_audit.domain import Zone,Detection,iou
from shelf_audit.engine import audit,TemporalValidator

OUT=ROOT/'runs/occupied-photo-safety-v1'
SCENES=ROOT/'runs/fresh-adaptive/artifacts/test_scenes.json'
GALLERY=ROOT/'runs/sku-adaptation/artifacts/gallery_open/gallery.json'

def main():
    if OUT.exists():raise ValueError('Preserve photo safety evidence')
    OUT.mkdir()
    scenes=read(SCENES);known=set(read(GALLERY)['classes'])
    save(OUT/'protocol.json',{'scene_sha256':file_sha(SCENES),'gallery_sha256':file_sha(GALLERY),
         'scope':__doc__,'zone_rule':'For every enrolled truth product, GT xyxy plus0.005 normalised padding defines an occupied artificial ROI; expected is its actual enrolled SKU, minimum1. All cached outputs remain, including weak and unknown; no naming injected.',
         'match_iou':.5,'temporal_replay_seconds':[0,3,6],'module_sha256':file_sha(__file__)})
    rows=[];stats=Counter();examples=[]
    for scene in scenes:
        detections=[Detection(p['bbox'],p['confidence'],p.get('sku')) for p in scene['predictions']]
        for truth in scene['truth']:
            if truth['sku'] not in known:continue
            x1,y1,x2,y2=truth['bbox'];bbox=[max(0,x1-.005),max(0,y1-.005),min(1,x2+.005),min(1,y2+.005)]
            z=Zone('occupied_probe',bbox,expected={truth['sku']:1},allowed=list(known),ordered=False)
            issues,state=audit([z],detections,{},0)
            v=TemporalValidator();events=[]
            for t in (0,3,6):events+=v.update(t,None if state[0]['uncertain'] else issues)
            matched=[p for p in scene['predictions'] if iou(p['bbox'],truth['bbox'])>=.5]
            unknown_match=any(p.get('sku') is None for p in matched)
            false=any(e['kind']=='SHELF_STOCKOUT' and e['status']=='OPEN' for e in events)
            row={'image':scene['image'],'image_sha256':scene['source_image_sha256'],'annotation_id':truth['annotation_id'],
                 'expected_sku':truth['sku'],'zone':bbox,'true_occupied':True,'matched_detector':bool(matched),
                 'matched_unknown':unknown_match,'occupancy':state[0]['occupancy'],
                 'held':state[0]['uncertain'],'false_stockout_open':false,'events':events}
            rows.append(row);stats['occupied_known_truth_probes']+=1;stats['false_stockout_openings']+=false
            stats['matched_unknown_probes']+=unknown_match;stats['false_openings_with_matched_unknown']+=false and unknown_match
            stats['no_matching_detection']+=not matched;stats['false_openings_no_matching_detection']+=false and not matched
            if false and len(examples)<12:examples.append(row)
    summary={'counts':dict(stats),'false_stockout_probe_rate':stats['false_stockout_openings']/stats['occupied_known_truth_probes'],
             'detected_unknown_false_stockout_rate':stats['false_openings_with_matched_unknown']/stats['matched_unknown_probes'],
             'physical_bin_field_rate':None,'fresh_neural_calls':0,
             'scope':'Previously measured RPC checkout photos, annotation-defined artificial per-item zones and repeated static predictions. Diagnostic absence-safety probes, not real-bin/independent event accuracy, calibrated field false-alerts or automatic visibility. Uses saved selected adaptive profile, separate from physical384D one-view profile.',
             'example_false_openings':examples}
    save(OUT/'probes.json',rows);save(OUT/'summary.json',summary);print(json.dumps({k:v for k,v in summary.items() if k!='example_false_openings'}))

if __name__=='__main__':main()
