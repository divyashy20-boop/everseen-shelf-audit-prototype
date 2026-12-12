"""Transcribe explicit chat review into source-bound labels, without inspecting model outputs."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from shelf_audit.sku_retrieval import file_sha
from shelf_audit.visibility_labels import validate_labels

def main(observations,output):
    supplied=json.loads(observations.read_text(encoding='utf-8'))
    review=Path(supplied['review']); manifest_path=review/'manifest.json'; manifest=json.loads(manifest_path.read_text())
    if supplied['schema_version']!=1 or file_sha(manifest_path)!=supplied['manifest_sha256']:
        raise ValueError('Direct review/source manifest mismatch')
    if supplied['blinded_to_predictions'] is not True or supplied['independently_adjudicated'] is not False:
        raise ValueError('This transcription requires an explicit human blinding confirmation and no invented adjudication')
    if supplied['other_zone_visibility'] is not True:
        raise ValueError('Explicit all-other-zone clear observation required; never infer clear from silence')
    if output.exists(): raise ValueError('Preserve recorded human observations; choose another output')
    rows=manifest['rows']; zones={z['id'] for z in manifest['calibration']['zones']}; blocked={}
    for item in supplied['blocked_ranges']:
        first,last=item['first'],item['last']; zone=item['zone']
        if type(first) is not int or type(last) is not int or not 1<=first<=last<=len(rows) or zone not in zones or item['occluder']!='hand':
            raise ValueError('Invalid direct-review range/zone')
        for position in range(first,last+1):
            key=(position,zone)
            if key in blocked: raise ValueError('Duplicate direct-review zone observation')
            blocked[key]=item
    value={'schema_version':1,'label_schema':manifest['protocol']['label_schema'],'manifest_sha256':file_sha(manifest_path),
        'reviewer':{'id':supplied['reviewer_id'],'kind':'human','blinded_to_predictions':True,'independently_adjudicated':False},
        'annotation_source':{'kind':'direct_user_chat_transcription','observations_file':str(observations),
            'observations_sha256':file_sha(observations),'interpretation':supplied['interpretation'],'assistant_added_visual_judgments':False},'rows':[]}
    mapping=[]
    for position,source in enumerate(rows,1):
        records={}
        for zone in sorted(zones):
            hand=(position,zone) in blocked
            records[zone]={'visible':not hand,'occluder':'hand' if hand else 'none',
                'note':f'Direct human review: hand in {zone} at review-page frame {position}.' if hand else
                       f'Direct human review: no obstruction in this zone at review-page frame {position}; user explicitly stated all other zones were unobstructed.'}
            if hand: mapping.append({'review_page_frame':position,'sequence':source['sequence'],'timestamp':source['timestamp'],'zone':zone})
        value['rows'].append({'sequence':source['sequence'],'zones':records})
    validate_labels(value,manifest,file_sha(manifest_path))
    output.mkdir(parents=True)
    (output/'observations.json').write_bytes(observations.read_bytes())
    (output/'labels_user_20261002.json').write_text(json.dumps(value,indent=2),encoding='utf-8')
    audit={'observations_sha256':file_sha(observations),'manifest_sha256':file_sha(manifest_path),'labels_sha256':file_sha(output/'labels_user_20261002.json'),
        'frames':len(rows),'blocked_zone_observations':len(blocked),'clear_zone_observations':len(rows)*len(zones)-len(blocked),
        'blocked_mapping':mapping,'scope':'Mechanical transcription of direct human observations, not model-derived labels or independent adjudication.'}
    (output/'mapping.json').write_text(json.dumps(audit,indent=2),encoding='utf-8'); print(json.dumps(audit,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observations',type=Path,default=Path('experiments/visibility_eval/reviews/merl_v2_user_20261002.json'))
    parser.add_argument('--output',type=Path,default=Path('runs/visibility-v2-user-review'))
    a=parser.parse_args(); main(a.observations,a.output)
