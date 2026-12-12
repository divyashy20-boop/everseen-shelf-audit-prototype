"""Independent audit of this chat's explicit one-based hand-label transcription."""
import hashlib,json
from pathlib import Path

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    review=Path('runs/visibility-v2-review'); record=Path('runs/visibility-v2-user-review')
    manifest=json.loads((review/'manifest.json').read_text()); labels_path=review/'labels_user_20261002.json'; labels=json.loads(labels_path.read_text())
    source=Path('experiments/visibility_eval/reviews/merl_v2_user_20261002.json'); errors=[]
    def check(ok,message):
        if not ok: errors.append(message)
    expected={(n,'shelf_right_bottom') for n in (1,2,3,4,5,23,24)}|{(n,'shelf_left_bottom') for n in (11,14,15,16)}
    check(sha(source)==sha(record/'observations.json')==labels['annotation_source']['observations_sha256'],'verbatim user observations preserved')
    check(sha(labels_path)==labels_path.with_suffix('.sha256').read_text().strip()==sha(record/labels_path.name),'source/import/freeze exact bytes')
    check(sha(review/'manifest.json')==labels['manifest_sha256']=='37c0652903024271eea12ea9e8aa4e5225eac8ea97f7e0ac254e706bf29cef40','original review binding')
    check(labels['reviewer']=={'id':'user-in-this-chat','kind':'human','blinded_to_predictions':True,'independently_adjudicated':False},'direct user confirmed blinding; no adjudication invented')
    check(len(labels['rows'])==len(manifest['rows'])==30,'all 30 review frames')
    zones={z['id'] for z in manifest['calibration']['zones']}; blocked=set(); clear=0
    for position,(row,original) in enumerate(zip(labels['rows'],manifest['rows']),1):
        check(row['sequence']==original['sequence'] and set(row['zones'])==zones,'source frame/zone mapping')
        for zone,value in row['zones'].items():
            hand=(position,zone) in expected
            check(value['visible'] is (not hand) and value['occluder']==('hand' if hand else 'none') and bool(value['note'].strip()),'explicit hand/clear transcription')
            if value['visible'] is False: blocked.add((position,zone))
            elif value['visible'] is True: clear+=1
    check(blocked==expected and clear==139,'exactly 11 specified blocked and 139 explicit remainder clear')
    result={'passed':not errors,'errors':errors,'checked_review_frames':30,'checked_zone_labels':150,
            'blocked':len(blocked),'clear':clear,'observations_sha256':sha(source),'labels_sha256':sha(labels_path),
            'verification_source_sha256':sha(__file__),'scope':'Independent mechanical mapping against the human statement. No second image reviewer or independent adjudication.'}
    (record/'verification.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2)); return not errors

if __name__=='__main__': raise SystemExit(0 if main() else 1)
