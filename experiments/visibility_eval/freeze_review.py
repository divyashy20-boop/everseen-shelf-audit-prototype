"""Record actual source-only assistant review; these are provisional, not human truth."""
import json
from pathlib import Path
from hashlib import sha256

for folder in ('runs/visibility-review','runs/visibility-reach-review'):
    root=Path(folder); output=root/'labels_assistant.json'
    if output.exists(): raise ValueError('Preserve frozen provisional labels')
    template=json.loads((root/'labels_template.json').read_text())
    template['reviewer']={'id':'codex-source-image-review-v1','kind':'assistant','blinded_to_predictions':True,
                          'independently_adjudicated':False,
                          'scope':'Reviewed original-zone images/contact sheets before model predictions on this cohort. Same assistant designed prototype; not independent human ground truth.'}
    for row in template['rows']:
        for zone in row['zones']:
            row['zones'][zone]={'visible':True,'occluder':'none','note':'No visible foreground obstruction inside this calibrated rectangle; this does not certify hidden stock or all shelf rows.'}
        row['scene_note']='Visible lower-shelf interactions, where present, are outside the calibrated product rectangles. Do not interpret zone-clear as scene-wide clear.'
        if row['sequence']==3602:
            row['zones']['shelf_right_lower']={'visible':None,'occluder':'uncertain','note':'Hand touches shelf lip at lower zone boundary; exact foreground product obstruction cannot be confidently judged.'}
    output.write_text(json.dumps(template,indent=2),encoding='utf-8')
    (root/'labels_assistant.sha256').write_text(sha256(output.read_bytes()).hexdigest()+'\n')
    print(folder,sha256(output.read_bytes()).hexdigest())
