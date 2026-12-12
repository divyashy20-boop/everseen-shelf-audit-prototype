"""Author action intervals are supplied negative visibility evidence, not a learned gate."""
import json
from pathlib import Path
import scipy.io
source=Path('runs/video-source'); mat=scipy.io.loadmat(source/'1_1_label.mat'); spans=[]
# Original selected MP4 is30fps. Declare the ordinal-frame mapping explicitly.
for label,records in enumerate(mat['tlabs'].flatten(),1):
 for start,end in records:
  spans.append({'start':(int(start)-1)/30,'end':int(end)/30,'visible':False,'classes':[label]})
merged=[]
for row in sorted(spans,key=lambda s:s['start']):
 if merged and row['start']<=merged[-1]['end']:
  merged[-1]['end']=max(merged[-1]['end'],row['end']); merged[-1]['classes']=sorted(set(merged[-1]['classes']+row['classes']))
 else: merged.append(row)
value={'schema_version':1,'source_video_sha256':json.loads((source/'source.json').read_text())['video_sha256'],
 'label_sha256':json.loads((source/'source.json').read_text())['label_sha256'],
 'mapping':'Assume original label spans are1-based inclusive video-frame ordinals; selected original video measured30fps. Convert[start-1,end)/30. No action-accuracy evaluation; this is an explicit supplied replay adapter.',
 'scope':'Every author-labeled action is conservatively marked blocked; all unannotated time remains unknown, never automatically clear.',
 'segments':merged}
(source/'visibility.json').write_text(json.dumps(value,indent=2))
print('Merged supplied blocked intervals:',len(merged))
