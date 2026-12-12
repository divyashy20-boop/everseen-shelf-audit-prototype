"""Freeze a dense diagnostic source-only review around human-identified interactions."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from shelf_audit.sku_retrieval import file_sha

def main():
    output=Path('experiments/visibility_dense/protocol.json')
    if output.exists(): raise ValueError('Preserve dense review protocol')
    source=Path('runs/visibility-v2-review/labels_user_20261002.json')
    if file_sha(source)!=source.with_suffix('.sha256').read_text().strip(): raise ValueError('Human source labels changed')
    p=json.loads(Path('experiments/camera_coverage/review_protocol.json').read_text())
    p.update(groups=[
        {'id':'window_1','split':'recovery-diagnostic','start':42,'focus_zone':'shelf_right_bottom','review_title':'Sequence 1: Right bottom (42-50 s)'},
        {'id':'window_2','split':'recovery-diagnostic','start':74,'focus_zone':'shelf_left_bottom','review_title':'Sequence 2: Left bottom (74-82 s)'},
        {'id':'window_3','split':'recovery-diagnostic','start':90,'focus_zone':'shelf_left_bottom','review_title':'Sequence 3: Left bottom (90-98 s)'},
        {'id':'window_4','split':'recovery-diagnostic','start':107,'focus_zone':'shelf_right_bottom','review_title':'Sequence 4: Right bottom (107-115 s)'}],
        offset_seconds=[i/4 for i in range(33)],
        selection='Four fixed eight-second windows around human-identified obstruction episodes; first original PTS at/after 0.25-second targets. Selection uses prior human observations, not new model predictions.',
        review_basis={'labels':str(source),'sha256':file_sha(source),'report':'docs/VISIBILITY_USER_REVIEW.md'},
        label_rule='Review every cyan zone independently: blocked for foreground hand/person/object obscuring products, clear only when confidently no foreground obstruction, unknown for ambiguous/hidden image evidence. Focus zones guide navigation only; other zones are not assumed clear.',
        scope='Dense source-only diagnostic around known episodes from one previously reviewed camera/subject. Overlapping prior frames are recorded, not promoted to unseen validation. No label transfer, threshold tuning, new model predictions, automatic clear or operational alerts. Human labels required; sequence boundaries/gaps reset recovery. A sequence without sufficient clear tail is censored, not assumed recovered.')
    p['recovery']={'clear_seconds':2,'min_clear_observations':3,'max_gap':0.75}
    output.write_text(json.dumps(p,indent=2),encoding='utf-8')
    print(json.dumps({'protocol':str(output),'frames':132,'zones_per_frame':5,'model_calls':0}))

if __name__=='__main__': main()
