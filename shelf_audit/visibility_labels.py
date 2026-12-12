"""Strict offline zone-label contracts; labels never enter model-only metrics."""
import json
from pathlib import Path
from .sku_retrieval import file_sha


def validate_labels(value,manifest,manifest_sha256):
    if value.get('schema_version')!=1 or value.get('label_schema')!=manifest['protocol']['label_schema']:
        raise ValueError('Unsupported visibility label schema')
    if value.get('manifest_sha256')!=manifest_sha256: raise ValueError('Visibility labels/source manifest mismatch')
    reviewer=value.get('reviewer',{})
    if not isinstance(reviewer.get('id'),str) or not reviewer['id'] or reviewer.get('kind') not in ('assistant','human'):
        raise ValueError('Explicit reviewer ID/kind required')
    if reviewer.get('blinded_to_predictions') is not True or type(reviewer.get('independently_adjudicated')) is not bool:
        raise ValueError('Explicit blinded review and adjudication status required')
    if reviewer['kind']=='assistant' and reviewer['independently_adjudicated']: raise ValueError('Assistant review is not independently human-adjudicated')
    rows=value.get('rows'); source_rows=manifest['rows']; zones={z['id'] for z in manifest['calibration']['zones']}
    sequences=[r.get('sequence') for r in source_rows]
    if any(type(seq) is not int or seq<0 for seq in sequences) or any(a>=b for a,b in zip(sequences,sequences[1:])):
        raise ValueError('Original source samples must have distinct increasing frame IDs')
    if not isinstance(rows,list) or len(rows)!=len(source_rows): raise ValueError('One label row per original sample required')
    for row,source in zip(rows,source_rows):
        if type(row.get('sequence')) is not int or row['sequence']!=source['sequence']: raise ValueError('Labels must preserve distinct original sample order')
        records=row.get('zones')
        if not isinstance(records,dict) or set(records)!=zones: raise ValueError('Exactly every calibrated zone requires a label')
        for record in records.values():
            if not isinstance(record,dict) or 'visible' not in record: raise ValueError('Explicit visibility record required')
            visible=record.get('visible'); occluder=record.get('occluder')
            if visible is not None and type(visible) is not bool: raise ValueError('Visibility label must be boolean or unknown')
            if occluder not in ('none','hand','person','object','uncertain'): raise ValueError('Unknown occluder class')
            if visible is True and occluder!='none' or visible is False and occluder not in ('hand','person','object') or visible is None and occluder!='uncertain':
                raise ValueError('Visibility/occluder labels contradict')
            if not isinstance(record.get('note'),str) or not record['note'].strip(): raise ValueError('Review notes required')
    return value


def load_labels(path,manifest_path,freeze_path):
    if Path(freeze_path).read_text().strip()!=file_sha(path): raise ValueError('Frozen visibility labels changed')
    manifest=json.loads(Path(manifest_path).read_text())
    value=json.loads(Path(path).read_text())
    return validate_labels(value,manifest,file_sha(manifest_path)),manifest


def blocked_metrics(truth,predicted):
    if len(truth)!=len(predicted): raise ValueError('Label/prediction count mismatch')
    if any(v is not None and type(v) is not bool for v in list(truth)+list(predicted)): raise ValueError('Boolean/unknown metrics inputs required')
    labeled=[(t,p) for t,p in zip(truth,predicted) if t is not None]
    blocked=sum(t is False for t,p in labeled); clear=sum(t is True for t,p in labeled)
    tp=sum(t is False and p is False for t,p in labeled); fp=sum(t is True and p is False for t,p in labeled)
    unknown_blocked=sum(t is False and p is None for t,p in labeled)
    unsafe_clear=sum(t is False and p is True for t,p in labeled)
    return {'total_snapshots':len(truth),'excluded_unknown_truth':len(truth)-len(labeled),
            'labeled_blocked':blocked,'labeled_clear':clear,'blocked_true_positive':tp,'false_blocked':fp,
            'blocked_not_detected':blocked-tp,'blocked_left_unknown':unknown_blocked,'unsafe_clear':unsafe_clear,
            'clear_left_unknown':sum(t is True and p is None for t,p in labeled),
            'blocked_recall':tp/blocked if blocked else None,'blocked_precision':tp/(tp+fp) if tp+fp else None,
            'false_blocked_rate':fp/clear if clear else None,
            'automatic_clear_predictions':sum(p is True for t,p in zip(truth,predicted))}
