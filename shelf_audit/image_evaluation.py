"""Class-independent one-to-one matching and end-to-end identity accounting."""
import math

from .domain import iou


def validate_box(box):
    if len(box)!=4 or not all(math.isfinite(v) for v in box) or box[0]>=box[2] or box[1]>=box[3]:
        raise ValueError('Invalid evaluation box')


def match_predictions(predictions,truth,threshold=.3,iou_threshold=.5):
    if not 0<=threshold<=1 or not 0<iou_threshold<=1: raise ValueError('Invalid matching threshold')
    if len({r['annotation_id'] for r in truth})!=len(truth): raise ValueError('Duplicate ground truth identity')
    for record in truth: validate_box(record['bbox'])
    for record in predictions:
        validate_box(record['bbox'])
        if not math.isfinite(record['confidence']) or not 0<=record['confidence']<=1:
            raise ValueError('Invalid detector confidence')
    order=sorted((i for i,r in enumerate(predictions) if r['confidence']>=threshold),
                 key=lambda i:(-predictions[i]['confidence'],i))
    available=set(range(len(truth))); matches=[]
    for index in order:
        best=max(available,key=lambda j:(iou(predictions[index]['bbox'],truth[j]['bbox']),-j)) if available else None
        overlap=iou(predictions[index]['bbox'],truth[best]['bbox']) if best is not None else 0
        if best is not None and overlap>=iou_threshold:
            available.remove(best); matches.append({'prediction':index,'truth':best,'iou':overlap})
        else: matches.append({'prediction':index,'truth':None,'iou':overlap})
    return matches,sorted(available)


def evaluate_scenes(scenes,known,focus_unknown,threshold,iou_threshold=.5):
    if not scenes: raise ValueError('Empty evaluation scenes')
    known=set(known); focus_unknown=set(focus_unknown)
    if known&focus_unknown: raise ValueError('Known/unknown pools overlap')
    keys=('images','truth','predictions','matched','unmatched_predictions','missed_truth','accepted',
          'known_truth','known_matched','known_missed','known_accepted','known_correct','known_wrong',
          'known_rejected','matched_known_nearest_correct','unknown_truth','unknown_matched','unknown_accepted',
          'focus_unknown_truth','focus_unknown_matched','focus_unknown_accepted','other_unknown_accepted',
          'unmatched_accepted','oracle_known_correct','matched_oracle_known_correct',
          'crop_lost_oracle_correct','crop_gained_correct')
    counts=dict.fromkeys(keys,0); overlaps=[]
    for scene in scenes:
        truth=scene['truth']; predictions=scene['predictions']
        matches,missed=match_predictions(predictions,truth,threshold,iou_threshold)
        counts['images']+=1; counts['truth']+=len(truth); counts['predictions']+=len(matches)
        counts['missed_truth']+=len(missed)
        counts['known_missed']+=sum(truth[i]['sku'] in known for i in missed)
        for record in truth:
            is_known=record['sku'] in known
            counts['known_truth' if is_known else 'unknown_truth']+=1
            counts['focus_unknown_truth']+=record['sku'] in focus_unknown
            counts['oracle_known_correct']+=is_known and record.get('oracle_sku')==record['sku']
        for match in matches:
            prediction=predictions[match['prediction']]; accepted=prediction['sku'] is not None
            counts['accepted']+=accepted
            if match['truth'] is None:
                counts['unmatched_predictions']+=1; counts['unmatched_accepted']+=accepted; continue
            counts['matched']+=1; overlaps.append(match['iou'])
            record=truth[match['truth']]
            if record['sku'] in known:
                correct=prediction['sku']==record['sku']
                oracle_correct=record.get('oracle_sku')==record['sku']
                counts['known_matched']+=1; counts['known_accepted']+=accepted
                counts['known_correct']+=correct; counts['known_wrong']+=accepted and not correct
                counts['known_rejected']+=not accepted
                counts['matched_known_nearest_correct']+=bool(prediction.get('candidates')) and prediction['candidates'][0][0]==record['sku']
                counts['matched_oracle_known_correct']+=oracle_correct
                counts['crop_lost_oracle_correct']+=oracle_correct and not correct
                counts['crop_gained_correct']+=not oracle_correct and correct
            else:
                counts['unknown_matched']+=1; counts['unknown_accepted']+=accepted
                focus=record['sku'] in focus_unknown
                counts['focus_unknown_matched']+=focus
                counts['focus_unknown_accepted' if focus else 'other_unknown_accepted']+=accepted
    divide=lambda a,b:counts[a]/counts[b] if counts[b] else None
    precision=divide('matched','predictions') or 0.; recall=divide('matched','truth') or 0.
    metrics={'detection_precision':precision,'detection_recall':recall,
        'detection_f1':2*precision*recall/(precision+recall) if precision+recall else 0.,
        'known_detector_recall':divide('known_matched','known_truth'),
        'known_identity_coverage':divide('known_accepted','known_truth'),
        'correct_known_identity_recall':divide('known_correct','known_truth'),
        'accepted_matched_known_precision':divide('known_correct','known_accepted'),
        'accepted_identity_precision':divide('known_correct','accepted'),
        'matched_known_rejection_rate':divide('known_rejected','known_matched'),
        'matched_known_nearest_accuracy':divide('matched_known_nearest_correct','known_matched'),
        'all_unknown_false_accept_per_gt':divide('unknown_accepted','unknown_truth'),
        'matched_all_unknown_false_accept':divide('unknown_accepted','unknown_matched'),
        'focus_unknown_false_accept_per_gt':divide('focus_unknown_accepted','focus_unknown_truth'),
        'matched_focus_unknown_false_accept':divide('focus_unknown_accepted','focus_unknown_matched'),
        'oracle_correct_known_coverage':divide('oracle_known_correct','known_truth'),
        'matched_oracle_correct_known_coverage':divide('matched_oracle_known_correct','known_matched'),
        'matched_detected_crop_correct_known_coverage':divide('known_correct','known_matched'),
        'mean_matched_iou':sum(overlaps)/len(overlaps) if overlaps else None}
    if counts['known_missed']+counts['known_rejected']+counts['known_wrong']+counts['known_correct']!=counts['known_truth']:
        raise ValueError('Known-product error accounting differs')
    return {'counts':counts,'metrics':metrics}


def select_detector_threshold(rows):
    if not rows or any(row['split']!='validation' for row in rows):
        raise ValueError('Threshold selection requires validation only')
    return max(rows,key=lambda row:(row['result']['metrics']['detection_f1'],row['threshold']))
