"""Product presence is independent of the ability to name the product.

NO_PRODUCT_DETECTED is a model observation, never proof that a bin is empty.
The visibility/geometry gate and temporal validator remain mandatory.
"""
def occupancy_evidence(zone, predictions, visible=True):
    hits = [p for p in predictions
            if min(p['bbox'][2], zone.bbox[2]) > max(p['bbox'][0], zone.bbox[0])
            and min(p['bbox'][3], zone.bbox[3]) > max(p['bbox'][1], zone.bbox[1])]
    unknown = [p for p in hits if p.get('sku') is None or p['confidence'] < .5
               or p.get('inference_geometry', {}).get('boundary_uncertain')]
    contained = all(p['bbox'][0] >= zone.bbox[0] and p['bbox'][1] >= zone.bbox[1]
                    and p['bbox'][2] <= zone.bbox[2] and p['bbox'][3] <= zone.bbox[3]
                    for p in hits)
    state = ('UNOBSERVABLE' if visible is not True else
             'OCCUPIED_UNKNOWN' if unknown else
             'OCCUPIED_KNOWN' if hits else 'NO_PRODUCT_DETECTED')
    return {'state': state, 'detected_objects': len(hits), 'unknown_or_weak_objects': len(unknown),
            'absence_eligible': visible is True and not unknown and contained,
            'scope': 'Detected occupancy only; a detector miss can still hide a product.'}
