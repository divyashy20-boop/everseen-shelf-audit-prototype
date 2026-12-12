"""Declared before validation exploration; no detector fitting or test tuning."""
GEOMETRIES=[{'method':'none','iou_threshold':1.,'score_floor':.2}]+[
    {'method':method,'iou_threshold':overlap,'score_floor':.2}
    for method in ('hard','linear_soft') for overlap in (.3,.4,.5,.6,.7,.8,.9)]
IDENTITIES=[{'min_detector_confidence':confidence,
             'sku_policy':{'threshold':similarity,'margin':margin,'reject_all':False}}
            for confidence in (.2,.3,.4,.5)
            for similarity in (.7,.75,.8,.85,.9,.95)
            for margin in (0.,.02,.05,.08,.1,.15)]
PROTOCOL={'schema_version':1,'detector_threshold':.2,'match_iou':.5,
    'geometry_candidates':GEOMETRIES,'identity_candidates':IDENTITIES,
    'targets':{'max_detection_recall_loss':.01,'min_all_accepted_identity_precision':.95,
               'max_matched_unknown_false_accept':.05},
    'selection':{'geometry':'Max validation generic detection F1 subject to recall >= frozen baseline minus 0.01; ties recall, fewer removed boxes, earlier candidate.',
                 'identity':'Max validation correct-known identity recall at >=95% all-accepted precision and <=5% detected-unknown acceptance. Ties precision, earlier candidate. If none feasible retain frozen SKU policy.',
                 'coverage':'Report gain or loss against frozen baseline; constraints do not guarantee coverage improvement.'},
    'scope':'Fixed cached detector/ranking replay; previously inspected RPC cohort, not a new blind test. Full test data accessed only after policy serialization; model weights and gallery fixed.',
    'sources':['https://docs.pytorch.org/vision/stable/generated/torchvision.ops.nms.html',
               'https://arxiv.org/abs/1704.04503']}
