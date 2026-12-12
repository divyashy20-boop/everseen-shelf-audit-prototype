from experiments.image_postprocess.protocol import IDENTITIES

CANDIDATES=[{'name':f'{representation}_{method}','representation':representation,'query_method':method,
             'view_count':{'tight':1,'context10':1,'rotations4':4,'scales3':3}[method]}
            for representation in ('adapted','base') for method in ('tight','context10','rotations4','scales3')]
PROTOCOL={'schema_version':1,'candidates':CANDIDATES,'identity_candidates':IDENTITIES,
    'geometry':{'method':'hard','iou_threshold':.4,'score_floor':.2},'match_iou':.5,
    'reference_gallery':'Same 32 known training exemplars per SKU and quarter-turn variants; no validation/test or unknown exemplar references.',
    'aggregation':'Normalize each view in its representation space, mean then normalize; adapted projection is applied to each view before aggregation.',
    'selection':'Validation correct-known recall maximum at >=95% all-accepted precision and <=5% detected-unknown acceptance; ties precision, fewer encoder views, declared order.',
    'test_rule':'Only selected representation/query method evaluated on test, after selection.json is saved.',
    'new_fitting':False,'detector_inference':False,
    'scope':'Cached frozen detector boxes and previously inspected RPC cohort; no new blind or shelf-video claims.',
    'sources':['https://github.com/facebookresearch/dinov2','https://arxiv.org/abs/2002.01642']}
