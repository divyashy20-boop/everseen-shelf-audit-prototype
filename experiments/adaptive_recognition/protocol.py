"""Predeclared router grid; no fitting, no test tuning."""
from experiments.image_postprocess.protocol import IDENTITIES
ROUTERS=[{'min_detector_confidence':.3,'low_similarity':low,'exit_similarity':exit_score,'exit_margin':margin}
         for low in (.65,.75,.8) for exit_score in (.9,.95,1.) for margin in (.08,.15)]
PROTOCOL={'schema_version':1,'geometry':{'method':'hard','iou_threshold':.4,'score_floor':.2},
 'routers':ROUTERS,'identity_candidates':IDENTITIES,'maximum_mean_views':2.5,
 'minimum_all_accepted_precision':.95,'maximum_matched_unknown_acceptance':.05,
 'selection':'Validation only. Max correct-known recall under precision/unknown/view-budget constraints; ties precision, fewer mean views, earlier router and gate. No feasible candidate: reject-all research fallback.',
 'test_rule':'Save selection before test recognition. Evaluate only selected adaptive policy and two declared frozen tight/all-rotation baselines; no test tuning.',
 'freshness':'Unused official RPC photos; all 200-class GT retained. Same catalog, projection, public domain and held-out classes seen during previous calibration. Not unseen-SKU/store or shelf video evidence.',
 'reference_policy':{'min_detector_confidence':.3,'sku_policy':{'threshold':.85,'margin':.05,'reject_all':False}},
 'sources':['https://rpc-dataset.github.io/','https://arxiv.org/abs/1702.07811']}
