import unittest
import json
from pathlib import Path

ROUTER={'min_detector_confidence':.3,'low_similarity':.65,'exit_similarity':.95,'exit_margin':.15}


class AdaptiveTests(unittest.TestCase):
    def test_pinned_adaptive_profile_requires_router_and_matching_model(self):
        import tempfile
        from shelf_audit.image_postprocess import load_postprocess_policy
        value={'schema_version':1,'query_method':'adaptive_rotations','router':ROUTER,
               'source_pins':{'detector_sha256':'detector','sku_encoder_id':'encoder','gallery_sha256':'gallery'},
               'geometry':{'method':'hard','iou_threshold':.4,'score_floor':.2},
               'identity':{'min_detector_confidence':.3,'sku_policy':{'threshold':.85,'margin':.05}}}
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'selection.json'; path.write_text(json.dumps(value))
            self.assertEqual(load_postprocess_policy(path,'detector','encoder','gallery',.2)['router'],ROUTER)
            with self.assertRaisesRegex(ValueError,'provenance'): load_postprocess_policy(path,'wrong','encoder','gallery',.2)
            value.pop('router'); path.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError,'router'): load_postprocess_policy(path,'detector','encoder','gallery',.2)

    def test_routes_use_scores_only_and_guard_invalid_thresholds(self):
        from shelf_audit.adaptive_recognition import route_record,validate_router
        from tests.test_image_postprocess import record
        strong=record(); strong.update(similarity=.97,margin=.2,candidates=[['a',.97],['b',.77]])
        self.assertEqual(route_record(strong,ROUTER),'confident_tight')
        self.assertEqual(route_record(dict(strong,sku='unknown',truth='invented'),ROUTER),'confident_tight')
        self.assertEqual(route_record(dict(strong,confidence=.25),ROUTER),'low_detector_confidence')
        low=dict(strong,similarity=.6,margin=.1,candidates=[['a',.6],['b',.5]])
        self.assertEqual(route_record(low,ROUTER),'low_similarity')
        self.assertEqual(route_record(record(),ROUTER),'extra_rotations')
        for value in (float('nan'),True,1.1):
            with self.assertRaises(ValueError): validate_router(dict(ROUTER,exit_similarity=value))
            with self.assertRaises(ValueError): route_record(dict(strong,confidence=value),ROUTER)
        with self.assertRaises(ValueError): validate_router(dict(ROUTER,low_similarity=.99))

    def test_only_ambiguous_crop_gets_three_extra_views_and_tight_is_reused(self):
        import numpy as np
        from PIL import Image
        from shelf_audit.domain import Detection
        from shelf_audit.image_pipeline import ImagePipeline
        from shelf_audit.sku_retrieval import SKUGallery
        class Detector:
            def detect(self,image):
                return [Detection((i*.25,0,(i+1)*.25,.5),.25 if i==3 else .9) for i in range(4)]
        class Encoder:
            encoder_id='test'
            def __init__(self): self.count=0; self.batches=[]
            def encode(self,images):
                values=np.array([[1,0],[2**-.5,2**-.5],[-1,0],[1,0],[0,1],[0,1],[0,1]],dtype=np.float32)
                at=self.count; self.count+=len(images); self.batches.append(len(images))
                return values[at:self.count]
        encoder=Encoder(); gallery=SKUGallery([[1,0],[0,1]],['a','b'],'test')
        post={'geometry':{'method':'hard','iou_threshold':.4,'score_floor':.2},'query_method':'adaptive_rotations',
              'router':ROUTER,'identity':{'min_detector_confidence':.3,'sku_policy':{'threshold':.8,'margin':.1}}}
        pipe=ImagePipeline(Detector(),encoder,gallery,{'threshold':.8,'margin':.1},batch_size=2,device='cpu',postprocess=post)
        result=pipe.predict(Image.new('RGB',(100,100))); rows=result['predictions']
        self.assertEqual(encoder.batches,[2,2,2,1]); self.assertEqual(result['timing']['encoder_view_count'],7)
        self.assertEqual([r['recognition_route'] for r in rows],['confident_tight','extra_rotations','low_similarity','low_detector_confidence'])
        self.assertEqual(rows[1]['sku'],'b'); self.assertIsNone(rows[3]['sku'])
        self.assertAlmostEqual(rows[1]['routing_evidence']['tight_similarity'],2**-.5,places=6)
        self.assertAlmostEqual(rows[1]['routing_evidence']['tight_margin'],0,places=6)
        self.assertGreater(rows[1]['similarity'],rows[1]['routing_evidence']['tight_similarity'])
        self.assertEqual([len(r['query_view_metadata']) for r in rows],[1,4,1,1])
        self.assertEqual([m['rotation_degrees'] for m in rows[1]['query_view_metadata']],[0,90,180,270])

    def test_empty_input_and_encoder_count_mismatch(self):
        from PIL import Image
        from shelf_audit.adaptive_recognition import adaptive_rank
        class Encoder:
            def encode(self,images): return [[1,0],[1,0]]
        self.assertEqual(adaptive_rank(Image.new('RGB',(10,10)),[],None,None,ROUTER),([],0))
        with self.assertRaisesRegex(ValueError,'count'):
            adaptive_rank(Image.new('RGB',(10,10)),[{'bbox':[0,0,1,1]}],Encoder(),None,ROUTER)

    def test_fresh_manifest_is_disjoint_stratified_and_preserves_all_truth(self):
        import zipfile,hashlib,random
        root=Path(__file__).resolve().parents[1]
        manifest=json.loads((root/'experiments/adaptive_recognition/fresh_manifest.json').read_text())
        all_names=set(); excluded=set(manifest['excluded_previous_names'])
        for split,key in [('val','validation'),('test','test')]:
            with zipfile.ZipFile(root/f'runs/rpc-source/instances_{split}2019.json.zip') as archive:
                raw=archive.read(archive.namelist()[0])
            self.assertEqual(hashlib.sha256(raw).hexdigest(),manifest['annotation_sha256'][split])
            source=json.loads(raw); scenes=manifest[key+'_scenes']; names={i['file_name'] for i in scenes}
            self.assertFalse(names&excluded); self.assertFalse(names&all_names); all_names|=names
            expected=[]
            for level in ('easy','medium','hard'):
                pool=sorted([i for i in source['images'] if i['level']==level and i['file_name'] not in excluded],key=lambda i:i['file_name'])
                random.Random(manifest['seed']).shuffle(pool); expected.extend(pool[:60])
                self.assertEqual(sum(i['level']==level for i in scenes),60)
            self.assertEqual(scenes,sorted(expected,key=lambda i:i['file_name']))
            ids={i['id'] for i in scenes}
            self.assertEqual(manifest[key+'_annotations'],[a for a in source['annotations'] if a['image_id'] in ids])
