import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from shelf_audit.rpc_data import prepare_rpc


class RPCMembershipTests(unittest.TestCase):
    def fixture(self,root):
        pins={}
        cats=[{'id':i,'name':f'product_{i}'} for i in range(1,201)]
        for split in ('train','val','test'):
            images=[]; anns=[]
            for at,level in enumerate(('easy','medium','hard')):
                image_id=at
                images.append({'id':image_id,'file_name':f'{split}_{at}.jpg',
                               'width':100,'height':100,'level':level})
                for cid in range(1,201):
                    # Catalog exemplars must have unique image IDs per product.
                    if split=='train':
                        image_id=cid
                        if at: continue
                        images.append({'id':cid,'file_name':f'train_sku_{cid}.jpg','width':100,'height':100})
                    anns.append({'id':len(anns),'image_id':image_id,'category_id':cid,'bbox':[1,1,10,20]})
            payload=json.dumps({'categories':cats,'images':images,'annotations':anns}).encode()
            (root/f'instances_{split}2019.json').write_bytes(payload)
            pins[split]=hashlib.sha256(payload).hexdigest()
        return pins

    def test_entire_unknown_skus_are_disjoint_and_do_not_enter_open_catalog(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); pins=self.fixture(root)
            manifest=prepare_rpc(root,pins,references=1,scenes_per_level=1)
            known=set(manifest['known']); val=set(manifest['unknown_validation']); test=set(manifest['unknown_test'])
            self.assertEqual((len(known),len(val),len(test)),(160,20,20))
            self.assertFalse(known&val or known&test or val&test)
            self.assertEqual({r['sku'] for r in manifest['validation']},known|val)
            self.assertEqual({r['sku'] for r in manifest['test']},known|test)
            self.assertEqual(manifest['validation_omitted_other_unknown_queries'],60)
            self.assertEqual(manifest['test_omitted_other_unknown_queries'],60)
            self.assertTrue(all(r['split']=='train' for r in manifest['gallery']))
            self.assertEqual(manifest,prepare_rpc(root,pins,references=1,scenes_per_level=1))

    def test_modified_annotation_source_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); pins=self.fixture(root)
            path=root/'instances_val2019.json'; path.write_bytes(path.read_bytes()+b' ')
            with self.assertRaisesRegex(ValueError,'hash changed: val'):
                prepare_rpc(root,pins,references=1,scenes_per_level=1)
