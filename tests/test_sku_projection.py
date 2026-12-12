import copy
import importlib.util
import tempfile
from pathlib import Path
import unittest

from shelf_audit.sku_projection import select_validation_candidate


class SelectionTests(unittest.TestCase):
    def row(self,coverage=.2,precision=.96,unknown=.02,refs=800,epoch=None):
        return {'calibration':{'policy':{'reject_all':False},
            'targets':{'min_accepted_known_precision':.95,'max_unknown_false_accept':.05},
            'validation':{'correct_known_coverage':coverage,'accepted_known_precision':precision,'unknown_false_accept':unknown}},
            'open_references':refs,'projection_epoch':epoch}

    def test_high_coverage_cannot_override_precision_or_unknown_targets(self):
        rows={'safe':self.row(),'wrong':self.row(.9,.8),'unknown':self.row(.9,.99,.1)}
        self.assertEqual(select_validation_candidate(rows,list(rows)),'safe')

    def test_ties_prefer_smaller_gallery_without_projection(self):
        rows={'big':self.row(refs=20480),'learned':self.row(epoch=5),'small':self.row()}
        self.assertEqual(select_validation_candidate(rows,list(rows)),'small')


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('numpy'),'Torch/NumPy not installed')
class ProjectionTests(unittest.TestCase):
    def test_saved_transform_and_checksum_and_base_identity(self):
        import numpy as np
        from shelf_audit.sku_projection import build_projection,save_projection,load_projection,project_vectors
        model=build_projection().eval(); vectors=np.random.default_rng(1).normal(size=(4,384)).astype('float32')
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)
            save_projection(path,model.state_dict(),'base',['a','b'],{'fit_split':'train'})
            loaded,_=load_projection(path,'base','cpu')
            output=project_vectors(loaded,vectors,'cpu')
            self.assertEqual(output.shape,(4,128))
            np.testing.assert_allclose(np.linalg.norm(output,axis=1),1,atol=1e-6)
            np.testing.assert_allclose(output,project_vectors(model,vectors,'cpu'),atol=1e-6)
            with self.assertRaisesRegex(ValueError,'base encoder'): load_projection(path,'other','cpu')
            (path/'projection.pth').write_bytes(b'tampered')
            with self.assertRaisesRegex(ValueError,'checksum'): load_projection(path,'base','cpu')

    def test_query_or_unknown_class_cannot_enter_fitting(self):
        import numpy as np
        from shelf_audit.sku_projection import train_projection
        vectors=np.ones((2,384),dtype='float32')
        for records in ([{'split':'val','sku':'a'},{'split':'train','sku':'b'}],
                        [{'split':'train','sku':'a'},{'split':'train','sku':'held-out'}]):
            with self.assertRaisesRegex(ValueError,'exclude validation/test and held-out'):
                train_projection(vectors,records,{'a','b'},'cpu')

    def test_real_gradient_training_changes_projection_weights(self):
        import numpy as np
        import torch
        from shelf_audit.sku_projection import build_projection,train_projection
        rng=np.random.default_rng(4); vectors=rng.normal(size=(32,384)).astype('float32')
        records=[{'split':'train','sku':'a' if i<16 else 'b'} for i in range(32)]
        torch.manual_seed(42); initial=copy.deepcopy(build_projection().state_dict())
        states,training=train_projection(vectors,records,{'a','b'},'cpu',epochs=1,checkpoints=(1,))
        self.assertTrue(any(not torch.equal(initial[k],states[1][k]) for k in initial))
        self.assertEqual(training['classes'],['a','b'])
        self.assertEqual(training['fit_split'],'official training exemplars only')
