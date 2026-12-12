import json
from pathlib import Path
import tempfile
import unittest
try:
    from PIL import Image
except ImportError:
    Image=None
from shelf_audit.original_data import digest, prepare_original_subset


@unittest.skipIf(Image is None, 'Original image loader checks require the vision environment (Pillow)')
class OriginalDataTests(unittest.TestCase):
    def fixture(self, directory, train_box='90,20,102,40'):
        source=Path(directory)/'source'
        (source/'images').mkdir(parents=True)
        (source/'annotations').mkdir()
        policy={'csv_sha256':{}}
        for split, color, box in [('train','red',train_box),('val','green','90,20,110,40'),('test','blue','90,20,110,40')]:
            Image.new('RGB',(100,100),color).save(source/'images'/f'{split}_1.jpg')
            path=source/'annotations'/f'annotations_{split}.csv'
            path.write_text(f'{split}_1.jpg,{box},object,100,100\n')
            policy['csv_sha256'][split]=digest(path)
        frozen={'test_1.jpg':digest(source/'images/test_1.jpg')}
        return source,policy,frozen

    def test_training_clips_corners_and_evaluation_keeps_original(self):
        with tempfile.TemporaryDirectory() as directory:
            source,policy,frozen=self.fixture(directory, '90,20,101,40')
            output=Path(directory)/'output'
            manifest=prepare_original_subset(source,output,policy,frozen,train_count=1,valid_count=1)
            train=json.loads((output/'train/_annotations.coco.json').read_text())
            valid=json.loads((output/'valid/_annotations.coco.json').read_text())
            self.assertEqual(train['annotations'][0]['bbox'],[90,20,10,20])
            self.assertEqual(valid['annotations'][0]['bbox'],[90,20,20,20])
            self.assertEqual(manifest['training_corrections'],1)
            correction=json.loads((output/'corrections.jsonl').read_text())
            self.assertEqual(correction['original_xyxy'],[90,20,101,40])
            self.assertEqual(digest(output/'test/test_1.jpg'),frozen['test_1.jpg'])

    def test_heavily_clipped_training_image_requires_review(self):
        with tempfile.TemporaryDirectory() as directory:
            source,policy,frozen=self.fixture(directory,'90,20,120,40')
            with self.assertRaisesRegex(ValueError,'Insufficient valid images in train'):
                prepare_original_subset(source,Path(directory)/'output',policy,frozen,train_count=1,valid_count=1)

    def test_changed_csv_stops_before_data_is_created(self):
        with tempfile.TemporaryDirectory() as directory:
            source,policy,frozen=self.fixture(directory)
            (source/'annotations/annotations_train.csv').write_text('changed')
            output=Path(directory)/'output'
            with self.assertRaisesRegex(ValueError,'checksum mismatch'):
                prepare_original_subset(source,output,policy,frozen,train_count=1,valid_count=1)
            self.assertFalse(output.exists())

    def test_frozen_test_cannot_be_replaced(self):
        with tempfile.TemporaryDirectory() as directory:
            source,policy,frozen=self.fixture(directory,'10,20,30,40')
            frozen['test_1.jpg']='0'*64
            with self.assertRaisesRegex(ValueError,'Frozen test cannot be replaced'):
                prepare_original_subset(source,Path(directory)/'output',policy,frozen,train_count=1,valid_count=1)

    def test_existing_subset_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            source,policy,frozen=self.fixture(directory)
            with self.assertRaisesRegex(ValueError,'Output must be new'):
                prepare_original_subset(source,source,policy,frozen,train_count=1,valid_count=1)
