import json
import tempfile
import unittest
from pathlib import Path
from shelf_audit.public_data import yolo_box, prepare_subset

try:
    from PIL import Image
except ImportError:
    Image = None


class PublicDataTests(unittest.TestCase):
    def test_normalized_conversion(self):
        for actual, expected in zip(yolo_box('0 0.5 0.5 0.4 0.2', 100, 200), (30,80,40,40)):
            self.assertAlmostEqual(actual, expected)

    def test_invalid_labels_rejected(self):
        for line in ('1 .5 .5 .2 .2', '0 nan .5 .2 .2', '0 0 0 2 2', '0 .5 .5 0 .2'):
            with self.assertRaises(ValueError): yolo_box(line,100,100)

    @unittest.skipIf(Image is None, 'Pillow is an optional vision dependency')
    def test_selection_preserves_splits_and_is_reproducible(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for index, split in enumerate(('train','val','test')):
                for child in ('images','labels'): (root/'source'/child/split).mkdir(parents=True)
                for i in range(3):
                    name=f'{split}_{i}'
                    Image.new('RGB',(100,100),(index*70,i*70,20)).save(root/'source'/'images'/split/(name+'.jpg'))
                    (root/'source'/'labels'/split/(name+'.txt')).write_text('0 .5 .5 .4 .4\n')
            limits={'train':2,'valid':1,'test':1}
            a=prepare_subset(root/'source',root/'a',limits)
            b=prepare_subset(root/'source',root/'b',limits)
            self.assertEqual(a,b)
            for split, raw in (('train','train'),('valid','val'),('test','test')):
                self.assertTrue(all(r['file'].startswith(raw+'_') for r in a['splits'][split]['records']))
                coco=json.loads((root/'a'/split/'_annotations.coco.json').read_text())
                self.assertEqual(coco['categories'][0]['id'],1)
                self.assertEqual(len(coco['images']),limits[split])
            (root/'source'/'labels'/'train'/'train_1.txt').write_text('0 0 0 2 2\n')
            cleaned=prepare_subset(root/'source',root/'clean',limits)
            self.assertEqual(cleaned['splits']['train']['images'],2)
            self.assertEqual(cleaned['exclusions'][0]['image'],'train_1.jpg')
            self.assertTrue(all(r['file']!='train_1.jpg' for r in cleaned['splits']['train']['records']))


if __name__=='__main__': unittest.main()
