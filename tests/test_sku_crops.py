import unittest

try:
    from PIL import Image
except ImportError:
    Image=None

from shelf_audit.sku_recognize import detection_crops
from shelf_audit.rpc_data import rpc_crop


@unittest.skipIf(Image is None,'Pillow not installed')
class CropChecks(unittest.TestCase):
    def setUp(self):
        self.image=Image.new('RGB',(100,50))
        self.observations={'source_image_sha256':'abc','width':100,'height':50,
                           'detections':[{'bbox':[.1,.2,.5,.8],'confidence':.9,'sku':None,'angle':None}]}

    def test_normalized_detector_boxes_use_original_dimensions(self):
        crops,records=detection_crops(self.image,self.observations,'abc')
        self.assertEqual(crops[0].size,(40,30))
        self.assertEqual(records[0]['crop_pixel_xyxy'],[10,10,50,40])
        self.assertEqual(records[0]['confidence'],.9)

    def test_wrong_photo_or_dimensions_rejected(self):
        with self.assertRaisesRegex(ValueError,'different image'):
            detection_crops(self.image,self.observations,'stale')
        self.observations['width']=99
        with self.assertRaisesRegex(ValueError,'dimensions'):
            detection_crops(self.image,self.observations,'abc')

    def test_fractional_border_crop_clips_but_invisible_or_invalid_rejected(self):
        crop,coords=rpc_crop(self.image,[-1.2,1.8,5.4,3.1])
        self.assertEqual(coords,[0,1,5,5]); self.assertEqual(crop.size,(5,4))
        for bbox in ([101,0,2,2],[0,0,-1,2],[float('nan'),0,1,1]):
            with self.assertRaises(ValueError): rpc_crop(self.image,bbox)
