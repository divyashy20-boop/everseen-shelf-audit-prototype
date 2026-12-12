import unittest
from shelf_audit.vision import normalize_pixel_detections


class CoordinatesTests(unittest.TestCase):
    def test_original_image_coordinates(self):
        d=normalize_pixel_detections([(200,100,600,400)],[.9],1000,500)[0]
        self.assertEqual(d.bbox,(.2,.2,.6,.8))
        self.assertIsNone(d.sku)

    def test_clipping_and_degenerate_boxes(self):
        ds=normalize_pixel_detections([(-5,0,110,90),(120,0,150,90)],[.9,.8],100,100)
        self.assertEqual(len(ds),1)
        self.assertEqual(ds[0].bbox,(0,0,1,.9))

    def test_corrupt_output_rejected(self):
        with self.assertRaises(ValueError): normalize_pixel_detections([(0,0,1,1)],[],100,100)
        with self.assertRaises(ValueError): normalize_pixel_detections([(0,0,float('nan'),1)],[.9],100,100)


if __name__=='__main__': unittest.main()
