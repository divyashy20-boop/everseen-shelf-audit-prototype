import tempfile
import unittest
from pathlib import Path
from shelf_audit.label_audit import compare_image, scan_csv, clip_xyxy


class LabelAuditTests(unittest.TestCase):
    def test_corner_clipping_does_not_shift_visible_edge(self):
        result=clip_xyxy((90,20,120,40),100,100)
        self.assertEqual(result['clipped_xyxy'],[90,20,100,40])
        self.assertAlmostEqual(result['visible_area_fraction'],1/3)
        self.assertTrue(result['changed'])

    def test_valid_box_is_unchanged(self):
        result=clip_xyxy((0,0,100,100),100,100)
        self.assertFalse(result['changed'])
        self.assertEqual(result['visible_area_fraction'],1)

    def test_invisible_or_malformed_boxes_need_review(self):
        for box in ((110,20,120,40),(10,10,10,20),(float('nan'),0,20,20)):
            with self.assertRaises(ValueError): clip_xyxy(box,100,100)
        with self.assertRaises(ValueError): clip_xyxy((0,0,10,10),0,100)

    def test_order_independent_comparison_and_missing_labels(self):
        rows=[{'xyxy':(10,20,30,40),'width':100,'height':100},
              {'xyxy':(50,50,90,90),'width':100,'height':100}]
        text='0 .7 .7 .4 .4\n0 .2 .3 .2 .2\n'
        result=compare_image(rows,text,(100,100))
        self.assertTrue(result['raw_coordinates_match'])
        self.assertTrue(result['image_dimensions_match'])
        missing=compare_image(rows,'0 .2 .3 .2 .2')
        self.assertFalse(missing['counts_match'])
        self.assertEqual(missing['missing_raw_boxes'],1)

    def test_independent_center_clipping_is_not_corner_clipping(self):
        rows=[{'xyxy':(90,20,120,40),'width':100,'height':100}]
        result=compare_image(rows,'0 1 .3 .3 .2')
        self.assertFalse(result['raw_coordinates_match'])
        self.assertTrue(result['matches_published_conversion'])
        self.assertEqual(result['mirror_invalid_boxes'],1)

    def test_csv_reports_invalid_data_without_silently_removing_it(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'annotations.csv'
            path.write_text('test_1.jpg,90,20,120,40,object,100,100\n'
                            'test_2.jpg,10,20,30,20,object,100,100\n')
            rows,summary=scan_csv(path,{'test_1.jpg'})
            self.assertEqual(summary,{'boxes':2,'invalid_bounds_boxes':2,'nonpositive_boxes':1,'images':2})
            self.assertEqual(len(rows['test_1.jpg']),1)
            self.assertNotIn('test_2.jpg',rows)

    def test_invalid_class_or_dimensions_cannot_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'annotations.csv'
            for text in ('test_1.jpg,1,2,3,4,wrong,100,100\n',
                         'test_1.jpg,1,2,3,4,object,0,100\n'):
                path.write_text(text)
                with self.assertRaises(ValueError): scan_csv(path,{'test_1.jpg'})
