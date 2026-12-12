import copy
import unittest
from shelf_audit.public_shelf_data import import_hitl,grouped_split


def sample():
    return {'size':{'width':100,'height':80},'objects':[
        {'id':1,'classTitle':'Product','geometryType':'rectangle','points':{'exterior':[[0,0],[30,70]],'interior':[]}},
        {'id':2,'classTitle':'Price','geometryType':'rectangle','points':{'exterior':[[5,70],[30,78]],'interior':[]}}]}


class ShelfDataTests(unittest.TestCase):
    def test_price_separate_and_original_ids_geometry_retained(self):
        r=import_hitl(sample());self.assertEqual(r['class_counts'],{'Product':1,'Price':1})
        self.assertEqual(r['rows'][0]['pixel_xyxy'],[0,0,30,70]);self.assertEqual(r['rows'][1]['annotation_id'],2)

    def test_invalid_boxes_classes_duplicate_ids_and_dimensions_rejected(self):
        variants=[]
        for key,value in [('classTitle','Milk'),('id',True),('id',2),('geometryType','polygon')]:
            d=sample();d['objects'][0][key]=value;variants.append(d)
        for corners in ([[0,0],[101,80]],[[0,0],[0,20]],[[0,0],[float('nan'),20]]):
            d=sample();d['objects'][0]['points']['exterior']=corners;variants.append(d)
        d=sample();d['size']['width']=True;variants.append(d)
        for d in variants:
            with self.assertRaises(ValueError):import_hitl(d)

    def test_connected_similar_images_stay_together_and_split_is_order_independent(self):
        records=[dict(name=str(i),sha256=str(i),pixel_sha256=str(i),dhash=(1<<(i*8))-1) for i in range(1,9)]
        a=copy.deepcopy(records[0]);a.update(name='near-a',sha256='a',pixel_sha256='a',dhash=records[0]['dhash']^1)
        b=copy.deepcopy(a);b.update(name='near-b',sha256='b',pixel_sha256='b',dhash=a['dhash']^2)
        rs=records+[a,b];s=grouped_split(rs,distance=1)
        self.assertEqual(s,grouped_split(rs[::-1],distance=1))
        self.assertEqual(s['membership']['1'],s['membership']['near-a']);self.assertEqual(s['membership']['near-a'],s['membership']['near-b'])
        self.assertEqual(set(s['membership'].values()),{'train','calibration','evaluation'})

    def test_collapsed_duplicates_cannot_create_fake_holdout(self):
        rs=[dict(name=str(i),sha256='same',pixel_sha256='same',dhash=0) for i in range(8)]
        with self.assertRaises(ValueError):grouped_split(rs)
