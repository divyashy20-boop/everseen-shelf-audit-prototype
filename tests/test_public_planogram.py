import copy
import unittest
from shelf_audit.public_planogram import import_graph,parse_annotations,compare_counts,reference_path
from shelf_audit.domain import Detection,Zone
from shelf_audit.engine import audit


def graph():
    refs=['Food/Tea/1.jpg','Food/Tea/2.jpg']
    nodes=[dict(ogg=p,n=-1,ne=-1,e=i+1 if i<2 else -1,se=-1,s=-1,sw=-1,w=i-1,nw=-1)
           for i,p in enumerate([0,0,1])]
    return {'objects':[dict(img_path=p,width=1,height=1) for p in refs],'graph':nodes}


class GraphTests(unittest.TestCase):
    def test_explicit_original_schema_normalization(self):
        g=graph()
        original={'oggetti':[dict(o,name='pippo',img_path='X:/Grocery stores/Grocery_products/Training//'+o['img_path']) for o in g['objects']],
                  'grafo':g['graph']}
        self.assertEqual(import_graph(original)['expected'],import_graph(g)['expected'])
        original['oggetti'][0]['img_path']='C:/untrusted/path.jpg'
        with self.assertRaises(ValueError):import_graph(original)
    def test_quantities_and_groups_separate(self):
        data=import_graph(graph());chain=data['horizontal_chains'][0]
        self.assertEqual(list(chain['expected'].values()),[2,1])
        self.assertEqual(len(chain['sequence']),2);self.assertFalse(data['camera_calibrated'])

    def test_unsafe_reference_paths(self):
        for p in ('Food/../a.jpg','Food//a.jpg','Food/./a.jpg','C:/Food/a.jpg',
                  '/Food/a.jpg','Food\\Tea\\a.jpg','Food/a.png','../Food/a.jpg'):
            with self.subTest(p=p),self.assertRaises(ValueError):reference_path(p)

    def test_duplicate_objects(self):
        g=graph();g['objects'][1]=copy.deepcopy(g['objects'][0])
        with self.assertRaises(ValueError):import_graph(g)

    def test_invalid_edges_and_dimensions(self):
        for location,key,value in [('node','e',True),('node','e',3),('node','ogg',-1),
                                   ('node','n',0),('object','width',float('nan')),
                                   ('object','height',True),('object','height',0)]:
            g=graph();g['graph' if location=='node' else 'objects'][0][key]=value
            with self.subTest(key=key,value=value),self.assertRaises(ValueError):import_graph(g)

    def test_nonreciprocal_and_closed_cycle(self):
        g=graph();g['graph'][1]['w']=-1
        with self.assertRaises(ValueError):import_graph(g)
        g=graph();g['graph'][0]['w']=2;g['graph'][2]['e']=0
        with self.assertRaises(ValueError):import_graph(g)

    def test_resource_bounds_and_extra_fields(self):
        for g in ({**graph(),'extra':1},{**graph(),'graph':[]},
                  {**graph(),'graph':graph()['graph']*171}):
            with self.assertRaises(ValueError):import_graph(g)

    def test_imported_rule_drives_audit_only_with_explicit_geometry(self):
        c=import_graph(graph())['horizontal_chains'][0]
        z=Zone('injected',(0,0,1,1),expected=c['expected'],sequence=c['sequence'])
        skus=c['skus'];ds=[Detection((.1+i*.25,.4,.2+i*.25,.6),.9,s) for i,s in enumerate(skus)]
        self.assertFalse(audit([z],ds,{},0)[0])
        self.assertEqual({i['kind'] for i in audit([z],ds[1:],{},0)[0].values()},{'LOW_FACINGS'})
        ds[0].sku=None
        issues,states=audit([z],ds,{},0)
        self.assertTrue(states[0]['uncertain']);self.assertNotIn('LOW_FACINGS',{i['kind'] for i in issues.values()})


class AnnotationTests(unittest.TestCase):
    def row(self,path='Food/Tea/1.jpg',x=-2):return f'{path},[{x}, 2],[4, 2],[4, 6],[{x}, 6],'
    def test_author_prefix_and_out_of_frame_preserved(self):
        a=parse_annotations(self.row('X:/Grocery stores/Grocery_products/Training//Food/Tea/1.jpg'))[0]
        self.assertEqual(a['pixel_xyxy'],[-2,2,4,6]);self.assertTrue(a['negative_coordinate'])
        self.assertEqual(a['sku'],'gp180:Food/Tea/1.jpg')

    def test_malformed_not_silently_skipped(self):
        for text in ('','a,b,c',self.row()+'\n\n',self.row().replace('[4, 2]','[5, 2]'),
                     self.row('Food/../1.jpg'),self.row(x=4)):
            with self.subTest(text=text),self.assertRaises(ValueError):parse_annotations(text)

    def test_comparison_is_descriptive_no_events(self):
        result=compare_counts(import_graph(graph()),parse_annotations(self.row()))
        self.assertEqual(result['shortfall'],2);self.assertEqual(result['surplus'],0)
        self.assertEqual(result['operational_events'],[])
        self.assertIn('without_camera_alignment',result['order_status'])

    def test_overlap_warning_does_not_change_original_counts(self):
        result=compare_counts(import_graph(graph()),parse_annotations(self.row()+'\n'+self.row()))
        self.assertEqual(result['annotated_facings'],2)
        self.assertEqual(result['high_overlap_pairs'],[{'rows':[1,2],'iou':1.,'same_sku':True}])
