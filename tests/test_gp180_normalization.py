import unittest
from shelf_audit.public_planogram import author_reference_path,parse_annotations,import_graph
from shelf_audit.public_members import resolve_reference_member


class AuthorPathTests(unittest.TestCase):
    def test_observed_prefixes_keep_same_identity_and_all_coordinates(self):
        rows=[]
        for prefix in ('X:/Grocery stores/Grocery_products/Training//',
                       'D:/Dataset/Grocery_products/Training/',''):
            rows.append(prefix+'Food/SoftDrinks/26.jpg,[-7, 2],[99, 2],[99, 100000],[-7, 100000],')
        # Signed and large coordinates remain original; no clipping/deduplication.
        parsed=parse_annotations('\n'.join(rows))
        self.assertEqual([r['row'] for r in parsed],[1,2,3])
        self.assertEqual({r['sku'] for r in parsed},{'gp180:Food/SoftDrinks/26.jpg'})
        self.assertTrue(all(r['pixel_xyxy']==[-7,2,99,100000] and r['negative_coordinate'] for r in parsed))

    def test_unobserved_drives_prefix_variants_and_traversal_rejected(self):
        prefix='D:/Dataset/Grocery_products/Training/'
        for path in ('C:/Dataset/Grocery_products/Training/Food/Tea/1.jpg',
                     'D:/Other/Grocery_products/Training/Food/Tea/1.jpg',
                     'd:/Dataset/Grocery_products/Training/Food/Tea/1.jpg',
                     prefix+'/Food/Tea/1.jpg',prefix+'Food/../1.jpg',
                     prefix+'Food/Tea/C:/1.jpg',prefix+'Food\\Tea\\1.jpg',
                     prefix+'Food/Tea/1.png',prefix+'Food/Tea/./1.jpg',
                     prefix+'Food//1.jpg'):
            with self.subTest(path=path),self.assertRaises(ValueError):
                author_reference_path(path)

    def test_original_graph_accepts_both_exact_author_prefixes(self):
        node=dict(ogg=0,n=-1,ne=-1,e=-1,se=-1,s=-1,sw=-1,w=-1,nw=-1)
        for prefix in ('X:/Grocery stores/Grocery_products/Training//',
                       'D:/Dataset/Grocery_products/Training/'):
            graph={'oggetti':[dict(name='example',height=1,width=1,img_path=prefix+'Food/Tea/1.jpg')],
                   'grafo':[node]}
            self.assertEqual(import_graph(graph)['references'],['Food/Tea/1.jpg'])
            graph['oggetti'][0]['img_path']='Food/Tea/1.jpg'
            with self.assertRaises(ValueError):import_graph(graph)

    def test_expanded_prefix_does_not_weaken_rectangular_validation(self):
        for row in ('[0, 0],[2, 0],[2, 0],[0, 0]',
                    '[0, 0],[3, 0],[2, 2],[0, 2]',
                    '[-100001, 0],[2, 0],[2, 2],[-100001, 2]'):
            with self.subTest(row=row),self.assertRaises(ValueError):
                parse_annotations('D:/Dataset/Grocery_products/Training/Food/Tea/1.jpg,'+row)


class MemberBindingTests(unittest.TestCase):
    def test_exact_and_extension_binding_preserve_identity(self):
        ref='Food/Tea/1.jpg'
        for ext,kind in (('.jpg','exact'),('.JPG','uppercase_JPG_extension')):
            member='Training/Food/Tea/1'+ext
            self.assertEqual(resolve_reference_member(ref,{member}),
                             dict(reference=ref,member=member,binding=kind))

    def test_ambiguous_and_missing_members_are_not_guessed(self):
        with self.assertRaises(ValueError):
            resolve_reference_member('Food/Tea/1.jpg',{'Training/Food/Tea/1.jpg','Training/Food/Tea/1.JPG'})
        self.assertIsNone(resolve_reference_member('Food/Tea/1.jpg',{'Training/Food/tea/1.JPG','Training/Food/Tea/1.jpeg'}))

    def test_author_absolute_or_traversal_path_cannot_reach_member_lookup(self):
        for ref in ('D:/Dataset/Grocery_products/Training/Food/Tea/1.jpg','Food/../1.jpg'):
            with self.assertRaises(ValueError):resolve_reference_member(ref,set())
