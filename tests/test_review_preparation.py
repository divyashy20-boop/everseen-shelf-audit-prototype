"""Guard source-time selection and dense contact-sheet completeness."""
import tempfile,unittest
from pathlib import Path
try:
    from experiments.visibility_eval.prepare import build_targets,write_contact_sheets
    from PIL import Image
except ImportError:
    Image=None

@unittest.skipUnless(Image is not None,'Optional video/image dependencies required')
class DensePreparationTests(unittest.TestCase):
    def test_duplicate_cross_group_times_rejected(self):
        p={'groups':[{'id':'a','split':'s','start':0},{'id':'b','split':'s','start':1}],'offset_seconds':[0,1]}
        with self.assertRaisesRegex(ValueError,'duplicate target'): build_targets(p)

    def test_invalid_offsets_or_resource_bounds_rejected(self):
        base={'groups':[{'id':'a','split':'s','start':0}]}
        for offsets in ([],[True],[float('nan')],[-1],[1,0],[0,0],list(range(501))):
            with self.assertRaises(ValueError): build_targets(dict(base,offset_seconds=offsets))

    def test_dense_contact_sheet_never_clips_seventh_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            images=[Image.new('RGB',(60,40),(i*30,0,0)) for i in range(7)]
            paths=write_contact_sheets('group',images,Path(directory))
            self.assertEqual(paths,['group_page_01.jpg','group_page_02.jpg'])
            with Image.open(Path(directory)/paths[1]) as last:
                self.assertEqual(last.size,(60,40)); self.assertGreater(last.getpixel((30,20))[0],170)

if __name__=='__main__': unittest.main()
