import io
from pathlib import Path
import tempfile
import unittest
import zlib
from experiments.public_retail.fetch_gp180_images import extract_images
from experiments.public_retail.run_gp180 import pinned


class ImageIntakeTests(unittest.TestCase):
    def test_closed_gallery_scores_and_signed_box_overlap(self):
        import numpy as np
        from experiments.public_retail.verify_gp180_baseline import rankings,overlap
        refs=np.array([[2.,0.],[0.,4.]],dtype=np.float32)
        values=rankings(np.array([[3.,0.]],dtype=np.float32),refs,['a','b'])
        self.assertEqual(values[0]['ranking'],['a','b']);self.assertEqual(values[0]['best_score'],1.)
        self.assertEqual(overlap([-1,0,1,1],[0,0,1,1]),.5)
    def test_solid_image_subset_crc_and_length(self):
        import py7zr
        from PIL import Image
        image=io.BytesIO();Image.new('RGB',(16,12),'blue').save(image,format='JPEG');payload=image.getvalue()
        expected={'Training/Food/Tea/1.jpg':{'uncompressed':len(payload),'crc32':zlib.crc32(payload)}}
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'data.7z'
            with py7zr.SevenZipFile(path,'w') as writer:
                writer.writestr(b'skip-this','earlier.csv');writer.writestr(payload,next(iter(expected)))
                writer.writestr(b'not-requested','after.jpg')
            self.assertEqual(extract_images(path,expected,1024*1024),{next(iter(expected)):payload})
            expected[next(iter(expected))]['crc32']=0
            with self.assertRaises(ValueError):extract_images(path,expected,1024*1024)

    def test_decoded_resource_limit(self):
        import py7zr
        from py7zr.exceptions import DecompressionBombError
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'data.7z';payload=b'file'
            with py7zr.SevenZipFile(path,'w') as writer:
                writer.writestr(b'0'*10000,'early.txt');writer.writestr(payload,'Training/Food/Tea/1.jpg')
            expected={'Training/Food/Tea/1.jpg':{'uncompressed':4,'crc32':zlib.crc32(payload)}}
            with self.assertRaises(DecompressionBombError):extract_images(path,expected,100)

    def test_resume_file_corruption_and_escape(self):
        import hashlib
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);p=root/'chunk.bin';p.write_bytes(b'original')
            record={'path':'chunk.bin','bytes':8,'sha256':hashlib.sha256(b'original').hexdigest()}
            self.assertEqual(pinned(root,record),p)
            p.write_bytes(b'modified')
            with self.assertRaises(ValueError):pinned(root,record)
            record['path']='../escape.bin'
            with self.assertRaises(ValueError):pinned(root,record)
