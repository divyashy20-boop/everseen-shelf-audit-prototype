import tempfile
import unittest
import zipfile
from pathlib import Path

from shelf_audit.sku_encoder import extract_verified_source


class SourceCacheTests(unittest.TestCase):
    def test_short_paths_keep_integrity_and_traversal_guards(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); archive=root/'source.zip'; cache=root/'cache'
            with zipfile.ZipFile(archive,'w') as writer:
                writer.writestr('dinov2-'+'a'*40+'/dinov2/layers/test.py','verified source')
            self.assertEqual(extract_verified_source(archive,cache),cache)
            saved=cache/'dinov2/layers/test.py'
            self.assertEqual(saved.read_text(),'verified source')
            extract_verified_source(archive,cache)
            saved.write_text('altered')
            with self.assertRaisesRegex(ValueError,'Cached source modified'):
                extract_verified_source(archive,cache)
            with zipfile.ZipFile(archive,'w') as writer:
                writer.writestr('root/../escape.py','bad')
            with self.assertRaisesRegex(ValueError,'Unsafe source archive member'):
                extract_verified_source(archive,cache)
            self.assertFalse((root/'escape.py').exists())
