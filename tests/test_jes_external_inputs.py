from pathlib import Path
import hashlib
import tempfile
import unittest
from scripts.verify_jes_external_inputs import confined, obtain


class ExternalInputTests(unittest.TestCase):
    def item(self, content=b'valid'):
        return dict(path='data/raw/opsd/input.csv', bytes=len(content),
                    sha256=hashlib.sha256(content).hexdigest())

    def test_check_only_never_fetches_missing(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                obtain(Path(d), self.item())
            self.assertFalse((Path(d) / 'data').exists())

    def test_existing_bad_file_not_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); p = confined(root, self.item()['path'])
            p.parent.mkdir(parents=True); p.write_bytes(b'bad')
            with self.assertRaises(ValueError):
                obtain(root, self.item(), download=True)
            self.assertEqual(p.read_bytes(), b'bad')

    def test_pinned_local_copy_and_repeat_check(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            src, dst = Path(a), Path(b); item = self.item()
            p = confined(src, item['path']); p.parent.mkdir(parents=True); p.write_bytes(b'valid')
            self.assertIn('copied', obtain(dst, item, src))
            self.assertEqual(confined(dst, item['path']).read_bytes(), b'valid')
            self.assertIn('existing', obtain(dst, item))

    def test_escape_and_nonraw_paths_refused(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ['../secret', 'data/raw/../../paper.tex', 'C:/data/raw/a.csv',
                         'manuscript/a.tex', '/data/raw/a.csv']:
                with self.assertRaises(ValueError):
                    confined(Path(d), name)

    def test_wrong_source_and_partial_preserved(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            src, dst = Path(a), Path(b); item = self.item()
            p = confined(src, item['path']); p.parent.mkdir(parents=True); p.write_bytes(b'wrong')
            with self.assertRaises(ValueError):
                obtain(dst, item, src)
            target = confined(dst, item['path']); target.with_suffix('.csv.part').write_bytes(b'partial')
            with self.assertRaises(ValueError):
                obtain(dst, item, src)
            self.assertEqual(target.with_suffix('.csv.part').read_bytes(), b'partial')
