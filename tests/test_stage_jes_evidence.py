import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from scripts.stage_jes_evidence import safe_source, declared_hashes, inspect_dependencies, copy_checked, primary_artifact


class CandidateBoundaryTests(unittest.TestCase):
    def test_private_and_traversal_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ['manuscript/paper.tex', 'submit - JES/letter.docx',
                         'nested/submit-old/file.json', '../file', 'C:/secret',
                         'data/raw/bdg2/file.csv', '.env', '.aws/key']:
                with self.assertRaises(ValueError, msg=name):
                    safe_source(root, name)

    def test_nested_hash_maps(self):
        h = 'a' * 64
        self.assertEqual(list(declared_hashes({'x': [{'source_sha256': {'src/a.py': h}}]})), [('src/a.py', h)])

    def test_sibling_output_and_root_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'analysis').mkdir()
            (root / 'src').mkdir()
            (root / 'analysis/output.csv').write_bytes(b'output')
            (root / 'src/a.py').write_bytes(b'source')
            sha = lambda value: hashlib.sha256(value).hexdigest()
            (root / 'analysis/protocol.json').write_text(json.dumps({
                'output_sha256': {'output.csv': sha(b'output')},
                'source_sha256': {'src\\a.py': sha(b'source')}}))
            selected = {'analysis/protocol.json'}
            self.assertEqual(inspect_dependencies(root, selected), [])
            self.assertEqual(selected, {'analysis/protocol.json', 'analysis/output.csv', 'src/a.py'})

    def test_private_missing_changed_dependencies_retained(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'p.json').write_text(json.dumps({'source_sha256': {
                'manuscript/paper.tex': 'a' * 64, 'missing.csv': 'b' * 64}}))
            selected = {'p.json'}
            self.assertEqual(len(inspect_dependencies(root, selected)), 2)
            self.assertEqual(selected, {'p.json'})

    def test_copy_refuses_changed_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'source'; src.write_bytes(b'actual')
            with self.assertRaises(ValueError):
                copy_checked(src, root / 'dest', '0' * 64)
            self.assertFalse((root / 'dest').exists())

    def test_snapshot_uses_original_output_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = ['analysis/full/source_snapshot/experiment_COMPLETE.json',
                     'analysis/full/source_snapshot/results/run/COMPLETE.json']
            originals = ['analysis/full/output.csv', 'results/run/output.csv']
            h = hashlib.sha256(b'output').hexdigest()
            for name in originals:
                p = root / name; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b'output')
            for name in paths:
                p = root / name; p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps({'output_sha256': {'output.csv': h}}))
            selected = set(paths)
            self.assertEqual(inspect_dependencies(root, selected), [])
            self.assertTrue(set(originals).issubset(selected))

    def test_smoke_and_partial_not_primary(self):
        self.assertFalse(primary_artifact('analysis/study/case_smoke_verified/audit.json'))
        self.assertFalse(primary_artifact('analysis/study/full/audit_partial_904/audit.json'))
        self.assertTrue(primary_artifact('analysis/study/full/source_snapshot/COMPLETE.json'))

    def test_output_basename_in_separate_data_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'analysis').mkdir(); (root / 'data').mkdir()
            (root / 'data/output.csv').write_bytes(b'data')
            h = hashlib.sha256(b'data').hexdigest()
            (root / 'analysis/audit.json').write_text(json.dumps({'output_sha256': {'output.csv': h}}))
            selected = {'analysis/audit.json', 'data/output.csv'}
            self.assertEqual(inspect_dependencies(root, selected), [])


if __name__ == '__main__':
    unittest.main()
