from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch
from scripts.plan_jes_release import permitted_path, evidence_gate, model_gate, digest


class ReleasePreflightTests(unittest.TestCase):
    def test_privacy_guards_apply_to_nested_windows_and_posix_paths(self):
        for name in ['manuscript/main.tex', 'submit - JES/main.pdf', 'snapshot/manuscript/a.tex',
                     'snapshot/submit-old/table.tex', '.git/config', '.env', '.aws/credentials',
                     '../secret.txt', 'C:\\Users\\secret.txt', '/etc/passwd', 'data/raw/data.csv',
                     'docs/.env.production', 'config/private.pem']:
            self.assertFalse(permitted_path(name), name)
        self.assertTrue(permitted_path('results/jes_rebuild/run/protocol.json'))
        self.assertTrue(permitted_path('src/safety/credible_controller_v21.py'))

    def test_missing_partial_and_miscounted_evidence_cannot_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertFalse(evidence_gate(root, 'audit.json')['passed'])
            path = root / 'audit.json'
            for value in [dict(status='PASSED', episodes=9), dict(status='PASSED', episodes=10, partial=True),
                          dict(status='PROVISIONAL', episodes=10)]:
                path.write_text(json.dumps(value))
                self.assertFalse(evidence_gate(root, 'audit.json', 'episodes', 10, 'PASSED')['passed'])
            path.write_text(json.dumps(dict(status='PASSED', episodes=10)))
            self.assertTrue(evidence_gate(root, 'audit.json', 'episodes', 10, 'PASSED')['passed'])

    def test_source_digest_is_checked_not_just_audit_pass_word(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'code.py'; source.write_text('x=1')
            (root / 'audit.json').write_text(json.dumps(dict(status='PASSED', source_sha256={'code.py': digest(source)})))
            self.assertTrue(evidence_gate(root, 'audit.json')['passed'])
            source.write_text('x=2')
            self.assertFalse(evidence_gate(root, 'audit.json')['passed'])

    def test_absent_model_does_not_trigger_loading_another_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory, patch('scripts.plan_jes_release.load_canonical_policy') as loader:
            result = model_gate(Path(directory), 'models', 'td3_bc', 9, 20000)
            self.assertFalse(result['passed'])
            loader.assert_not_called()


if __name__ == '__main__':
    unittest.main()
