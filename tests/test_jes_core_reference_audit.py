import unittest
from scripts.audit_jes_core_references import volume_pages_agree


class CoreReferenceAuditTests(unittest.TestCase):
    def test_explicit_registry_page_volume_suffix_matches_without_losing_fields(self):
        ok,note=volume_pages_agree({'volume':'6','pages':'3504--3508'},{'volume':None,'pages':'3504-3508 vol.6'})
        self.assertTrue(ok);self.assertIsNotNone(note)

    def test_a_suffix_cannot_hide_wrong_pages_or_volume(self):
        self.assertFalse(volume_pages_agree({'volume':'7','pages':'3504--3508'},{'volume':None,'pages':'3504-3508 vol.6'})[0])
        self.assertFalse(volume_pages_agree({'volume':'6','pages':'3504--3509'},{'volume':None,'pages':'3504-3508 vol.6'})[0])
        self.assertFalse(volume_pages_agree({'volume':'6','pages':'3504--3508'},{'volume':'7','pages':'3504-3508 vol.6'})[0])

    def test_ordinary_article_fields_still_match_exactly(self):
        self.assertTrue(volume_pages_agree({'volume':'249','pages':'119380'},{'volume':'249','pages':'119380'})[0])
        self.assertFalse(volume_pages_agree({'volume':'249','pages':'119381'},{'volume':'249','pages':'119380'})[0])
