import unittest
from scripts.audit_working_bibliography import parse_bib,assess,normalized,entry_digest,apply_primary_resolution


class BibliographyAuditTests(unittest.TestCase):
    def test_nested_braces_are_preserved_and_all_entry_types_seen(self):
        text="@article{A,\n title={A {safe} control},\n author={X {Corp}},\n year={2023},\n doi={10.1/a}\n}\n@misc{B,\n title={Dataset}\n}"
        entries=parse_bib(text)
        self.assertEqual(len(entries),2);self.assertEqual(entries[0]['title'],'A {safe} control')
        self.assertEqual(entries[1]['type'],'misc')

    def test_real_doi_does_not_mask_wrong_title_or_year(self):
        entry=dict(title='Wrong title',year='2024',journal='Journal',author='Smith')
        metadata=dict(title='Correct title',container=['Journal'],years=[2023],authors=[{'family':'Smith'}])
        self.assertEqual(assess(entry,metadata)['status'],'title_mismatch')
        entry['title']='Correct title'
        self.assertEqual(assess(entry,metadata)['status'],'year_needs_review')

    def test_duplicate_keys_are_rejected(self):
        with self.assertRaises(ValueError):parse_bib('@misc{A,\n title={One}}\n@misc{A,\n title={Two}}')

    def test_utf8_bom_does_not_hide_the_first_reference(self):
        self.assertEqual(parse_bib('\ufeff@misc{Dataset,\n title={Source}}')[0]['key'],'Dataset')

    def test_unicode_and_latex_accents_agree_without_corrupting_authors(self):
        self.assertEqual(normalized('Hörsch'),normalized('H{\\"o}rsch'))
        self.assertEqual(normalized('Vázquez-Canteli'),normalized("V{\\'a}zquez-Canteli"))
        self.assertEqual(normalized('Drgoňa'),normalized('Drgo\\v{n}a'))

    def test_manual_source_resolution_cannot_hide_a_changed_title(self):
        entry={'title':'Verified title','year':'2020'}
        resolution={'entry_sha256':entry_digest(entry),'source_url':'https://primary.example/record'}
        row=apply_primary_resolution({'input':entry.copy(),'status':'primary_source_needed'},resolution)
        self.assertEqual(row['status'],'primary_identity_checked')
        self.assertEqual(row['automated_status'],'primary_source_needed')
        entry['title']='Another paper'
        self.assertEqual(apply_primary_resolution({'input':entry,'status':'primary_source_needed'},resolution)['status'],
                         'manual_resolution_stale')

if __name__=='__main__':unittest.main()
