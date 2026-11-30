import unittest
from scripts.download_bdg2_candidate import parse_lfs_pointer


class Bdg2SourcePointerTests(unittest.TestCase):
    def test_pointer_is_not_accepted_as_meter_data(self):
        d='a'*64
        self.assertEqual(parse_lfs_pointer(f'version https://git-lfs.github.com/spec/v1\noid sha256:{d}\nsize 272024\n'.encode()),(d,272024))
        self.assertIsNone(parse_lfs_pointer(b'timestamp,building\n2016-01-01,12'))
        with self.assertRaises(ValueError):parse_lfs_pointer(b'version https://git-lfs.github.com/spec/v1\nsize broken\n')


if __name__=='__main__':unittest.main()
