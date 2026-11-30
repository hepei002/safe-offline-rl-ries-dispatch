import unittest
import numpy as np
import pandas as pd
from scripts.plot_jes_single_graphs import boolean, matched_reference


class SingleGraphSourceTests(unittest.TestCase):
    def row(self, **updates):
        r = dict(eligible='True', mip_success='True', lp_success='True',
                 lp_cached_fallback='False', native_mip_gap_available='True',
                 mip_refinement='False', mip_gap='0.0',
                 mip_distance_l1='1.59393949117638', lp_distance_l1='1.60611351217429')
        r.update(updates)
        return r

    def test_string_distances_are_not_categorical_plot_coordinates(self):
        f = matched_reference(pd.DataFrame([self.row(), self.row(mip_distance_l1='2.75')]))
        self.assertEqual(f.mip_distance_l1.dtype.kind, 'f')
        self.assertAlmostEqual(f.mip_distance_l1.iloc[1], 2.75)

    def test_rejected_refined_and_non_native_references_excluded(self):
        f = matched_reference(pd.DataFrame([
            self.row(), self.row(mip_success='False', mip_distance_l1=''),
            self.row(mip_refinement='True'), self.row(native_mip_gap_available='False'),
            self.row(mip_gap='0.002')]))
        self.assertEqual(len(f), 1)

    def test_corrupt_accepted_distance_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            matched_reference(pd.DataFrame([self.row(lp_distance_l1='oops')]))
        with self.assertRaisesRegex(ValueError, 'boolean'):
            boolean(pd.Series(['true', 'unknown']))


if __name__ == '__main__':
    unittest.main()
