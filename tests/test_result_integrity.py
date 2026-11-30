import unittest
import pandas as pd
from src.experiments.result_integrity import assert_episode_grid


class EpisodeGridTests(unittest.TestCase):
    def setUp(self):
        self.dimensions={'seed':[0,1], 'scenario':['base','shift'], 'mode':['raw','safe']}
        self.frame=pd.MultiIndex.from_product(self.dimensions.values(),
            names=self.dimensions.keys()).to_frame(index=False)

    def test_complete_grid_passes(self):
        assert_episode_grid(self.frame,self.dimensions)

    def test_missing_case_fails_even_when_all_seeds_present(self):
        with self.assertRaisesRegex(ValueError,'missing=1'):
            assert_episode_grid(self.frame.iloc[1:],self.dimensions)

    def test_duplicate_case_fails(self):
        with self.assertRaisesRegex(ValueError,'duplicate'):
            assert_episode_grid(pd.concat([self.frame,self.frame.iloc[:1]]),self.dimensions)

    def test_unexpected_case_fails(self):
        f=self.frame.copy();f.loc[0,'scenario']='other'
        with self.assertRaisesRegex(ValueError,'extra=1'):
            assert_episode_grid(f,self.dimensions)

if __name__=='__main__':
    unittest.main()
