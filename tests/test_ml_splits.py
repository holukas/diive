"""Tests for the test records from artificial gaps (#461).

gap_shaped_test_records must hold out whole runs of measured records with the gap lengths of
the target, keep artificial gaps apart, give each test record the length of the merged gap a
model sees, and be fast. The models, the long-term models and the flux chain take it with
test_split='gaps'.
"""
import time
import unittest

import numpy as np
import pandas as pd

from diive.core.ml.splits import (
    _runs,
    describe_test_gaps,
    gap_class_scores,
    gap_shaped_test_records,
)


def _series(n: int = 20000, gap_lengths=(1, 3, 12, 48), n_gaps: int = 400, seed: int = 0,
            freq: str = '30min') -> pd.Series:
    """A half-hourly series with real gaps of the given lengths at random places."""
    rng = np.random.default_rng(seed)
    s = pd.Series(rng.normal(size=n), index=pd.date_range('2020-01-01', periods=n, freq=freq))
    for start, length in zip(rng.integers(1, n - 100, n_gaps), rng.choice(gap_lengths, n_gaps),
                             strict=True):
        s.iloc[start:start + length] = np.nan
    return s


def _merged_run_length(target: pd.Series, test: pd.DataFrame) -> np.ndarray:
    """Length of the run of missing or test records around each test record, by a plain loop."""
    gap = target.isna().to_numpy().copy()
    pos = target.index.get_indexer(test.index)
    gap[pos] = True
    starts, lengths = _runs(gap)
    run = np.zeros(gap.size, dtype=int)
    for a, n in zip(starts, lengths, strict=True):
        run[a:a + n] = n
    return run[pos]


class TestGapShapedTestRecords(unittest.TestCase):

    def test_share_and_measured_records_only(self):
        s = _series()
        for share in (0.1, 0.25):
            test = gap_shaped_test_records(s, test_size=share, random_state=1)
            self.assertTrue(s.loc[test.index].notna().all())
            self.assertAlmostEqual(len(test) / s.notna().sum(), share, delta=0.01)
            self.assertTrue(test.index.is_monotonic_increasing)

    def test_gap_length_is_the_merged_gap(self):
        s = _series()
        test = gap_shaped_test_records(s, test_size=0.25, random_state=2)
        np.testing.assert_array_equal(test['GAP_LENGTH'].to_numpy(), _merged_run_length(s, test))
        # One GAP_ID per merged gap, numbered from 0 in time order.
        ids = test['GAP_ID'].to_numpy()
        self.assertEqual(ids[0], 0)
        self.assertTrue(np.all(np.diff(ids) >= 0))

    def test_artificial_gaps_keep_apart_and_follow_the_drawn_lengths(self):
        # Without real gaps inside the record, the drawn length is one day, and artificial
        # gaps must not touch each other: every merged gap is exactly one day long.
        s = pd.Series(1.0, index=pd.date_range('2020-01-01', periods=10000, freq='30min'))
        s.iloc[:5] = np.nan  # a gap at the start is not a real gap
        test = gap_shaped_test_records(s, test_size=0.3, random_state=3)
        self.assertTrue((test['GAP_LENGTH'] == 48).all())
        self.assertTrue((test.groupby('GAP_ID').size() == 48).all())

    def test_lengths_come_from_the_real_gaps(self):
        # Real gaps of 4 records only, far apart: most artificial gaps keep their length 4.
        n = 50000
        s = pd.Series(1.0, index=pd.date_range('2020-01-01', periods=n, freq='30min'))
        for start in range(500, n - 500, 1000):
            s.iloc[start:start + 4] = np.nan
        test = gap_shaped_test_records(s, test_size=0.1, random_state=4)
        per_gap = test.groupby('GAP_ID')['GAP_LENGTH'].first()
        self.assertGreater((per_gap == 4).mean(), 0.9)

    def test_max_gap_caps_the_drawn_lengths(self):
        s = pd.Series(1.0, index=pd.date_range('2020-01-01', periods=40000, freq='30min'))
        for start in range(1000, 39000, 3000):
            s.iloc[start:start + 600] = np.nan  # real gaps of 12.5 days
        s.iloc[20500:20502] = np.nan  # one short real gap of 2 records
        test = gap_shaped_test_records(s, test_size=0.05, max_gap='1D', random_state=5)
        drawn = test.groupby('GAP_ID').size()
        self.assertLessEqual(drawn.max(), 48)

    def test_same_seed_same_draw(self):
        s = _series()
        a = gap_shaped_test_records(s, test_size=0.25, random_state=7)
        self.assertTrue(a.equals(gap_shaped_test_records(s, test_size=0.25, random_state=7)))
        self.assertFalse(a.index.equals(gap_shaped_test_records(s, 0.25, random_state=8).index))

    def test_invalid_share(self):
        with self.assertRaises(ValueError):
            gap_shaped_test_records(_series(), test_size=1.0)

    def test_fast_on_ten_years(self):
        s = _series(n=175296, n_gaps=6000, seed=9)
        gap_shaped_test_records(s, test_size=0.25, random_state=0)
        t = time.perf_counter()
        gap_shaped_test_records(s, test_size=0.25, random_state=1)
        self.assertLess(time.perf_counter() - t, 1.0)


class TestGapClassScores(unittest.TestCase):

    def test_scores_per_class_and_period(self):
        idx = pd.date_range('2020-01-01', periods=8, freq='30min')
        # Gap 0: one record. Gap 1: three records (1.5 h). They do not touch.
        test = pd.DataFrame({'GAP_ID': [0, 1, 1, 1], 'GAP_LENGTH': [1, 3, 3, 3]},
                            index=idx[[0, 4, 5, 6]])
        test.attrs['step'] = pd.Timedelta('30min')
        observed = pd.Series([1.0, 2.0, 2.0, 2.0], index=test.index)
        predicted = pd.Series([2.0, 1.0, 3.0, 2.0], index=test.index)
        night = pd.Series([1, 0, 0, 1], index=test.index)
        tab = gap_class_scores(observed, predicted, test, night=night)
        self.assertEqual(tab.loc[('all', 'all'), 'n_gaps'], 2)
        self.assertEqual(tab.loc[('all', 'all'), 'n'], 4)
        self.assertAlmostEqual(tab.loc[('all', '1 record'), 'bias'], 1.0)
        self.assertAlmostEqual(tab.loc[('all', 'up to 6 h'), 'RMSE'], np.sqrt(2 / 3))
        self.assertAlmostEqual(tab.loc[('all', 'up to 6 h'), 'bias'], 0.0)
        self.assertEqual(tab.loc[('night', 'all'), 'n'], 2)
        self.assertEqual(tab.loc[('night', 'all'), 'n_gaps'], 2)
        self.assertEqual(tab.loc[('day', 'up to 6 h'), 'n'], 2)
        self.assertTrue(tab['few_gaps'].all())
        self.assertNotIn(('all', 'longer than 1 d'), tab.index)

    def test_describe(self):
        s = _series()
        test = gap_shaped_test_records(s, test_size=0.25, random_state=1)
        text = describe_test_gaps(test, int(s.notna().sum()))
        self.assertIn('gaps with test records', text)
        self.assertIn('25 % of the measured records', text)


def _frame(n_years: int = 3, seed: int = 0) -> pd.DataFrame:
    """Half-hourly target with day and night gaps, and two drivers."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range('2020-01-01 00:15', periods=n_years * 17520, freq='30min')
    hour = idx.hour + idx.minute / 60
    sw = np.clip(800 * np.sin((hour - 6) / 12 * np.pi), 0, None)
    ta = 10 + 8 * np.sin(2 * np.pi * idx.dayofyear / 365) + rng.normal(0, 1, idx.size)
    y = -0.02 * sw + 0.3 * ta + rng.normal(0, 1, idx.size)
    df = pd.DataFrame({'y': y, 'sw': sw, 'ta': ta}, index=idx)
    night = (sw == 0)
    df.loc[night & (rng.random(idx.size) < 0.6), 'y'] = np.nan
    df.loc[rng.random(idx.size) < 0.05, 'y'] = np.nan
    return df


class TestModelsWithGaps(unittest.TestCase):

    def test_single_model(self):
        from diive.gapfilling.xgboost_ts import XGBoostTS
        df = _frame(n_years=1)
        night = (df['sw'] == 0).astype(int)
        m = XGBoostTS(input_df=df, target_col='y', verbose=0, n_estimators=20, random_state=1,
                      test_split='gaps', night=night)
        m.trainmodel(showplot_scores=False, showplot_importance=False)
        tab = m.scores_traintest_by_class_
        self.assertEqual(tab.loc[('all', 'all'), 'n'], len(m.test_df))
        self.assertIn('night', tab.index.get_level_values('period'))
        self.assertTrue(m.test_df.index.isin(m.test_gaps_.index).all())
        self.assertFalse(m.train_df.index.isin(m.test_df.index).any())
        self.assertAlmostEqual(tab.loc[('all', 'all'), 'RMSE'], m.scores_traintest_['rmse'],
                               places=6)

    def test_random_split_has_no_class_scores(self):
        from diive.gapfilling.randomforest_ts import RandomForestTS
        m = RandomForestTS(input_df=_frame(n_years=1), target_col='y', verbose=0, n_estimators=10,
                           random_state=1, test_split='random')
        m.trainmodel(showplot_scores=False, showplot_importance=False)
        self.assertIsNone(m.test_gaps_)
        with self.assertRaises(Exception):
            _ = m.scores_traintest_by_class_

    def test_default_is_gaps(self):
        from diive.gapfilling.longterm import LongTermGapFillingRandomForestTS
        from diive.gapfilling.randomforest_ts import RandomForestTS
        df = _frame(n_years=1)
        self.assertEqual(RandomForestTS(input_df=df, target_col='y', verbose=0).test_split, 'gaps')
        lt = LongTermGapFillingRandomForestTS(input_df=df, target_col='y', verbose=0)
        self.assertIsInstance(lt.test_records_, pd.DataFrame)

    def test_falls_back_to_random_when_no_gap_fits(self):
        from diive.gapfilling.randomforest_ts import RandomForestTS
        # 30 complete records and no real gap: the drawn gap of one day does not fit.
        idx = pd.date_range('2020-01-01', periods=30, freq='30min')
        rng = np.random.default_rng(0)
        df = pd.DataFrame({'y': rng.normal(size=30), 'x': rng.normal(size=30)}, index=idx)
        m = RandomForestTS(input_df=df, target_col='y', verbose=0, n_estimators=5, random_state=1)
        self.assertEqual(m.test_split, 'random')
        self.assertIsNone(m.test_gaps_)
        self.assertGreater(len(m.test_df), 0)

    def test_invalid_split(self):
        from diive.gapfilling.xgboost_ts import XGBoostTS
        with self.assertRaises(ValueError):
            XGBoostTS(input_df=_frame(n_years=1), target_col='y', test_split='blocks')

    def test_long_term_counts_each_test_record_once(self):
        from diive.gapfilling.longterm import LongTermGapFillingXGBoostTS
        df = _frame(n_years=3)
        night = (df['sw'] == 0).astype(int)
        lt = LongTermGapFillingXGBoostTS(input_df=df, target_col='y', verbose=0, n_estimators=20,
                                         test_split='gaps', night=night)
        self.assertIsInstance(lt.test_records_, pd.DataFrame)
        lt.create_yearpools()
        lt.initialize_yearly_models()
        lt.fillgaps()
        tab = lt.scores_traintest_by_class_
        n_test = len(lt.test_records_.index.intersection(df.dropna().index))
        self.assertEqual(tab.loc[('all', 'all'), 'n'], n_test)
        for model in lt.results_yearly_.values():
            self.assertTrue(model.test_df.index.isin(lt.test_records_.index).all())


class TestChainWithGaps(unittest.TestCase):

    def test_run_level41_xgb_gaps(self):
        from tests.test_tree_selection import _level33
        from diive.core.ml.feature_engineer import FeatureEngineer
        from diive.flux.postprocessingchain import (
            report_traintest_scores_by_gap_length, run_level41_xgb)
        from diive.flux.postprocessingchain.levels._shared import middle_scenario
        data = _level33()
        engineer = FeatureEngineer(target_col='_target_', features_lag=[-1, 1], verbose=0)
        out = run_level41_xgb(data, features=['TA_1_1_1', 'SW_IN_1_1_1', 'VPD_kPa'],
                              engineer=engineer, n_estimators=20, verbose=0, test_split='gaps')
        instances = out.levels.level41_xgb
        self.assertEqual(list(instances), list(data.levels.level33_qcf))
        middle = middle_scenario(out, instances)
        first = instances[middle].test_records_
        self.assertIsInstance(first, pd.DataFrame)
        for inst in instances.values():
            self.assertTrue(inst.test_records_.equals(first))
            self.assertEqual(inst.test_split, 'gaps')
        # The draw follows the gaps of the middle scenario.
        target = instances[middle].input_df[instances[middle].target_col]
        self.assertTrue(target.loc[first.index].notna().all())
        tab = report_traintest_scores_by_gap_length(out, verbose=0)
        self.assertEqual(set(tab.index.get_level_values('USTAR')), set(instances))
        self.assertIn('night', tab.index.get_level_values('period'))


if __name__ == '__main__':
    unittest.main()
