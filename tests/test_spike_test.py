"""Tests for the synthetic spike test of the Level 3.2 outlier settings (#462)."""
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd


def _fake(n_days=30, noise=0.2, gap=None, seed=1):
    """A smooth daily cycle with small noise, as the Level 3.1 QCF series."""
    ix = pd.date_range('2021-07-01 00:15', periods=48 * n_days, freq='30min',
                       name='TIMESTAMP_MIDDLE')
    hours = ix.hour + ix.minute / 60
    rng = np.random.default_rng(seed)
    values = -10 * np.clip(np.sin((hours - 6) / 12 * np.pi), 0, None) + 3 \
        + rng.normal(0, noise, len(ix))
    series = pd.Series(values, index=ix, name='NEE_L3.1_QCF')
    if gap is not None:
        series.iloc[gap[0]:gap[1]] = np.nan
    night = pd.Series(((hours < 6) | (hours >= 18)).astype(int), index=ix)
    meta = SimpleNamespace(night_col='NIGHTTIME', site_lat=47.0, site_lon=8.0, utc_offset=1,
                           nighttime_threshold=20)
    levels = SimpleNamespace(filteredseries_level31_qcf=series)
    return SimpleNamespace(levels=levels, meta=meta,
                           fpc_df=pd.DataFrame({'NIGHTTIME': night}, index=ix))


class TestSpikeTest(unittest.TestCase):

    def test_large_and_small_spikes(self):
        from diive.flux.postprocessingchain import spike_test
        data = _fake()
        before = data.levels.filteredseries_level31_qcf.copy()
        big = spike_test(data, n_spikes=30, size_range=(8, 10))
        self.assertEqual(len(big.spikes), 30)
        self.assertEqual(big.detection_rate, 1.0)
        self.assertEqual(set(big.by_period.index), {'daytime', 'nighttime'})
        small = spike_test(data, n_spikes=30, size_range=(0.2, 0.5))
        self.assertLess(small.detection_rate, 0.2)
        # The real data are not changed
        pd.testing.assert_series_equal(data.levels.filteredseries_level31_qcf, before)
        # Spike size is in robust SDs of the double differences: added = size * sd
        np.testing.assert_allclose(big.spikes['added'].abs(),
                                   big.spikes['size_sd'] * big.sd_doublediff)
        self.assertIn('Spike test: 30 spikes, 30 found (100%).', big.summary())

    def test_positions(self):
        from diive.flux.postprocessingchain import spike_test
        data = _fake(gap=(100, 140))
        result = spike_test(data, n_spikes=50, random_state=7)
        pos = data.fpc_df.index.get_indexer(result.spikes.index)
        self.assertTrue((np.diff(pos) > 3).all())  # at least three records apart
        values = data.levels.filteredseries_level31_qcf.to_numpy()
        for i in pos:  # two neighbours on each side have data
            self.assertTrue(np.isfinite(values[i - 2:i + 3]).all())
        again = spike_test(data, n_spikes=50, random_state=7)
        pd.testing.assert_frame_equal(result.spikes, again.spikes)
        # Default: 1 % of the records with data, at least 10
        default = spike_test(data)
        n_data = int(data.levels.filteredseries_level31_qcf.notna().sum())
        self.assertEqual(len(default.spikes), max(10, round(0.01 * n_data)))
        self.assertEqual(default.records, n_data)

    def test_settings(self):
        from diive.flux.postprocessingchain import FluxConfig, spike_test
        data = _fake(n_days=10)
        result = spike_test(data, config=FluxConfig(fluxcol='FC', outlier_window_length=96,
                                                     outlier_sigma_nighttime=4.0),
                            n_spikes=10, repeat=False)
        self.assertEqual((result.settings['window_length'], result.settings['n_sigma_nighttime'],
                          result.settings['n_sigma_daytime'], result.settings['repeat']),
                         (96, 4.0, None, False))
        with self.assertRaisesRegex(TypeError, r"unknown Hampel setting\(s\) \['sigma'\]"):
            spike_test(data, sigma=3)
        data.levels.filteredseries_level31_qcf = None
        with self.assertRaisesRegex(RuntimeError, 'run_level31'):
            spike_test(data)

    def test_neighbours(self):
        from diive.flux.postprocessingchain import spike_test
        # A spike shifts the double differences of its neighbours by -h, so large
        # spikes pull neighbours out with them.
        result = spike_test(_fake(), n_spikes=20, size_range=(15, 20))
        self.assertGreater(result.removed_neighbours, 0)
        self.assertLessEqual(result.removed_neighbours, 2 * 20)
        # Small spikes pull out fewer neighbours
        small = spike_test(_fake(), n_spikes=20, size_range=(3, 4))
        self.assertLess(small.removed_neighbours, result.removed_neighbours)

    def test_chain(self):
        import warnings
        from test_postprocessingchain import _eddypro_input
        from diive.flux.postprocessingchain import (
            init_flux_data, run_level2, run_level31, spike_test)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            data = init_flux_data(df=_eddypro_input(), fluxcol='FC', site_lat=46.583056,
                                  site_lon=9.790639, utc_offset=1)
            data = run_level31(run_level2(data, ssitc={'apply': True,
                                                       'setflag_timeperiod': None}))
            result = spike_test(data)
        self.assertEqual(len(result.spikes), 10)
        self.assertEqual(result.records, int(data.levels.filteredseries_level31_qcf.notna().sum()))
        self.assertTrue(0 <= result.detection_rate <= 1)
        self.assertGreaterEqual(result.removed_real_with_spikes, result.removed_neighbours)

    def test_same_records_as_level_32(self):
        """The absolute limits of Level 3.2 come first, so the Hampel filter does not count
        their records (L510)."""
        import warnings
        from test_run_chain_level import _config, _eddypro_input
        from diive.flux.postprocessingchain import init_flux_data, run_chain, spike_test
        df = _eddypro_input()
        good = df.index[df['FC'].notna() & (df['FC_SSITC_TEST'] == 0)]
        df.loc[good[50::60], 'FC'] = 90.0  # outside the limits, and spikes for the Hampel filter
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            data = init_flux_data(df=df, fluxcol='FC', site_lat=46.583056, site_lon=9.790639,
                                  utc_offset=1)
            data = run_chain(data, _config(), until='L3.2')
            result = spike_test(data, config=_config())
        flags = data.levels.level32.flags
        limits, hampel = (int((flags[next(c for c in flags if t in c)] == 2).sum())
                          for t in ('ABSLIM', 'HAMPEL'))
        self.assertGreater(limits, 5)
        self.assertEqual(result.removed_real, hampel)
        before = data.levels.filteredseries_level31_qcf.count()
        self.assertEqual(before - data.levels.filteredseries_level32_qcf.count(),
                         before - result.records + result.removed_real)


if __name__ == '__main__':
    unittest.main()
