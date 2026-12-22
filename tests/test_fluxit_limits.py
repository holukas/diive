"""Tests for the FluxIT limits: the storage outlier screen of Level 3.1 and the absolute flux
limits of Level 3.2."""
import unittest

import numpy as np
import pandas as pd


def _storage_df(n_days=30, seed=5, sc_name='SC_SINGLE', fluxcol='FC'):
    rng = np.random.default_rng(seed)
    index = pd.date_range('2022-07-01 00:15', periods=48 * n_days, freq='30min',
                          name='TIMESTAMP_MIDDLE')
    return pd.DataFrame({fluxcol: rng.normal(-5, 2, len(index)),
                         sc_name: rng.normal(0, 0.5, len(index))}, index=index)


def _corrector(df, fluxcol='FC', **kw):
    from diive.flux.lowres.storage_correction import FluxStorageCorrectionSinglePointEddyPro
    sc = FluxStorageCorrectionSinglePointEddyPro(df=df, fluxcol=fluxcol, basevar='CO2', **kw)
    sc.storage_correction()
    return sc


class TestStorageOutlierScreen(unittest.TestCase):

    def test_out_of_range_value_is_interpolated(self):
        df = _storage_df()
        t = df.index[700]
        df.loc[t, 'SC_SINGLE'] = 80.0  # above 70
        before, after = df['SC_SINGLE'].iloc[699], df['SC_SINGLE'].iloc[701]
        sc = _corrector(df, screen_storage_outliers=True)
        r = sc.results
        self.assertIn(t, sc.storage_out_of_range_)
        self.assertEqual(r.loc[t, sc.flag_isgapfilled], 4)
        self.assertAlmostEqual(r.loc[t, sc.gapfilled_strgcol], (before + after) / 2)
        self.assertAlmostEqual(r.loc[t, sc.flux_corrected_col],
                               df.loc[t, 'FC'] + (before + after) / 2)
        # The measured value stays in the original column.
        self.assertEqual(r.loc[t, 'SC_SINGLE'], 80.0)

    def test_value_on_a_limit_is_kept(self):
        df = _storage_df()
        t = df.index[700]
        df.loc[t, 'SC_SINGLE'] = -100.0
        sc = _corrector(df, screen_storage_outliers=True,
                        storage_outlier_screening={'iqr_factor': 1e9})
        self.assertNotIn(t, sc.storage_out_of_range_)
        self.assertEqual(sc.results.loc[t, sc.flag_isgapfilled], 0)

    def test_iqr_outlier_of_its_time_of_day(self):
        df = _storage_df()
        t = df.index[700]
        df.loc[t, 'SC_SINGLE'] = 20.0  # within the range, far outside the spread
        sc = _corrector(df, screen_storage_outliers=True)
        self.assertNotIn(t, sc.storage_out_of_range_)
        self.assertIn(t, sc.storage_iqr_outliers_)
        self.assertEqual(sc.results.loc[t, sc.flag_isgapfilled], 4)

    def test_interpolation_limit(self):
        df = _storage_df()
        # Six removed values in a row: the valid neighbours are 3.5 h apart.
        long = df.index[700:706]
        df.loc[long, 'SC_SINGLE'] = 90.0
        # Three in a row: the neighbours are 2 h apart, the limit is inclusive.
        short = df.index[900:903]
        df.loc[short, 'SC_SINGLE'] = 90.0
        sc = _corrector(df, screen_storage_outliers=True)
        flag = sc.results[sc.flag_isgapfilled]
        self.assertTrue((flag.loc[long] == 5).all())
        self.assertTrue((flag.loc[short] == 4).all())
        # Without a limit all are interpolated, as in FluxIT.
        sc = _corrector(df, screen_storage_outliers=True,
                        storage_outlier_screening={'interpolation_limit': None})
        self.assertTrue((sc.results.loc[long, sc.flag_isgapfilled] == 4).all())

    def test_input_gaps_are_not_interpolated(self):
        df = _storage_df()
        gap = df.index[300]
        df.loc[gap, 'SC_SINGLE'] = np.nan
        sc = _corrector(df, screen_storage_outliers=True)
        self.assertEqual(sc.results.loc[gap, sc.flag_isgapfilled], 1)
        self.assertNotIn(gap, sc.storage_interpolated_)

    def test_without_gapfilling_removed_values_stay_missing(self):
        df = _storage_df()
        long = df.index[700:706]
        df.loc[long, 'SC_SINGLE'] = 90.0
        short = df.index[900]
        df.loc[short, 'SC_SINGLE'] = 90.0
        sc = _corrector(df, screen_storage_outliers=True, gapfill_storage_term=False)
        r = sc.results
        self.assertTrue(r.loc[long, sc.flux_corrected_col].isna().all())
        self.assertTrue(np.isfinite(r.loc[short, sc.flux_corrected_col]))

    def test_energy_flux_limits(self):
        df = _storage_df(sc_name='SLE_SINGLE', fluxcol='LE')
        t = df.index[700]
        df.loc[t, 'SLE_SINGLE'] = 150.0
        sc = _corrector(df, fluxcol='LE', screen_storage_outliers=True)
        self.assertEqual(sc.storage_outlier_screening['limits'], (-100.0, 100.0))
        self.assertIn(t, sc.storage_out_of_range_)

    def test_flux_without_limits_is_not_screened(self):
        df = _storage_df(sc_name='SCH4_SINGLE', fluxcol='FCH4')
        df.loc[df.index[700], 'SCH4_SINGLE'] = 500.0
        sc = _corrector(df, fluxcol='FCH4', screen_storage_outliers=True)
        self.assertFalse(sc.screen_storage_outliers)
        plain = _corrector(df, fluxcol='FCH4')
        pd.testing.assert_frame_equal(sc.results, plain.results)

    def test_off_gives_the_old_result(self):
        df = _storage_df()
        df.loc[df.index[700], 'SC_SINGLE'] = 80.0
        sc = _corrector(df)
        self.assertFalse(sc.screen_storage_outliers)
        self.assertEqual(sc.results.loc[df.index[700], sc.gapfilled_strgcol], 80.0)


def _chain_input():
    from diive.configs.exampledata import load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN
    df, _ = load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN()
    return df.drop(columns=[c for c in ('SW_IN_POT', 'DAYTIME', 'NIGHTTIME') if c in df.columns])


class TestFluxLimits(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from diive.flux.postprocessingchain import init_flux_data, run_level2, run_level31
        df = _chain_input()
        fc = df['FC'].dropna()
        cls.above, cls.on_limit = fc.index[200], fc.index[300]
        df.loc[cls.above, 'FC'] = 80.0
        df.loc[cls.on_limit, 'FC'] = -100.0
        data = init_flux_data(df=df, fluxcol='FC', site_lat=46.583056, site_lon=9.790639,
                              utc_offset=1)
        data = run_level2(data)
        cls.data = run_level31(data)

    def test_storage_screen_only_for_co2_by_default(self):
        """L496: LE keeps its storage term, unless the screen is switched on."""
        from diive.flux.postprocessingchain import init_flux_data, run_level2, run_level31
        df = _chain_input()
        spike = df['SLE_SINGLE'].dropna().index[200]
        df.loc[spike, 'SLE_SINGLE'] = 150.0
        data = init_flux_data(df=df, fluxcol='LE', site_lat=46.583056, site_lon=9.790639,
                              utc_offset=1)
        data = run_level2(data)
        for kw, screened in (({}, False), ({'screen_storage_outliers': True}, True),
                             ({'screen_storage_outliers': False}, False)):
            lv = run_level31(data, **kw).levels.level31
            self.assertEqual(lv.screen_storage_outliers, screened, kw)
            self.assertEqual(spike in lv.storage_out_of_range_, screened, kw)
        self.assertTrue(self.data.levels.level31.screen_storage_outliers)  # FC

    def test_flags_the_flux_without_storage(self):
        from diive.flux.postprocessingchain import flag_flux_limits, make_level32_detector
        data, sod = make_level32_detector(self.data)
        self.assertTrue(flag_flux_limits(data, sod))
        sod.addflag()
        flag = sod.flags[[c for c in sod.flags.columns if 'OUTLIER_ABSLIM' in str(c)][0]]
        # Named as the detector's own tests: after the series it flags (NEE).
        self.assertIn(str(sod.series_hires_cleaned.name), str(flag.name))
        self.assertEqual(flag.loc[self.above], 2)
        self.assertEqual(flag.loc[self.on_limit], 0)
        self.assertTrue(np.isnan(sod.series_hires_cleaned.loc[self.above]))

    def test_run_chain_order_and_switch(self):
        from diive.flux.postprocessingchain import FluxConfig, run_chain
        cfg = dict(fluxcol='FC', ustar_thresholds=[0.1], ustar_labels=['CUT_50'])
        data = run_chain(self.data_start(), FluxConfig(**cfg), until='L3.2')
        cols = [str(c) for c in data.levels.level32.flags.columns]
        tests = [c for c in cols if 'OUTLIER_' in c]
        self.assertIn('OUTLIER_ABSLIM', tests[0])
        self.assertIn('OUTLIER_HAMPEL', tests[1])
        # The record counts the one record that the limits removed.
        from diive.flux.postprocessingchain.record import run_record
        limits = run_record(data, config=FluxConfig(**cfg))['outliers']['absolute_limits']
        flag = data.levels.level32.flags[tests[0]] == 2
        kept_l31 = data.levels.filteredseries_level31_qcf.reindex(flag.index).notna()
        self.assertEqual(limits, {'fluxcol': 'FC', 'min': -100.0, 'max': 70.0,
                                  'n_removed': int((flag & kept_l31).sum())})
        self.assertGreaterEqual(limits['n_removed'], 1)
        off = run_chain(self.data_start(), FluxConfig(**cfg, outlier_absolute_limits=False),
                        until='L3.2')
        self.assertFalse(any('OUTLIER_ABSLIM' in str(c)
                             for c in off.levels.level32.flags.columns))

    @classmethod
    def data_start(cls):
        from diive.flux.postprocessingchain import init_flux_data
        df = _chain_input()
        df.loc[cls.above, 'FC'] = 80.0
        return init_flux_data(df=df, fluxcol='FC', site_lat=46.583056, site_lon=9.790639,
                              utc_offset=1)

    def test_flux_without_limits(self):
        from diive.flux.postprocessingchain.levels.level32 import FLUXIT_FLUX_LIMITS
        self.assertNotIn('FCH4', FLUXIT_FLUX_LIMITS)
        self.assertNotIn('FN2O', FLUXIT_FLUX_LIMITS)

    def test_settings_belong_to_their_levels(self):
        from diive.flux.postprocessingchain.run_chain import config_fields_by_level
        fields = config_fields_by_level()
        self.assertIn('outlier_absolute_limits', fields['L3.2'])
        self.assertIn('screen_storage_outliers', fields['L3.1'])
        self.assertIn('storage_interpolation_limit', fields['L3.1'])

    def test_check_lists_the_limits(self):
        """diive fluxchain check names both steps, only where they run."""
        from types import SimpleNamespace
        from diive.flux.postprocessingchain import FluxConfig
        from diive.flux.postprocessingchain.site import _steps
        data = SimpleNamespace(meta=SimpleNamespace(decisions=()))

        def steps(fluxcol, **kw):
            prep = {'config': FluxConfig(fluxcol=fluxcol, **kw), 'levels': ['L3.1', 'L3.2']}
            return dict(_steps(prep, data))

        self.assertIn('outliers removed (-100 to 70, 3 interquartile ranges), gaps filled',
                      steps('FC')['L3.1'])
        self.assertEqual(steps('FC')['L3.2'], 'absolute limits (-100 to 70), Hampel filter')
        self.assertNotIn('outliers removed', steps('LE')['L3.1'])
        self.assertIn('outliers removed (-100 to 100', steps('LE', screen_storage_outliers=True)['L3.1'])
        self.assertEqual(steps('LE')['L3.2'], 'absolute limits (-300 to 1000), Hampel filter')
        for got in (steps('FCH4'), steps('FC', screen_storage_outliers=False,
                                         outlier_absolute_limits=False)):
            self.assertNotIn('outliers removed', got['L3.1'])
            self.assertEqual(got['L3.2'], 'Hampel filter')
        self.assertEqual(steps('LE', set_storage_to_zero=True)['L3.1'],
                         'storage term set to zero')

    def test_invalid_interpolation_limit(self):
        from diive.flux.postprocessingchain import FluxConfig
        from diive.flux.postprocessingchain.run_chain import CHAIN_LEVELS, _invalid_values
        for bad in ('soon', 5, '-1h'):
            with self.subTest(bad=bad):
                cfg = FluxConfig(fluxcol='FC', storage_interpolation_limit=bad)
                self.assertTrue(_invalid_values(cfg, len(CHAIN_LEVELS) - 1))
        cfg = FluxConfig(fluxcol='FC', storage_interpolation_limit=None)
        self.assertFalse(_invalid_values(cfg, len(CHAIN_LEVELS) - 1))


if __name__ == '__main__':
    unittest.main()
