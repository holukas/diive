import unittest

import numpy as np
from numpy import mean

import diive.configs.exampledata as ed
from diive.core.ml.common import MlRegressorGapFillingBase
from diive.core.ml.feature_engineer import FeatureEngineer
from diive.gapfilling.randomforest_ts import RandomForestTS
from diive.gapfilling.xgboost_ts import XGBoostTS


class TestGapFilling(unittest.TestCase):

    def test_optimize_rf_params(self):
        pass

    def test_quickfill(self):
        """Test QuickFillRFTS for rapid gap-filling exploration"""
        from diive.gapfilling.randomforest_ts import QuickFillRFTS
        df = ed.load_exampledata_parquet()
        df = df.loc[(df.index.year == 2020) & (df.index.month == 7)].copy()

        TARGET_COL = 'NEE_CUT_REF_orig'
        subsetcols = [TARGET_COL, 'Tair_f', 'VPD_f', 'Rg_f']

        # Subset with target and features
        lowquality = df["QCF_NEE"] > 0
        df.loc[lowquality, TARGET_COL] = np.nan
        df = df[subsetcols].copy()

        # QuickFillRFTS uses minimal internal feature engineering (pre-configured for speed)
        # Only takes df and target_col, all other parameters are hardcoded for fast exploration
        qfill = QuickFillRFTS(df=df, target_col=TARGET_COL)

        # Train and fill gaps with minimal parameters (for speed)
        qfill.fill()

        # Verify quick fill works
        gapfilled = qfill.get_gapfilled_target()
        self.assertGreater(len(gapfilled), 0)
        self.assertLess(gapfilled.isnull().sum(), len(gapfilled))  # Some gaps filled
        self.assertEqual(gapfilled.isnull().sum(), 0)  # No gaps remain: the fallback fills the rest

    def test_fluxmds(self):
        from collections import Counter
        from diive.configs.exampledata import load_exampledata_parquet
        from diive.gapfilling.mds import FluxMDS
        df = load_exampledata_parquet()
        locs = (df.index.year >= 2022) & (df.index.year <= 2022)
        df = df.loc[locs].copy()
        locs = (df.index.month >= 7) & (df.index.month <= 7)
        df = df.loc[locs].copy()

        mds = FluxMDS(
            df=df,
            flux='NEE_CUT_REF_orig',
            ta='Tair_f',
            swin='Rg_f',
            vpd='VPD_f',
            mode='oneflux',  # the exact numbers below are ONEFlux's plain mean
            fill_long_gaps=True,  # as gf_mds, which fills every gap
            # swin_tol=[20, 50],
            # ta_tol=2.5,
            # vpd_tol=0.5,  # kPa; 5 hPa is default for reference
            # avg_min_n_vals=5
        )
        mds.run()
        # mds.report()
        # mds.showplot()

        results = mds.gapfilling_df_
        self.assertEqual(len(results), 1488)
        self.assertEqual(mds.scores_['r2'], 0.720601595663773)
        self.assertAlmostEqual(mds.scores_['medae'], 1.70347175141243, places=10)
        self.assertEqual(results[mds.target_gapfilled].isnull().sum(), 0)
        # Faithful ONEFlux quality (1/2/3) averaged over the gap predictions.
        self.assertAlmostEqual(mds.scores_['mean_quality_flag_gap_predictions'],
                               1.1285714285714286, places=10)
        flag = results[mds.target_gapfilled_flag]
        counts = Counter(flag.dropna().astype(int))
        # Missing in measured as indicated by flag > 0
        a = flag[flag > 0].count()
        # Missing in measured
        b = results[mds.flux].isnull().sum()
        self.assertEqual(a, 770)
        self.assertEqual(b, 770)
        # Flag is granular: 0 = measured, else method*1000 + time_window (days).
        self.assertEqual(counts[0], 718)       # measured
        self.assertEqual(counts[1014], 515)    # method 1 (SWIN+TA+VPD), 14 d
        self.assertEqual(counts[1028], 99)     # method 1, 28 d
        self.assertEqual(counts[2014], 156)    # method 2 (SWIN only), 14 d

        # `.results` returns the same GapFillingResult type as the ML fillers,
        # but MDS is not a regressor: it has no held-out split, no SHAP and no
        # model object, so those fields stay None. Asserted on the run above
        # rather than in a second MDS run, which is not cheap.
        from diive.core.ml.results import GapFillingResult
        res = mds.results
        self.assertIsInstance(res, GapFillingResult)
        self.assertEqual(int(res.gapfilled.isna().sum()), 0)
        self.assertIn('r2', res.scores)
        for ml_only in ('scores_traintest', 'feature_importances',
                        'feature_importances_traintest',
                        'feature_importances_reduction', 'model',
                        'accepted_features', 'rejected_features'):
            with self.subTest(field=ml_only):
                self.assertIsNone(getattr(res, ml_only))

    def test_fluxmds_hpa_vpd_tolerance_boundary(self):
        # VPD in hPa: ONEFlux compares hPa differences with 5 hPa. 5.154 and
        # 0.154 hPa are 5.0 apart, so not similar; scaled to kPa they were
        # 0.49999999999999994 apart and passed the 0.5 kPa test, which pulled
        # every 0.154 record into the fill.
        import pandas as pd
        from diive.gapfilling.mds import FluxMDS
        n = 20 * 48
        idx = pd.date_range('2020-06-01 00:15', periods=n, freq='30min')
        df = pd.DataFrame({'flux': np.random.RandomState(0).normal(0, 1, n),
                           'sw': 300.0, 'ta': 15.0, 'vpd': 0.154}, index=idx)
        pos = n // 2
        df.iloc[[pos, pos - 3, pos + 3, pos + 5], df.columns.get_loc('vpd')] = 5.154
        df.iloc[pos, df.columns.get_loc('flux')] = np.nan
        mds = FluxMDS(df=df, flux='flux', swin='sw', ta='ta', vpd='vpd',
                      vpd_in_kpa=False, verbose=0)
        mds.run()
        out = mds.gapfilling_df_
        self.assertEqual(out['.PREDICTIONS_COUNTS'].iloc[pos], 3)
        self.assertEqual(out['.PREDICTIONS_METHOD'].iloc[pos], 1)

    def test_fluxmds_driver_qc_like_nee_proc(self):
        # ONEFlux nee_proc: the gap compares against its own gap-filled driver,
        # but only records whose driver QC is 0 serve as samples; a missing QC
        # does not exclude. All drivers constant, so every record within the
        # 14-day window (+/- 335 records) is similar.
        import pandas as pd
        from diive.gapfilling.mds import FluxMDS
        n = 20 * 48
        idx = pd.date_range('2020-06-01 00:15', periods=n, freq='30min')
        df = pd.DataFrame({'flux': np.random.RandomState(0).normal(0, 1, n),
                           'sw': 300.0, 'ta': 15.0, 'vpd': 1.0,
                           'sw_qc': 0.0, 'ta_qc': 0.0}, index=idx)
        pos = n // 2
        df.iloc[pos, df.columns.get_loc('flux')] = np.nan
        sw_qc = df.columns.get_loc('sw_qc')
        df.iloc[pos - 10:pos + 11, sw_qc] = 1.0     # gap-filled, incl. the gap itself
        df.iloc[pos + 20:pos + 30, sw_qc] = np.nan  # QC missing: still a sample
        window = 2 * 335

        plain = FluxMDS(df=df, flux='flux', swin='sw', ta='ta', vpd='vpd', verbose=0)
        plain.run()
        self.assertEqual(plain.gapfilling_df_['.PREDICTIONS_COUNTS'].iloc[pos], window)

        qc = FluxMDS(df=df, flux='flux', swin='sw', ta='ta', vpd='vpd',
                     swin_qc='sw_qc', verbose=0)
        qc.run()
        out = qc.gapfilling_df_
        self.assertEqual(out['.PREDICTIONS_METHOD'].iloc[pos], 1)
        self.assertEqual(out['.PREDICTIONS_COUNTS'].iloc[pos], window - 20)

        # TA flagged everywhere: method 1 (needs all three drivers) has no
        # sample left, method 2 (SWIN only) is unaffected by the TA flag
        df['ta_qc'] = 1.0
        qc = FluxMDS(df=df, flux='flux', swin='sw', ta='ta', vpd='vpd',
                     swin_qc='sw_qc', ta_qc='ta_qc', verbose=0)
        qc.run()
        out = qc.gapfilling_df_
        self.assertEqual(out['.PREDICTIONS_METHOD'].iloc[pos], 2)
        self.assertEqual(out['.PREDICTIONS_COUNTS'].iloc[pos], window - 20)

        with self.assertRaises(KeyError):
            FluxMDS(df=df, flux='flux', swin='sw', ta='ta', vpd='vpd', vpd_qc='nope')

    @staticmethod
    def _mds_sym_case(sw_gap, sw_low, sw_high):
        """One gap with three similar records below its SWIN (flux 1) and one
        above (flux 3); every other record has SWIN far outside the tolerance."""
        import pandas as pd
        n = 20 * 48
        idx = pd.date_range('2020-06-01 00:15', periods=n, freq='30min')
        df = pd.DataFrame({'flux': 10.0, 'sw': 900.0, 'ta': 15.0, 'vpd': 1.0}, index=idx)
        pos = n // 2
        flux, sw = df.columns.get_loc('flux'), df.columns.get_loc('sw')
        df.iloc[pos, [flux, sw]] = [np.nan, sw_gap]
        df.iloc[pos + 1:pos + 4, [flux, sw]] = [1.0, sw_low]
        df.iloc[pos + 4, [flux, sw]] = [3.0, sw_high]
        return df, pos

    def test_fluxmds_mode_diive_symmetric_mean_in_daytime(self):
        from diive.gapfilling.mds import FluxMDS

        def filled(df, pos, mode):
            m = FluxMDS(df=df, flux='flux', swin='sw', ta='ta', vpd='vpd', mode=mode, verbose=0)
            m.run()
            return m.get_gapfilled_target().iloc[pos], m

        # Daytime: plain mean (3 * 1 + 3) / 4, symmetric mean (1 + 3) / 2
        df, pos = self._mds_sym_case(300.0, 260.0, 340.0)
        plain, m_of = filled(df, pos, 'oneflux')
        sym, m_dv = filled(df, pos, 'diive')
        self.assertAlmostEqual(plain, 1.5)
        self.assertAlmostEqual(sym, 2.0)
        self.assertEqual(m_dv.mode, 'diive')
        # Count, SD and method at the gap do not depend on the mode
        for col in ('.PREDICTIONS_COUNTS', '.PREDICTIONS_SD', '.PREDICTIONS_METHOD'):
            self.assertEqual(m_of.gapfilling_df_[col].iloc[pos],
                             m_dv.gapfilling_df_[col].iloc[pos])

        # A record with the gap's own SWIN (flux 5) counts in both halves:
        # lower (1, 1, 5), upper (5, 3)
        df.iloc[pos + 3, df.columns.get_loc('sw')] = 300.0
        df.iloc[pos + 3, df.columns.get_loc('flux')] = 5.0
        self.assertAlmostEqual(filled(df, pos, 'diive')[0], (7 / 3 + 8 / 2) / 2)

        # Night (SWIN below 20 W m-2): the plain mean in both modes
        df, pos = self._mds_sym_case(10.0, 5.0, 15.0)
        self.assertAlmostEqual(filled(df, pos, 'diive')[0], 1.5)
        self.assertAlmostEqual(filled(df, pos, 'oneflux')[0], 1.5)

    def test_fluxmds_mode_diive_leaves_a_measured_record_out_of_its_sample(self):
        from diive.gapfilling.mds import FluxMDS
        # 280 and 320 W m-2 are within each other's tolerance (50 W m-2)
        df, pos = self._mds_sym_case(300.0, 280.0, 320.0)
        counts = {}
        for mode in ('oneflux', 'diive'):
            m = FluxMDS(df=df, flux='flux', swin='sw', ta='ta', vpd='vpd', mode=mode, verbose=0)
            m.run()
            counts[mode] = m.gapfilling_df_['.PREDICTIONS_COUNTS'].iloc[pos + 4]
            if mode == 'diive':
                # The record at 320 W m-2 is predicted from the three at 280 only
                self.assertAlmostEqual(m.gapfilling_df_['.PREDICTIONS'].iloc[pos + 4], 1.0)
        self.assertEqual(counts['oneflux'], 4)
        self.assertEqual(counts['diive'], 3)

    def test_fluxmds_mode_arguments(self):
        from diive.gapfilling.mds import FluxMDS
        df, _ = self._mds_sym_case(300.0, 260.0, 340.0)
        with self.assertRaisesRegex(TypeError, "replaced by 'mode'"):
            FluxMDS(df=df, flux='flux', swin='sw', ta='ta', vpd='vpd', sym_mean=True)
        with self.assertRaisesRegex(TypeError, 'unexpected keyword'):
            FluxMDS(df=df, flux='flux', swin='sw', ta='ta', vpd='vpd', nope=1)
        with self.assertRaisesRegex(ValueError, 'mode must be one of'):
            FluxMDS(df=df, flux='flux', swin='sw', ta='ta', vpd='vpd', mode='nope')

    def test_fluxmds_mode_reddyproc_window_ends(self):
        # REddyProc's +/-7-day look-up window includes the records exactly 7 days
        # away (+/-336 half-hours), ONEFlux's stops one record short.
        from diive.gapfilling.mds import FluxMDS
        df, pos = self._mds_sym_case(300.0, 280.0, 320.0)
        df.iloc[pos + 336, [0, 1]] = [7.0, 300.0]
        counts = {}
        for mode in ('oneflux', 'reddyproc'):
            m = FluxMDS(df=df, flux='flux', swin='sw', ta='ta', vpd='vpd', mode=mode, verbose=0)
            m.run()
            out = m.gapfilling_df_
            self.assertEqual(out['.PREDICTIONS_METHOD'].iloc[pos], 1)
            counts[mode] = out['.PREDICTIONS_COUNTS'].iloc[pos]
        self.assertEqual(counts['oneflux'], 4)
        self.assertEqual(counts['reddyproc'], 5)

    def test_fluxmds_mode_reddyproc_leaves_long_gaps_unfilled(self):
        # REddyProc leaves every gap longer than 60 days unfilled, also one in
        # the middle of the record; ONEFlux fills it.
        import pandas as pd
        from diive.gapfilling.mds import FluxMDS
        n = 150 * 48
        idx = pd.date_range('2020-01-01 00:15', periods=n, freq='30min')
        rng = np.random.RandomState(0)
        df = pd.DataFrame({'flux': rng.normal(0, 1, n), 'sw': rng.uniform(0, 800, n),
                           'ta': 15.0, 'vpd': 1.0}, index=idx)
        long_gap = slice(40 * 48, 40 * 48 + 61 * 48)   # 61 days
        short_gap = slice(120 * 48, 120 * 48 + 59 * 24)  # 29.5 days
        df.iloc[long_gap, 0] = np.nan
        df.iloc[short_gap, 0] = np.nan
        filled = {}
        for mode in ('oneflux', 'reddyproc'):
            # fill_long_gaps=True: gf_mds fills every gap
            m = FluxMDS(df=df, flux='flux', swin='sw', ta='ta', vpd='vpd', mode=mode,
                        fill_long_gaps=True, verbose=0)
            m.run()
            filled[mode] = m.get_gapfilled_target()
        self.assertEqual(int(filled['oneflux'].isna().sum()), 0)
        self.assertTrue(filled['reddyproc'].iloc[long_gap].isna().all())
        self.assertFalse(filled['reddyproc'].iloc[short_gap].isna().any())
        self.assertEqual(int(filled['reddyproc'].isna().sum()), 61 * 48)

    @staticmethod
    def _mds_regular_case():
        """40 days of half-hourly data with a diurnal cycle and 30 % flux gaps."""
        import pandas as pd
        n = 40 * 48
        idx = pd.date_range('2021-06-01 00:15', periods=n, freq='30min')
        rng = np.random.RandomState(42)
        hr = idx.hour + idx.minute / 60
        sw = np.clip(800 * np.sin((hr - 6) / 12 * np.pi), 0, None) + rng.uniform(0, 50, n)
        ta = 15 + 5 * np.sin((hr - 9) / 24 * 2 * np.pi) + rng.normal(0, 1, n)
        vpd = np.clip(1 + 0.5 * np.sin((hr - 9) / 24 * 2 * np.pi) + rng.normal(0, 0.2, n), 0, None)
        flux = -0.02 * sw + 0.3 * ta + rng.normal(0, 2, n)
        df = pd.DataFrame({'flux': flux, 'sw': sw, 'ta': ta, 'vpd': vpd}, index=idx)
        df.loc[rng.uniform(size=n) < 0.3, 'flux'] = np.nan
        return df

    def test_fluxmds_missing_timestamps_filled_like_nan_records(self):
        # L326: the MDS windows count records, so two days of missing
        # timestamps stretched every window across them and changed 188 fills.
        # The data are now put on the regular grid first.
        import pandas as pd
        from diive.gapfilling.mds import FluxMDS
        df = self._mds_regular_case()
        missing = df.index[10 * 48:12 * 48]
        with_nan_rows = df.copy()
        with_nan_rows.loc[missing, :] = np.nan
        gapped = df.drop(index=missing)
        self.assertIsNone(gapped.index.freq)
        gapped_before = gapped.copy()
        for mode in ('diive', 'oneflux', 'reddyproc'):
            with self.subTest(mode=mode):
                ref = FluxMDS(df=with_nan_rows, flux='flux', swin='sw', ta='ta', vpd='vpd',
                              mode=mode, verbose=0)
                ref.run()
                m = FluxMDS(df=gapped, flux='flux', swin='sw', ta='ta', vpd='vpd',
                            mode=mode, verbose=0)
                m.run()
                # Results are on the regular grid, the missing timestamps filled
                pd.testing.assert_frame_equal(m.gapfilling_df_, ref.gapfilling_df_)
                self.assertTrue(m.get_gapfilled_target().loc[missing].notna().all())
                self.assertEqual(m.scores_, ref.scores_)
        # The caller's data are not changed
        pd.testing.assert_frame_equal(gapped, gapped_before)

    def test_fluxmds_undetectable_time_resolution_raises(self):
        import pandas as pd
        from diive.gapfilling.mds import FluxMDS
        df = self._mds_regular_case().iloc[:50]
        df.index = pd.DatetimeIndex(sorted(pd.Timestamp('2021-01-01') + pd.to_timedelta(
            np.random.RandomState(1).uniform(0, 1e7, len(df)), unit='s')))
        with self.assertRaisesRegex(ValueError, 'cannot detect the time resolution'):
            FluxMDS(df=df, flux='flux', swin='sw', ta='ta', vpd='vpd', verbose=0)

    def test_fluxmds_regular_index_without_freq_unchanged(self):
        # A regular index without a set frequency gets no extra records, and
        # every result is the same as with the frequency set.
        import pandas as pd
        from diive.gapfilling.mds import FluxMDS
        df = self._mds_regular_case()
        no_freq = df.copy()
        no_freq.index = pd.DatetimeIndex(list(df.index))
        self.assertIsNone(no_freq.index.freq)
        a = FluxMDS(df=df, flux='flux', swin='sw', ta='ta', vpd='vpd', mode='oneflux', verbose=0)
        a.run()
        b = FluxMDS(df=no_freq, flux='flux', swin='sw', ta='ta', vpd='vpd', mode='oneflux', verbose=0)
        b.run()
        self.assertTrue(a.gapfilling_df_.index.equals(df.index))
        pd.testing.assert_frame_equal(a.gapfilling_df_, b.gapfilling_df_)
        self.assertEqual(a.scores_, b.scores_)

    def test_gapfilling_longterm_randomforest(self):
        from diive.configs.exampledata import load_exampledata_parquet
        from diive.gapfilling.longterm import LongTermGapFillingRandomForestTS
        TARGET_COL = 'NEE_CUT_REF_orig'
        subsetcols = [TARGET_COL, 'Tair_f', 'VPD_f', 'Rg_f']
        source_df = load_exampledata_parquet()
        df = source_df.copy()
        locs = (df.index.year >= 2017) & (df.index.year <= 2018)
        df = df.loc[locs].copy()
        # This example uses NEE flux data, only records where the quality flag QCF is 0 (highest quality) are retained
        lowquality = df["QCF_NEE"] > 0
        df.loc[lowquality, TARGET_COL] = np.nan  # Set fluxes of lower quality to missing
        df = df[subsetcols].copy()  # Keep subset columns only

        # Step 1: Engineer features
        engineer = FeatureEngineer(
            target_col=TARGET_COL,
            features_lag=[-1, -1],
            features_lag_stepsize=1,
            features_lag_exclude_cols=None,
            features_rolling=None,
            features_rolling_exclude_cols=None,
            features_rolling_stats=None,
            features_diff=None,
            features_diff_exclude_cols=None,
            features_poly_degree=None,
            features_poly_exclude_cols=None,
            vectorize_timestamps=False,
            add_continuous_record_number=False,
            sanitize_timestamp=False
        )
        df_engineered = engineer.fit_transform(df)

        # Step 2: Create long-term gap-filling model with engineered features
        gf = LongTermGapFillingRandomForestTS(
            input_df=df_engineered,
            target_col=TARGET_COL,
            verbose=1,
            test_size=0.25,
            n_estimators=3,
            random_state=42,
            min_samples_split=5,
            min_samples_leaf=2,
            n_jobs=-1
        )
        gf.create_yearpools()
        gf.initialize_yearly_models()
        gf.reduce_features_across_years()
        gf.fillgaps()

        results = gf.gapfilling_df_
        # Verify results structure
        self.assertGreater(len(results), 0)
        self.assertEqual(len(results.columns), 8)
        self.assertEqual(results[gf.gapfilled_.name].sum(), gf.gapfilled_.sum())
        self.assertEqual(results[gf.gapfilled_.name].isnull().sum(), 0)
        self.assertGreater(results[TARGET_COL].isnull().sum(), 0)
        self.assertGreater(results['FLAG_NEE_CUT_REF_orig_gfRF_ISFILLED'].sum(), 0)

        # Verify feature reduction and yearly models
        self.assertGreater(len(gf.features_reduced_across_years), 0)
        self.assertEqual(gf.feature_ranks_per_year.min().min(), 1)
        self.assertGreater(gf.feature_ranks_per_year.max().max(), 0)
        self.assertEqual(len(gf.feature_importances_yearly_.keys()), 2)

        # Verify SHAP importance exists for all years
        for year in gf.feature_importances_yearly_.keys():
            self.assertIn('SHAP_IMPORTANCE', gf.feature_importances_yearly_[year].columns)

        # Verify scores exist and are reasonable
        scores = []
        r2s = []
        for year, s in gf.scores_.items():
            scores.append(s['mae'])
            r2s.append(s['r2'])
        self.assertEqual(len(scores), 2)
        self.assertGreater(mean(scores), 0)
        self.assertLess(mean(r2s), 1.0)
        self.assertGreater(mean(r2s), 0)

        # Verify yearly results exist
        self.assertEqual(type(gf.results_yearly_['2017']), MlRegressorGapFillingBase)
        self.assertGreater(gf.results_yearly_['2017'].scores_['rmse'], 0)

    def test_linear_interpolation(self):
        from diive.configs.exampledata import load_exampledata_parquet
        from diive.gapfilling.interpolate import linear_interpolation
        df = load_exampledata_parquet()
        df = df.loc[df.index.year == 2022].copy()
        series = df['NEE_CUT_REF_orig'].copy()
        series_gapfilled = linear_interpolation(series=series, limit=10)
        self.assertEqual(series_gapfilled.isnull().sum(), 7856)
        self.assertEqual(series.isnull().sum(), 11412)

    def test_linear_interpolation_edge_cases_match_reference(self):
        """Gaps up to the limit are filled, all others stay NaN (L349).

        The reference walks the NaN runs one by one. Covers gaps at the start and
        end, gaps longer than the limit, all-NaN, no NaN, int and float32 dtypes,
        a time zone and a column taken from a DataFrame.
        """
        import pandas as pd
        from diive.gapfilling.interpolate import linear_interpolation

        def reference(series, limit):
            interpolated = series.interpolate(method='linear', limit_area='inside')
            out = series.copy()
            isna = series.isna().to_numpy()
            i = 0
            while i < len(series):
                if not isna[i]:
                    i += 1
                    continue
                j = i
                while j < len(series) and isna[j]:
                    j += 1
                if j - i <= limit:
                    out.iloc[i:j] = interpolated.iloc[i:j]
                i = j
            return out

        idx = pd.date_range('2022-06-01', periods=300, freq='30min')
        rng = np.random.default_rng(7)
        values = rng.normal(size=300)
        values[rng.random(300) < 0.4] = np.nan
        values[:3] = np.nan     # gap at the start
        values[-5:] = np.nan    # gap at the end
        values[100:120] = np.nan  # gap longer than every limit below
        cases = {
            'random': pd.Series(values, index=idx, name='x'),
            'float32': pd.Series(values.astype('float32'), index=idx, name='x'),
            'tz': pd.Series(values, index=idx.tz_localize('Europe/Zurich'), name='x'),
            'frame_column': pd.DataFrame({'x': values, 'y': 1.0}, index=idx)['x'],
            'all_nan': pd.Series(np.nan, index=idx, name='x'),
            'no_nan': pd.Series(np.arange(300.0), index=idx, name='x'),
            'int': pd.Series(np.arange(300), index=idx, name='x'),
        }
        for name, series in cases.items():
            for limit in (1, 2, 3, 5, 25):
                with self.subTest(case=name, limit=limit):
                    result = linear_interpolation(series=series, limit=limit)
                    pd.testing.assert_series_equal(result, reference(series, limit),
                                                   check_exact=True)
                    # A copy, never the input object
                    self.assertIsNot(result, series)

    def test_linear_interpolation_verbose_reports_the_limit(self):
        """The verbose gap-analysis header must show the limit, not the literal.

        The header used to sit in a plain (non-f) inner literal, so `{limit}` was
        never interpolated and the report read `Gap Analysis (limit={limit})`.
        Both the normal and the nothing-to-fill code path print this header.
        """
        import re
        import pandas as pd
        from diive.gapfilling import interpolate as interpolate_module
        from diive.gapfilling.interpolate import linear_interpolation

        # Capture on the console object `interpolate` itself holds, not on whatever
        # `diive.core.utils.console.console` currently points at. The module binds it by
        # name at import time, and `refresh_console()` rebinds the global to a NEW object
        # (its own docstring says so) — so after tests/test_console.py has run, importing
        # the name here captured a different console and this test saw empty output.
        console = interpolate_module._console

        idx = pd.date_range('2022-06-01', periods=20, freq='30min', name='TIMESTAMP_END')
        series = pd.Series(np.arange(20.0), index=idx, name='TA')
        series.iloc[[5, 6]] = np.nan  # a 2-record gap

        def _report(limit):
            # Rich wraps the padded header at the console width, so compare on
            # whitespace-normalised text.
            with console.capture() as captured:
                linear_interpolation(series=series, limit=limit, verbose=True)
            return re.sub(r'\s+', ' ', captured.get())

        # Normal path: the gap is within the limit, so it gets filled.
        out = _report(3)
        self.assertIn('Gap Analysis (limit=3)', out)
        self.assertNotIn('limit={limit}', out)

        # Nothing-to-fill path: same header, printed before the early return.
        out = _report(1)
        self.assertIn('Gap Analysis (limit=1)', out)
        self.assertNotIn('limit={limit}', out)

    def test_observed_preserved_when_feature_missing(self):
        """Observed targets must never be overwritten/mis-flagged when a feature
        is missing at that row (driver gap not aligned with the target gap)."""
        import pandas as pd
        idx = pd.date_range('2022-07-01', periods=400, freq='30min', name='TIMESTAMP_END')
        rng = np.random.RandomState(1)
        f1 = rng.normal(size=400).astype(float)
        target = (3 * f1 + rng.normal(scale=0.3, size=400)).astype(float)
        df = pd.DataFrame({'target': target, 'f1': f1}, index=idx)
        # Driver-only gaps at rows where the target IS observed, plus real target gaps.
        driver_gap_rows = [100, 150, 200, 250]
        df.loc[df.index[driver_gap_rows], 'f1'] = np.nan
        df.loc[df.index[[120, 170]], 'target'] = np.nan
        observed = df['target'].copy()

        rf = RandomForestTS(input_df=df, target_col='target', n_estimators=30, verbose=0)
        rf.run(showplot_scores=False, showplot_importance=False)
        gf, flag = rf.results.gapfilled, rf.results.flag

        obs_mask = observed.notna()
        # Every observed value is preserved exactly and flagged 0 (observed)...
        self.assertTrue(np.allclose(gf[obs_mask], observed[obs_mask]))
        self.assertTrue((flag[obs_mask] == 0).all())
        # ...including the rows where the driver was missing.
        self.assertTrue(np.allclose(gf.iloc[driver_gap_rows], observed.iloc[driver_gap_rows]))
        self.assertTrue((flag.iloc[driver_gap_rows] == 0).all())
        # The gap-filled series is complete (no remaining gaps).
        self.assertEqual(int(gf.isna().sum()), 0)

    def test_swin_gapfiller(self):
        """SW_IN gap-filling with the physical nighttime constraint."""
        import pandas as pd
        from diive.gapfilling.swin import SWINGapFillerXGBoost
        from diive.variables import potrad
        lat, lon, utc = 47.0, 8.0, 1
        idx = pd.date_range('2022-06-01', '2022-06-30 23:30', freq='30min', name='TIMESTAMP_END')
        pot = potrad(timestamp_index=idx, lat=lat, lon=lon, utc_offset=utc)
        rng = np.random.RandomState(0)
        swin = (pot * (0.7 + 0.3 * rng.rand(len(idx)))).clip(lower=0)  # cloudy modulation
        swin.name = 'SW_IN'
        swin_gappy = swin.copy()
        swin_gappy[rng.rand(len(idx)) < 0.3] = np.nan  # punch ~30% gaps

        # Seed both the train/test split and the regressor: without random_state
        # the split is redrawn every run and the scores below drift.
        # interpolate_short_gaps=None pins the model-only path this test asserts
        # (every daytime gap flag 1, not flag 4), independent of the class default.
        g = SWINGapFillerXGBoost(series=swin_gappy, lat=lat, lon=lon, utc_offset=utc,
                                 interpolate_short_gaps=None, random_state=42, verbose=0)
        g.run()
        gf = g.results.gapfilled
        self.assertEqual(int(gf.isna().sum()), 0)   # complete after gap-filling
        self.assertTrue((gf >= 0).all())            # radiation is non-negative
        # Nighttime (SW_IN_POT below threshold) is forced to ~0 by physics.
        night = pot < 0.001
        self.assertLess(float(gf[night].abs().max()), 1.0)

        # The checks above are satisfied by the physics wrapper alone and pass
        # even if the daytime model is broken. Score XGBoost against the known
        # synthetic truth at the daytime gaps it is actually responsible for.
        gaps = swin_gappy.isna()
        daytime_gaps = gaps & (pot >= 0.001)
        truth = swin[daytime_gaps]
        pred = gf[daytime_gaps]
        # Cloudiness here is IID uniform noise, so nothing can beat "mean
        # cloudiness x potential radiation" and r2 cannot exceed ~0.957. Seeded
        # r2 is ~0.926, so 0.90 catches a real regression without being brittle.
        ss_res = float(((truth - pred) ** 2).sum())
        ss_tot = float(((truth - truth.mean()) ** 2).sum())
        self.assertGreater(1 - ss_res / ss_tot, 0.90)
        # Mean cloudiness is unbiased, so the fill must not systematically over-
        # or under-estimate daytime radiation (seeded: ~1.7%).
        self.assertLess(abs(float(pred.mean() - truth.mean())) / float(truth.mean()), 0.03)

        # Flags 0/1/2 keep their library-wide meaning (observed / model /
        # fallback); 3 is the nighttime physics branch. Without context_df every
        # feature derives from the timestamp alone, so a complete feature row
        # always exists and no daytime gap can reach the fallback.
        flag = g.results.flag
        self.assertTrue((flag[swin_gappy.notna()] == 0).all())
        self.assertTrue((flag[daytime_gaps] == 1).all())
        self.assertTrue((flag[gaps & (pot < 0.001)] == 3).all())

        # daytime_model_ exposes the gap-filling model, so a caller can validate
        # against data it never saw. The gaps are filled by a refit on all records,
        # so the held-out score is reproduced with the model trained on the
        # training split, kept in traintest_details_ — that proves the exposed test
        # set is the one the model was actually scored on.
        dtm = g.daytime_model_
        self.assertIsNotNone(dtm)
        test_df = dtm.traintest_details_['test_df']
        y = test_df[dtm.target_col].values
        p = dtm.traintest_details_['model'].predict(test_df.drop(columns=dtm.target_col))
        rmse = float(np.sqrt(((p - y) ** 2).mean()))
        self.assertAlmostEqual(rmse, g.results.scores_traintest['rmse'], places=4)

    def test_swin_gapfiller_daytime_model_absent_without_gaps(self):
        """No daytime gaps means no daytime model, and daytime_model_ says so."""
        import pandas as pd
        from diive.gapfilling.swin import SWINGapFillerXGBoost
        from diive.variables import potrad
        lat, lon, utc = 47.0, 8.0, 1
        idx = pd.date_range('2022-06-01', '2022-06-10 23:30', freq='30min', name='TIMESTAMP_END')
        pot = potrad(timestamp_index=idx, lat=lat, lon=lon, utc_offset=utc)
        swin = (pot * 0.8).clip(lower=0)
        swin.name = 'SW_IN'

        g = SWINGapFillerXGBoost(series=swin, lat=lat, lon=lon, utc_offset=utc, verbose=0)
        # Accessing it before run() is a caller error, not a silent None.
        with self.assertRaises(RuntimeError):
            _ = g.daytime_model_
        g.run()
        self.assertIsNone(g.daytime_model_)

    def test_swin_gapfiller_interpolate_short_gaps(self):
        """Short-gap interpolation must beat the model, and never bridge a night."""
        import pandas as pd
        from diive.configs.exampledata import load_exampledata_parquet
        from diive.gapfilling.swin import SWINGapFillerXGBoost
        from diive.variables import potrad
        lat, lon, utc = 46.8153, 9.8559, 1  # CH-DAV

        # Real data: the sky state must be autocorrelated for interpolation to have
        # anything to exploit. Synthetic IID cloud noise would rig this against it.
        df = load_exampledata_parquet().loc['2020-06-01':'2020-06-30'].copy()
        truth = df['Rg_f'].copy()
        truth.name = 'SW_IN'
        pot = potrad(timestamp_index=truth.index, lat=lat, lon=lon, utc_offset=utc)

        rng = np.random.RandomState(0)
        gappy = truth.copy()
        gappy[rng.rand(len(truth)) < 0.15] = np.nan  # scattered short gaps

        # correct_nighttime_offset=False keeps observed records equal to truth (the
        # default correction subtracts a nonzero nighttime bias from the whole
        # series, shifting observed values too — checked at the end of this test).
        common = dict(series=gappy, lat=lat, lon=lon, utc_offset=utc,
                      correct_nighttime_offset=False, random_state=42, verbose=0)
        # interpolate_short_gaps=None pins the baseline as genuinely model-only,
        # independent of the class default.
        model_only = SWINGapFillerXGBoost(interpolate_short_gaps=None, **common).run().results
        with_interp = SWINGapFillerXGBoost(interpolate_short_gaps=16, **common).run().results

        flag = with_interp.flag
        interp_locs = flag == 4
        self.assertGreater(int(interp_locs.sum()), 0)

        # Interpolation must only touch daytime gaps.
        self.assertTrue(gappy[interp_locs].isna().all())
        self.assertTrue((pot[interp_locs] >= SWINGapFillerXGBoost.KT_MIN_SWINPOT).all())

        # It must never bridge a night: every interpolated record needs an observed
        # daytime value on both sides within its own calendar day.
        day_obs = gappy.notna() & (pot >= SWINGapFillerXGBoost.KT_MIN_SWINPOT)
        for ts in flag[interp_locs].index:
            same_day = day_obs[day_obs.index.normalize() == ts.normalize()]
            self.assertTrue((same_day.index < ts).any() and (same_day.index > ts).any())

        # The point of the feature: better than the model on the gaps it takes over.
        def rmse(pred):
            d = truth[interp_locs] - pred[interp_locs]
            return float(np.sqrt((d ** 2).mean()))

        self.assertLess(rmse(with_interp.gapfilled), rmse(model_only.gapfilled))
        self.assertEqual(int(with_interp.gapfilled.isna().sum()), 0)
        # Observed records stay untouched.
        obs = gappy.notna()
        self.assertTrue(np.allclose(with_interp.gapfilled[obs], truth[obs]))

    def test_swin_gapfiller_short_gap_interpolation_at_day_edges(self):
        """Short-gap interpolation near dawn/dusk: anchored gaps in, unanchored out."""
        import pandas as pd
        from diive.gapfilling.swin import SWINGapFillerXGBoost
        from diive.variables import potrad

        def above_floor(pot, day):
            """Positions of the above-floor (clearness-index-valid) records of one day."""
            above = (pot >= SWINGapFillerXGBoost.KT_MIN_SWINPOT).to_numpy()
            sel = np.flatnonzero(pot.index.normalize() == pd.Timestamp(day))
            return [i for i in sel if above[i]]

        lat, lon, utc = 46.8153, 9.8559, 1  # CH-DAV
        idx = pd.date_range('2022-06-01', '2022-06-06 23:30', freq='30min',
                            name='TIMESTAMP_END')
        pot = potrad(timestamp_index=idx, lat=lat, lon=lon, utc_offset=utc)
        swin = (pot * (0.7 + 0.05 * np.sin(np.arange(len(idx)) / 40))).clip(lower=0)
        swin.name = 'SW_IN'

        d3 = above_floor(pot, '2022-06-03')
        d4 = above_floor(pot, '2022-06-04')
        d5 = above_floor(pot, '2022-06-05')
        # Four identical 2-record daytime gaps, differing only in where they sit.
        dawn = d3[1:3]        # right after the day's first above-floor record
        midday = d3[len(d3) // 2:len(d3) // 2 + 2]
        edge_dawn = d4[0:2]   # ON the day's first above-floor record
        edge_dusk = d5[-2:]   # ON the day's last above-floor record

        gappy = swin.copy()
        for pos in (dawn, midday, edge_dawn, edge_dusk):
            gappy.iloc[pos] = np.nan

        common = dict(lat=lat, lon=lon, utc_offset=utc, correct_nighttime_offset=False,
                      interpolate_short_gaps=2, random_state=42, n_estimators=10,
                      verbose=0)
        flag = SWINGapFillerXGBoost(series=gappy, **common).run().results.flag

        # A gap adjacent to the day's first above-floor record still has an observed
        # record on each side within its day, so the record limit must be measured
        # over that gap alone — not merged into the neighbouring night, whose NaN run
        # in clearness-index space is hundreds of records long.
        self.assertTrue((flag.iloc[dawn] == 4).all())
        self.assertTrue((flag.iloc[midday] == 4).all())
        # A gap ON the day's first/last above-floor record has no anchor on its dark
        # side, so interpolation must decline it and leave it to the model.
        self.assertTrue((flag.iloc[edge_dawn] == 1).all())
        self.assertTrue((flag.iloc[edge_dusk] == 1).all())

        # The gap-length count is also what keeps interpolation from reaching across
        # a dark band that falls INSIDE a calendar day, which happens when solar noon
        # is near calendar midnight (a site near the date line, or a wrong
        # utc_offset). Per-day interpolation alone would happily anchor across it.
        lat2, lon2, utc2 = 47.0, 0.0, 11
        pot2 = potrad(timestamp_index=idx, lat=lat2, lon=lon2, utc_offset=utc2)
        swin2 = (pot2 * 0.7).clip(lower=0)
        swin2.name = 'SW_IN'
        dom = above_floor(pot2, '2022-06-03')
        split = next(k for k in range(1, len(dom)) if dom[k] != dom[k - 1] + 1)
        across = dom[split:split + 2]  # first records after the day's dark band
        gappy2 = swin2.copy()
        gappy2.iloc[across] = np.nan
        flag2 = SWINGapFillerXGBoost(series=gappy2, lat=lat2, lon=lon2, utc_offset=utc2,
                                     correct_nighttime_offset=False,
                                     interpolate_short_gaps=2, random_state=42,
                                     n_estimators=10, verbose=0).run().results.flag
        self.assertTrue((flag2.iloc[across] != 4).all())

    def test_swin_gapfiller_fallback_flag(self):
        """A context-driver gap must surface as flag 2, not hide inside flag 1."""
        import pandas as pd
        from diive.gapfilling.swin import SWINGapFillerXGBoost
        from diive.variables import potrad
        lat, lon, utc = 47.0, 8.0, 1
        idx = pd.date_range('2022-06-01', '2022-06-30 23:30', freq='30min', name='TIMESTAMP_END')
        pot = potrad(timestamp_index=idx, lat=lat, lon=lon, utc_offset=utc)
        rng = np.random.RandomState(0)
        swin = (pot * (0.7 + 0.3 * rng.rand(len(idx)))).clip(lower=0)
        swin.name = 'SW_IN'
        swin_gappy = swin.copy()
        swin_gappy[rng.rand(len(idx)) < 0.3] = np.nan

        # A driver gap overlapping daytime target gaps leaves those records without
        # a complete feature row, so they can only be filled from timestamps.
        ta = pd.Series(15 + 10 * np.sin(np.arange(len(idx)) * 2 * np.pi / 48),
                       index=idx, name='TA')
        ta.iloc[500:560] = np.nan

        g = SWINGapFillerXGBoost(series=swin_gappy, lat=lat, lon=lon, utc_offset=utc,
                                 context_df=ta.to_frame(), random_state=42, verbose=0)
        g.run()

        flag = g.results.flag
        fallback = flag == 2
        self.assertGreater(int(fallback.sum()), 0)      # the branch is reachable ...
        self.assertTrue(swin_gappy[fallback].isna().all())    # ... only at gaps ...
        self.assertTrue((pot[fallback] >= 0.001).all())       # ... in daytime ...
        self.assertEqual(int(g.results.gapfilled.isna().sum()), 0)  # ... and still complete

    def test_swin_gapfiller_skip_message_tracks_daytime_gaps(self):
        """The 'XGBoost step skipped' log must track daytime gaps, not short-gap interpolation."""
        import pandas as pd
        from diive.core.utils.console import add_console_sink, remove_console_sink
        from diive.gapfilling.swin import SWINGapFillerXGBoost
        from diive.variables import potrad

        class _Recorder:
            """Console sink that records everything the library prints."""

            def __init__(self):
                self.msgs = []

            def print(self, *args, **kwargs):
                self.msgs.append(' '.join(str(a) for a in args))

            def log(self, *args, **kwargs):
                pass

            def text(self):
                return '\n'.join(self.msgs)

        def _run(series):
            # verbose=1 gates the messages under test. interpolate_short_gaps stays at
            # its default ('auto', so enabled here — no context_df) — the setting the
            # messages used to be wrongly wired to.
            rec = _Recorder()
            add_console_sink(rec)
            try:
                g = SWINGapFillerXGBoost(series=series, lat=lat, lon=lon, utc_offset=utc,
                                         random_state=42, verbose=1).run()
            finally:
                remove_console_sink(rec)
            return g, rec.text()

        lat, lon, utc = 47.0, 8.0, 1
        idx = pd.date_range('2022-06-01', '2022-06-30 23:30', freq='30min', name='TIMESTAMP_END')
        pot = potrad(timestamp_index=idx, lat=lat, lon=lon, utc_offset=utc)
        rng = np.random.RandomState(0)
        swin = (pot * (0.7 + 0.3 * rng.rand(len(idx)))).clip(lower=0)
        swin.name = 'SW_IN'
        night = pot < 0.001

        # Daytime gaps present: the model runs, so the log must not claim it was skipped.
        with_daytime_gaps = swin.copy()
        with_daytime_gaps[(rng.rand(len(idx)) < 0.3) & ~night] = np.nan
        g, out = _run(with_daytime_gaps)
        self.assertIsNotNone(g.results.model)          # the model really ran ...
        self.assertNotIn('XGBoost step skipped', out)  # ... so the log must agree

        # Nighttime-only gaps: no daytime gap exists, so here the message is correct.
        night_gaps_only = swin.copy()
        night_gaps_only[(rng.rand(len(idx)) < 0.3) & night] = np.nan
        g, out = _run(night_gaps_only)
        self.assertIsNone(g.results.model)             # no daytime gap -> no model
        self.assertIn('XGBoost step skipped', out)

    def test_swin_gapfiller_context_driver_gaps_stay_local(self):
        """A missing driver value must disqualify its own record only, never its neighbours."""
        import pandas as pd
        from diive.gapfilling.swin import SWINGapFillerXGBoost
        from diive.variables import potrad
        lat, lon, utc = 47.0, 8.0, 1
        idx = pd.date_range('2022-06-01', '2022-06-30 23:30', freq='30min', name='TIMESTAMP_END')
        pot = potrad(timestamp_index=idx, lat=lat, lon=lon, utc_offset=utc)
        rng = np.random.RandomState(0)
        swin = (pot * (0.7 + 0.3 * rng.rand(len(idx)))).clip(lower=0)
        swin.name = 'SW_IN'
        swin_gappy = swin.copy()
        swin_gappy[rng.rand(len(idx)) < 0.3] = np.nan

        # A second radiation sensor — the input this class is built around. Its own
        # gaps are isolated single daytime records, so every neighbour still has a
        # driver value of its own and only the gap record itself is unfillable.
        ppfd = (swin * 2.1).rename('PPFD')
        daytime = pot >= 0.001
        day_pos = np.flatnonzero(daytime.to_numpy())
        ppfd.iloc[day_pos[20::30]] = np.nan  # ~1 isolated gap/day, none at the series start

        # interpolate_short_gaps=None pins the model/fallback split this test asserts,
        # independent of the class default; otherwise these single-record daytime gaps
        # could be interpolated to flag 4 instead of surfacing as fallback (flag 2).
        common = dict(series=swin_gappy, lat=lat, lon=lon, utc_offset=utc,
                      context_df=ppfd.to_frame(), interpolate_short_gaps=None,
                      random_state=42, verbose=0, n_estimators=10)
        flag = SWINGapFillerXGBoost(**common).run().results.flag

        driver_missing = ppfd.isna()
        fallback = flag == 2
        self.assertGreater(int(fallback.sum()), 0)   # the branch is reachable ...
        # ... but only where the driver is missing at that very timestamp. This is
        # the regression: a record holding a perfectly good driver value must not be
        # demoted to the timestamp-only fallback because a NEIGHBOUR has a gap.
        self.assertTrue(driver_missing[fallback].all())
        # Conversely, a daytime gap with no driver value has nothing else to fall
        # back on, so it must be flagged 2 rather than silently pass as flag 1.
        gaps = swin_gappy.isna()
        self.assertTrue((flag[gaps & daytime & driver_missing] == 2).all())

        # Proof the data above is diagnostic: the old default features_lag=[-2, 2]
        # smears every driver gap into a 5-record hole in the feature matrix, so
        # records with their own driver value present do end up on the fallback.
        with_lags = SWINGapFillerXGBoost(feature_kwargs={'features_lag': [-2, 2]},
                                         **common).run().results.flag
        lag_fallback = with_lags == 2
        self.assertGreater(int((lag_fallback & ~driver_missing).sum()), 0)
        self.assertGreater(int(lag_fallback.sum()), int(fallback.sum()))

    def test_swin_gapfiller_default_feature_set(self):
        """Without context drivers the defaults give SW_IN_POT + timestamps + record number."""
        import pandas as pd
        from diive.gapfilling.swin import SWINGapFillerXGBoost
        from diive.variables import potrad
        lat, lon, utc = 47.0, 8.0, 1
        idx = pd.date_range('2022-06-01', '2022-06-30 23:30', freq='30min', name='TIMESTAMP_END')
        pot = potrad(timestamp_index=idx, lat=lat, lon=lon, utc_offset=utc)
        rng = np.random.RandomState(0)
        swin = (pot * (0.7 + 0.3 * rng.rand(len(idx)))).clip(lower=0)
        swin.name = 'SW_IN'
        swin[rng.rand(len(idx)) < 0.3] = np.nan

        g = SWINGapFillerXGBoost(series=swin, lat=lat, lon=lon, utc_offset=utc,
                                 random_state=42, verbose=0, n_estimators=10).run()

        # feature_importances is indexed by the feature names the model was given.
        features = set(g.results.feature_importances.index)
        self.assertEqual(features, {
            'SW_IN_POT', '.RECORDNUMBER',
            '.DOY_SIN', '.DOY_COS', '.HOUR_SIN', '.HOUR_COS',
            '.SEASON_SIN', '.SEASON_COS', '.WEEK_SIN', '.WEEK_COS',
            '.MONTH_SIN', '.MONTH_COS',
            '.YEAR', '.YEARDOY', '.YEARWEEK', '.YEARMONTH',
        })

    def test_swin_gapfiller_add_record_number(self):
        """add_record_number=False drops .RECORDNUMBER and touches nothing else."""
        import pandas as pd
        from diive.gapfilling.swin import SWINGapFillerXGBoost
        from diive.variables import potrad
        lat, lon, utc = 47.0, 8.0, 1
        idx = pd.date_range('2022-06-01', '2022-06-30 23:30', freq='30min', name='TIMESTAMP_END')
        pot = potrad(timestamp_index=idx, lat=lat, lon=lon, utc_offset=utc)
        rng = np.random.RandomState(0)
        swin = (pot * (0.7 + 0.3 * rng.rand(len(idx)))).clip(lower=0)
        swin.name = 'SW_IN'
        swin[rng.rand(len(idx)) < 0.3] = np.nan

        common = dict(series=swin, lat=lat, lon=lon, utc_offset=utc,
                      random_state=42, verbose=0, n_estimators=10)
        on = set(SWINGapFillerXGBoost(**common).run().results.feature_importances.index)
        off = set(SWINGapFillerXGBoost(
            feature_kwargs={'add_continuous_record_number': False},
            **common).run().results.feature_importances.index)

        self.assertIn('.RECORDNUMBER', on)
        self.assertEqual(on - off, {'.RECORDNUMBER'})

    def test_swin_gapfiller_interpolate_auto_follows_context(self):
        """'auto' enables short-gap interpolation only when there is no context driver."""
        import pandas as pd
        from diive.gapfilling.swin import SWINGapFillerXGBoost

        idx = pd.date_range('2022-06-01', periods=2000, freq='30min', name='TIMESTAMP_END')
        swin = pd.Series(np.linspace(0, 500, len(idx)), index=idx, name='SW_IN')
        ctx = pd.DataFrame({'PPFD': np.linspace(0, 900, len(idx))}, index=idx)
        common = dict(series=swin, lat=47.0, lon=8.0, utc_offset=1)

        # No context: the model is climatology-bound, so interpolation earns its keep.
        self.assertEqual(SWINGapFillerXGBoost(**common).interpolate_short_gaps, 2)
        # Context present: the driver resolves short gaps better than interpolation.
        self.assertIsNone(
            SWINGapFillerXGBoost(context_df=ctx, **common).interpolate_short_gaps)
        # Explicit settings always win over 'auto'.
        self.assertEqual(
            SWINGapFillerXGBoost(interpolate_short_gaps=5, **common).interpolate_short_gaps, 5)
        self.assertIsNone(
            SWINGapFillerXGBoost(interpolate_short_gaps=None, **common).interpolate_short_gaps)
        with self.assertRaises(ValueError):
            SWINGapFillerXGBoost(interpolate_short_gaps=0, **common)

    def test_swin_gapfiller_rolling_ema_skip_swinpot(self):
        """Rolling and EMA features are for context drivers; SW_IN_POT is excluded."""
        import pandas as pd
        from diive.gapfilling.swin import SWINGapFillerXGBoost
        from diive.variables import potrad
        lat, lon, utc = 47.0, 8.0, 1
        idx = pd.date_range('2022-06-01', '2022-06-30 23:30', freq='30min', name='TIMESTAMP_END')
        pot = potrad(timestamp_index=idx, lat=lat, lon=lon, utc_offset=utc)
        rng = np.random.RandomState(0)
        swin = (pot * (0.7 + 0.3 * rng.rand(len(idx)))).clip(lower=0)
        swin.name = 'SW_IN'
        swin[rng.rand(len(idx)) < 0.3] = np.nan
        ta = pd.Series(15 + 10 * np.sin(np.arange(len(idx)) * 2 * np.pi / 48),
                       index=idx, name='TA')

        g = SWINGapFillerXGBoost(series=swin, lat=lat, lon=lon, utc_offset=utc,
                                 context_df=ta.to_frame(), random_state=42, verbose=0,
                                 n_estimators=10).run()
        features = set(g.results.feature_importances.index)

        # The context driver measures sky state, so smoothing it is worth features.
        for f in ['.TA_MEAN4', '.TA_SD4', '.TA_ROLLMEDIAN4', '.TA_MEAN48', '.TA_EMA6', '.TA_EMA24']:
            self.assertIn(f, features)

        # SW_IN_POT is a deterministic function of the timestamp, so its rolling and
        # EMA variants are that same function again — cost without information.
        self.assertEqual(sorted(f for f in features if f.startswith('.SW_IN_POT')), [])
        self.assertIn('SW_IN_POT', features)  # ... the raw curve is still the top driver

        # No lag features by default: a lag is NaN whenever a neighbour is missing,
        # which is what pushes otherwise-fillable records onto the fallback.
        self.assertEqual(sorted(f for f in features if f.startswith(('.TA-', '.TA+'))), [])

    def test_gapfilling_randomforest(self):
        """Fill gaps using random forest"""
        df = ed.load_exampledata_parquet()
        df = df.loc[(df.index.year == 2020) & (df.index.month == 7)].copy()

        TARGET_COL = 'NEE_CUT_REF_orig'
        subsetcols = [TARGET_COL, 'Tair_f', 'VPD_f', 'Rg_f']

        # Subset with target and features
        # Only High-quality (QCF=0) measured NEE used for model training in this example
        lowquality = df["QCF_NEE"] > 0
        df.loc[lowquality, TARGET_COL] = np.nan
        df = df[subsetcols].copy()

        # Step 1: Engineer features
        engineer = FeatureEngineer(
            target_col=TARGET_COL,
            features_lag=[-1, -1],
            features_lag_stepsize=1,
            features_rolling=None,
            features_rolling_exclude_cols=None,
            features_rolling_stats=None,
            features_diff=None,
            features_diff_exclude_cols=None,
            features_poly_degree=None,
            features_poly_exclude_cols=None,
            vectorize_timestamps=False,
            add_continuous_record_number=False,
            sanitize_timestamp=False
        )
        df_engineered = engineer.fit_transform(df)

        # Step 2: Create gap-filling model with engineered features
        rfts = RandomForestTS(
            input_df=df_engineered,
            target_col=TARGET_COL,
            verbose=True,
            n_estimators=3,
            random_state=42,
            min_samples_split=10,
            min_samples_leaf=5,
            n_jobs=-1
        )
        rfts.reduce_features(shap_threshold_factor=0.5)
        rfts.report_feature_reduction()
        rfts.trainmodel(showplot_scores=False, showplot_importance=False)
        rfts.report_traintest()
        rfts.fillgaps(showplot_scores=False, showplot_importance=False)
        rfts.report_gapfilling()

        fi = rfts.feature_importances_
        scores = rfts.scores_
        gfdf = rfts.gapfilling_df_
        gapfilled = rfts.get_gapfilled_target()

        # # Plot
        # import matplotlib.pyplot as plt
        # from diive.core.plotting.heatmap_datetime import HeatmapDateTime
        # observed = df[TARGET_COL].copy()
        # HeatmapDateTime(series=observed).show()
        # HeatmapDateTime(series=gapfilled).show()
        # gapfilled.cumsum().plot()
        # plt.show()

        # Note: Values use flexible ranges for minimal parameter RF model
        # Simple model (n_estimators=3, no timestamp features) with good generalization
        self.assertGreater(scores['mae'], 1.0)
        self.assertLess(scores['mae'], 2.5)
        self.assertGreater(scores['r2'], 0.5)
        self.assertLess(scores['r2'], 1.0)
        self.assertEqual(gfdf['NEE_CUT_REF_orig_gfRF'].sum(), gapfilled.sum())
        self.assertGreater(len(fi['SHAP_IMPORTANCE']), 0)  # Has feature importances

    def test_gapfilling_xgboost(self):
        """Fill gaps using XGBoost"""
        df = ed.load_exampledata_parquet()
        df = df.loc[(df.index.year == 2020) & (df.index.month == 7)].copy()

        TARGET_COL = 'NEE_CUT_REF_orig'
        subsetcols = [TARGET_COL, 'Tair_f', 'VPD_f', 'Rg_f']

        # Subset with target and features
        # Only High-quality (QCF=0) measured NEE used for model training in this example
        lowquality = df["QCF_NEE"] > 0
        df.loc[lowquality, TARGET_COL] = np.nan
        df = df[subsetcols].copy()

        # Step 1: Engineer features
        engineer = FeatureEngineer(
            target_col=TARGET_COL,
            features_lag=[-1, -1],
            features_lag_stepsize=1,
            features_rolling=None,
            features_rolling_exclude_cols=None,
            features_rolling_stats=None,
            features_diff=None,
            features_diff_exclude_cols=None,
            features_poly_degree=None,
            features_poly_exclude_cols=None,
            vectorize_timestamps=True,
            add_continuous_record_number=True,
            sanitize_timestamp=True
        )
        df_engineered = engineer.fit_transform(df)

        # Step 2: Create gap-filling model with engineered features
        xgbts = XGBoostTS(
            input_df=df_engineered,
            target_col=TARGET_COL,
            verbose=1,
            n_estimators=9,
            random_state=42,
            validate_parameters=True,
            early_stopping_rounds=10,
            max_depth=6,
            learning_rate=0.3,
            n_jobs=-1
        )
        xgbts.reduce_features(shap_threshold_factor=0.5)
        xgbts.report_feature_reduction()
        xgbts.trainmodel(showplot_scores=False, showplot_importance=False)
        xgbts.report_traintest()
        xgbts.fillgaps(showplot_scores=False, showplot_importance=False)
        xgbts.report_gapfilling()

        fi = xgbts.feature_importances_
        scores = xgbts.scores_
        gfdf = xgbts.gapfilling_df_
        gapfilled = xgbts.get_gapfilled_target()

        # # Plot
        # import matplotlib.pyplot as plt
        # from diive.core.plotting.heatmap_datetime import HeatmapDateTime
        # observed = df[TARGET_COL].copy()
        # HeatmapDateTime(series=observed).show()
        # HeatmapDateTime(series=gapfilled).show()
        # gapfilled.cumsum().plot()
        # plt.show()

        # Note: Values updated to reflect SHAP-based feature importance and shap_threshold_factor=0.5
        # Using flexible ranges due to slight variability in SHAP calculations.
        # Upper bound of the gap-filled sum widened after early stopping was fixed
        # to use a genuine hold-out in the feature-reduction path (early_stopping_rounds
        # is set here), which shifts the fitted model slightly.
        # Values for the default test records from artificial gaps (#461). With at most 9
        # trees, early stopping picks 4 to 9 trees, and the gap-filled sum of this month
        # depends on the seed: -1000 to -2700 over 6 seeds, for both test splits.
        self.assertGreater(scores['mae'], 0.9)
        self.assertLess(scores['mae'], 1.2)
        self.assertGreater(scores['r2'], 0.88)
        self.assertLess(scores['r2'], 0.96)
        self.assertGreater(gfdf['NEE_CUT_REF_orig_gfXG'].sum(), -1300)
        self.assertLess(gfdf['NEE_CUT_REF_orig_gfXG'].sum(), -800)
        self.assertEqual(gfdf['NEE_CUT_REF_orig_gfXG'].sum(), gapfilled.sum())
        self.assertGreater(fi['SHAP_IMPORTANCE']['Rg_f'], 2.5)
        self.assertLess(fi['SHAP_IMPORTANCE']['Rg_f'], 3.5)

    def test_xgboost_early_stopping_ignores_the_test_set_and_refits_on_all_records(self):
        """Early stopping watches a split of the training data, never the test set, and the
        gaps are filled by a model fitted on all complete records with the trees it chose."""
        import pandas as pd
        from xgboost import XGBRegressor
        rng = np.random.default_rng(0)
        index = pd.date_range('2022-01-01', periods=2000, freq='30min')
        df = pd.DataFrame(rng.normal(size=(2000, 2)), index=index, columns=['x1', 'x2'])
        df['y'] = 2 * df['x1'] - df['x2'] + rng.normal(scale=0.3, size=2000)
        df.loc[df.index[::7], 'y'] = np.nan
        kwargs = dict(target_col='y', verbose=0, n_estimators=300, early_stopping_rounds=10,
                      learning_rate=0.3, max_depth=3, random_state=42)
        a = XGBoostTS(input_df=df, **kwargs)
        b = XGBoostTS(input_df=df, **kwargs)
        b.test_df['y'] = rng.normal(scale=100, size=len(b.test_df))  # test targets are noise
        for m in (a, b):
            m.trainmodel(showplot_scores=False, showplot_importance=False)
        self.assertIsNotNone(a._n_trees)
        self.assertLess(a._n_trees, 300)
        self.assertEqual(a._n_trees, b._n_trees)

        a.fillgaps(showplot_scores=False, showplot_importance=False)
        self.assertIsNot(a.model_, a.traintest_details_['model'])
        self.assertEqual(a.model_.get_booster().num_boosted_rounds(), a._n_trees)
        complete = df.dropna()
        X = complete[['x1', 'x2']].to_numpy()
        ref = XGBRegressor(n_estimators=a._n_trees, learning_rate=0.3, max_depth=3, random_state=42)
        ref.fit(X, complete['y'].to_numpy())
        np.testing.assert_allclose(a.model_.predict(X), ref.predict(X), rtol=1e-5)

    def test_longterm_use_features_after_reduction(self):
        """use_features() can bring back features that the reduction dropped."""
        import pandas as pd
        from diive.gapfilling.longterm import LongTermGapFillingXGBoostTS
        rng = np.random.default_rng(3)
        index = pd.date_range('2021-01-01 00:15', '2022-12-31 23:45', freq='30min')
        df = pd.DataFrame(rng.normal(size=(len(index), 3)), index=index, columns=['x1', 'x2', 'noise'])
        df['y'] = 3 * df['x1'] + rng.normal(scale=0.2, size=len(index))
        df.loc[df.index[::5], 'y'] = np.nan
        gf = LongTermGapFillingXGBoostTS(input_df=df, target_col='y', verbose=0, n_estimators=20,
                                         max_depth=3, random_state=42)
        gf.create_yearpools()
        gf.initialize_yearly_models()
        gf.reduce_features_across_years()
        gf.use_features(['x1'])  # as a reduction that dropped x2 and noise
        self.assertEqual(sorted(gf.input_df.columns), ['x1', 'y'])
        gf.use_features(['x1', 'x2', 'noise'])
        self.assertEqual(sorted(gf.input_df.columns), ['noise', 'x1', 'x2', 'y'])
        gf.fillgaps()
        self.assertEqual(int(gf.gapfilled_.isna().sum()), 0)

    def test_gapfilling_stl_features_randomforest(self):
        """Test STL decomposition features with RandomForest gap-filling"""
        df = ed.load_exampledata_parquet()
        # Use longer time period for STL decomposition (requires substantial data)
        df = df.loc[(df.index.year >= 2019) & (df.index.year <= 2019)].copy()

        TARGET_COL = 'NEE_CUT_REF_orig'
        subsetcols = [TARGET_COL, 'Tair_f', 'VPD_f', 'Rg_f']

        # Subset with target and features
        lowquality = df["QCF_NEE"] > 0
        df.loc[lowquality, TARGET_COL] = np.nan
        df = df[subsetcols].copy()

        # Step 1: Engineer features with STL decomposition
        engineer = FeatureEngineer(
            target_col=TARGET_COL,
            features_lag=[-1, -1],
            features_lag_stepsize=1,
            features_rolling=[6],  # Short rolling window for testing
            features_rolling_exclude_cols=None,
            features_rolling_stats=None,
            features_diff=None,
            features_diff_exclude_cols=None,
            features_ema=None,
            features_ema_exclude_cols=None,
            features_poly_degree=None,
            features_poly_exclude_cols=None,
            features_stl=True,  # Enable STL features
            features_stl_method='harmonic',  # Use harmonic method for better compatibility
            features_stl_seasonal_period=48,  # Daily cycle for 30-min data
            features_stl_exclude_cols=None,
            features_stl_components=['trend', 'seasonal', 'residual'],  # Extract all
            vectorize_timestamps=False,
            add_continuous_record_number=False,
            sanitize_timestamp=False
        )
        df_engineered = engineer.fit_transform(df)

        # Step 2: Create gap-filling model with engineered features (STL included)
        rfts = RandomForestTS(
            input_df=df_engineered,
            target_col=TARGET_COL,
            verbose=True,
            n_estimators=3,
            random_state=42,
            min_samples_split=10,
            min_samples_leaf=5,
            n_jobs=-1
        )

        # Verify that STL features were created in the model dataframe
        model_df_cols = rfts.model_df.columns.tolist()
        stl_cols = [c for c in model_df_cols if 'STL' in c]
        self.assertGreater(len(stl_cols), 0, "No STL feature columns found in model dataframe")

        # Verify STL column naming convention
        for col in stl_cols:
            self.assertIn('_STL_', col)
            # Check that it ends with a component name
            valid_endings = ['_STL_TREND', '_STL_SEASONAL', '_STL_RESIDUAL']
            found_valid = any(col.endswith(ending) for ending in valid_endings)
            self.assertTrue(found_valid, f"STL column {col} doesn't end with valid component name")

        # Run gap-filling with STL features
        rfts.trainmodel(showplot_scores=False, showplot_importance=False)
        rfts.fillgaps(showplot_scores=False, showplot_importance=False)

        scores = rfts.scores_
        gapfilled = rfts.get_gapfilled_target()

        # Verify results are reasonable
        self.assertGreater(scores['mae'], 0.5)
        self.assertLess(scores['mae'], 3.0)
        self.assertGreater(scores['r2'], -0.5)
        self.assertLess(scores['r2'], 1.0)
        self.assertGreater(len(gapfilled), 0)

    def test_gapfilling_stl_features_xgboost(self):
        """Test STL decomposition features with XGBoost gap-filling"""
        df = ed.load_exampledata_parquet()
        # Use longer time period for STL decomposition
        df = df.loc[(df.index.year >= 2019) & (df.index.year <= 2019)].copy()

        TARGET_COL = 'NEE_CUT_REF_orig'
        subsetcols = [TARGET_COL, 'Tair_f', 'VPD_f', 'Rg_f']

        # Subset with target and features
        lowquality = df["QCF_NEE"] > 0
        df.loc[lowquality, TARGET_COL] = np.nan
        df = df[subsetcols].copy()

        # Step 1: Engineer features with selective STL components
        engineer = FeatureEngineer(
            target_col=TARGET_COL,
            features_lag=[-1, -1],
            features_lag_stepsize=1,
            features_rolling=None,
            features_rolling_exclude_cols=None,
            features_rolling_stats=None,
            features_diff=None,
            features_diff_exclude_cols=None,
            features_ema=None,
            features_ema_exclude_cols=None,
            features_poly_degree=None,
            features_poly_exclude_cols=None,
            features_stl=True,  # Enable STL features
            features_stl_method='harmonic',  # Use harmonic method for better compatibility
            features_stl_seasonal_period=48,  # Daily cycle for 30-min data
            features_stl_exclude_cols=None,
            features_stl_components=['trend', 'seasonal'],  # Only trend and seasonal
            vectorize_timestamps=False,
            add_continuous_record_number=False,
            sanitize_timestamp=False
        )
        df_engineered = engineer.fit_transform(df)

        # Step 2: Create gap-filling model with engineered features (STL included)
        xgbts = XGBoostTS(
            input_df=df_engineered,
            target_col=TARGET_COL,
            verbose=1,
            n_estimators=3,
            random_state=42,
            validate_parameters=False,
            early_stopping_rounds=5,
            max_depth=3
        )

        # Verify that STL features were created
        model_df_cols = xgbts.model_df.columns.tolist()
        stl_cols = [c for c in model_df_cols if 'STL' in c]
        self.assertGreater(len(stl_cols), 0, "No STL feature columns found in model dataframe")

        # Should have trend and seasonal, but NOT residual
        residual_cols = [c for c in stl_cols if c.endswith('_STL_RESIDUAL')]
        self.assertEqual(len(residual_cols), 0, "Found residual STL columns when only trend/seasonal requested")

        # Run gap-filling
        xgbts.trainmodel(showplot_scores=False, showplot_importance=False)
        xgbts.fillgaps(showplot_scores=False, showplot_importance=False)

        scores = xgbts.scores_
        gapfilled = xgbts.get_gapfilled_target()

        # Verify results are reasonable. The bound was 3.0, tuned to a harmonic
        # reconstruction built from the strongest FFT *bins*; since L73 it is built
        # from the strongest *peaks*, so a component's leakage skirt no longer
        # contributes extra bins and the reconstruction carries slightly less of the
        # signal's energy (this 3-tree model: mae 2.79 -> 3.01, r2 0.53 -> 0.47).
        # Distinct components are what the decomposition documents; a marginally
        # weaker reconstruction feature is the price.
        self.assertGreater(scores['mae'], 0.5)
        self.assertLess(scores['mae'], 3.5)
        self.assertGreater(len(gapfilled), 0)

    def test_shap_treeexplainer_xgboost(self):
        """shap must parse XGBoost's base_score unaided.

        XGBoost serializes base_score as e.g. '[-3.18E0]'. shap <= 0.49 chokes on
        the brackets and diive carried a monkey-patch for it; shap >= 0.50 parses
        it natively, which is why the pin has that floor. This fails if the floor
        is ever lowered again.
        """
        import shap
        from xgboost import XGBRegressor

        rng = np.random.default_rng(42)
        X = rng.random((200, 3))
        y = X[:, 0] * 3 + rng.random(200)
        model = XGBRegressor(n_estimators=10, random_state=42).fit(X, y)

        shap_values = shap.TreeExplainer(model).shap_values(X)

        self.assertEqual(shap_values.shape, X.shape)
        self.assertTrue(np.isfinite(shap_values).all())

        # y depends only on X[:, 0], so that feature must dominate. Flexible bounds
        # because SHAP values fluctuate between runs.
        importances = np.abs(shap_values).mean(axis=0)
        self.assertGreater(importances[0], importances[1])
        self.assertGreater(importances[0], importances[2])


class TestPredictionScores(unittest.TestCase):
    """`dv.gapfilling.prediction_scores` — the metric dict every gap-filler reports."""

    METRICS = ('mae', 'medae', 'mse', 'rmse', 'mape', 'maxe', 'r2')

    def test_returns_all_seven_metrics(self):
        from diive.core.ml.scores import prediction_scores
        scores = prediction_scores(predictions=np.array([1.0, 2.0]),
                                   targets=np.array([1.1, 2.1]))
        self.assertEqual(set(scores), set(self.METRICS))

    def test_perfect_prediction(self):
        from diive.core.ml.scores import prediction_scores
        values = np.array([1.0, 5.0, -3.0, 7.5])
        scores = prediction_scores(predictions=values, targets=values)
        for metric in ('mae', 'medae', 'mse', 'rmse', 'mape', 'maxe'):
            with self.subTest(metric=metric):
                self.assertAlmostEqual(scores[metric], 0.0, places=12)
        self.assertAlmostEqual(scores['r2'], 1.0, places=12)

    def test_known_values(self):
        from diive.core.ml.scores import prediction_scores
        # Errors are -0.5, +0.2, -0.6, +0.1 -> hand-checkable.
        predictions = np.array([1.0, 2.0, 3.0, 4.0])
        targets = np.array([1.5, 1.8, 3.6, 3.9])
        scores = prediction_scores(predictions=predictions, targets=targets)
        self.assertAlmostEqual(scores['mae'], 0.35, places=10)
        self.assertAlmostEqual(scores['mse'], 0.165, places=10)
        self.assertAlmostEqual(scores['rmse'], float(np.sqrt(0.165)), places=10)
        self.assertAlmostEqual(scores['maxe'], 0.6, places=10)
        self.assertAlmostEqual(scores['medae'], 0.35, places=10)

    def test_argument_order_is_honoured(self):
        # r2 and mape are asymmetric in (true, predicted): swapping the two
        # changes them. This pins that `targets` really is treated as the truth
        # inside, which a symmetric-only check (mae/rmse) could never catch.
        from diive.core.ml.scores import prediction_scores
        predictions = np.array([1.0, 2.0, 3.0, 4.0])
        targets = np.array([1.5, 1.8, 3.6, 3.9])
        forward = prediction_scores(predictions=predictions, targets=targets)
        swapped = prediction_scores(predictions=targets, targets=predictions)
        self.assertAlmostEqual(forward['r2'], 0.853333, places=6)
        self.assertAlmostEqual(forward['mape'], 0.159188, places=6)
        self.assertNotAlmostEqual(forward['r2'], swapped['r2'], places=6)
        self.assertNotAlmostEqual(forward['mape'], swapped['mape'], places=6)
        # The symmetric metrics are unaffected either way.
        for metric in ('mae', 'mse', 'rmse', 'maxe', 'medae'):
            with self.subTest(metric=metric):
                self.assertAlmostEqual(forward[metric], swapped[metric], places=12)

    def test_worse_predictions_score_worse(self):
        from diive.core.ml.scores import prediction_scores
        targets = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        good = prediction_scores(predictions=targets + 0.1, targets=targets)
        bad = prediction_scores(predictions=targets + 2.0, targets=targets)
        self.assertGreater(good['r2'], bad['r2'])
        self.assertLess(good['rmse'], bad['rmse'])


class TestGapFillingResult(unittest.TestCase):
    """The `.results` contract shared by every gap-filler.

    `GapFillingResult` is the documented return type of `.results`, and no
    non-GUI test constructed or inspected one.
    """

    @staticmethod
    def _frame(n: int = 600, gap: slice = slice(100, 160)):
        """Small frame with a known gap; the target is a clean function of TA/SW_IN."""
        import pandas as pd
        idx = pd.date_range('2021-01-01', periods=n, freq='30min',
                            name='TIMESTAMP_MIDDLE')
        rng = np.random.RandomState(0)
        ta = 15 + 8 * np.sin(2 * np.pi * np.arange(n) / 48) + rng.randn(n)
        sw = np.clip(500 * np.sin(2 * np.pi * ((np.arange(n) % 48) - 12) / 48), 0, None)
        target = -0.02 * sw - 0.08 * ta + rng.randn(n) * 0.5
        df = pd.DataFrame({'NEE': target, 'TA': ta, 'SW_IN': sw}, index=idx)
        df.iloc[gap, df.columns.get_loc('NEE')] = np.nan
        return df

    @staticmethod
    def _fitted(df, **kwargs):
        """A tiny fitted RandomForestTS.

        showplot_* default to True on trainmodel/fillgaps, which blocks on a
        real backend -- always pass them False from a test.
        """
        model = RandomForestTS(input_df=df, target_col='NEE', verbose=0,
                               n_estimators=3, min_samples_leaf=5,
                               random_state=42, n_jobs=1, **kwargs)
        model.run(showplot_scores=False, showplot_importance=False)
        return model

    def test_dataclass_defaults(self):
        import pandas as pd
        from diive.core.ml.results import GapFillingResult
        # Only four fields are required; every other output is optional so the
        # non-ML fillers (MDS) can return the same type.
        result = GapFillingResult(gapfilled=pd.Series([1.0]), flag=pd.Series([0]),
                                  scores={'r2': 1.0}, gapfilling_df=pd.DataFrame())
        for optional in ('scores_traintest', 'feature_importances',
                         'feature_importances_traintest',
                         'feature_importances_reduction', 'model',
                         'accepted_features', 'rejected_features'):
            with self.subTest(field=optional):
                self.assertIsNone(getattr(result, optional))

    def test_results_before_run_raises(self):
        df = self._frame()
        model = RandomForestTS(input_df=df, target_col='NEE', verbose=0,
                               n_estimators=3, random_state=42, n_jobs=1)
        with self.assertRaises(Exception):
            _ = model.results

    def test_gapfilled_and_flag(self):
        from diive.core.ml.results import GapFillingResult
        df = self._frame()
        result = self._fitted(df).results

        self.assertIsInstance(result, GapFillingResult)
        # Gap-filling leaves no gaps, and keeps the input index.
        self.assertEqual(int(result.gapfilled.isna().sum()), 0)
        self.assertTrue(result.gapfilled.index.equals(df.index))
        # 0 = observed, 1 = gap-filled, 2 = fallback.
        self.assertTrue(set(result.flag.dropna().unique()) <= {0, 1, 2})
        # Both states are present: 60 records were blanked, the rest observed.
        self.assertEqual(int((result.flag == 1).sum()), 60)
        self.assertEqual(int((result.flag == 0).sum()), len(df) - 60)
        # Observed records must come back untouched -- filling must not overwrite
        # measured data.
        observed = result.flag == 0
        np.testing.assert_allclose(result.gapfilled[observed].to_numpy(),
                                   df['NEE'][observed].to_numpy())

    def test_scores_are_present_for_ml(self):
        result = self._fitted(self._frame()).results
        metrics = {'mae', 'medae', 'mse', 'rmse', 'mape', 'maxe', 'r2'}
        self.assertEqual(set(result.scores), metrics)
        # scores_traintest is the held-out estimate; ML fillers always have it.
        self.assertIsNotNone(result.scores_traintest)
        self.assertEqual(set(result.scores_traintest), metrics)

    def test_model_and_importances_present_for_ml(self):
        from pandas import DataFrame
        from sklearn.ensemble import RandomForestRegressor
        result = self._fitted(self._frame()).results
        self.assertIsInstance(result.model, RandomForestRegressor)
        self.assertIsInstance(result.feature_importances, DataFrame)
        self.assertEqual(list(result.feature_importances.columns),
                         ['SHAP_IMPORTANCE', 'SHAP_SD'])

    def test_reduction_fields_are_none_unless_reduction_ran(self):
        result = self._fitted(self._frame()).results
        self.assertIsNone(result.feature_importances_reduction)
        self.assertIsNone(result.accepted_features)
        self.assertIsNone(result.rejected_features)

    def test_reduction_fields_populated_when_reduction_ran(self):
        from pandas import DataFrame
        df = self._frame()
        model = RandomForestTS(input_df=df, target_col='NEE', verbose=0,
                               n_estimators=3, min_samples_leaf=5,
                               random_state=42, n_jobs=1)
        model.reduce_features(shap_threshold_factor=0.5)
        model.run(showplot_scores=False, showplot_importance=False)
        result = model.results
        # The reduction view is the only one carrying the .RANDOM benchmark the
        # threshold is derived from.
        self.assertIsInstance(result.feature_importances_reduction, DataFrame)
        self.assertIn('.RANDOM', result.feature_importances_reduction.index)
        self.assertIsNotNone(result.accepted_features)

    def test_legacy_result_is_the_gapfilling_frame(self):
        from pandas import DataFrame
        model = self._fitted(self._frame())
        # `.result` (singular) predates `.results` and stays available.
        self.assertIsInstance(model.result, DataFrame)
        self.assertTrue(model.result.equals(model.results.gapfilling_df))


if __name__ == '__main__':
    unittest.main()


class TestStlFeaturesOnGappyColumns(unittest.TestCase):
    """A gappy driver must still get STL features - or say why not.

    `_stl_features` used to skip any column holding a single NaN, and said so only
    at DEBUG level. Real flux drivers essentially always have gaps, so asking for
    STL features at the default verbosity produced none of them, silently. The skip
    existed because `stl_decompose` could not fit around a gap (L47); it can now.
    """

    TARGET = 'NEE_CUT_REF_orig'
    GAPPY = 'TA_GAPPY'

    @classmethod
    def setUpClass(cls):
        import numpy as np
        from diive.configs.exampledata import load_exampledata_parquet
        df = load_exampledata_parquet().loc['2021', [cls.TARGET, 'Tair_f', 'Rg_f']].copy()
        df[cls.GAPPY] = df['Tair_f']
        df.iloc[100:400, df.columns.get_loc(cls.GAPPY)] = np.nan
        cls.df = df

    def _engineer(self, method):
        import warnings
        from diive.core.ml.feature_engineer import FeatureEngineer
        engineer = FeatureEngineer(
            target_col=self.TARGET, features_lag=None, features_rolling=None,
            features_rolling_stats=None, features_diff=None, features_ema=None,
            features_poly_degree=None, features_stl=True, features_stl_method=method,
            features_stl_seasonal_period=48, features_stl_components=['trend'],
            vectorize_timestamps=False, add_continuous_record_number=False,
            sanitize_timestamp=False)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return engineer.fit_transform(self.df)

    def test_a_gappy_column_gets_its_stl_features(self):
        for method in ('stl', 'harmonic'):
            with self.subTest(method=method):
                out = self._engineer(method)
                self.assertIn(f'.{self.GAPPY}_STL_TREND', out.columns)

    def test_the_features_cost_no_records_the_column_had_not_lost_already(self):
        # The components are NaN exactly where the source column is. Were they NaN
        # anywhere else, those records would drop out of the model matrix - the
        # feature would cost more than it is worth.
        for method in ('stl', 'harmonic'):
            with self.subTest(method=method):
                out = self._engineer(method)
                feature = out[f'.{self.GAPPY}_STL_TREND']
                source = out[self.GAPPY]
                self.assertEqual(int((source.notna() & feature.isna()).sum()), 0)

    def test_classical_cannot_and_says_so(self):
        # statsmodels' classical decomposition genuinely cannot handle gaps. The
        # column is skipped - but visibly, and only that column.
        from diive.core.utils.console import console
        with console.capture() as captured:
            out = self._engineer('classical')
        self.assertNotIn(f'.{self.GAPPY}_STL_TREND', out.columns)
        self.assertIn('.Tair_f_STL_TREND', out.columns)
        self.assertIn(self.GAPPY, captured.get())


class TestEngineeredColumnsAreNotReEngineered(unittest.TestCase):
    """No stage takes an already-engineered ('.'-prefixed) column as a source.

    The rolling stages used to have no such filter while differencing, EMA,
    polynomial and STL did, so running the engineer on a frame that already held
    engineered columns - what the GUI's feature-engineering tab produces, since
    its output is merged into the dataset - emitted names outside the
    `.{col}_TYPE{detail}` convention (`..TA_POL2_MEAN4`) from the rolling stages
    only, and grew the feature count quadratically across repeat runs.
    """

    def _frame(self):
        import pandas as pd
        idx = pd.date_range('2022-06-01', periods=200, freq='30min', name='TIMESTAMP_END')
        rng = np.random.RandomState(0)
        return pd.DataFrame({'NEE': rng.normal(size=200), 'TA': rng.normal(size=200)}, index=idx)

    def _engineer(self):
        from diive.core.ml.feature_engineer import FeatureEngineer
        return FeatureEngineer(
            target_col='NEE', features_rolling=[4], features_rolling_stats=['median'],
            features_diff=[1], features_ema=[6], features_poly_degree=2)

    def test_a_second_run_adds_nothing(self):
        engineer = self._engineer()
        first = engineer.fit_transform(self._frame())
        second = engineer.fit_transform(first)
        added = [c for c in second.columns if c not in first.columns]
        self.assertEqual(added, [])
        self.assertEqual([c for c in second.columns if c.startswith('..')], [])

    def test_the_feature_set_of_a_plain_frame_is_unchanged(self):
        # The filter only ever drops '.'-prefixed sources, so a raw driver frame -
        # every library path (flux chain L4.1, SWIN, driver analysis) - keeps
        # exactly the features it had. Guards against the filter over-reaching.
        out = self._engineer().fit_transform(self._frame())
        self.assertEqual(
            sorted(c for c in out.columns if c.startswith('.')),
            ['.TA_DIFF1', '.TA_EMA6', '.TA_MEAN4', '.TA_POL2', '.TA_ROLLMEDIAN4', '.TA_SD4'])
