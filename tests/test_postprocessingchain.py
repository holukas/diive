import unittest


class TestFluxPostProcessingChainComposable(unittest.TestCase):
    """Exercise the standalone level callables (composable API) directly."""

    def test_partial_pipeline_l2_l31_l32(self):
        from diive.configs.exampledata import load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN
        from diive.flux.postprocessingchain import (
            FluxLevelData, LevelResults,
            init_flux_data, run_level2, run_level31,
            make_level32_detector, run_level32,
        )

        df, _ = load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN()
        # Drop reserved columns init_flux_data computes itself; otherwise the
        # reserved-name guard rejects the input.
        df = df.drop(columns=[c for c in ('SW_IN_POT', 'DAYTIME', 'NIGHTTIME')
                              if c in df.columns])
        df['TA_1_1_1'] = df['TA_1_1_1'].bfill()
        df['SW_IN_1_1_1'] = df['SW_IN_1_1_1'].bfill()
        df['VPD_EP'] = df['VPD_EP'].bfill()

        # --- init ---
        data = init_flux_data(
            df=df, fluxcol='FC',
            site_lat=46.583056, site_lon=9.790639, utc_offset=1,
            nighttime_threshold=20,
            daytime_accept_qcf_below=2, nighttime_accept_qcf_below=2,
        )
        self.assertIsInstance(data, FluxLevelData)
        self.assertIsInstance(data.levels, LevelResults)
        self.assertIsNone(data.filteredseries)
        self.assertEqual(data.level_ids, [])
        self.assertEqual(data.meta.fluxcol, 'FC')
        self.assertEqual(data.meta.outname, 'NEE')

        # --- Level-2 ---
        data2 = run_level2(
            data,
            ssitc={'apply': True, 'setflag_timeperiod': None},
            gas_completeness={'apply': True},
            spectral_correction_factor={'apply': True},
            signal_strength={
                'apply': True,
                'signal_strength_col': 'CUSTOM_SIGNAL_STRENGTH_IRGA72_MEAN',
                'method': 'discard below', 'threshold': 60,
            },
            raw_data_screening_vm97={
                'apply': True,
                'spikes': True, 'amplitude': False, 'dropout': True,
                'abslim': False, 'skewkurt_hf': False, 'skewkurt_sf': False,
                'discont_hf': False, 'discont_sf': False,
            },
            angle_of_attack={
                'apply': True,
                'application_dates': [['2023-07-01', '2023-09-01']],
            },
        )
        # Pure function contract: input data unchanged
        self.assertIsNone(data.filteredseries)
        self.assertEqual(data.level_ids, [])
        # Output has L2 results
        self.assertEqual(data2.level_ids, ['L2'])
        self.assertEqual(data2.filteredseries.name, 'FC_L2_QCF')
        self.assertEqual(data2.filteredseries.dropna().count(), 778)
        self.assertIsNotNone(data2.levels.level2)
        self.assertIsNotNone(data2.levels.level2_qcf)
        self.assertIsNotNone(data2.levels.filteredseries_hq)

        # --- Level-3.1 ---
        data31 = run_level31(data2, gapfill_storage_term=True)
        self.assertEqual(data31.level_ids, ['L2', 'L3.1'])
        self.assertEqual(data31.filteredseries.name, 'NEE_L3.1_QCF')
        self.assertEqual(data31.filteredseries.dropna().count(), 778)
        self.assertEqual(data31.levels.flux_corrected_col, 'NEE_L3.1')
        # data2 untouched
        self.assertEqual(data2.level_ids, ['L2'])
        self.assertIsNone(data2.levels.flux_corrected_col)

        # --- Level-3.2 with factory ---
        data31, sod = make_level32_detector(data31)
        sod.flag_outliers_abslim_test(
            separate_day_night=True,
            minval_daytime=-50, maxval_daytime=50, minval_nighttime=-50, maxval_nighttime=50,
            showplot=False, verbose=False,
        )
        sod.addflag()
        data32 = run_level32(data31, outlier_detector=sod)
        self.assertEqual(data32.level_ids, ['L2', 'L3.1', 'L3.2'])
        self.assertIsNotNone(data32.levels.level32)
        self.assertIsNotNone(data32.levels.level32_qcf)
        # data31 untouched
        self.assertEqual(data31.level_ids, ['L2', 'L3.1'])
        self.assertIsNone(data31.levels.level32)

    def test_level2_test_inputs_and_vm97_subtests(self):
        from diive.flux.postprocessingchain import VM97_SUBTESTS, level2_test_inputs

        # Eight VM97 sub-tests, each (key, label, kind in {'hard','soft'}).
        self.assertEqual(len(VM97_SUBTESTS), 8)
        keys = [k for k, _, _ in VM97_SUBTESTS]
        self.assertIn("spikes", keys)
        self.assertIn("discont_sf", keys)
        self.assertTrue(all(kind in ("hard", "soft") for _, _, kind in VM97_SUBTESTS))

        # Input columns are templated on the flux column + its base variable.
        info = level2_test_inputs("FC", "CO2")
        self.assertEqual(info["ssitc"]["inputs"], ["FC_SSITC_TEST"])
        self.assertEqual(info["raw_data_screening_vm97"]["inputs"], ["CO2_VM97_TEST"])
        self.assertIn("CO2_NR", info["gas_completeness"]["inputs"])
        # Signal strength reads a user-chosen column (no fixed input).
        self.assertTrue(info["signal_strength"]["user_col"])
        self.assertEqual(info["signal_strength"]["inputs"], [])
        # A different flux re-templates the columns.
        self.assertEqual(level2_test_inputs("LE", "H2O")["spectral_correction_factor"]["inputs"],
                         ["LE_SCF"])

    def test_level31_storage_col(self):
        from diive.flux.postprocessingchain import level31_storage_col
        self.assertEqual(level31_storage_col("FC"), "SC_SINGLE")
        self.assertEqual(level31_storage_col("LE"), "SLE_SINGLE")
        self.assertEqual(level31_storage_col("H"), "SH_SINGLE")
        self.assertIsNone(level31_storage_col("NOT_A_FLUX"))

    def test_level31_set_storage_to_zero_without_storage_column(self):
        """set_storage_to_zero=True must not require a storage column.

        This is the documented H / LE path: those fluxes have no storage
        profile, so the storage column is missing from the input data.
        """
        import pandas as pd
        from diive.configs.exampledata import load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN
        from diive.flux.postprocessingchain import init_flux_data, run_level2, run_level31

        df, _ = load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN()
        df = df.drop(columns=[c for c in ('SW_IN_POT', 'DAYTIME', 'NIGHTTIME')
                              if c in df.columns])
        df = df.drop(columns=['SLE_SINGLE'])  # no storage profile for LE
        data = init_flux_data(df=df, fluxcol='LE',
                              site_lat=46.583056, site_lon=9.790639, utc_offset=1)
        data = run_level2(data, ssitc={'apply': True, 'setflag_timeperiod': None})

        data31 = run_level31(data, set_storage_to_zero=True)

        self.assertEqual(data31.level_ids, ['L2', 'L3.1'])
        self.assertEqual(data31.levels.flux_corrected_col, 'LE_L3.1')
        self.assertIsNone(data31.levels.level31.strgcol)
        self.assertNotIn('SLE_SINGLE', data31.fpc_df.columns)
        # Storage term zero -> corrected flux is the measured flux
        pd.testing.assert_series_equal(data31.fpc_df['LE_L3.1'], df['LE'], check_names=False)
        # The report must not need the storage column either
        data31.levels.level31.report()

    def test_level2_custom_input_columns(self):
        # Each L2 test can read a differently-named column via a 'col' override
        # (two keys for the two-column completeness test).
        from diive.configs.exampledata import load_exampledata_parquet_lae_level1_30MIN
        from diive.flux.postprocessingchain import init_flux_data, run_level2

        df = load_exampledata_parquet_lae_level1_30MIN().loc["2024-07":"2024-07"]
        df = df.drop(columns=[c for c in ("SW_IN_POT", "DAYTIME", "NIGHTTIME")
                              if c in df.columns])
        # Rename the standard inputs to non-standard names.
        df = df.rename(columns={"FC_SSITC_TEST": "MY_SSITC",
                                "CO2_VM97_TEST": "MY_VM97",
                                "CO2_NR": "MY_CO2_NR"})
        data = init_flux_data(df=df, fluxcol="FC", site_lat=47.478333, site_lon=8.364389, utc_offset=1)
        data = run_level2(
            data,
            ssitc={"apply": True, "setflag_timeperiod": None, "col": "MY_SSITC"},
            gas_completeness={"apply": True, "basevar_nr_col": "MY_CO2_NR"},
            raw_data_screening_vm97={
                "apply": True, "spikes": True, "dropout": True, "amplitude": False,
                "abslim": False, "skewkurt_hf": False, "skewkurt_sf": False,
                "discont_hf": False, "discont_sf": False, "col": "MY_VM97"},
        )
        # The chain ran on the renamed columns and produced the standard flags.
        assert data.filteredseries.dropna().count() > 0
        assert any("SSITC" in str(c) for c in data.fpc_df.columns)
        assert any("VM97_DROPOUT" in str(c) for c in data.fpc_df.columns)

    def test_ordering_errors(self):
        """Level callables should fail loudly when called out of order."""
        from diive.configs.exampledata import load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN
        from diive.flux.postprocessingchain import (
            init_flux_data, run_level31, make_level32_detector, run_level33_constant_ustar,
            run_level41_mds,
        )

        df, _ = load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN()
        df = df.drop(columns=[c for c in ('SW_IN_POT', 'DAYTIME', 'NIGHTTIME')
                              if c in df.columns])
        data = init_flux_data(
            df=df, fluxcol='FC',
            site_lat=46.583056, site_lon=9.790639, utc_offset=1,
        )

        # run_level31 without run_level2
        with self.assertRaises(RuntimeError):
            run_level31(data, gapfill_storage_term=True)

        # make_level32_detector without any filtered series
        with self.assertRaises(RuntimeError):
            make_level32_detector(data)

        # run_level33 without run_level31
        with self.assertRaises(RuntimeError):
            run_level33_constant_ustar(
                data, thresholds=[0.05], threshold_labels=['CUT_50'], showplot=False)

        # run_level41_mds without run_level33
        with self.assertRaises(RuntimeError):
            run_level41_mds(data, swin='SW_IN_1_1_1', ta='TA_1_1_1', vpd='VPD_EP')

    def test_run_chain_single_call_driver(self):
        """Smoke-test the headline single-call FLUXNET driver (run_chain + FluxConfig)."""
        from diive.configs.exampledata import load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN
        from diive.flux.postprocessingchain import (
            FluxConfig, FluxLevelData, init_flux_data, run_chain,
        )
        df, _ = load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN()
        df = df.drop(columns=[c for c in ('SW_IN_POT', 'DAYTIME', 'NIGHTTIME') if c in df.columns])
        df['TA_1_1_1'] = df['TA_1_1_1'].bfill()
        df['SW_IN_1_1_1'] = df['SW_IN_1_1_1'].bfill()
        df['VPD_kPa'] = df['VPD_EP'].bfill().multiply(0.1)  # hPa -> kPa for MDS

        data = init_flux_data(df=df, fluxcol='FC',
                              site_lat=46.583056, site_lon=9.790639, utc_offset=1)

        cfg = FluxConfig(
            fluxcol='FC',
            ustar_thresholds=[0.1], ustar_labels=['CUT_50'],
            outlier_sigma_daytime=5.5, outlier_sigma_nighttime=5.5,
            level2_test_settings={'ssitc': {'apply': True, 'setflag_timeperiod': None}},
            gapfill_main='mds', gapfill_rf=False, gapfill_xgb=False, gapfill_mds=True,   # MDS only (no ML training)
            mds_swin='SW_IN_1_1_1', mds_ta='TA_1_1_1', mds_vpd='VPD_kPa',
        )
        out = run_chain(data, cfg)

        self.assertIsInstance(out, FluxLevelData)
        # All levels ran in order.
        for lvl in ('L2', 'L3.1', 'L3.2', 'L3.3'):
            self.assertIn(lvl, out.level_ids)
        # L3.3 QCF column carries the chained-idstr provenance.
        self.assertTrue(any('L3.3' in str(c) and str(c).endswith('_QCF')
                            for c in out.fpc_df.columns))
        # MDS gap-filled column is produced for the USTAR scenario.
        gf = out.gapfilled_cols()
        self.assertIn('mds', gf)
        self.assertIn('CUT_50', gf['mds'])
        self.assertIn(gf['mds']['CUT_50'], out.fpc_df.columns)


    def test_run_chain_mds_driver_qc(self):
        """FluxConfig mds_*_qc reach FluxMDS; a missing QC column fails up front."""
        from diive.configs.exampledata import load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN
        from diive.flux.postprocessingchain import FluxConfig, init_flux_data, run_chain
        df, _ = load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN()
        df = df.drop(columns=[c for c in ('SW_IN_POT', 'DAYTIME', 'NIGHTTIME') if c in df.columns])
        for c in ('TA_1_1_1', 'SW_IN_1_1_1'):
            df[f'{c}_QC'] = df[c].isna().astype(float)   # 1 = gap-filled below
            df[c] = df[c].bfill()
        df['VPD_kPa'] = df['VPD_EP'].bfill().multiply(0.1)
        data = init_flux_data(df=df, fluxcol='FC',
                              site_lat=46.583056, site_lon=9.790639, utc_offset=1)
        kw = dict(fluxcol='FC', ustar_thresholds=[0.1], ustar_labels=['CUT_50'],
                  outlier_sigma_daytime=5.5, outlier_sigma_nighttime=5.5,
                  level2_test_settings={'ssitc': {'apply': True, 'setflag_timeperiod': None}},
                  gapfill_main='mds', gapfill_rf=False, gapfill_xgb=False, gapfill_mds=True,
                  mds_swin='SW_IN_1_1_1', mds_ta='TA_1_1_1', mds_vpd='VPD_kPa')

        with self.assertRaises(KeyError):
            run_chain(data, FluxConfig(**kw, mds_vpd_qc='NOT_THERE'))

        out = run_chain(data, FluxConfig(**kw, mds_swin_qc='SW_IN_1_1_1_QC',
                                         mds_ta_qc='TA_1_1_1_QC'))
        mds = out.levels.level41_mds['CUT_50']
        self.assertEqual((mds.swin_qc, mds.ta_qc, mds.vpd_qc),
                         ('SW_IN_1_1_1_QC', 'TA_1_1_1_QC', None))
        self.assertEqual(set(mds._driver_qc), {'swin', 'ta'})

    def test_level42_partitioning_run_chain(self):
        """Wire the four NEE partitioning variants through run_chain (L4.2)."""
        import warnings
        from diive.configs.exampledata import load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN
        from diive.flux.postprocessingchain import (
            FluxConfig, FluxLevelData, init_flux_data, run_chain,
        )
        df, _ = load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN()
        df = df.drop(columns=[c for c in ('SW_IN_POT', 'DAYTIME', 'NIGHTTIME') if c in df.columns])
        # Gap-filled meteo drivers the partitioning needs (the chain doesn't
        # produce them itself). bfill is a test stand-in for real gap-filling.
        df['TA_F'] = df['TA_1_1_1'].bfill()
        df['SW_IN_F'] = df['SW_IN_1_1_1'].bfill()
        df['VPD_F'] = df['VPD_EP'].bfill().multiply(0.1)  # hPa -> kPa

        data = init_flux_data(df=df, fluxcol='FC',
                              site_lat=46.583056, site_lon=9.790639, utc_offset=1)
        cfg = FluxConfig(
            fluxcol='FC', ustar_thresholds=[0.1], ustar_labels=['CUT_50'],
            level2_test_settings={'ssitc': {'apply': True, 'setflag_timeperiod': None}},
            gapfill_main='mds', gapfill_rf=False, gapfill_xgb=False, gapfill_mds=True,   # MDS feeds nighttime
            mds_swin='SW_IN_1_1_1', mds_ta='TA_1_1_1', mds_vpd='VPD_F',
            partition_nighttime_oneflux=True, partition_nighttime_reddyproc=True,
            partition_daytime_reddyproc=True, partition_daytime_oneflux=True,
            partition_ta='TA_1_1_1', partition_sw_in='SW_IN_1_1_1',
            partition_ta_f='TA_F', partition_sw_in_f='SW_IN_F', partition_vpd_f='VPD_F',
        )
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')  # short test record -> unconstrained fits
            out = run_chain(data, cfg)

        self.assertIsInstance(out, FluxLevelData)
        self.assertIn('L4.2', out.level_ids)
        # All four variants produced their scenario-suffixed columns.
        pc = out.partitioned_cols()
        for variant in ('nt_of', 'nt_rp', 'dt_rp', 'dt_of'):
            self.assertIn(variant, pc)
            self.assertIn('CUT_50', pc[variant])
            for col in pc[variant]['CUT_50']:
                self.assertIn(col, out.fpc_df.columns)
        # The RECO/GPP columns carry the variant token and the USTAR suffix.
        self.assertIn('RECO_NT_OF_CUT_50', out.fpc_df.columns)
        self.assertIn('GPP_DT_RP_CUT_50', out.fpc_df.columns)
        # Instances are stored per variant, keyed by USTAR scenario.
        self.assertIn('CUT_50', out.levels.level42_nt_of)
        self.assertEqual(set(out.levels.level42_variants()),
                         {'nt_of', 'nt_rp', 'dt_rp', 'dt_of'})

        # Re-running an upstream cascade-aware level (L3.3) must clear L4.2.
        from diive.flux.postprocessingchain import run_level33_constant_ustar
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            out2 = run_level33_constant_ustar(
                out, thresholds=[0.2], threshold_labels=['CUT_50'], showplot=False, verbose=False)
        self.assertNotIn('L4.2', out2.level_ids)
        self.assertFalse(out2.levels.has_level42())
        self.assertNotIn('RECO_NT_OF_CUT_50', out2.fpc_df.columns)

    def test_level42_nighttime_requires_gapfilled_nee(self):
        """A nighttime partitioning variant must have its gap-fill method run first."""
        from diive.configs.exampledata import load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN
        from diive.flux.postprocessingchain import (
            init_flux_data, run_level2, run_level31, make_level32_detector,
            run_level32, run_level33_constant_ustar, run_level42_nighttime_oneflux,
        )
        df, _ = load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN()
        df = df.drop(columns=[c for c in ('SW_IN_POT', 'DAYTIME', 'NIGHTTIME') if c in df.columns])
        df['TA_F'] = df['TA_1_1_1'].bfill()
        data = init_flux_data(df=df, fluxcol='FC',
                              site_lat=46.583056, site_lon=9.790639, utc_offset=1)
        data = run_level2(data, ssitc={'apply': True, 'setflag_timeperiod': None})
        data = run_level31(data, gapfill_storage_term=True)
        data, sod = make_level32_detector(data)
        sod.flag_outliers_hampel_test(showplot=False, verbose=False)
        sod.addflag()
        data = run_level32(data, outlier_detector=sod)
        data = run_level33_constant_ustar(
            data, thresholds=[0.1], threshold_labels=['CUT_50'], showplot=False, verbose=False)
        # No L4.1 gap-filling has run -> nighttime partitioning cannot find nee_f.
        with self.assertRaises(RuntimeError):
            run_level42_nighttime_oneflux(
                data, ta='TA_1_1_1', sw_in='SW_IN_1_1_1', ta_f='TA_F')


class TestFluxPostProcessingChainLevel2(unittest.TestCase):
    """Level 2 in isolation: quality-flag expansion + QCF on EddyPro output.

    Mirrors ``examples/flux/postprocessingchain/postprocessingchain_level2.py``,
    which runs L2 standalone on a real EddyPro FLUXNET output file.
    """

    def _init_data(self, **init_kwargs):
        from diive.configs.exampledata import load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN
        from diive.flux.postprocessingchain import init_flux_data

        df, _ = load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN()
        df = df.drop(columns=[c for c in ('SW_IN_POT', 'DAYTIME', 'NIGHTTIME')
                              if c in df.columns])
        kwargs = dict(site_lat=46.583056, site_lon=9.790639, utc_offset=1,
                      nighttime_threshold=20,
                      daytime_accept_qcf_below=2, nighttime_accept_qcf_below=2)
        kwargs.update(init_kwargs)
        return init_flux_data(df=df, fluxcol='FC', **kwargs)

    def test_level2_produces_qcf_and_flags(self):
        """L2 emits the QCF-filtered flux, the HQ series, and per-test flags."""
        from diive.flux.postprocessingchain import run_level2

        data = self._init_data()
        out = run_level2(
            data,
            ssitc={'apply': True, 'setflag_timeperiod': None},
            gas_completeness={'apply': True},
            spectral_correction_factor={'apply': True},
            signal_strength={
                'apply': True,
                'signal_strength_col': 'CUSTOM_SIGNAL_STRENGTH_IRGA72_MEAN',
                'method': 'discard below', 'threshold': 60,
            },
            raw_data_screening_vm97={
                'apply': True,
                'spikes': True, 'amplitude': False, 'dropout': True,
                'abslim': False, 'skewkurt_hf': False, 'skewkurt_sf': False,
                'discont_hf': False, 'discont_sf': False,
            },
        )

        # Pure-function contract: the input container is untouched.
        self.assertEqual(data.level_ids, [])
        self.assertIsNone(data.filteredseries)

        # Output has L2 results.
        self.assertEqual(out.level_ids, ['L2'])
        self.assertEqual(out.filteredseries.name, 'FC_L2_QCF')
        self.assertIsNotNone(out.levels.level2)
        self.assertIsNotNone(out.levels.level2_qcf)

        # The HQ (QCF=0) series is a strict subset of the accepted (QCF<2) flux.
        n_accepted = out.filteredseries.dropna().count()
        n_hq = out.levels.filteredseries_hq.dropna().count()
        self.assertGreater(n_accepted, 0)
        self.assertLessEqual(n_hq, n_accepted)

        # The enabled tests each produced a flag column under the L2 idstr.
        cols = [str(c) for c in out.fpc_df.columns]
        self.assertTrue(any('SSITC' in c for c in cols))
        self.assertTrue(any('VM97_SPIKE' in c for c in cols))
        self.assertTrue(any('VM97_DROPOUT' in c for c in cols))
        self.assertTrue(any(c.endswith('_QCF') for c in cols))

    def test_level2_skips_unset_tests(self):
        """A test whose config is omitted produces no flag column for it."""
        from diive.flux.postprocessingchain import run_level2

        out = run_level2(self._init_data(),
                         ssitc={'apply': True, 'setflag_timeperiod': None})
        cols = [str(c) for c in out.fpc_df.columns]
        self.assertTrue(any('SSITC' in c for c in cols))
        # VM97 raw-data screening was not requested.
        self.assertFalse(any('VM97_SPIKE' in c for c in cols))

    def test_level2_signal_strength_requires_keys(self):
        """Enabling signal_strength without its keys raises a clear KeyError."""
        from diive.flux.postprocessingchain import run_level2

        with self.assertRaises(KeyError):
            run_level2(self._init_data(), signal_strength={'apply': True})

    def test_level2_vm97_requires_all_eight_subkeys(self):
        """Enabling VM97 with a missing sub-key raises a clear KeyError."""
        from diive.flux.postprocessingchain import run_level2

        with self.assertRaises(KeyError):
            run_level2(self._init_data(),
                       raw_data_screening_vm97={'apply': True, 'spikes': True})

    def test_level2_accept_threshold_changes_retained_count(self):
        """A stricter daytime accept threshold cannot retain more records."""
        from diive.flux.postprocessingchain import run_level2

        settings = dict(
            ssitc={'apply': True, 'setflag_timeperiod': None},
            gas_completeness={'apply': True},
            spectral_correction_factor={'apply': True},
        )
        lenient = run_level2(self._init_data(daytime_accept_qcf_below=2,
                                             nighttime_accept_qcf_below=2), **settings)
        strict = run_level2(self._init_data(daytime_accept_qcf_below=1,
                                            nighttime_accept_qcf_below=1), **settings)
        self.assertLessEqual(strict.filteredseries.dropna().count(),
                             lenient.filteredseries.dropna().count())

    def test_one_night_flag_through_l33(self):
        """NIGHTTIME is SW_IN_POT below the threshold, and every level's QCF and the L3.2 tests use it."""
        from diive.flux.postprocessingchain import (
            run_level2, run_level31, make_level32_detector, run_level32,
            run_level33_constant_ustar,
        )

        data = self._init_data(nighttime_threshold=50)
        night = (data.fpc_df['SW_IN_POT'] < 50).astype(int)
        self.assertTrue(data.fpc_df['NIGHTTIME'].astype(int).equals(night))
        self.assertTrue(data.full_df['NIGHTTIME'].astype(int).equals(night))
        self.assertTrue((data.fpc_df['DAYTIME'] == 1 - data.fpc_df['NIGHTTIME']).all())
        self.assertEqual(data.meta.night_col, 'NIGHTTIME')

        d = run_level2(data, ssitc={'apply': True, 'setflag_timeperiod': None})
        d = run_level31(d, gapfill_storage_term=True)
        d, sod = make_level32_detector(d)
        self.assertTrue(sod.night.astype(int).equals(night))
        sod.flag_outliers_abslim_test(
            separate_day_night=True,
            minval_daytime=-50, maxval_daytime=50, minval_nighttime=-50, maxval_nighttime=50,
            showplot=False, verbose=False)
        sod.addflag()
        d = run_level32(d, outlier_detector=sod)
        d = run_level33_constant_ustar(
            d, thresholds=[0.05], threshold_labels=['CUT_50'], showplot=False)
        self.assertEqual(d.level_ids, ['L2', 'L3.1', 'L3.2', 'L3.3'])

        for nighttime in (d.levels.level2_qcf.nighttime, d.levels.level32_qcf.nighttime,
                          d.levels.level33_qcf['CUT_50'].nighttime):
            self.assertTrue(nighttime.astype(int).equals(night))
        self.assertIn('NIGHTTIME', d.merged_df(verbose=0).columns)

    def test_l32_tests_read_the_chain_night(self):
        """A changed NIGHTTIME reaches the L3.2 day/night tests: they do not compute their own night."""
        from dataclasses import replace
        from diive.flux.postprocessingchain import run_level2, run_level31, make_level32_detector

        d = run_level31(run_level2(self._init_data(), ssitc={'apply': True, 'setflag_timeperiod': None}),
                        gapfill_storage_term=True)
        d = replace(d, fpc_df=d.fpc_df.assign(NIGHTTIME=1))
        d, sod = make_level32_detector(d)
        sod.flag_outliers_abslim_test(
            separate_day_night=True, minval_daytime=-1e9, maxval_daytime=1e9,
            minval_nighttime=0, maxval_nighttime=0, showplot=False, verbose=False)
        flag = sod.last_flag
        measured = sod.series_hires_cleaned.notna() & (sod.series_hires_cleaned != 0)
        # All records are night now, so the strict nighttime limits reject every nonzero value.
        self.assertTrue((flag[measured] == 2).all())

    def test_swin_col_removed(self):
        """swin_col was removed: the chain's night always comes from SW_IN_POT."""
        with self.assertRaisesRegex(TypeError, "swin_col' was removed"):
            self._init_data(swin_col='SW_IN_1_1_1')


class TestRerunCascade(unittest.TestCase):
    """Re-running a level must invalidate that level and every later one.

    Documented behaviour with no test: without the cascade, a second
    `run_level2` would concat duplicate column labels into `fpc_df`, leaving
    ambiguous lookups and stale flags for `FlagQCF` to consume. Its coverage
    came only from the GUI driving levels repeatedly.
    """

    LEVEL2_SETTINGS = dict(ssitc={'apply': True, 'setflag_timeperiod': None},
                           gas_completeness={'apply': True})

    @classmethod
    def setUpClass(cls):
        import matplotlib
        matplotlib.use('Agg')
        from diive.configs.exampledata import load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN
        from diive.flux.postprocessingchain import (
            init_flux_data, run_level2, run_level31, make_level32_detector,
            run_level32, run_level33_constant_ustar)

        df, _ = load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN()
        df = df.drop(columns=[c for c in ('SW_IN_POT', 'DAYTIME', 'NIGHTTIME')
                              if c in df.columns])
        for col in ('TA_1_1_1', 'SW_IN_1_1_1', 'VPD_EP'):
            df[col] = df[col].bfill()
        cls.data = init_flux_data(
            df=df, fluxcol='FC', site_lat=46.583056, site_lon=9.790639,
            utc_offset=1, nighttime_threshold=20,
            daytime_accept_qcf_below=2, nighttime_accept_qcf_below=2)

        # Build the full cascade-aware chain once; levels are pure, so every
        # test can re-run from these snapshots.
        cls.d2 = run_level2(cls.data, **cls.LEVEL2_SETTINGS)
        cls.d31 = run_level31(cls.d2, gapfill_storage_term=True)
        d31b, sod = make_level32_detector(cls.d31)
        sod.flag_outliers_abslim_test(minval=-50, maxval=50, showplot=False,
                                      verbose=False)
        sod.addflag()
        cls.d32 = run_level32(d31b, outlier_detector=sod)
        cls.d33 = run_level33_constant_ustar(cls.d32, thresholds=[0.1],
                                             threshold_labels=['CUT_50'])

    def test_level_qcf_keeps_only_the_columns_it_reads(self):
        # #450: each level's FlagQCF stays in data.levels (L3.3 once per USTAR
        # scenario). Given the whole fpc_df, every one held a full copy of it.
        import pandas as pd
        levels = self.d33.levels
        for name, qcf in [('L2', levels.level2_qcf), ('L3.2', levels.level32_qcf),
                          ('L3.3', levels.level33_qcf['CUT_50'])]:
            with self.subTest(level=name):
                self.assertLess(qcf.df.shape[1], 15)
                self.assertLess(qcf.df.shape[1], self.d33.fpc_df.shape[1] / 2)
                self.assertIn(qcf.series_name, qcf.df.columns)
                self.assertTrue(set(qcf.df.columns) <= set(self.d33.fpc_df.columns))
        # The results still land in fpc_df
        q33 = levels.level33_qcf['CUT_50']
        pd.testing.assert_series_equal(self.d33.fpc_df[q33.flagqcfcol], q33.flagqcf)

    # --- integration: re-running a real level ---

    def test_rerun_level2_drops_its_own_columns_and_cascades(self):
        from diive.flux.postprocessingchain import run_level2
        again = run_level2(self.d33, **self.LEVEL2_SETTINGS)

        # Back to a container that has only been through L2.
        self.assertEqual(again.level_ids, ['L2'])
        self.assertEqual(list(again.added_columns), ['L2'])
        # The previous L2 columns were dropped before the new ones landed, so
        # the frame matches a fresh first L2 run instead of carrying doubles.
        self.assertEqual(len(again.fpc_df.columns), len(self.d2.fpc_df.columns))
        self.assertEqual(int(again.fpc_df.columns.duplicated().sum()), 0)
        # Downstream state is gone. Scalar fields reset to None; the per-scenario
        # dicts (L3.3 keys its QCF by USTAR scenario) reset to {}, not None.
        for field in ('level31', 'level31_qcf', 'level32', 'level32_qcf',
                      'level33'):
            with self.subTest(field=field):
                self.assertIsNone(getattr(again.levels, field))
        self.assertEqual(again.levels.level33_qcf, {})

    def test_rerun_level31_keeps_level2_but_clears_below(self):
        from diive.flux.postprocessingchain import run_level31
        again = run_level31(self.d33, gapfill_storage_term=True)
        self.assertEqual(again.level_ids, ['L2', 'L3.1'])
        self.assertIsNotNone(again.levels.level2)          # upstream survives
        self.assertIsNone(again.levels.level32)
        self.assertIsNone(again.levels.level33)
        self.assertEqual(set(again.added_columns), {'L2', 'L3.1'})

    def test_rerun_does_not_mutate_the_input_container(self):
        from diive.flux.postprocessingchain import run_level2
        before_ids = list(self.d33.level_ids)
        before_cols = len(self.d33.fpc_df.columns)
        run_level2(self.d33, **self.LEVEL2_SETTINGS)
        self.assertEqual(self.d33.level_ids, before_ids)
        self.assertEqual(len(self.d33.fpc_df.columns), before_cols)

    # --- unit: cascade_reset ---

    def test_cascade_reset_keeps_upstream_levels(self):
        from diive.flux.postprocessingchain.levels._rerun import cascade_reset
        reset = cascade_reset(self.d33, 'L3.2')
        self.assertEqual(reset.level_ids, ['L2', 'L3.1'])
        self.assertIsNotNone(reset.levels.level2)
        self.assertIsNotNone(reset.levels.level31)
        self.assertIsNone(reset.levels.level32)
        self.assertIsNone(reset.levels.level33)
        self.assertEqual(set(reset.added_columns), {'L2', 'L3.1'})

    def test_cascade_reset_restores_the_surviving_filteredseries(self):
        # filteredseries always belongs to the most recently completed level, so
        # after a cascade it must fall back to the newest survivor -- not linger
        # on the invalidated level's series.
        from diive.flux.postprocessingchain.levels._rerun import cascade_reset
        self.assertEqual(cascade_reset(self.d33, 'L3.2').filteredseries.name,
                         'NEE_L3.1_QCF')
        self.assertEqual(cascade_reset(self.d33, 'L3.3').filteredseries.name,
                         'NEE_L3.1_L3.2_QCF')
        # Cascading from the first level leaves nothing to fall back to.
        self.assertIsNone(cascade_reset(self.d33, 'L2').filteredseries)

    def test_cascade_reset_rejects_an_unknown_level(self):
        from diive.flux.postprocessingchain.levels._rerun import cascade_reset
        with self.assertRaises(ValueError) as ctx:
            cascade_reset(self.d33, 'L4.1')
        self.assertIn('L4.1', str(ctx.exception))

    def test_cascade_clears_the_additive_levels(self):
        # L4.1 / L4.2 do not cascade among themselves, but a cascade from any
        # earlier level must clear them: their output was computed against
        # upstream inputs that just became stale.
        import dataclasses
        from diive.flux.postprocessingchain.levels._rerun import cascade_reset
        seeded = dataclasses.replace(
            self.d33,
            levels=dataclasses.replace(self.d33.levels,
                                       level41_mds={'CUT_50': 'stale'},
                                       level41_xgbwn={'CUT_50': 'stale'},
                                       level42_nt_of={'CUT_50': 'stale'}),
            level_ids=list(self.d33.level_ids) + ['L4.1', 'L4.2'],
            added_columns={**self.d33.added_columns,
                           'L4.1_mds': [], 'L4.1_xgbwn': [], 'L4.2_nt_of': []})
        reset = cascade_reset(seeded, 'L3.1')
        self.assertEqual(reset.levels.level41_mds, {})
        self.assertEqual(reset.levels.level41_xgbwn, {})
        self.assertEqual(reset.levels.level42_nt_of, {})
        self.assertEqual(reset.level_ids, ['L2'])
        self.assertNotIn('L4.1_mds', reset.added_columns)
        self.assertNotIn('L4.1_xgbwn', reset.added_columns)
        self.assertNotIn('L4.2_nt_of', reset.added_columns)

    def test_every_additive_level_is_reset_and_its_columns_tracked(self):
        # A new level41_*/level42_* field must be reset by a cascade and its
        # columns dropped, or merged_df() exports fills from old thresholds (#451).
        import dataclasses
        from diive.flux.postprocessingchain.container import LevelResults
        from diive.flux.postprocessingchain.levels._rerun import (
            _ADDITIVE_FIELDS, _ADDITIVE_TRACKED_KEYS)
        for f in dataclasses.fields(LevelResults):
            for prefix, level in (('level41_', 'L4.1'), ('level42_', 'L4.2')):
                if f.name.startswith(prefix):
                    self.assertIn(f.name, _ADDITIVE_FIELDS)
                    self.assertIn(f"{level}_{f.name.removeprefix(prefix)}", _ADDITIVE_TRACKED_KEYS)

    # --- unit: the additive (per-method) helpers ---

    def test_drop_columns_for_key_touches_only_that_key(self):
        # This is what keeps L4.1 additive: re-running MDS must not disturb the
        # random-forest or XGBoost output sitting in the same frame.
        import dataclasses
        from diive.flux.postprocessingchain.levels._rerun import drop_columns_for_key
        mds_col, rf_col = list(self.d33.fpc_df.columns)[:2]
        seeded = dataclasses.replace(
            self.d33,
            added_columns={**self.d33.added_columns,
                           'L4.1_mds': [mds_col], 'L4.1_rf': [rf_col]})
        dropped = drop_columns_for_key(seeded, 'L4.1_mds')
        self.assertNotIn(mds_col, dropped.fpc_df.columns)
        self.assertIn(rf_col, dropped.fpc_df.columns)      # the other method survives
        self.assertNotIn('L4.1_mds', dropped.added_columns)
        self.assertIn('L4.1_rf', dropped.added_columns)

    def test_drop_columns_for_key_is_a_noop_for_an_unknown_key(self):
        from diive.flux.postprocessingchain.levels._rerun import drop_columns_for_key
        self.assertIs(drop_columns_for_key(self.d33, 'L4.1_never_ran'), self.d33)

    def test_record_added_columns_attributes_new_columns(self):
        from diive.flux.postprocessingchain.levels._rerun import record_added_columns
        pre = list(self.d2.fpc_df.columns)
        recorded = record_added_columns(self.d31, 'L3.1', pre)
        expected = [c for c in self.d31.fpc_df.columns if c not in set(pre)]
        self.assertEqual(recorded['L3.1'], expected)
        self.assertTrue(expected, "L3.1 should add at least one column")
        # Existing entries are carried through untouched.
        self.assertEqual(recorded['L2'], list(self.d31.added_columns['L2']))


class TestLevel42DaytimeOneFluxSharedRanges(unittest.TestCase):
    """L4.2 daytime ONEFlux shares the days removed after a failed fit between
    USTAR scenarios, as ONEFlux shares its error file between u* percentiles."""

    @classmethod
    def setUpClass(cls):
        import matplotlib
        matplotlib.use('Agg')
        from diive.configs.exampledata import load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN
        from diive.flux.postprocessingchain import (
            init_flux_data, run_level2, run_level31, make_level32_detector,
            run_level32, run_level33_constant_ustar)

        df, _ = load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN()
        df = df.drop(columns=[c for c in ('SW_IN_POT', 'DAYTIME', 'NIGHTTIME')
                              if c in df.columns])
        df['TA_F'] = df['TA_1_1_1'].bfill()
        df['SW_IN_F'] = df['SW_IN_1_1_1'].bfill()
        df['VPD_F'] = df['VPD_EP'].bfill().multiply(0.1)  # hPa -> kPa
        data = init_flux_data(
            df=df, fluxcol='FC', site_lat=46.583056, site_lon=9.790639,
            utc_offset=1, nighttime_threshold=20,
            daytime_accept_qcf_below=2, nighttime_accept_qcf_below=2)
        data = run_level2(data, ssitc={'apply': True, 'setflag_timeperiod': None})
        data = run_level31(data, gapfill_storage_term=True)
        data, sod = make_level32_detector(data)
        sod.flag_outliers_abslim_test(minval=-50, maxval=50, showplot=False,
                                      verbose=False)
        sod.addflag()
        data = run_level32(data, outlier_detector=sod)
        cls.d33 = run_level33_constant_ustar(
            data, thresholds=[0.1, 0.3], threshold_labels=['CUT_16', 'CUT_84'],
            showplot=False, verbose=False)

    def test_broken_fit_in_one_scenario_removes_the_range_in_all(self):
        # The fit breaks only in the second scenario. The first one must be
        # partitioned again with that range removed, and both must report it.
        from unittest import mock
        import numpy as np
        from diive.flux.partitioning import daytime_oneflux as mod
        from diive.flux.postprocessingchain import run_level42_daytime_oneflux

        nee = self.d33.levels.filteredseries_level33_qcf
        n_measured = {s: int(nee[s].notna().sum()) for s in ('CUT_16', 'CUT_84')}
        self.assertNotEqual(n_measured['CUT_16'], n_measured['CUT_84'])
        rng = (190, 202)
        cols = ['RECO_DT_OF', 'GPP_DT_OF', 'SE_GPP_DT_OF', 'ALPHA_DT_OF',
                'BETA_DT_OF', 'K_DT_OF', 'RREF_DT_OF', 'E0_DT_OF']
        calls = []

        def fake(**kw):
            calls.append((kw['nee'], kw['julday']))
            if len(calls) > 10:  # a range that removes nothing would loop forever
                raise AssertionError("partitioning did not settle")
            if int((kw['nee'] > mod.NAN_TEST).sum()) == n_measured['CUT_84']:
                e = mod._BrokenWindow('HLRC_LloydVPD')
                e.day_range = rng
                raise e
            return {c: np.full(kw['nee'].size, np.nan) for c in cols}

        with mock.patch.object(mod, '_partition_one_year', side_effect=fake):
            out = run_level42_daytime_oneflux(
                self.d33, ta='TA_1_1_1', sw_in='SW_IN_1_1_1', ta_f='TA_F',
                sw_in_f='SW_IN_F', vpd_f='VPD_F', verbose=0)

        parts = out.levels.level42_dt_of
        self.assertEqual(set(parts), {'CUT_16', 'CUT_84'})
        for scen in parts:
            self.assertEqual(parts[scen].removed_days, {2021: [rng]})
        # CUT_16, CUT_84 (breaks), CUT_84 again with the range removed, then
        # CUT_16 again in the final sweep.
        self.assertEqual(len(calls), 4)
        first, julday = calls[0]
        rerun = calls[3][0]
        self.assertFalse(np.array_equal(first, rerun))
        np.testing.assert_array_equal(rerun, mod._remove_days(first, julday, [rng]))
        for scen in parts:
            self.assertIn(f'GPP_DT_OF_{scen}', out.fpc_df.columns)


class TestLevel42Partitioning(unittest.TestCase):
    """run_level42_partitioning selects a variant with method/mode and equals
    the matching per-variant function. FluxConfig does the same with
    partition_method / partition_mode."""

    @classmethod
    def setUpClass(cls):
        import matplotlib
        matplotlib.use('Agg')
        import warnings
        from diive.configs.exampledata import load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN
        from diive.flux.postprocessingchain import (
            init_flux_data, run_level2, run_level31, make_level32_detector,
            run_level32, run_level33_constant_ustar, run_level41_mds)

        df, _ = load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN()
        df = df.drop(columns=[c for c in ('SW_IN_POT', 'DAYTIME', 'NIGHTTIME')
                              if c in df.columns])
        df['TA_F'] = df['TA_1_1_1'].bfill()
        df['SW_IN_F'] = df['SW_IN_1_1_1'].bfill()
        df['VPD_F'] = df['VPD_EP'].bfill().multiply(0.1)  # hPa -> kPa
        cls.data0 = init_flux_data(df=df, fluxcol='FC', site_lat=46.583056,
                                   site_lon=9.790639, utc_offset=1)
        data = run_level2(cls.data0, ssitc={'apply': True, 'setflag_timeperiod': None})
        data = run_level31(data, gapfill_storage_term=True)
        data, sod = make_level32_detector(data)
        sod.flag_outliers_abslim_test(minval=-50, maxval=50, showplot=False,
                                      verbose=False)
        sod.addflag()
        data = run_level32(data, outlier_detector=sod)
        data = run_level33_constant_ustar(
            data, thresholds=[0.1], threshold_labels=['CUT_50'],
            showplot=False, verbose=False)
        cls.d33 = data
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            cls.d41 = run_level41_mds(data, swin='SW_IN_1_1_1', ta='TA_1_1_1',
                                      vpd='VPD_F')
        cls.drivers = dict(ta='TA_1_1_1', sw_in='SW_IN_1_1_1', ta_f='TA_F',
                           sw_in_f='SW_IN_F', vpd_f='VPD_F')

    def test_equals_per_variant_function(self):
        import warnings
        import pandas as pd
        from diive.flux.postprocessingchain import (
            run_level42_partitioning, run_level42_nighttime_oneflux,
            run_level42_nighttime_reddyproc, run_level42_daytime_oneflux,
            run_level42_daytime_reddyproc, run_level42_nighttime_diive,
            run_level42_daytime_diive)
        d = self.drivers
        cases = {
            ('nighttime', 'oneflux'): ('nt_of', lambda data: run_level42_nighttime_oneflux(
                data, ta=d['ta'], sw_in=d['sw_in'], ta_f=d['ta_f'], verbose=0)),
            ('nighttime', 'reddyproc'): ('nt_rp', lambda data: run_level42_nighttime_reddyproc(
                data, ta=d['ta'], sw_in=d['sw_in'], ta_f=d['ta_f'], verbose=0)),
            ('daytime', 'oneflux'): ('dt_of', lambda data: run_level42_daytime_oneflux(
                data, ta=d['ta'], sw_in=d['sw_in'], ta_f=d['ta_f'],
                sw_in_f=d['sw_in_f'], vpd_f=d['vpd_f'], verbose=0)),
            ('daytime', 'reddyproc'): ('dt_rp', lambda data: run_level42_daytime_reddyproc(
                data, ta_f=d['ta_f'], vpd_f=d['vpd_f'], sw_in_f=d['sw_in_f'], verbose=0)),
            ('nighttime', 'diive'): ('nt_dv', lambda data: run_level42_nighttime_diive(
                data, ta=d['ta'], sw_in=d['sw_in'], ta_f=d['ta_f'], verbose=0)),
            ('daytime', 'diive'): ('dt_dv', lambda data: run_level42_daytime_diive(
                data, ta=d['ta'], sw_in=d['sw_in'], ta_f=d['ta_f'],
                sw_in_f=d['sw_in_f'], vpd_f=d['vpd_f'], verbose=0)),
        }
        for (method, mode), (variant, direct_fn) in cases.items():
            with self.subTest(method=method, mode=mode), warnings.catch_warnings():
                warnings.simplefilter('ignore')
                # All drivers are passed: those a variant does not use are ignored.
                out = run_level42_partitioning(self.d41, method=method, mode=mode,
                                               verbose=0, **d)
                ref = direct_fn(self.d41)
                self.assertEqual(set(out.levels.level42_variants()), {variant})
                pd.testing.assert_frame_equal(out.fpc_df, ref.fpc_df, check_exact=True)
                self.assertEqual(out.partitioned_cols(), ref.partitioned_cols())

    def test_diive_variants_add_up_with_oneflux(self):
        # mode='diive' writes its own columns next to the ONEFlux ones: the
        # nighttime numbers are ONEFlux's, the daytime ones too wherever
        # ONEFlux gives a number (the fix only fills 0/0 in the dark).
        import warnings
        import numpy as np
        from diive.flux.postprocessingchain import run_level42_partitioning
        out = self.d41
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            for method in ('nighttime', 'daytime'):
                for mode in ('oneflux', 'diive'):
                    out = run_level42_partitioning(out, method=method, mode=mode,
                                                   verbose=0, **self.drivers)
        self.assertEqual(set(out.levels.level42_variants()),
                         {'nt_of', 'dt_of', 'nt_dv', 'dt_dv'})
        df = out.fpc_df
        for tag in ('NT', 'DT'):
            for prod in ('RECO', 'GPP'):
                of, dvc = df[f'{prod}_{tag}_OF_CUT_50'], df[f'{prod}_{tag}_DV_CUT_50']
                ok = of.notna()
                self.assertGreater(ok.sum(), 0)
                np.testing.assert_array_equal(of[ok].to_numpy(), dvc[ok].to_numpy())
                if (tag, prod) != ('DT', 'GPP'):
                    self.assertTrue(dvc[~ok].isna().all())
        self.assertEqual(out._column_level('GPP_DT_DV_CUT_50'), 'L4.2')
        self.assertIn('dt_dv', out.partitioned_cols())
        # A re-run of the diive variant leaves the ONEFlux columns alone.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            again = run_level42_partitioning(out, method='daytime', mode='diive',
                                             verbose=0, **self.drivers)
        self.assertEqual(list(again.fpc_df.columns), list(out.fpc_df.columns))

    def _daytime_oneflux_nee_f_first(self, data, **kw):
        """Run L4.2 daytime ONEFlux with the year's partitioning stubbed out and
        return the gap-filled NEE of the first record that reached it."""
        from unittest import mock
        import numpy as np
        from diive.flux.partitioning import daytime_oneflux as mod
        from diive.flux.postprocessingchain import run_level42_daytime_oneflux
        cols = ['RECO_DT_OF', 'GPP_DT_OF', 'SE_GPP_DT_OF', 'ALPHA_DT_OF',
                'BETA_DT_OF', 'K_DT_OF', 'RREF_DT_OF', 'E0_DT_OF']
        seen = []

        def fake(**k):
            seen.append(k['nee_f_first'])
            return {c: np.full(k['nee'].size, np.nan) for c in cols}

        with mock.patch.object(mod, '_partition_one_year', side_effect=fake):
            run_level42_daytime_oneflux(data, verbose=0, **self.drivers, **kw)
        return seen[0]

    def test_daytime_oneflux_passes_the_l41_gapfilled_nee(self):
        # ONEFlux reads the gap-filled NEE of the year's first record for
        # windows without measured nighttime NEE (L215). L4.2 passes the L4.1
        # gap-filled NEE of the scenario on, and nothing when L4.1 did not run
        # or gapfill_method=None.
        import numpy as np
        col = self.d41.gapfilled_cols()['mds']['CUT_50']
        gf = self.d41.fpc_df[col]
        expected = np.float32(gf[gf.index.year == gf.index.year[0]].iloc[0])
        self.assertEqual(self._daytime_oneflux_nee_f_first(self.d41), expected)
        self.assertIsNone(self._daytime_oneflux_nee_f_first(self.d41, gapfill_method=None))
        self.assertIsNone(self._daytime_oneflux_nee_f_first(self.d33))
        with self.assertRaisesRegex(ValueError, 'gapfill_method'):
            self._daytime_oneflux_nee_f_first(self.d41, gapfill_method='rfx')

    def test_default_mode_is_diive(self):
        import warnings
        from diive.flux.postprocessingchain import FluxConfig, run_level42_partitioning
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            out = run_level42_partitioning(self.d41, method='daytime', verbose=0,
                                           **self.drivers)
        self.assertEqual(set(out.levels.level42_variants()), {'dt_dv'})
        self.assertEqual(FluxConfig(fluxcol='FC').partition_mode, 'diive')

    def test_missing_driver_and_invalid_values(self):
        from diive.flux.postprocessingchain import run_level42_partitioning
        with self.assertRaisesRegex(ValueError, r'Missing: vpd_f, sw_in_f\.'):
            run_level42_partitioning(self.d41, method='daytime', mode='reddyproc',
                                     ta_f='TA_F')
        with self.assertRaisesRegex(ValueError, 'mode'):
            run_level42_partitioning(self.d41, method='daytime', mode='fluxnet',
                                     **self.drivers)
        with self.assertRaisesRegex(ValueError, 'method'):
            run_level42_partitioning(self.d41, method='night', **self.drivers)

    def _config(self, **kw):
        from diive.flux.postprocessingchain import FluxConfig
        return FluxConfig(
            fluxcol='FC', ustar_thresholds=[0.1], ustar_labels=['CUT_50'],
            level2_test_settings={'ssitc': {'apply': True, 'setflag_timeperiod': None}},
            gapfill_main='mds', gapfill_rf=False, gapfill_xgb=False, gapfill_mds=True,
            mds_swin='SW_IN_1_1_1', mds_ta='TA_1_1_1', mds_vpd='VPD_F', **kw)

    def test_run_chain_daytime_oneflux_gets_the_l41_gapfilled_nee(self):
        # run_chain passes partition_gapfill_method on to daytime ONEFlux, so
        # its MDS gap-filled NEE reaches the partitioning (L215).
        import warnings
        from unittest import mock
        import numpy as np
        from diive.flux.partitioning import daytime_oneflux as mod
        from diive.flux.postprocessingchain import run_chain
        cols = ['RECO_DT_OF', 'GPP_DT_OF', 'SE_GPP_DT_OF', 'ALPHA_DT_OF',
                'BETA_DT_OF', 'K_DT_OF', 'RREF_DT_OF', 'E0_DT_OF']
        seen = []

        def fake(**k):
            seen.append(k['nee_f_first'])
            return {c: np.full(k['nee'].size, np.nan) for c in cols}

        cfg = self._config(partition_method='daytime', partition_mode='oneflux',
                           partition_ta='TA_1_1_1',
                           partition_sw_in='SW_IN_1_1_1', partition_ta_f='TA_F',
                           partition_sw_in_f='SW_IN_F', partition_vpd_f='VPD_F')
        with warnings.catch_warnings(), \
                mock.patch.object(mod, '_partition_one_year', side_effect=fake):
            warnings.simplefilter('ignore')
            out = run_chain(self.data0, cfg)
        col = out.gapfilled_cols()['mds']['CUT_50']
        gf = out.fpc_df[col]
        self.assertEqual(seen[0], np.float32(gf[gf.index.year == gf.index.year[0]].iloc[0]))

    def test_run_chain_partition_method_mode(self):
        import warnings
        from diive.flux.postprocessingchain import run_chain
        # The flag selects the same variant as method/mode, so it runs once.
        cfg = self._config(partition_method='daytime', partition_mode='reddyproc',
                           partition_daytime_reddyproc=True,
                           partition_ta_f='TA_F', partition_sw_in_f='SW_IN_F',
                           partition_vpd_f='VPD_F')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            out = run_chain(self.data0, cfg)
        self.assertEqual(set(out.levels.level42_variants()), {'dt_rp'})
        self.assertIn('GPP_DT_RP_CUT_50', out.fpc_df.columns)
        self.assertEqual(out.level_ids.count('L4.2'), 1)

    def test_run_chain_partition_mode_diive(self):
        import warnings
        from diive.flux.postprocessingchain import run_chain
        cfg = self._config(partition_method='nighttime', partition_mode='diive',
                           partition_ta='TA_1_1_1', partition_sw_in='SW_IN_1_1_1',
                           partition_ta_f='TA_F')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            out = run_chain(self.data0, cfg)
        self.assertEqual(set(out.levels.level42_variants()), {'nt_dv'})
        self.assertIn('GPP_NT_DV_CUT_50', out.fpc_df.columns)
        # The nighttime diive variant needs the L4.1 gap-filled NEE too.
        with self.assertRaisesRegex(ValueError, 'gapfill_rf=True'):
            run_chain(self.data0, self._config(
                partition_nighttime_diive=True, partition_gapfill_method='rf',
                partition_ta='TA_1_1_1', partition_sw_in='SW_IN_1_1_1',
                partition_ta_f='TA_F'))

    def test_run_chain_partition_validation(self):
        from diive.flux.postprocessingchain import run_chain
        with self.assertRaisesRegex(ValueError, 'partition_mode'):
            run_chain(self.data0, self._config(partition_method='daytime',
                                               partition_mode='fluxnet'))
        with self.assertRaisesRegex(ValueError, 'partition_method'):
            run_chain(self.data0, self._config(partition_method='night'))
        # A missing driver is reported with the method/mode that needs it.
        with self.assertRaisesRegex(ValueError,
                                    "partition_sw_in_f .partition_method='daytime'"):
            run_chain(self.data0, self._config(partition_method='daytime',
                                               partition_ta='TA_1_1_1',
                                               partition_sw_in='SW_IN_1_1_1',
                                               partition_ta_f='TA_F',
                                               partition_vpd_f='VPD_F'))


class TestChainReports(unittest.TestCase):
    """Reporting over a finished chain (diive/flux/postprocessingchain/reports.py)."""

    @classmethod
    def setUpClass(cls):
        import matplotlib
        matplotlib.use('Agg')
        from diive.configs.exampledata import load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN
        from diive.flux.postprocessingchain import (
            FluxConfig, init_flux_data, run_chain,
        )
        df, _ = load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN()
        df = df.drop(columns=[c for c in ('SW_IN_POT', 'DAYTIME', 'NIGHTTIME') if c in df.columns])
        df['TA_1_1_1'] = df['TA_1_1_1'].bfill()
        df['SW_IN_1_1_1'] = df['SW_IN_1_1_1'].bfill()
        df['VPD_kPa'] = df['VPD_EP'].bfill().multiply(0.1)
        data = init_flux_data(df=df, fluxcol='FC',
                              site_lat=46.583056, site_lon=9.790639, utc_offset=1)
        cfg = FluxConfig(
            fluxcol='FC',
            ustar_thresholds=[0.1], ustar_labels=['CUT_50'],
            outlier_sigma_daytime=5.5, outlier_sigma_nighttime=5.5,
            level2_test_settings={'ssitc': {'apply': True, 'setflag_timeperiod': None}},
            # MDS only: it needs no model training, so the whole class stays fast.
            gapfill_main='mds', gapfill_rf=False, gapfill_xgb=False, gapfill_mds=True,
            mds_swin='SW_IN_1_1_1', mds_ta='TA_1_1_1', mds_vpd='VPD_kPa',
        )
        cls.data = run_chain(data, cfg)

    @staticmethod
    def _capture(fn, *args, **kwargs) -> str:
        """Run fn and return what it printed to the shared console."""
        from diive.core.utils.console import console
        with console.capture() as cap:
            fn(*args, **kwargs)
        return cap.get()

    def test_nongapfilled_cols_mirrors_gapfilled_cols(self):
        gf = self.data.gapfilled_cols()
        ngf = self.data.nongapfilled_cols()
        self.assertEqual(set(gf.keys()), set(ngf.keys()))
        for method in gf:
            self.assertEqual(set(gf[method].keys()), set(ngf[method].keys()))
        target = ngf['mds']['CUT_50']
        self.assertIn(target, self.data.fpc_df.columns)
        # The target is the measured series, not the gap-filled one.
        self.assertNotEqual(target, gf['mds']['CUT_50'])

    def test_merged_df_adds_columns_without_overwriting_input(self):
        merged = self.data.merged_df(verbose=0)
        full = self.data.full_df
        self.assertEqual(len(merged), len(full))
        # Every input column survives unchanged.
        for c in full.columns:
            self.assertIn(c, merged.columns)
        pd_testing_equal = merged[full.columns.tolist()].equals(full)
        self.assertTrue(pd_testing_equal)
        # The gap-filled column came along.
        self.assertIn(self.data.gapfilled_cols()['mds']['CUT_50'], merged.columns)

    def test_merged_df_reports_the_added_columns(self):
        out = self._capture(self.data.merged_df)
        self.assertIn("New variables from the flux post-processing chain", out)
        self.assertIn("only new variables added", out)

    def test_gapfilled_variables_holds_both_sides(self):
        from diive.flux.postprocessingchain import gapfilled_variables
        df = gapfilled_variables(self.data)
        self.assertIn(self.data.gapfilled_cols()['mds']['CUT_50'], df.columns)
        self.assertIn(self.data.nongapfilled_cols()['mds']['CUT_50'], df.columns)
        # A copy, not a view into fpc_df.
        self.assertIsNot(df, self.data.fpc_df)

    def test_report_gapfilling_variables_names_target_and_output(self):
        from diive.flux.postprocessingchain import report_gapfilling_variables
        out = self._capture(report_gapfilling_variables, self.data)
        self.assertIn(self.data.nongapfilled_cols()['mds']['CUT_50'], out)
        self.assertIn(self.data.gapfilled_cols()['mds']['CUT_50'], out)
        self.assertIn('MDS', out)

    def test_ml_only_reports_say_so_for_mds_instead_of_raising(self):
        """MDS has no train/test split, no year pools and no SHAP importances.

        The long-term gap-fillers expose those as properties that *raise* when
        unset, so a plain hasattr() guard would let the exception through.
        """
        from diive.flux.postprocessingchain import (
            report_gapfilling_feature_importances,
            report_gapfilling_poolyears,
            report_traintest_details,
            report_traintest_model_scores,
        )
        for fn in (report_traintest_model_scores, report_traintest_details,
                   report_gapfilling_feature_importances, report_gapfilling_poolyears):
            out = self._capture(fn, self.data)
            self.assertIn('MDS', out, msg=f"{fn.__name__} said nothing about MDS")

    def test_report_annual_sums_matches_the_gap_filled_series(self):
        from diive.flux.postprocessingchain import report_annual_sums
        gain = 12.011 * 1e-6 * 1800
        out = self._capture(report_annual_sums, self.data, gain=gain, units='gC m-2')
        sums = report_annual_sums(self.data, gain=gain, verbose=0)
        col = self.data.gapfilled_cols()['mds']['CUT_50']
        series = self.data.fpc_df[col]
        expected = series.multiply(gain).groupby(series.index.year).sum(min_count=1)
        self.assertTrue(sums[col].equals(expected))
        self.assertIn('Annual sums (gC m-2)', out)
        self.assertIn(f"{expected.iloc[0]:,.0f}", out)

    def test_merged_df_summary_counts_columns_per_level(self):
        out = self._capture(self.data.merged_df)
        new_cols = [c for c in self.data.fpc_df.columns if c not in self.data.full_df.columns]
        self.assertIn(f"chain: {len(new_cols)} (", out)
        self.assertIn('L4.1: ', out)
        # The full column list is a debug detail, not part of the default output.
        self.assertNotIn(self.data.gapfilled_cols()['mds']['CUT_50'], out)

    def test_report_gapfilling_model_scores_prints_a_table(self):
        from diive.flux.postprocessingchain import report_gapfilling_model_scores
        out = self._capture(report_gapfilling_model_scores, self.data)
        self.assertIn('MDS', out)
        # MDS in mode='diive' leaves each record out of its own prediction.
        self.assertIn('without using it', out)

    def test_report_writes_csv_when_outpath_given(self):
        import tempfile
        from pathlib import Path
        from diive.flux.postprocessingchain import report_gapfilling_model_scores
        with tempfile.TemporaryDirectory() as tmp:
            report_gapfilling_model_scores(self.data, outpath=tmp)
            written = list(Path(tmp).glob('*.csv'))
            self.assertTrue(written, "no CSV written")
            self.assertIn('CUT_50', written[0].name)

    def test_plot_gapfilled_cumulative_over_the_whole_record(self):
        import matplotlib.pyplot as plt
        from diive.flux.postprocessingchain import plot_gapfilled_cumulative
        before = len(plt.get_fignums())
        plot_gapfilled_cumulative(self.data, gain=12.011 * 1e-6 * 1800, units='gC m-2',
                                  per_year=False, showplot=False)
        self.assertGreater(len(plt.get_fignums()), before)
        plt.close('all')

    def test_plot_mds_gapfilling_qualities_runs(self):
        import matplotlib.pyplot as plt
        from diive.flux.postprocessingchain import plot_mds_gapfilling_qualities
        plot_mds_gapfilling_qualities(self.data)
        plt.close('all')

    def test_quality_classes_split_the_records(self):
        """QCF 0 lies inside the used records, and used and rejected never share a record."""
        from diive.flux.postprocessingchain.reports import _quality_classes
        q = _quality_classes(self.data, 'CUT_50')
        self.assertTrue((q['best'].notna() <= q['used'].notna()).all())
        self.assertFalse((q['used'].notna() & q['rejected'].notna()).any())
        self.assertEqual(int(q['qcf1'].count()), int(q['used'].count() - q['best'].count()))

    def test_quality_plots_draw_one_figure_each(self):
        import matplotlib.pyplot as plt
        from diive.flux.postprocessingchain import (plot_nighttime_negatives, plot_quality_heatmaps,
                                                    plot_quality_timeseries)
        for fn in (plot_quality_heatmaps, plot_quality_timeseries, plot_nighttime_negatives):
            plt.close('all')
            fn(self.data, showplot=False)
            self.assertEqual(len(plt.get_fignums()), 1, msg=fn.__name__)
        plt.close('all')

    def test_report_nighttime_negatives_counts_below_the_limit(self):
        from diive.flux.postprocessingchain import report_nighttime_negatives
        table = report_nighttime_negatives(self.data, z_values=(1.96,), verbose=0)
        used = self.data.levels.filteredseries_level33_qcf['CUT_50']
        night = self.data.fpc_df['NIGHTTIME'] == 1
        nee = used[night].dropna()
        sigma = self.data.full_df['FC_RANDUNC_HF'].reindex(nee.index)
        keep = sigma.notna() & (sigma > 0)
        expected = int((nee[keep] / sigma[keep] < -1.96).sum())
        self.assertEqual(int(table.loc[0, 'records']), expected)
        self.assertEqual(int(table.loc[0, 'night records']), int(keep.sum()))

    def test_gapfilling_input_counts_add_up(self):
        from diive.flux.postprocessingchain import report_gapfilling_input
        out = report_gapfilling_input(self.data, verbose=0)
        self.assertEqual(list(out.index), list(self.data.levels.filteredseries_level33_qcf))
        for scenario, row in out.iterrows():
            self.assertEqual(row['removed by tests and outliers'] + row['removed by USTAR']
                             + row['used for gap-filling'], row['measured'])
            self.assertEqual(row['QCF 0'] + row['QCF 1'], row['used for gap-filling'])
            self.assertEqual(row['used by day'] + row['used by night'], row['used for gap-filling'])
            used = self.data.levels.filteredseries_level33_qcf[scenario]
            self.assertEqual(row['used for gap-filling'], int(used.count()))
            self.assertEqual(row['QCF 0'], int(self.data.levels.filteredseries_level33_hq[scenario].count()))

    def test_report_gaps(self):
        from diive.flux.postprocessingchain import report_gaps
        out = report_gaps(self.data, verbose=0)
        used = self.data.levels.filteredseries_level33_qcf['CUT_50']
        self.assertAlmostEqual(out.loc['CUT_50', 'missing %'], round(100 * used.isna().mean(), 1))
        self.assertGreater(out.loc['CUT_50', 'gaps'], 0)

    def test_plot_gapfilling_input_draws_two_rows(self):
        import matplotlib.pyplot as plt
        from diive.flux.postprocessingchain import plot_gapfilling_input
        try:
            plot_gapfilling_input(self.data, units='umol m-2 s-1', showplot=False)
            fig = plt.gcf()
            panels = [ax for ax in fig.axes if ax.images]
            self.assertEqual(len(panels), 2 * len(self.data.levels.filteredseries_level33_qcf))
        finally:
            plt.close('all')

    def test_plot_gapfilling_input_timeseries_draws_two_rows(self):
        import matplotlib.pyplot as plt
        from diive.flux.postprocessingchain import plot_gapfilling_input_timeseries
        try:
            plot_gapfilling_input_timeseries(self.data, units='umol m-2 s-1', showplot=False)
            fig = plt.gcf()
            panels = [ax for ax in fig.axes if ax.lines]
            self.assertEqual(len(panels), 2 * len(self.data.levels.filteredseries_level33_qcf))
        finally:
            plt.close('all')

    def test_nighttime_uncertainty_gives_four_uncertainties(self):
        from diive.flux.postprocessingchain import make_level32_detector, nighttime_uncertainty
        data, sod = make_level32_detector(self.data)
        sigma = nighttime_uncertainty(data, sod, randunc_col='FC_RANDUNC_HF', ta='TA_1_1_1',
                                      vpd='VPD_kPa', swin='SW_IN_1_1_1', verbose=0)
        self.assertEqual(list(sigma.columns), ['FS', 'PAS20', 'MAX', 'POOLED'])
        both = sigma.dropna()
        self.assertGreater(len(both), 0)
        self.assertTrue((both['MAX'] >= both['FS']).all() and (both['MAX'] >= both['PAS20']).all())
        # Only records with a value get an uncertainty.
        self.assertFalse(sigma['FS'][sod.series_hires_cleaned.isna()].notna().any())

    def test_nighttime_uncertainty_falls_back_where_fs_is_missing(self):
        from dataclasses import replace
        import pandas as pd
        from diive.flux.postprocessingchain import make_level32_detector, nighttime_uncertainty
        full = self.data.full_df.copy()
        full.iloc[:500, full.columns.get_loc('FC_RANDUNC_HF')] = float('nan')
        data, sod = make_level32_detector(replace(self.data, full_df=full))
        sigma = nighttime_uncertainty(data, sod, randunc_col='FC_RANDUNC_HF', ta='TA_1_1_1',
                                      vpd='VPD_kPa', swin='SW_IN_1_1_1', verbose=0)
        no_fs = sigma['FS'].isna() & sigma['PAS20'].notna()
        self.assertGreater(int(no_fs.sum()), 0)
        pd.testing.assert_series_equal(sigma.loc[no_fs, 'MAX'], sigma.loc[no_fs, 'PAS20'],
                                       check_names=False)

    def test_pooled_night_spread_is_not_widened_by_a_few_bad_values(self):
        """POOLED: robust spread of all night values within 15 days, at night records only. A few
        bad night values barely change it, so they fall far below -4 times it."""
        from dataclasses import replace
        import numpy as np
        import pandas as pd
        from diive.flux.postprocessingchain import make_level32_detector, nighttime_uncertainty
        args = dict(randunc_col='FC_RANDUNC_HF', ta='TA_1_1_1', vpd='VPD_kPa', swin='SW_IN_1_1_1',
                    verbose=0)
        data, sod = make_level32_detector(self.data)
        clean = nighttime_uncertainty(data, sod, **args)['POOLED']
        # Night as in the negative-nighttime test: the chain's NIGHTTIME flag (L424).
        series = sod.series_hires_cleaned
        night = data.fpc_df['NIGHTTIME'].reindex(series.index) == 1
        self.assertFalse(clean[~night].notna().any())
        # 1.4826 x MAD of the night values within 15 days, at records across the year (L424).
        values = series[night & series.notna()]
        for t in values.index[[100, len(values) // 3, len(values) // 2, -100]]:
            window = values[t - pd.Timedelta(days=15):t + pd.Timedelta(days=15)]
            expected = 1.4826 * np.median(np.abs(window - window.median()))
            self.assertAlmostEqual(float(clean[t]), float(expected), places=9)

        bad = values.index[len(values) // 2: len(values) // 2 + 3]
        df = self.data.fpc_df.copy()
        df.loc[bad, sod.series_hires_cleaned.name] = -40.0
        data_bad, sod_bad = make_level32_detector(replace(self.data, fpc_df=df))
        pooled = nighttime_uncertainty(data_bad, sod_bad, **args)['POOLED']
        self.assertLess(float((pooled[bad] / clean[bad]).max()), 1.2)
        self.assertTrue((-40.0 < -4 * pooled[bad]).all())


class TestLevel41SharedFeatures(unittest.TestCase):
    """With reduce_features, all USTAR scenarios use the features any of them selected."""

    @classmethod
    def setUpClass(cls):
        import matplotlib
        matplotlib.use('Agg')
        from diive.flux.postprocessingchain import (
            init_flux_data, run_level2, run_level31, make_level32_detector,
            run_level32, run_level33_constant_ustar)
        df = _eddypro_input()
        data = init_flux_data(df=df, fluxcol='FC', site_lat=46.583056, site_lon=9.790639, utc_offset=1)
        data = run_level2(data, ssitc={'apply': True, 'setflag_timeperiod': None})
        data = run_level31(data, gapfill_storage_term=True)
        data, sod = make_level32_detector(data)
        sod.flag_outliers_abslim_test(minval=-50, maxval=50, showplot=False, verbose=False)
        sod.addflag()
        data = run_level32(data, outlier_detector=sod)
        cls.data = run_level33_constant_ustar(data, thresholds=[0.1, 0.2],
                                              threshold_labels=['CUT_16', 'CUT_84'],
                                              showplot=False, verbose=False)

    def _run(self, shared):
        import pandas as pd
        from diive.flux.postprocessingchain.levels.level41 import _run_level41_ml
        selections = iter([['a'], ['b']])
        made = []

        class Engineer:
            def fit_transform(self, df):
                return pd.DataFrame({'a': 1.0, 'b': 2.0}, index=df.index)

        class Model:
            def __init__(self, input_df, target_col, verbose=0, test_records=None, **kw):
                self.input_df, self.target_col, self.used = input_df, target_col, None
                # Long-term models expose the test records they hold out (L412).
                self.test_records_ = test_records if test_records is not None else frozenset()
                made.append(self)

            def create_yearpools(self):
                pass

            def initialize_yearly_models(self):
                pass

            def reduce_features_across_years(self):
                self.features_reduced_across_years = next(selections)

            def use_features(self, features):
                self.used = list(features)

            def fillgaps(self):
                name = f'{self.target_col}_gfFAKE'
                self.gapfilled_ = self.input_df[self.target_col].fillna(0).rename(name)
                self.gapfilling_df_ = pd.DataFrame({
                    name: self.gapfilled_,
                    f'FLAG_{name}_ISFILLED': self.input_df[self.target_col].isna().astype(int)})

        _run_level41_ml(self.data, model_factory=Model, features=['TA_1_1_1'], engineer=Engineer(),
                        reduce_features=True, verbose=0, model_kwargs={}, results_attr='level41_xgb',
                        shared_features=shared)
        return made

    def test_scenarios_share_the_union_of_their_features(self):
        made = self._run(shared=True)
        self.assertEqual(len(made), 2)
        self.assertEqual([m.used for m in made], [['a', 'b'], ['a', 'b']])

    def test_each_scenario_keeps_its_own_selection_when_not_shared(self):
        made = self._run(shared=False)
        self.assertEqual([m.used for m in made], [None, None])


def _eddypro_input():
    """EddyPro example data without the columns init_flux_data computes."""
    from diive.configs.exampledata import load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN
    df, _ = load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN()
    df = df.drop(columns=[c for c in ('SW_IN_POT', 'DAYTIME', 'NIGHTTIME') if c in df.columns])
    df['TA_1_1_1'] = df['TA_1_1_1'].bfill()
    df['SW_IN_1_1_1'] = df['SW_IN_1_1_1'].bfill()
    df['VPD_kPa'] = df['VPD_EP'].bfill().multiply(0.1)  # hPa -> kPa for MDS
    return df


class TestInitIrregularIndex(unittest.TestCase):
    """init_flux_data puts data with missing timestamps on a regular grid (L332)."""

    def test_chain_runs_on_data_with_missing_timestamps(self):
        import pandas as pd
        from diive.flux.postprocessingchain import FluxConfig, init_flux_data, run_chain

        df = _eddypro_input()
        dropped = df.index[500:510]
        df = df.drop(index=dropped)
        self.assertIsNone(df.index.freq)
        df_before = df.copy()

        data = init_flux_data(df=df, fluxcol='FC',
                              site_lat=46.583056, site_lon=9.790639, utc_offset=1)
        # The caller's frame is not changed
        pd.testing.assert_frame_equal(df, df_before)
        self.assertIsNone(df.index.freq)
        # The missing timestamps are back, as empty records
        self.assertEqual(len(data.fpc_df), len(df) + len(dropped))
        self.assertTrue(data.fpc_df.loc[dropped, 'FC'].isna().all())
        self.assertTrue(data.full_df.loc[dropped, 'TA_1_1_1'].isna().all())
        self.assertIsNotNone(data.fpc_df.index.freq)

        cfg = FluxConfig(
            fluxcol='FC',
            ustar_thresholds=[0.1], ustar_labels=['CUT_50'],
            outlier_sigma_daytime=5.5, outlier_sigma_nighttime=5.5,
            level2_test_settings={'ssitc': {'apply': True, 'setflag_timeperiod': None}},
            gapfill_main='mds', gapfill_rf=False, gapfill_xgb=False, gapfill_mds=True,
            mds_swin='SW_IN_1_1_1', mds_ta='TA_1_1_1', mds_vpd='VPD_kPa',
        )
        out = run_chain(data, cfg)
        for lvl in ('L2', 'L3.1', 'L3.2', 'L3.3', 'L4.1'):
            self.assertIn(lvl, out.level_ids)
        self.assertTrue(out.levels.filteredseries_level32_qcf.loc[dropped].isna().all())
        self.assertIn(out.gapfilled_cols()['mds']['CUT_50'], out.fpc_df.columns)

    def test_undetectable_frequency_raises_a_clear_error(self):
        import numpy as np
        import pandas as pd
        from diive.flux.postprocessingchain import init_flux_data

        # Time steps between 1 and 300 minutes, no step dominates
        steps = np.random.default_rng(1).integers(1, 300, size=200)
        ix = pd.DatetimeIndex(pd.Timestamp('2024-01-01')
                              + pd.to_timedelta(np.cumsum(steps), unit='min'),
                              name='TIMESTAMP_MIDDLE')
        df = pd.DataFrame({'FC': 1.0, 'USTAR': 0.3}, index=ix)
        with self.assertRaises(ValueError) as ctx:
            init_flux_data(df=df, fluxcol='FC',
                           site_lat=46.583056, site_lon=9.790639, utc_offset=1)
        self.assertIn('time resolution', str(ctx.exception))
        self.assertIn("asfreq", str(ctx.exception))


class TestInitTimestampConvention(unittest.TestCase):
    """init_flux_data moves a START or END index to TIMESTAMP_MIDDLE (L441)."""

    _kw = dict(fluxcol='FC', site_lat=46.583056, site_lon=9.790639, utc_offset=1)

    @classmethod
    def setUpClass(cls):
        cls.df = _eddypro_input()
        assert cls.df.index.name == 'TIMESTAMP_MIDDLE'
        cls.middle = cls._to_level32(cls.df)

    @staticmethod
    def _shifted(df, convention):
        import pandas as pd
        out = df.copy()
        shift = pd.Timedelta('15min') if convention == 'END' else -pd.Timedelta('15min')
        out.index = (out.index + shift).rename(f'TIMESTAMP_{convention}')
        return out

    @classmethod
    def _to_level32(cls, df):
        """Init, L2, L3.1, the L3.2 detector with one test, uncertainty and L3.2."""
        from diive.flux.postprocessingchain import (
            init_flux_data, make_level32_detector, nighttime_uncertainty, run_level2,
            run_level31, run_level32,
        )
        init = init_flux_data(df=df, **cls._kw)
        data = run_level2(init, ssitc={'apply': True, 'setflag_timeperiod': None})
        data = run_level31(data, gapfill_storage_term=True)
        data, sod = make_level32_detector(data)
        sod.flag_outliers_abslim_test(minval=-50, maxval=50, showplot=False, verbose=False)
        sod.addflag()
        sigma = nighttime_uncertainty(data, sod, randunc_col='FC_RANDUNC_HF', ta='TA_1_1_1',
                                      vpd='VPD_kPa', swin='SW_IN_1_1_1', verbose=0)
        return init, sigma, run_level32(data, outlier_detector=sod)

    def test_start_and_end_index_run_like_middle(self):
        import pandas as pd
        init_m, sigma_m, data32_m = self.middle
        for convention in ('END', 'START'):
            with self.subTest(convention=convention):
                df = self._shifted(self.df, convention)
                df_before = df.copy()
                init, sigma, data32 = self._to_level32(df)
                # The caller's frame keeps its own convention
                pd.testing.assert_frame_equal(df, df_before)
                self.assertEqual(df.index.name, f'TIMESTAMP_{convention}')
                for frame in (init.fpc_df, init.full_df, data32.fpc_df):
                    self.assertEqual(frame.index.name, 'TIMESTAMP_MIDDLE')
                    self.assertTrue(frame.index.equals(init_m.fpc_df.index))
                self.assertEqual(init.fpc_df.index.freq, init_m.fpc_df.index.freq)
                # Day/night at the middle of each period, as for MIDDLE input
                for col in ('SW_IN_POT', 'DAYTIME', 'NIGHTTIME'):
                    pd.testing.assert_series_equal(init.fpc_df[col], init_m.fpc_df[col])
                # FS, PAS20 and MAX are filled, not only POOLED
                pd.testing.assert_frame_equal(sigma, sigma_m)
                self.assertGreater(int(sigma['PAS20'].notna().sum()), 0)
                self.assertEqual(data32.level_ids, ['L2', 'L3.1', 'L3.2'])
                pd.testing.assert_series_equal(data32.filteredseries, data32_m.filteredseries)

    def test_end_index_with_missing_timestamps(self):
        from diive.flux.postprocessingchain import init_flux_data
        df = self._shifted(self.df, 'END')
        df = df.drop(index=df.index[500:510])
        self.assertIsNone(df.index.freq)
        data = init_flux_data(df=df, **self._kw)
        self.assertEqual(data.fpc_df.index.name, 'TIMESTAMP_MIDDLE')
        self.assertTrue(data.fpc_df.index.equals(self.middle[0].fpc_df.index))
        self.assertTrue(data.fpc_df['FC'].iloc[500:510].isna().all())

    def test_index_with_other_name_is_taken_as_middle(self):
        import pandas as pd
        from diive.flux.postprocessingchain import init_flux_data
        df = self.df.rename_axis('TIMESTAMP')
        data = init_flux_data(df=df, **self._kw)
        self.assertEqual(data.fpc_df.index.name, 'TIMESTAMP')
        self.assertTrue(data.fpc_df.index.equals(df.index))
        pd.testing.assert_series_equal(data.fpc_df['DAYTIME'],
                                       self.middle[0].fpc_df['DAYTIME'].rename_axis('TIMESTAMP'))


class TestUstarNoneKeepsMissingUstar(unittest.TestCase):
    """thresholds=[0] with CUT_NONE flags nothing, also without USTAR (L347)."""

    @staticmethod
    def _run_to_l33(fluxcol, thresholds, labels, no_ustar):
        from diive.flux.postprocessingchain import (
            init_flux_data, run_level2, run_level31, make_level32_detector,
            run_level32, run_level33_constant_ustar)
        df = _eddypro_input()
        df.loc[no_ustar, 'USTAR'] = float('nan')
        data = init_flux_data(df=df, fluxcol=fluxcol,
                              site_lat=46.583056, site_lon=9.790639, utc_offset=1)
        data = run_level2(data, ssitc={'apply': True, 'setflag_timeperiod': None})
        if fluxcol == 'FC':
            data = run_level31(data, gapfill_storage_term=True)
        else:
            data = run_level31(data, set_storage_to_zero=True)
        data, sod = make_level32_detector(data)
        sod.flag_outliers_abslim_test(minval=-1000, maxval=1000, showplot=False, verbose=False)
        sod.addflag()
        data = run_level32(data, outlier_detector=sod)
        data = run_level33_constant_ustar(data, thresholds=thresholds,
                                          threshold_labels=labels, showplot=False)
        results = data.levels.level33.get_results()
        flagcol = [c for c in results.columns if str(c).startswith('FLAG') and 'USTAR' in str(c)]
        return data, results[flagcol[0]]

    def test_cut_none_keeps_records_without_ustar(self):
        df = _eddypro_input()
        # Records with a measured flux, USTAR removed
        no_ustar = df.index[df['LE'].notna() & df['USTAR'].notna()][100:130]
        data, flag = self._run_to_l33('LE', [0], ['CUT_NONE'], no_ustar)
        self.assertTrue((flag.loc[no_ustar] == 0).all())
        self.assertEqual(int((flag == 2).sum()), 0)
        # Nothing is lost between L3.2 and L3.3
        l32 = data.levels.filteredseries_level32_qcf
        l33 = data.levels.filteredseries_level33_qcf['CUT_NONE']
        self.assertEqual(l33.dropna().count(), l32.dropna().count())

    def test_real_threshold_still_rejects_records_without_ustar(self):
        df = _eddypro_input()
        no_ustar = df.index[df['FC'].notna() & df['USTAR'].notna()][100:130]
        _, flag = self._run_to_l33('FC', [0.1], ['CUT_50'], no_ustar)
        self.assertTrue((flag.loc[no_ustar] == 2).all())



class TestFluxProcessingChainAlias(unittest.TestCase):
    """The old import path keeps working and points at the same modules."""

    def test_old_path_warns_and_aliases_new_modules(self):
        import importlib
        import sys
        import diive.flux.postprocessingchain as new
        for name in [k for k in sys.modules if k.startswith('diive.flux.fluxprocessingchain')]:
            del sys.modules[name]
        with self.assertWarns(FutureWarning):
            old = importlib.import_module('diive.flux.fluxprocessingchain')
        self.assertIs(old, new)
        from diive.flux.fluxprocessingchain.levels.level2 import run_level2
        self.assertIs(run_level2, new.run_level2)
        from diive.flux.fluxprocessingchain.container import FluxLevelData
        self.assertIs(FluxLevelData, new.FluxLevelData)


class TestStorageScreening(unittest.TestCase):
    """screen_storage_term removes spikes from the storage term and fills them."""

    @staticmethod
    def _df():
        import numpy as np
        import pandas as pd
        rng = np.random.default_rng(5)
        index = pd.date_range('2022-07-01 00:15', periods=48 * 30, freq='30min', name='TIMESTAMP_MIDDLE')
        df = pd.DataFrame({'FC': rng.normal(-5, 2, len(index)),
                           'SC_SINGLE': rng.normal(0, 0.5, len(index))}, index=index)
        spike = index[700]
        df.loc[spike, 'SC_SINGLE'] = 60.0
        df.loc[index[100], 'SC_SINGLE'] = np.nan  # an ordinary gap
        return df, spike

    def test_spike_is_removed_and_filled(self):
        from diive.flux.lowres.storage_correction import FluxStorageCorrectionSinglePointEddyPro
        df, spike = self._df()
        sc = FluxStorageCorrectionSinglePointEddyPro(df=df, fluxcol='FC', basevar='CO2',
                                                      screen_storage_term=True)
        sc.storage_correction()
        r = sc.results
        # The double differences also take the spike's two neighbours; they are filled too.
        self.assertIn(spike, sc.storage_outliers_)
        self.assertLessEqual(len(sc.storage_outliers_), 3)
        self.assertEqual(r.loc[spike, sc.flag_isgapfilled], 2)
        self.assertEqual(r.loc[df.index[100], sc.flag_isgapfilled], 1)
        # The block (spikes and one record on either side) gets its own mean: the spike is
        # spread out, the sum of the block is kept.
        block = sc.storage_replaced_
        self.assertTrue(set(sc.storage_outliers_) <= set(block))
        self.assertEqual(len(block), len(sc.storage_outliers_) + 2)
        self.assertAlmostEqual(r.loc[block, sc.gapfilled_strgcol].sum(), r.loc[block, 'SC_SINGLE'].sum(), places=9)
        self.assertLess(r.loc[spike, sc.gapfilled_strgcol], 60.0 / len(block) + 2)
        self.assertTrue((r.loc[block, sc.flag_isgapfilled] == 2).all())
        self.assertEqual(r.loc[spike, 'SC_SINGLE'], 60.0)  # the measured value is kept
        # Every measured flux keeps a storage term.
        self.assertEqual(int(r['NEE_L3.1'].notna().sum()), int(df['FC'].notna().sum()))

    def test_screening_summary_and_plot(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from diive.flux.lowres.storage_correction import FluxStorageCorrectionSinglePointEddyPro
        df, spike = self._df()
        sc = FluxStorageCorrectionSinglePointEddyPro(df=df, fluxcol='FC', basevar='CO2',
                                                      screen_storage_term=True)
        sc.storage_correction()
        s = sc.screening_summary()
        self.assertEqual(s['spikes'], len(sc.storage_outliers_))
        self.assertEqual(s['replaced'], len(sc.storage_replaced_))
        r = sc.results
        # Runs keep their sums, so the screening does not change the storage sum.
        self.assertAlmostEqual(s['sum_unscreened'], s['sum_used'], places=9)
        try:
            fig = sc.plot_screening(showplot=False)
            self.assertEqual(len(fig.axes), 3)
        finally:
            plt.close('all')

    def test_single_spike_is_spread_over_three_records(self):
        """A spike flagged alone still changes: it shares its value with its neighbours."""
        import pandas as pd
        from diive.flux.lowres.storage_correction import FluxStorageCorrectionSinglePointEddyPro
        df, spike = self._df()
        sc = FluxStorageCorrectionSinglePointEddyPro(df=df, fluxcol='FC', basevar='CO2',
                                                      screen_storage_term=True)
        sc.storage_outliers_ = pd.DatetimeIndex([spike])  # as if the filter flagged it alone
        sc._results = df[['FC', 'SC_SINGLE']].copy()
        means = sc._screened_block_means()
        self.assertEqual(len(means), 3)
        self.assertAlmostEqual(float(means.iloc[0]), float(df['SC_SINGLE'].loc[means.index].mean()))
        self.assertLess(float(means.loc[spike]), 25)

    def test_long_runs_stay_as_measured(self):
        """A noisy block is not a spike: it is kept, not filled with one value."""
        import numpy as np
        from diive.flux.lowres.storage_correction import FluxStorageCorrectionSinglePointEddyPro
        df, spike = self._df()
        block = df.index[900:920]
        df.loc[block, 'SC_SINGLE'] = np.tile([40.0, -40.0], 10)
        sc = FluxStorageCorrectionSinglePointEddyPro(df=df, fluxcol='FC', basevar='CO2',
                                                      screen_storage_term=True)
        sc.storage_correction()
        self.assertIn(spike, sc.storage_outliers_)
        self.assertFalse(sc.storage_outliers_.isin(block).any())

    def test_without_screening_the_spike_stays(self):
        from diive.flux.lowres.storage_correction import FluxStorageCorrectionSinglePointEddyPro
        df, spike = self._df()
        sc = FluxStorageCorrectionSinglePointEddyPro(df=df, fluxcol='FC', basevar='CO2')
        sc.storage_correction()
        self.assertEqual(sc.results.loc[spike, sc.gapfilled_strgcol], 60.0)

    def test_screening_needs_gapfilling(self):
        from diive.flux.lowres.storage_correction import FluxStorageCorrectionSinglePointEddyPro
        df, _ = self._df()
        with self.assertRaises(ValueError):
            FluxStorageCorrectionSinglePointEddyPro(df=df, fluxcol='FC', basevar='CO2',
                                                    gapfill_storage_term=False, screen_storage_term=True)

    def test_run_level31_passes_it_on(self):
        from diive.configs.exampledata import load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN
        from diive.flux.postprocessingchain import init_flux_data, run_level2, run_level31
        df, _ = load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN()
        df = df.drop(columns=[c for c in ('SW_IN_POT', 'DAYTIME', 'NIGHTTIME') if c in df.columns])
        spike = df.index[df['FC'].notna() & df['SC_SINGLE'].notna()][300]
        df.loc[spike, 'SC_SINGLE'] = 500.0
        data = init_flux_data(df=df, fluxcol='FC', site_lat=46.583056, site_lon=9.790639, utc_offset=1)
        data = run_level2(data, ssitc={'apply': True, 'setflag_timeperiod': None})
        # Without the outlier screen, which would remove the 500 first (out of range).
        data31 = run_level31(data, screen_storage_term=True, screen_storage_outliers=False)
        self.assertIn(spike, data31.levels.level31.storage_outliers_)


class TestStorageRestarts(unittest.TestCase):
    """concentration_col discards the storage term where the analyser is off next to a gap."""

    H = 40.0  # m, storage column height of the synthetic site

    def _df(self):
        """30 days of a concentration with a daily cycle and its single-point storage term.

        At record 700 the analyser restarts after a 6-record gap, reading 15 mmol m-3 high,
        and returns to the real concentration over 6 records. Before the gap at record 1000
        it drifts 12 mmol m-3 up over 4 records. As in EddyPro, the first storage value after
        a gap is missing.
        """
        import numpy as np
        import pandas as pd
        rng = np.random.default_rng(3)
        index = pd.date_range('2022-07-01 00:15', periods=48 * 30, freq='30min', name='TIMESTAMP_MIDDLE')
        hour = index.hour + index.minute / 60
        real = 16.5 + 0.8 * np.cos(2 * np.pi * (hour - 5) / 24) + rng.normal(0, 0.05, len(index))
        conc = pd.Series(real, index=index)
        conc.iloc[694:700] = np.nan
        conc.iloc[700:706] += 15 * np.exp(-np.arange(6) / 1.5)
        conc.iloc[996:1000] += [3, 6, 9, 12]
        conc.iloc[1000:1003] = np.nan
        strg = self.H * conc.diff() * 1000 / 1800
        df = pd.DataFrame({'FC': rng.normal(-5, 2, len(index)), 'SC_SINGLE': strg,
                           'CO2_MOLAR_DENSITY': conc}, index=index)
        return df

    def _run(self, **kwargs):
        from diive.flux.lowres.storage_correction import FluxStorageCorrectionSinglePointEddyPro
        df = self._df()
        sc = FluxStorageCorrectionSinglePointEddyPro(df=df, fluxcol='FC', basevar='CO2',
                                                      concentration_col='CO2_MOLAR_DENSITY', **kwargs)
        sc.storage_correction()
        return df, sc

    def test_transient_after_restart_is_discarded_and_filled(self):
        df, sc = self._run()
        r = sc.results
        after = df.index[701:706]  # the first record after the gap has no storage value
        self.assertIn(df.index[700], sc.storage_restarts_)
        self.assertTrue(set(after) <= set(sc.storage_discarded_))
        self.assertTrue((r.loc[after, sc.flag_isgapfilled] == 3).all())
        self.assertTrue((r.loc[after, sc.gapfilled_strgcol].abs() < 5).all())
        self.assertTrue((r.loc[after, 'SC_SINGLE'] < -20).any())  # the measured values are kept
        # Normal records stay as measured; every measured flux keeps a storage term.
        self.assertTrue((r.iloc[300:600][sc.flag_isgapfilled] == 0).all())
        self.assertEqual(int(r['NEE_L3.1'].notna().sum()), int(df['FC'].notna().sum()))

    def test_drift_before_a_gap_is_discarded(self):
        df, sc = self._run()
        self.assertTrue(set(df.index[996:1000]) <= set(sc.storage_discarded_))
        _, sc_off = self._run(restart_screening={'before_gaps': False})
        self.assertFalse(sc_off.storage_discarded_.isin(df.index[996:1000]).any())

    def test_storage_sum_is_balanced_again(self):
        df, sc = self._run()
        s = sc.screening_summary()
        self.assertEqual(s['discarded'], len(sc.storage_discarded_))
        self.assertGreater(s['restarts'], 0)
        # Measured: the one-sided return after the restart and the drift before the gap.
        self.assertLess(abs(s['sum_used']), 0.2 * abs(s['sum_unscreened']))

    def test_plot_and_report(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        _, sc = self._run()
        sc.report()
        try:
            self.assertEqual(len(sc.plot_screening(showplot=False).axes), 3)
        finally:
            plt.close('all')

    def test_needs_the_column_and_gapfilling(self):
        from diive.flux.lowres.storage_correction import FluxStorageCorrectionSinglePointEddyPro
        df = self._df()
        with self.assertRaises(KeyError):
            FluxStorageCorrectionSinglePointEddyPro(df=df, fluxcol='FC', basevar='CO2',
                                                    concentration_col='CO2_X')
        with self.assertRaises(ValueError):
            FluxStorageCorrectionSinglePointEddyPro(df=df, fluxcol='FC', basevar='CO2',
                                                    gapfill_storage_term=False,
                                                    concentration_col='CO2_MOLAR_DENSITY')
        with self.assertRaises(ValueError):
            FluxStorageCorrectionSinglePointEddyPro(df=df, fluxcol='FC', basevar='CO2',
                                                    concentration_valid=df['FC'].notna())
        with self.assertRaises(KeyError):
            FluxStorageCorrectionSinglePointEddyPro(df=df, fluxcol='FC', basevar='CO2',
                                                    concentration_col='CO2_MOLAR_DENSITY',
                                                    concentration_valid='VALID_X')


class TestStorageInvalidConcentration(unittest.TestCase):
    """concentration_valid and skip_after_gaps set aside wrong concentration readings."""

    H = 40.0

    def _df(self):
        """20 days of a concentration with a daily cycle. Records 400-405 read 20 mmol m-3 high
        (a wet optical path), then a 4-record gap, then the reading returns from 10 high over 3
        records. The band of the restart screening is wide enough to accept the return."""
        import numpy as np
        import pandas as pd
        rng = np.random.default_rng(5)
        index = pd.date_range('2022-07-01 00:15', periods=48 * 20, freq='30min', name='TIMESTAMP_MIDDLE')
        hour = index.hour + index.minute / 60
        conc = pd.Series(16.5 + 0.8 * np.cos(2 * np.pi * (hour - 5) / 24) + rng.normal(0, 0.05, len(index)),
                         index=index)
        conc.iloc[400:406] += 20
        conc.iloc[406:410] = np.nan
        conc.iloc[410:413] += [10, 4, 1]
        conc.iloc[600:604] += [20, 25, 25, 20]  # a wet episode without a gap
        strg = self.H * conc.diff() * 1000 / 1800
        valid = pd.Series(True, index=index)
        valid.iloc[400:406] = False
        valid.iloc[600:604] = False
        return pd.DataFrame({'FC': rng.normal(-5, 2, len(index)), 'SC_SINGLE': strg,
                             'CO2_MOLAR_DENSITY': conc, 'CONC_VALID': valid}, index=index)

    def _run(self, skip=0, **kwargs):
        from diive.flux.lowres.storage_correction import FluxStorageCorrectionSinglePointEddyPro
        df = self._df()
        # n_sigma 1000: the band of the restart screening alone accepts every reading.
        sc = FluxStorageCorrectionSinglePointEddyPro(
            df=df, fluxcol='FC', basevar='CO2', concentration_col='CO2_MOLAR_DENSITY',
            restart_screening={'n_sigma': 1000, 'skip_after_gaps': skip}, **kwargs)
        sc.storage_correction()
        return df, sc

    def test_stretch_between_valid_readings_keeps_its_sum(self):
        df, sc = self._run(concentration_valid='CONC_VALID')
        r = sc.results
        block = df.index[600:605]  # the storage values that use readings 600-603
        self.assertTrue((r.loc[block, sc.flag_isgapfilled] == 3).all())
        self.assertAlmostEqual(r.loc[block, sc.gapfilled_strgcol].sum(), df.loc[block, 'SC_SINGLE'].sum())
        self.assertTrue((r.loc[block, sc.gapfilled_strgcol].abs() < 5).all())

    def test_invalid_readings_are_set_aside(self):
        df, sc = self._run(concentration_valid='CONC_VALID')
        self.assertTrue(set(df.index[400:406]) | set(df.index[600:604]) == set(sc.storage_invalid_))
        # Their storage values use them and are discarded and filled (record 406 is in the gap).
        self.assertTrue(set(df.index[400:406]) <= set(sc.storage_discarded_))
        self.assertTrue((sc.results.loc[df.index[400:406], sc.flag_isgapfilled] == 3).all())

    def test_skip_after_gaps(self):
        df, sc = self._run(skip=3, concentration_valid='CONC_VALID')
        self.assertTrue(set(df.index[410:413]) <= set(sc.storage_invalid_))
        self.assertTrue(set(df.index[411:414]) <= set(sc.storage_discarded_))
        s = sc.screening_summary()
        self.assertLess(abs(s['sum_used']), 0.2 * abs(s['sum_unscreened']))

    def test_all_valid_changes_nothing(self):
        import pandas as pd
        from diive.flux.lowres.storage_correction import FluxStorageCorrectionSinglePointEddyPro
        df = self._df()
        a = FluxStorageCorrectionSinglePointEddyPro(df=df, fluxcol='FC', basevar='CO2',
                                                    concentration_col='CO2_MOLAR_DENSITY')
        a.storage_correction()
        b = FluxStorageCorrectionSinglePointEddyPro(df=df, fluxcol='FC', basevar='CO2',
                                                    concentration_col='CO2_MOLAR_DENSITY',
                                                    concentration_valid=pd.Series(True, index=df.index))
        b.storage_correction()
        self.assertTrue(a.results.equals(b.results))
        self.assertEqual(len(b.storage_invalid_), 0)



class TestModelOverview(unittest.TestCase):
    """report_model_overview describes each year's XGBoost model."""

    @classmethod
    def setUpClass(cls):
        import matplotlib
        matplotlib.use('Agg')
        from diive.core.ml.feature_engineer import FeatureEngineer
        from diive.flux.postprocessingchain import (
            init_flux_data, run_level2, run_level31, make_level32_detector,
            run_level32, run_level33_constant_ustar, run_level41_xgb)
        df = _eddypro_input()
        data = init_flux_data(df=df, fluxcol='FC', site_lat=46.583056, site_lon=9.790639, utc_offset=1)
        data = run_level2(data, ssitc={'apply': True, 'setflag_timeperiod': None})
        data = run_level31(data, gapfill_storage_term=True)
        data, sod = make_level32_detector(data)
        sod.flag_outliers_abslim_test(minval=-50, maxval=50, showplot=False, verbose=False)
        sod.addflag()
        data = run_level32(data, outlier_detector=sod)
        data = run_level33_constant_ustar(data, thresholds=[0.1, 0.2], threshold_labels=['CUT_16', 'CUT_84'],
                                          showplot=False, verbose=False)
        engineer = FeatureEngineer(target_col='_target_', features_lag=[-1, 1], vectorize_timestamps=True,
                                   verbose=0)
        data = run_level41_xgb(data, features=['TA_1_1_1', 'SW_IN_1_1_1', 'VPD_kPa'],
                               engineer=engineer, n_estimators=60, learning_rate=0.3,
                               early_stopping_rounds=5, random_state=42, verbose=0)
        import warnings
        from diive.flux.postprocessingchain import run_level41_mds
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            cls.data = run_level41_mds(data, swin='SW_IN_1_1_1', ta='TA_1_1_1', vpd='VPD_kPa')

    def test_feature_ranks_skip_mds(self):
        import matplotlib.pyplot as plt
        from diive.flux.postprocessingchain import plot_feature_ranks_per_year
        plt.close('all')
        try:
            plot_feature_ranks_per_year(self.data, showplot=False)
            self.assertEqual(len(plt.gcf().axes), 2)  # one panel per XGBoost scenario
        finally:
            plt.close('all')

    def test_overview_note_gives_the_split_used(self):
        # The note gave "75 / 25 %" whatever test_size was (L430).
        from unittest import mock
        from diive.core.ml.feature_engineer import FeatureEngineer
        from diive.flux.postprocessingchain import reports, run_level41_xgb
        engineer = FeatureEngineer(target_col='_target_', features_lag=[-1, 1], verbose=0)
        data = run_level41_xgb(self.data, features=['TA_1_1_1', 'SW_IN_1_1_1', 'VPD_kPa'],
                               engineer=engineer, n_estimators=20, test_size=0.4,
                               random_state=42, verbose=0, test_split='random')
        with mock.patch.object(reports, '_print_report') as printed:
            out = reports.report_model_overview(data, verbose=0)
        test_pct = 100 * out['test'].sum() / (out['train'].sum() + out['test'].sum())
        self.assertGreater(test_pct, 35)
        note = printed.call_args.args[2][1]
        self.assertIn(f"{100 - test_pct:.0f} / {test_pct:.0f} % split", note)
        # Artificial gaps: the note gives the shares and says how the records were selected.
        data = run_level41_xgb(self.data, features=['TA_1_1_1', 'SW_IN_1_1_1', 'VPD_kPa'],
                               engineer=engineer, n_estimators=20, random_state=42, verbose=0)
        with mock.patch.object(reports, '_print_report') as printed:
            out = reports.report_model_overview(data, verbose=0)
        test_pct = 100 * out['test'].sum() / (out['train'].sum() + out['test'].sum())
        note = printed.call_args.args[2][1]
        self.assertIn(f"{100 - test_pct:.0f} / {test_pct:.0f} % of the complete records", note)
        self.assertIn("artificial gaps", note)

    def test_cumulative_comparison_gives_each_method_its_own_hue(self):
        # RF and XGBoost were drawn in nearly the same blue (L430).
        import matplotlib.pyplot as plt
        from diive.core.plotting.styles import chainplots as cp
        plt.close('all')
        try:
            self.data.plot_cumulative_comparison(ustar_scenario='CUT_16', show_measured=False,
                                                 showplot=False)
            colours = {line.get_label(): line.get_color() for line in plt.gcf().axes[0].lines
                       if not line.get_label().startswith('_')}
            self.assertEqual(colours['gap-filled, MDS'], cp.METHOD_COLORS['mds'][1])
            self.assertEqual(colours['gap-filled, XGBoost'], cp.METHOD_COLORS['xgb'][1])
        finally:
            plt.close('all')

    def test_wide_report_table_is_not_cut(self):
        import io
        from unittest import mock
        from rich.console import Console
        from diive.flux.postprocessingchain import reports
        buf = io.StringIO()
        table = reports._table()
        for year in range(2016, 2027):
            table.add_column(str(year), justify='right')
        table.add_row(*['12.345'] * 11)
        with mock.patch.object(reports, '_console', Console(width=60, file=buf)), \
                mock.patch.object(reports, '_show', return_value=True):
            reports._print_report('wide', table)
            self.assertEqual(reports._console.width, 60)  # restored afterwards
        self.assertNotIn('…', buf.getvalue())
        self.assertEqual(buf.getvalue().count('12.345'), 11)

    def test_one_row_per_scenario_and_year(self):
        from diive.flux.postprocessingchain import report_model_overview
        out = report_model_overview(self.data, verbose=0)
        self.assertEqual(list(out['USTAR']), ['CUT_16', 'CUT_84'])
        for _, row in out.iterrows():
            inst = self.data.levels.level41_xgb[row['USTAR']].results_yearly_[row['year']]
            self.assertEqual(row['trees'], inst._n_trees)
            self.assertLessEqual(row['trees'], 60)
            self.assertEqual(row['train'] + row['test'], row['final fit'])
            self.assertEqual(row['measured'] + row['filled'] + row['fallback'],
                             int((inst.gapfilling_df_.index.year == int(row['year'])).sum()))

    def test_gapfilling_comparison_adds_up(self):
        from diive.flux.postprocessingchain import report_gapfilling_comparison
        out = report_gapfilling_comparison(self.data, methods=('mds', 'xgb'), verbose=0)
        self.assertEqual(list(out.index), ['CUT_16', 'CUT_84'])
        gf = self.data.gapfilled_cols()
        for sc, r in out.iterrows():
            a, b = self.data.fpc_df[gf['mds'][sc]], self.data.fpc_df[gf['xgb'][sc]]
            self.assertAlmostEqual(r['sum XGBoost'] - r['sum MDS'], r['difference'], places=6)
            self.assertAlmostEqual(float(b.sum() - a.sum()), r['difference'], places=6)
            self.assertAlmostEqual(r['from day gaps'] + r['from night gaps'], r['difference'], places=6)
            self.assertAlmostEqual(sum(r[f'gaps {c}'] for c in ('1', '2-12', '13-48', '>48')),
                                   r['difference'], places=6)
        # Artificial gaps (the default): MDS would still see the measured neighbours inside
        # them, so there are no scores on the same records (#461).
        self.assertNotIn('test records', out.columns)
        # A random split: both methods are scored on the same held-out records.
        from unittest import mock
        insts = list(self.data.levels.level41_xgb.values())
        with mock.patch.multiple(insts[0], test_split='random'), \
                mock.patch.multiple(insts[1], test_split='random'):
            out = report_gapfilling_comparison(self.data, methods=('mds', 'xgb'), verbose=0)
        for _, r in out.iterrows():
            self.assertGreater(r['test records'], 0)

    def test_gapfilling_comparison_plot(self):
        import matplotlib.pyplot as plt
        from diive.flux.postprocessingchain import plot_gapfilling_comparison
        try:
            fig = plot_gapfilling_comparison(self.data, showplot=False)
            self.assertEqual(len([ax for ax in fig.axes if ax.get_label() != '<colorbar>']), 4)
        finally:
            plt.close('all')

    def test_quality_plots_take_the_method(self):
        from diive.flux.postprocessingchain.reports import _quality_classes
        q = _quality_classes(self.data, 'CUT_16', method='xgb')
        self.assertEqual(q['method'], 'xgb')
        self.assertEqual(q['filled'].name, self.data.gapfilled_cols()['xgb']['CUT_16'])
        self.assertEqual(_quality_classes(self.data, 'CUT_16')['method'], 'mds')  # first that ran
        with self.assertRaises(ValueError):
            _quality_classes(self.data, 'CUT_16', method='rf')

    def test_feature_importances_for_one_scenario(self):
        from diive.core.utils.console import console
        from diive.flux.postprocessingchain import report_gapfilling_feature_importances
        with console.capture() as cap:
            report_gapfilling_feature_importances(self.data, ustar_scenario='CUT_84', verbose=True)
        text = cap.get()
        self.assertIn('CUT_84', text)
        self.assertNotIn('CUT_16', text)


class TestReportsOnefluxMds(unittest.TestCase):
    """Reports over MDS in mode='oneflux': in-sample MDS scores (L410), unfilled long gaps (L411)."""

    @classmethod
    def setUpClass(cls):
        import warnings
        import matplotlib
        matplotlib.use('Agg')
        import numpy as np
        import pandas as pd
        from diive.core.ml.feature_engineer import FeatureEngineer
        from diive.flux.postprocessingchain import (
            init_flux_data, run_level2, run_level31, make_level32_detector,
            run_level32, run_level33_constant_ustar, run_level41_mds, run_level41_xgb)
        # 120 days from the one-month example, with a 50-day outage of the flux and the drivers
        # in the middle: MDS in mode='oneflux' removes the inner part of that long gap.
        df = _eddypro_input().select_dtypes('number')
        n = 120 * 48
        df = pd.concat([df] * -(-n // len(df))).iloc[:n]
        df.index = pd.date_range('2021-05-01 00:15', periods=n, freq='30min', name='TIMESTAMP_MIDDLE')
        start = n // 2 - 25 * 48
        for c in ('FC', 'TA_1_1_1', 'SW_IN_1_1_1', 'VPD_kPa'):
            df.iloc[start:start + 50 * 48, df.columns.get_loc(c)] = np.nan
        data = init_flux_data(df=df, fluxcol='FC', site_lat=46.583056, site_lon=9.790639, utc_offset=1)
        data = run_level2(data, ssitc={'apply': True, 'setflag_timeperiod': None})
        data = run_level31(data, gapfill_storage_term=True)
        data, sod = make_level32_detector(data)
        sod.flag_outliers_abslim_test(minval=-50, maxval=50, showplot=False, verbose=False)
        sod.addflag()
        data = run_level32(data, outlier_detector=sod)
        data = run_level33_constant_ustar(data, thresholds=[0.1], threshold_labels=['CUT_50'],
                                          showplot=False, verbose=False)
        engineer = FeatureEngineer(target_col='_target_', features_lag=[-1, 1], vectorize_timestamps=True,
                                   verbose=0)
        data = run_level41_xgb(data, features=['TA_1_1_1', 'SW_IN_1_1_1', 'VPD_kPa'],
                               engineer=engineer, n_estimators=60, learning_rate=0.3,
                               early_stopping_rounds=5, random_state=42, verbose=0)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            cls.data = run_level41_mds(data, swin='SW_IN_1_1_1', ta='TA_1_1_1', vpd='VPD_kPa',
                                       mode='oneflux')
        gf = cls.data.gapfilled_cols()
        cls.mds = cls.data.fpc_df[gf['mds']['CUT_50']]
        cls.xgb = cls.data.fpc_df[gf['xgb']['CUT_50']]
        cls.gain = 12.011e-6 * 1800

    def _capture(self, fn, *args, **kwargs):
        from diive.core.utils.console import console
        with console.capture() as cap:
            out = fn(*args, verbose=True, **kwargs)
        return out, cap.get()

    def test_setup_mds_left_the_long_gap_unfilled(self):
        self.assertEqual(self.data.levels.level41_mds['CUT_50'].mode, 'oneflux')
        self.assertGreater(int(self.mds.isna().sum()), 500)
        self.assertEqual(int(self.xgb.isna().sum()), 0)

    def test_comparison_leaves_out_in_sample_mds_scores(self):
        from diive.flux.postprocessingchain import report_gapfilling_comparison
        from diive.flux.postprocessingchain.reports import _same_record_skill
        self.assertIsNone(_same_record_skill(self.data, 'CUT_50', ('mds', 'xgb')))
        out, text = self._capture(report_gapfilling_comparison, self.data, methods=('mds', 'xgb'))
        self.assertNotIn('test records', out.columns)
        self.assertNotIn('R2 MDS', out.columns)
        self.assertIn("mode='oneflux'", text)
        self.assertNotIn('MDS R²', text)

    def test_in_sample_note_follows_the_mds_mode(self):
        from diive.flux.postprocessingchain import report_gapfilling_model_scores
        _, text = self._capture(report_gapfilling_model_scores, self.data)
        self.assertIn('in-sample as well', text)
        self.assertNotIn('without using it', text)

    def test_annual_sums_mark_unfilled_records(self):
        from diive.flux.postprocessingchain import report_annual_sums
        sums, text = self._capture(report_annual_sums, self.data, gain=self.gain)
        col = self.mds.name
        expected = self.mds.isna().groupby(self.mds.index.year).sum()
        self.assertTrue((sums.attrs['unfilled'][col] == expected).all())
        self.assertEqual(int(sums.attrs['unfilled'][self.xgb.name].sum()), 0)
        # The sum itself still skips the unfilled records, and the table says so.
        self.assertAlmostEqual(sums.loc[2021, col], self.mds.sum() * self.gain, places=6)
        self.assertIn('**', text)
        self.assertIn('Incomplete sum', text)
        self.assertIn(f"2021 {int(expected[2021]):,}", text)

    def test_comparison_uses_the_records_both_filled(self):
        from diive.flux.postprocessingchain import report_gapfilling_comparison
        out, text = self._capture(report_gapfilling_comparison, self.data, methods=('mds', 'xgb'),
                                  gain=self.gain)
        r = out.loc['CUT_50']
        self.assertAlmostEqual(r['sum XGBoost'] - r['sum MDS'], r['difference'], places=6)
        both = self.mds.notna() & self.xgb.notna()
        self.assertAlmostEqual(r['sum XGBoost'], self.xgb[both].sum() * self.gain, places=6)
        self.assertEqual(r['unfilled MDS'], int(self.mds.isna().sum()))
        self.assertEqual(r['unfilled XGBoost'], 0)
        self.assertIn('Incomplete sums', text)

    def test_comparison_plot_states_the_unfilled_records(self):
        import matplotlib.pyplot as plt
        from diive.flux.postprocessingchain import plot_gapfilling_comparison
        try:
            fig = plot_gapfilling_comparison(self.data, gain=self.gain, showplot=False)
            subtitle = fig.texts[-1].get_text()
        finally:
            plt.close('all')
        self.assertNotIn('Both methods fill the same', subtitle)
        self.assertIn(f"Unfilled: MDS {int(self.mds.isna().sum()):,}, XGBoost 0", subtitle)
        both = self.mds.notna() & self.xgb.notna()
        diff = (self.xgb[both].sum() - self.mds[both].sum()) * self.gain
        self.assertIn(f"difference {diff:+,.0f}", subtitle)

    def test_cumulative_plots_mark_incomplete_lines(self):
        import matplotlib.pyplot as plt
        from diive.flux.postprocessingchain import plot_gapfilled_cumulative
        n = int(self.mds.isna().sum())
        for per_year in (False, True):
            plt.close('all')
            try:
                plot_gapfilled_cumulative(self.data, gain=self.gain, per_year=per_year, showplot=False)
                fig = plt.gcf()
                labels = [t.get_text() for ax in fig.axes if ax.get_legend()
                          for t in ax.get_legend().get_texts()]
                self.assertTrue(any(f"{n:,} unfilled" in t for t in labels), msg=labels)
                self.assertIn('Incomplete', fig.texts[-1].get_text())
            finally:
                plt.close('all')


class TestBlockedTreeSelection(unittest.TestCase):
    """n_estimators_cv chooses one number of trees by blocked cross-validation."""

    def test_blocked_folds_hold_out_whole_blocks(self):
        import numpy as np
        import pandas as pd
        from diive.gapfilling.tree_selection import blocked_folds
        index = pd.date_range('2022-01-01 00:15', periods=48 * 90, freq='30min')
        index = index.delete(np.arange(100, 400))  # a gap does not matter
        folds = blocked_folds(index, block_days=7, n_folds=4, random_state=1)
        self.assertEqual(len(folds), 4)
        held_out = np.concatenate([test for _, test in folds])
        self.assertEqual(sorted(held_out.tolist()), list(range(len(index))))
        block = ((index - index[0]) / pd.Timedelta(days=7)).astype(int)
        for train, test in folds:
            self.assertEqual(len(set(train) & set(test)), 0)
            # A block is either held out as a whole or not at all.
            self.assertEqual(set(block[test]) & set(block[train]), set())
        with self.assertRaises(ValueError):
            blocked_folds(index[:48], block_days=7, n_folds=4)

    def test_selection_on_synthetic_pools(self):
        import numpy as np
        import pandas as pd
        from diive.gapfilling.tree_selection import select_n_estimators_blocked_cv
        rng = np.random.default_rng(0)
        pools = {}
        for label in ('2020-2022', '2021-2023'):
            index = pd.date_range('2021-01-01 00:15', periods=48 * 120, freq='30min')
            x = rng.normal(size=(len(index), 3))
            y = 2 * x[:, 0] - x[:, 1] ** 2 + rng.normal(0, 0.5, len(index))
            pools[label] = pd.DataFrame({'y': y, 'a': x[:, 0], 'b': x[:, 1], 'c': x[:, 2]},
                                        index=index)
        sel = select_n_estimators_blocked_cv(pools, 'y', dict(n_estimators=150, learning_rate=0.1,
                                                                 max_depth=3, random_state=1,
                                                                 early_stopping_rounds=10),
                                             block_days=10, n_folds=4)
        self.assertLessEqual(sel.n_estimators, 150)
        self.assertEqual(sel.n_estimators % 10, 0)
        self.assertEqual(sel.curves.shape, (150, 2))
        self.assertEqual(list(sel.scores.index), list(pools))
        # The minimum of the median curve, rounded to ten.
        best = int(sel.median_curve.to_numpy().argmin()) + 1
        self.assertLessEqual(abs(sel.n_estimators - best), 5)
        # With a tolerance, the smallest number within it of the minimum: never more trees.
        sel_tol = select_n_estimators_blocked_cv(pools, 'y', dict(n_estimators=150, learning_rate=0.1,
                                                                     max_depth=3, random_state=1),
                                                 block_days=10, n_folds=4, tolerance=0.05)
        self.assertLessEqual(sel_tol.n_estimators, sel.n_estimators)
        self.assertTrue((sel.scores['r2'] > 0.5).all())

    def test_run_level41_xgb_uses_one_fixed_number(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from diive.core.ml.feature_engineer import FeatureEngineer
        from diive.flux.postprocessingchain import (
            init_flux_data, run_level2, run_level31, make_level32_detector, run_level32,
            run_level33_constant_ustar, run_level41_xgb, report_tree_selection,
            plot_tree_selection, report_model_overview)
        df = _eddypro_input()
        data = init_flux_data(df=df, fluxcol='FC', site_lat=46.583056, site_lon=9.790639, utc_offset=1)
        data = run_level2(data, ssitc={'apply': True, 'setflag_timeperiod': None})
        data = run_level31(data, gapfill_storage_term=True)
        data, sod = make_level32_detector(data)
        sod.flag_outliers_abslim_test(minval=-50, maxval=50, showplot=False, verbose=False)
        sod.addflag()
        data = run_level32(data, outlier_detector=sod)
        data = run_level33_constant_ustar(data, thresholds=[0.1, 0.2], threshold_labels=['CUT_16', 'CUT_84'],
                                          showplot=False, verbose=False)
        engineer = FeatureEngineer(target_col='_target_', features_lag=[-1, 1], vectorize_timestamps=True,
                                   verbose=0)
        data = run_level41_xgb(data, features=['TA_1_1_1', 'SW_IN_1_1_1', 'VPD_kPa'], engineer=engineer,
                               n_estimators=80, learning_rate=0.3, early_stopping_rounds=5,
                               random_state=42, verbose=0,
                               n_estimators_cv={'block_days': 7, 'n_folds': 3})
        sel = data.levels.level41_xgb['CUT_16'].tree_selection_
        self.assertEqual(sel.scenario, 'CUT_16')  # both are as far from the 50th percentile: the first
        self.assertLessEqual(sel.n_estimators, 80)
        for inst in data.levels.level41_xgb.values():
            self.assertIs(inst.tree_selection_, sel)
            for model in inst.results_yearly_.values():
                self.assertEqual(model.kwargs['n_estimators'], sel.n_estimators)
                self.assertIsNone(model.kwargs['early_stopping_rounds'])
                self.assertIsNone(model._n_trees)
                self.assertEqual(model.model_.n_estimators, sel.n_estimators)
        out = report_tree_selection(data, verbose=0)
        self.assertEqual(len(out), len(sel.scores))
        self.assertTrue({'rmse', 'gaps RMSE', 'gaps R2'} <= set(out.columns))
        overview = report_model_overview(data, verbose=0)
        self.assertTrue((overview['trees'] == sel.n_estimators).all())
        try:
            fig = plot_tree_selection(data, showplot=False)
            self.assertEqual(len(fig.axes), 2)
        finally:
            plt.close('all')


class TestChainPresets(unittest.TestCase):
    """Presets expand to the expected FluxConfig values; user settings win (#466)."""

    EXPECTED = {
        'oneflux-1.3.7': {
            'ustar_detection_mode': 'bootstrap',
            'ustar_bootstrap_detection_mode': 'oneflux',
            'ustar_bootstrap_percentiles': (16, 50, 84),
            'ustar_threshold_type': 'vut',
            'ustar_nighttime_only': False,
            'ustar_reference': True,
            'gapfill_main': 'mds',
            'mds_mode': 'oneflux',
            'mds_fill_long_gaps': False,
            'partition_method': 'nighttime',
            'partition_mode': 'oneflux',
            'partition_gapfill_method': 'mds',
            'partition_reference': True,
        },
        'reddyproc-1.3.4': {
            'ustar_detection_mode': 'bootstrap',
            'ustar_bootstrap_detection_mode': 'reddyproc',
            'ustar_bootstrap_percentiles': (5, 50, 95),
            'ustar_threshold_type': 'vut',
            'ustar_nighttime_only': True,
            'ustar_reference': False,
            'gapfill_main': 'mds',
            'mds_mode': 'reddyproc',
            'mds_fill_long_gaps': True,
            'partition_method': 'nighttime',
            'partition_mode': 'reddyproc',
            'partition_gapfill_method': 'mds',
            'partition_reference': False,
        },
        'diive': {
            'ustar_detection_mode': 'bootstrap',
            'ustar_bootstrap_detection_mode': 'oneflux',
            'ustar_bootstrap_percentiles': (16, 50, 84),
            'ustar_threshold_type': 'cut',
            'ustar_nighttime_only': False,
            'ustar_reference': False,
            'gapfill_main': 'xgb',
            'mds_mode': 'diive',
            'mds_fill_long_gaps': True,
            'partition_method': 'nighttime',
            'partition_mode': 'diive',
            'partition_gapfill_method': None,
            'partition_reference': False,
        },
    }

    def test_each_preset_gives_expected_kwargs(self):
        import dataclasses
        from diive.flux.postprocessingchain import PRESETS, FluxConfig, apply_preset
        self.assertEqual(set(PRESETS), set(self.EXPECTED))
        for name, expected in self.EXPECTED.items():
            with self.subTest(preset=name):
                self.assertEqual(dict(PRESETS[name].fields), expected)
                cfg = apply_preset(FluxConfig(fluxcol='FC'), name)
                values = dataclasses.asdict(cfg)
                self.assertEqual({k: values[k] for k in expected}, expected)
                self.assertTrue(PRESETS[name].harnesses)

    def test_preset_modes_exist(self):
        from diive.flux.lowres.ustar_detection import USTAR_MODES
        from diive.flux.partitioning.nee import PARTITION_METHODS, PARTITION_MODES
        from diive.flux.postprocessingchain import PRESETS
        for preset in PRESETS.values():
            with self.subTest(preset=preset.name):
                self.assertIn(preset.fields['ustar_bootstrap_detection_mode'], USTAR_MODES)
                self.assertIn(preset.fields['partition_method'], PARTITION_METHODS)
                self.assertIn(preset.fields['partition_mode'], PARTITION_MODES)
                self.assertIn(preset.fields['mds_mode'], ('diive', 'oneflux', 'reddyproc'))

    def test_oneflux_preset_states_ref_limit(self):
        from diive.flux.postprocessingchain import PRESETS, presets
        self.assertIn('L74', PRESETS['oneflux-1.3.7'].description)
        self.assertIn('L74', presets.__doc__)

    def test_user_settings_win(self):
        from diive.flux.postprocessingchain import FluxConfig, apply_preset
        cfg = FluxConfig(fluxcol='FC', mds_mode='reddyproc', ustar_reference=False,
                         ustar_bootstrap_percentiles=(5, 50, 95))
        out = apply_preset(cfg, 'oneflux-1.3.7')
        self.assertEqual(out.mds_mode, 'reddyproc')  # user setting kept
        self.assertEqual(out.ustar_bootstrap_percentiles, (5, 50, 95))
        self.assertEqual(out.ustar_threshold_type, 'vut')  # default -> preset
        self.assertTrue(out.ustar_reference)  # False is the default, so the preset sets it
        self.assertEqual(cfg.ustar_threshold_type, 'cut')  # input unchanged

    def test_unknown_preset_raises(self):
        from diive.flux.postprocessingchain import FluxConfig, apply_preset
        with self.assertRaisesRegex(ValueError, 'Unknown preset'):
            apply_preset(FluxConfig(fluxcol='FC'), 'oneflux')

    def test_run_chain_applies_preset(self):
        """run_chain validates the config after the preset: the preset's
        bootstrap detection and partitioning ask for their driver columns."""
        from types import SimpleNamespace
        from diive.flux.postprocessingchain import FluxConfig, run_chain
        data = SimpleNamespace(meta=SimpleNamespace(fluxcol='FC', fluxbasevar='CO2'))
        cfg = FluxConfig(fluxcol='FC', gapfill_rf=False, mds_swin='SW_IN',
                         mds_ta='TA', mds_vpd='VPD')
        with self.assertRaises(ValueError) as ctx:
            run_chain(data, cfg, preset='oneflux-1.3.7')
        msg = str(ctx.exception)
        self.assertIn("ustar_bootstrap_ta_col (ustar_detection_mode='bootstrap')", msg)
        self.assertIn("partition_mode='oneflux'", msg)
        with self.assertRaisesRegex(ValueError, 'ustar_thresholds'):
            run_chain(data, cfg)  # no preset: constant mode needs thresholds


class TestRunChainStorageOptions(unittest.TestCase):
    """run_chain passes the FluxConfig storage options to run_level31."""

    def test_storage_fields_reach_run_level31(self):
        from types import SimpleNamespace
        from unittest import mock
        from diive.flux.postprocessingchain import FluxConfig, run_chain

        class _Stop(Exception):
            pass

        def _fake_level31(data, **kwargs):
            raise _Stop(kwargs)

        cfg = FluxConfig(
            fluxcol='FC', ustar_thresholds=[0.1], ustar_labels=['CUT_50'],
            gapfill_main=None, gapfill_mds=False, gapfill_rf=False,
            storage_col='co2_strg', screen_storage_term=True,
            storage_screening={'n_sigma': 7},
            storage_concentration_col='CO2_MOLAR_DENSITY',
            storage_restart_screening={'skip_after_gaps': 3},
            storage_concentration_valid='CO2_VALID')
        import pandas as pd
        # The input columns of the default Level-2 tests, checked before the run
        l2_cols = ['FC_SSITC_TEST', 'EXPECT_NR', 'CO2_NR', 'FC_SCF', 'CO2_VM97_TEST']
        strg_cols = ['co2_strg', 'CO2_MOLAR_DENSITY', 'CO2_VALID']  # checked too
        data = SimpleNamespace(meta=SimpleNamespace(fluxcol='FC', fluxbasevar='CO2'),
                               full_df=pd.DataFrame(columns=l2_cols + strg_cols))
        mod = 'diive.flux.postprocessingchain.run_chain'
        with mock.patch(f'{mod}.run_level2', side_effect=lambda d, **kw: d), \
                mock.patch(f'{mod}.run_level31', side_effect=_fake_level31), \
                self.assertRaises(_Stop) as ctx:
            run_chain(data, cfg)
        kwargs = ctx.exception.args[0]
        self.assertEqual(kwargs['strgcol'], 'co2_strg')
        self.assertTrue(kwargs['screen_storage_term'])
        self.assertEqual(kwargs['storage_screening'], {'n_sigma': 7})
        self.assertEqual(kwargs['concentration_col'], 'CO2_MOLAR_DENSITY')
        self.assertEqual(kwargs['restart_screening'], {'skip_after_gaps': 3})
        self.assertEqual(kwargs['concentration_valid'], 'CO2_VALID')


class TestFluxConfigToml(unittest.TestCase):
    """FluxConfig.to_toml / from_toml round trip (#463)."""

    def _roundtrip(self, cfg):
        import tempfile
        from pathlib import Path
        from diive.flux.postprocessingchain import FluxConfig
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'cfg.toml'
            text = cfg.to_toml(path)
            self.assertEqual(path.read_text(encoding='utf-8'), text)
            return FluxConfig.from_toml(path), text

    def test_roundtrip(self):
        from diive.flux.postprocessingchain import FluxConfig
        cfg = FluxConfig(
            fluxcol='FC',
            ustar_thresholds={2021: {16: 0.17, 50: 0.21, 1.25: 0.1},
                              2022: {16: 0.18, 50: 0.22, 1.25: 0.11}},
            ustar_threshold_type='vut',
            ustar_bootstrap_percentiles=(5, 50, 95),
            level2_test_settings={
                'ssitc': {'apply': True,
                          'setflag_timeperiod': {2: [['2022-05-01', '2022-05-03']]}},
                'gas_completeness': {'apply': True},
            },
            gapfilling_features=['TA_1_1_1', 'SW_IN_1_1_1'],
            outlier_sigma_daytime=5.0,
            outlier_window_length=624,
            screen_storage_term=True,
            storage_screening={'n_sigma': 7, 'max_run': 5},
            storage_concentration_col='CO2_MOLAR_DENSITY',
            gapfill_rf=False,
            mds_swin='SW_IN "1" \\ x',
            mds_mode='oneflux',
            mds_fill_long_gaps=False,
            partition_method='nighttime',
        )
        back, text = self._roundtrip(cfg)
        self.assertEqual(back, cfg)
        self.assertIsInstance(back.ustar_bootstrap_percentiles, tuple)
        self.assertNotIn('gapfill_mds', text)  # default values are not written

    def test_default_config_writes_fluxcol_only(self):
        from diive.flux.postprocessingchain import FluxConfig
        cfg = FluxConfig(fluxcol='H')
        back, text = self._roundtrip(cfg)
        self.assertEqual(back, cfg)
        keys = [ln.split('=')[0].strip() for ln in text.splitlines()
                if ln and not ln.startswith('#')]
        self.assertEqual(keys, ['fluxcol'])

    def test_presets_roundtrip(self):
        from diive.flux.postprocessingchain import PRESETS, FluxConfig, apply_preset
        for name in PRESETS:
            with self.subTest(preset=name):
                cfg = apply_preset(FluxConfig(fluxcol='FC'), name)
                self.assertEqual(self._roundtrip(cfg)[0], cfg)

    def test_none_in_dict_is_left_out(self):
        from diive.flux.postprocessingchain import FluxConfig
        cfg = FluxConfig(fluxcol='FC', level2_test_settings={
            'ssitc': {'apply': True, 'setflag_timeperiod': None}})
        back, _ = self._roundtrip(cfg)
        self.assertEqual(back.level2_test_settings, {'ssitc': {'apply': True}})

    def test_unknown_key_raises(self):
        import tempfile
        from pathlib import Path
        from diive.flux.postprocessingchain import FluxConfig
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'cfg.toml'
            path.write_text('fluxcol = "FC"\nmds_mod = "oneflux"\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'mds_mod'):
                FluxConfig.from_toml(path)

    def test_none_for_non_none_default_raises(self):
        from diive.flux.postprocessingchain import FluxConfig
        with self.assertRaisesRegex(ValueError, 'no null'):
            FluxConfig(fluxcol='FC', mds_mode=None).to_toml()


class TestSiteFile(unittest.TestCase):
    """Site file, run_site and the diive command line."""

    SITE = """
[site]
id = "CH-AWS"
lat = 46.583056
lon = 9.790639
utc_offset = 1

[input]
files = ["{pattern}"]
filetype = "EDDYPRO-FLUXNET-CSV-30MIN"

[input.derived]
VPD_kPa = {{ from = "VPD_EP", factor = 0.1 }}

[init]
nighttime_threshold = 20

[flux.FC]
ustar_thresholds = [0.1]
ustar_labels = ["CUT_50"]
gapfill_main = "mds"
gapfill_rf = false
mds_swin = "SW_IN_1_1_1"
mds_ta = "TA_1_1_1"
mds_vpd = "VPD_kPa"
"""

    def setUp(self):
        import tempfile
        from pathlib import Path
        from diive.configs.exampledata import DIR_PATH
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        pattern = (Path(DIR_PATH) / 'exampledata_EDDYPRO-FLUXNET-CSV-30MIN_CH-AWS_*.csv').as_posix()
        self.site_text = self.SITE.format(pattern=pattern)

    def tearDown(self):
        self._tmp.cleanup()

    def test_set_decision_file(self):
        from diive.flux.postprocessingchain.site import read_site_file, set_decision_file
        site = self.tmp / 'site.toml'
        text = self.site_text.replace('[input]\n', '[input]\n# input files\n')
        site.write_bytes(text.replace('\n', '\r\n').encode('utf-8'))
        (self.tmp / 'decisions.toml').write_text('', encoding='utf-8')
        (self.tmp / 'sub').mkdir()
        (self.tmp / 'sub' / 'other.toml').write_text('', encoding='utf-8')

        # New key: added to [input], before [input.derived]. Comments and line ends stay.
        self.assertEqual(set_decision_file(site, self.tmp / 'decisions.toml'), 'decisions.toml')
        raw = site.read_bytes().decode('utf-8')
        self.assertNotIn('\n', raw.replace('\r\n', ''))
        lines = raw.split('\r\n')
        self.assertIn('# input files', lines)
        self.assertLess(lines.index('decisions = "decisions.toml"'), lines.index('[input.derived]'))
        self.assertEqual(read_site_file(site).decisions, (self.tmp / 'decisions.toml').resolve())

        # Existing key: its line changes, the path is relative to the site file.
        self.assertEqual(set_decision_file(site, self.tmp / 'sub' / 'other.toml'),
                         'sub/other.toml')
        raw = site.read_bytes().decode('utf-8')
        self.assertEqual(raw.count('decisions ='), 1)
        self.assertIn('decisions = "sub/other.toml"', raw)

        # A decision file that does not exist: error, file unchanged.
        before = site.read_bytes()
        with self.assertRaises(ValueError):
            set_decision_file(site, self.tmp / 'missing.toml')
        self.assertEqual(site.read_bytes(), before)

        # None removes the key.
        self.assertIsNone(set_decision_file(site, None))
        self.assertNotIn('decisions', site.read_bytes().decode('utf-8'))
        self.assertIsNone(read_site_file(site).decisions)

    def _site(self, text=None, name='CH-AWS.toml'):
        path = self.tmp / name
        path.write_text(text if text is not None else self.site_text, encoding='utf-8')
        return path

    def test_read_site_file(self):
        from diive.flux.postprocessingchain import FluxConfig, read_site_file
        site = read_site_file(self._site())
        self.assertEqual((site.site_id, site.utc_offset), ('CH-AWS', 1))
        self.assertEqual(dict(site.init), {'nighttime_threshold': 20})
        self.assertEqual(site.fluxes['FC'].config,
                         FluxConfig(fluxcol='FC', ustar_thresholds=[0.1], ustar_labels=['CUT_50'],
                                    gapfill_main='mds', gapfill_rf=False, mds_swin='SW_IN_1_1_1',
                                    mds_ta='TA_1_1_1', mds_vpd='VPD_kPa'))
        self.assertIsNone(site.fluxes['FC'].preset)
        self.assertEqual(len(site.input_paths()), 1)

    def test_derived_column(self):
        import pandas as pd
        from diive.flux.postprocessingchain import load_site_input, read_site_file
        df, removed = load_site_input(read_site_file(self._site()))
        pd.testing.assert_series_equal(df['VPD_kPa'], df['VPD_EP'] * 0.1, check_names=False)
        self.assertNotIn('SW_IN_POT', df.columns)
        self.assertEqual(removed, ['SW_IN_POT'])

    def test_errors(self):
        from diive.flux.postprocessingchain import read_site_file
        cases = {
            "unknown setting.*Did you mean 'mds_mode'": self.site_text + 'mds_mod = "oneflux"\n',
            'Unknown preset': self.site_text + 'preset = "oneflux"\n',
            'remove .fluxcol.': self.site_text + 'fluxcol = "FC"\n',
            'unknown filetype': self.site_text.replace('EDDYPRO-FLUXNET-CSV-30MIN', 'EP'),
            r"missing key\(s\) \['utc_offset'\]": self.site_text.replace('utc_offset = 1', ''),
            r'\[init\]: unknown key': self.site_text.replace('nighttime_threshold', 'night'),
        }
        for msg, text in cases.items():
            with self.subTest(msg), self.assertRaisesRegex(ValueError, msg):
                read_site_file(self._site(text))
        site = read_site_file(self._site(self.site_text.replace('CH-AWS_*', 'NOPE_*')))
        with self.assertRaises(FileNotFoundError):
            site.input_paths()

    def test_run_site_writes_project(self):
        from diive.core.io.project import load_project
        from diive.flux.postprocessingchain import run_site
        with self.assertRaisesRegex(ValueError, 'no \\[flux'):
            run_site(self._site(), fluxes=['LE'])
        folder = run_site(self._site())
        self.assertEqual(folder, self.tmp / 'CH-AWS_fluxchain.diive')
        for f in ('data.parquet', 'project.json', 'site.toml', 'report.md', 'report.html'):
            self.assertTrue((folder / f).is_file(), f)
        project = load_project(folder)
        self.assertEqual(project.extras['site']['latitude'], 46.583056)
        self.assertIn('VPD_kPa', project.data.columns)  # input columns are kept
        self.assertTrue(any(str(c).endswith('_gfMDS') or 'gfMDS' in str(c)
                            for c in project.data.columns))
        report = (folder / 'report.md').read_text(encoding='utf-8')
        self.assertIn('## Flux FC', report)
        self.assertIn('L4.1', report)
        self.assertIn('VPD_kPa = VPD_EP * 0.1', report)

    def test_run_site_writes_record(self):
        import json
        from diive.flux.postprocessingchain import methods_text, read_site_file, run_site
        from diive.flux.postprocessingchain.record import file_sha256
        folder = run_site(self._site())
        record = json.loads((folder / 'record.json').read_text(encoding='utf-8'))['FC']
        path = read_site_file(self._site()).input_paths()[0]
        self.assertEqual(record['inputs'], [{'path': path.name, 'bytes': path.stat().st_size,
                                             'sha256': file_sha256(path)}])
        self.assertEqual(record['config']['mds_vpd'], 'VPD_kPa')
        self.assertEqual(record['site']['utc_offset'], 1)
        self.assertEqual(record['ustar']['thresholds'], {'CUT_50': 0.1})
        self.assertEqual(record['gapfilling']['mds']['mode'], 'diive')
        self.assertEqual(record['gapfilling']['mds']['scenarios'], ['CUT_50'])
        counts = record['records']
        self.assertGreater(counts['L2'], counts['L3.3']['CUT_50'])
        self.assertLessEqual(counts['L3.2'], counts['L3.1'])
        report = (folder / 'report.md').read_text(encoding='utf-8')
        self.assertIn(methods_text(record), report)
        self.assertIn('Reichstein, M. et al. (2005)', report)
        self.assertIn('MISSING', record['quality_tests'])
        self.assertEqual(record['storage']['storage_col'], 'SC_SINGLE')
        self.assertEqual(record['outliers']['tests'], ['OUTLIER_ABSLIM', 'OUTLIER_HAMPEL'])
        self.assertEqual(record['outliers']['hampel']['n_sigma_daytime'], 5.5)
        self.assertEqual(record['site']['time_resolution_minutes'], 30)
        self.assertIn('Hampel filter on the double differences of the flux', report)
        self.assertIn('window 13 days', report)
        budget = record['budget']['NEE']
        self.assertEqual(budget['units'], 'gC m-2')
        self.assertEqual(budget['levels'], {'ustar': ['CUT_50'], 'gapfilling': ['mds']})
        self.assertEqual(budget['main_member'], {'ustar': 'CUT_50', 'gapfilling': 'mds'})
        self.assertIn('| Year | CUT_50 (gC m-2) |\n', report)  # one member: no range

    def test_run_site_with_decisions(self):
        import json
        from diive.flux.postprocessingchain import DecisionLog, read_site_file, run_site
        DecisionLog(utc_offset=1).add(
            'FC', 'remove', '2021-07-05', '2021-07-06', 'window dirty', author='LH',
            decided='2021-07-08').write(self.tmp / 'decisions.toml')
        text = self.site_text.replace('filetype = "EDDYPRO-FLUXNET-CSV-30MIN"\n',
                                      'filetype = "EDDYPRO-FLUXNET-CSV-30MIN"\n'
                                      'decisions = "decisions.toml"\n')
        folder = run_site(self._site(text))
        self.assertTrue((folder / 'decisions.toml').is_file())
        record = json.loads((folder / 'record.json').read_text(encoding='utf-8'))['FC']
        (d,) = record['decisions']
        self.assertEqual((d['variable'], d['reason'], d['decided']),
                         ('FC', 'window dirty', '2021-07-08'))
        self.assertGreater(d['n_records'], 0)
        self.assertEqual(record['outliers']['tests'],
                         ['OUTLIER_MANUAL', 'OUTLIER_ABSLIM', 'OUTLIER_HAMPEL'])
        self.assertIn('hampel', record['outliers'])
        report = (folder / 'report.md').read_text(encoding='utf-8')
        self.assertIn('| FC | 2021-07-05 to 2021-07-06 | remove |', report)
        self.assertIn('removed by hand', report)
        with self.assertRaisesRegex(ValueError, "decision file 'nope.toml' not found"):
            read_site_file(self._site(text.replace('decisions.toml', 'nope.toml')))

    def test_cli(self):
        from diive.cli import main
        out = self.tmp / 'out.diive'
        self.assertEqual(main(['fluxchain', 'run', str(self._site()), '--flux', 'FC', '--out', str(out)]), 0)
        self.assertTrue((out / 'report.html').is_file())
        bad = self._site(self.site_text.replace('id = ', 'name = '), name='bad.toml')
        self.assertEqual(main(['fluxchain', 'run', str(bad)]), 1)

    def test_plan(self):
        from diive.cli import main
        from diive.flux.postprocessingchain import plan_site
        plan = plan_site(self._site())
        self.assertTrue(plan.ok)
        self.assertEqual(plan.records, 1488)
        flux = plan.fluxes['FC']
        self.assertEqual(flux.levels, ('L2', 'L3.1', 'L3.2', 'L3.3', 'L4.1'))
        self.assertEqual(dict(flux.steps)['L3.3'], 'given u* thresholds 0.1 (CUT_50)')
        self.assertEqual(dict(flux.steps)['L4.1'], 'gap-filling MDS (diive) (main)')
        self.assertIn('Ready to run.', plan.text())
        # Without the MDS drivers the run would stop, but not when it ends at L3.3
        drivers = 'mds_swin = "SW_IN_1_1_1"\nmds_ta = "TA_1_1_1"\nmds_vpd = "VPD_kPa"\n'
        no_drivers = self._site(self.site_text.replace(drivers, ''), name='nodrivers.toml')
        plan = plan_site(no_drivers)
        self.assertFalse(plan.ok)
        self.assertIn('PROBLEM: settings are missing.', plan.text())
        self.assertIn('sw_in_f = "SW_IN_1_1_1"  # incoming radiation, gap-filled, for mds_swin',
                      plan.fluxes['FC'].problems[0])
        plan = plan_site(no_drivers, until='L3.3')
        self.assertTrue(plan.ok)
        self.assertEqual(plan.fluxes['FC'].levels, ('L2', 'L3.1', 'L3.2', 'L3.3'))
        missing = self._site(self.site_text.replace('CH-AWS_*', 'NOPE_*'), name='missing.toml')
        plan = plan_site(missing)
        self.assertFalse(plan.ok)
        self.assertIn('NO FILE FOUND', plan.text())
        self.assertEqual(plan.fluxes['FC'].steps, ())
        self.assertEqual(main(['fluxchain', 'plan', str(self._site())]), 0)
        self.assertEqual(main(['fluxchain', 'plan', str(no_drivers)]), 1)
        self.assertEqual(main(['fluxchain', 'plan', str(no_drivers), '--until', 'L3.3']), 0)

    def test_check_site_values(self):
        from diive.cli import main
        from diive.flux.postprocessingchain import read_site_file
        text = (self.site_text.replace('id = "CH-AWS"', 'id = ""')
                .replace('lat = 46.583056', 'lat = 146.6')
                .replace('lon = 9.790639', 'lon = nan')
                .replace('utc_offset = 1', 'utc_offset = 1.5'))
        bad = self._site(text, name='badsite.toml')
        with self.assertRaises(ValueError) as cm:
            read_site_file(bad)
        for part in ('[site] id', '[site] lat = 146.6', '[site] lon = nan',
                     '[site] utc_offset = 1.5'):
            self.assertIn(part, str(cm.exception))
        # A message, not a traceback
        self.assertEqual(main(['fluxchain', 'check', str(bad)]), 1)

    def test_check(self):
        from diive.cli import main
        from diive.flux.postprocessingchain import plan_site
        plan = plan_site(self._site())
        self.assertEqual(plan.resolution, '30min')
        self.assertIn('Time resolution: 30min', plan.text())
        # The MDS drivers are not in [roles]: a note says in which units they are read
        self.assertIn('NOTE: not declared in [roles], so read in these units: '
                      'mds_swin = SW_IN_1_1_1 (W m-2), mds_ta = TA_1_1_1 (degC), '
                      'mds_vpd = VPD_kPa (kPa)', plan.text())
        # Values out of range stop the run, for the levels that run
        text = self.site_text.replace('ustar_thresholds = [0.1]', 'ustar_thresholds = [-0.1]')
        text += 'outlier_sigma_daytime = 0\n'
        bad = self._site(text, name='values.toml')
        (problem,) = plan_site(bad).fluxes['FC'].problems
        self.assertIn('outlier_sigma_daytime=0 (must be a number above 0)', problem)
        self.assertIn('ustar_thresholds [-0.1]', problem)
        (problem,) = plan_site(bad, until='L3.2').fluxes['FC'].problems
        self.assertNotIn('ustar_thresholds', problem)
        self.assertTrue(plan_site(bad, until='L3.1').ok)
        # Without u* thresholds, a run up to L3.2 needs none
        no_ustar = self._site(self.site_text.replace('ustar_thresholds = [0.1]\n', ''),
                              name='noustar.toml')
        self.assertFalse(plan_site(no_ustar).ok)
        self.assertTrue(plan_site(no_ustar, until='L3.2').ok)
        # A missing column of a Level-2 test, and a short message without all columns
        text = self.site_text + 'level2_test_settings = { ssitc = { apply = true, col = "NOPE" } }\n'
        (problem,) = plan_site(self._site(text, name='l2.toml')).fluxes['FC'].problems
        self.assertIn("Level-2 test ssitc: column 'NOPE'", problem)
        self.assertRegex(problem, r'The data have \d+ columns')
        self.assertNotIn("'FC_SSITC_TEST'", problem)
        self.assertEqual(main(['fluxchain', 'check', str(self._site())]), 0)

    def test_cli_setup(self):
        from diive.cli import main
        folder = self.tmp / 'new'
        self.assertEqual(main(['fluxchain', 'setup', str(folder), '--site-id', 'CH-XYZ']), 0)
        site = folder / 'CH-XYZ.toml'
        self.assertTrue(site.is_file())
        self.assertEqual(main(['fluxchain', 'setup', str(folder), '--site-id', 'CH-XYZ']), 1)  # exists
        self.assertEqual(main(['fluxchain', 'setup', str(folder), '--site-id', 'CH-XYZ', '--force']), 0)
        # The untouched template is not ready
        self.assertEqual(main(['fluxchain', 'check', str(site)]), 1)

    def test_run_until(self):
        import json
        from diive.cli import main
        from diive.flux.postprocessingchain import FluxConfig, init_flux_data, run_chain
        out = self.tmp / 'until.diive'
        self.assertEqual(main(['fluxchain', 'run', str(self._site()), '--until', 'L3.2', '--out', str(out)]), 0)
        record = json.loads((out / 'record.json').read_text(encoding='utf-8'))['FC']
        self.assertEqual(record['levels'], ['L2', 'L3.1', 'L3.2'])
        self.assertEqual(record['budget'], {})
        self.assertIn('| Stopped after | L3.2 |', (out / 'report.md').read_text(encoding='utf-8'))
        data = init_flux_data(df=_eddypro_input(), fluxcol='FC', site_lat=46.583056,
                              site_lon=9.790639, utc_offset=1)
        with self.assertRaisesRegex(ValueError, 'until must be one of'):
            run_chain(data, FluxConfig(fluxcol='FC', ustar_thresholds=[0.1]), until='L5')

    def test_change_report(self):
        import json
        from diive.flux.postprocessingchain import run_site
        folder = run_site(self._site(), figures=False)
        self.assertFalse((folder / 'changes.txt').exists())
        first = json.loads((folder / 'record.json').read_text(encoding='utf-8'))['FC']
        # Same settings again: no changes, the old record goes to history/
        run_site(self._site(), figures=False, fresh=True)
        text = (folder / 'changes.txt').read_text(encoding='utf-8')
        self.assertIn('No changes.', text)
        (kept,) = (folder / 'history').glob('record_*.json')
        # The old report too
        self.assertEqual(sorted(p.suffix for p in (folder / 'history').glob('report_*')),
                         ['.html', '.md'])
        self.assertEqual(json.loads(kept.read_text(encoding='utf-8'))['FC']['created'],
                         first['created'])
        # Another threshold: the threshold, the counts and the annual sums change
        run_site(self._site(self.site_text.replace('[0.1]', '[0.12]')), figures=False)
        text = (folder / 'changes.txt').read_text(encoding='utf-8')
        self.assertIn('FC  ustar.thresholds.CUT_50: 0.1 -> 0.12', text)
        self.assertIn('FC  records.L3.3.CUT_50:', text)
        self.assertIn('FC  budget.NEE.years.2021.median:', text)
        report = (folder / 'report.md').read_text(encoding='utf-8')
        self.assertIn('## Changes since the previous run', report)
        self.assertIn('- `FC  ustar.thresholds.CUT_50: 0.1 -> 0.12`', report)
        project = json.loads((folder / 'project.json').read_text(encoding='utf-8'))
        self.assertTrue(json.dumps(project).count('history/record_'))
        # A record that cannot be read gives a warning and no change report
        (folder / 'record.json').write_text('{', encoding='utf-8')
        (folder / 'changes.txt').unlink()
        run_site(self._site(), figures=False)
        self.assertFalse((folder / 'changes.txt').exists())

    def test_run_site_with_roles(self):
        import json
        from diive.flux.postprocessingchain import read_site_file, run_site
        drivers = 'mds_swin = "SW_IN_1_1_1"\nmds_ta = "TA_1_1_1"\nmds_vpd = "VPD_kPa"\n'
        self.assertIn(drivers, self.site_text)
        text = self.site_text.replace(drivers, '') + (
            '\n[roles]\nconvention = "fluxnet"\nta_f = "TA_1_1_1"\nsw_in_f = "SW_IN_1_1_1"\n'
            'vpd_f = { column = "VPD_EP", unit = "hPa" }\n')
        site = read_site_file(self._site(text))
        self.assertEqual(site.roles.to_dict()['vpd_f'], {'column': 'VPD_EP', 'unit': 'hPa'})
        folder = run_site(site)
        record = json.loads((folder / 'record.json').read_text(encoding='utf-8'))['FC']
        self.assertEqual(record['roles']['vpd_f'],
                         {'column': 'VPD_EP', 'unit': 'hPa', 'chain_column': 'VPD_EP_kPa'})
        self.assertEqual(record['roles']['ustar'], {'column': 'USTAR', 'unit': 'm s-1'})
        self.assertEqual((record['config']['mds_ta'], record['config']['mds_vpd']),
                         ('TA_1_1_1', 'VPD_EP_kPa'))
        report = (folder / 'report.md').read_text(encoding='utf-8')
        self.assertIn('vpd_f = VPD_EP (hPa) -> VPD_EP_kPa', report)
        bad = text.replace('unit = "hPa"', 'unit = "mbar"')
        with self.assertRaisesRegex(ValueError, r"\[roles\]: Role 'vpd_f': unknown unit"):
            read_site_file(self._site(bad))


class TestRoles(unittest.TestCase):
    """Variable roles and units declared once (#467)."""

    COLUMNS = ['FC', 'USTAR', 'TA', 'TA_1_1_1', 'SW_IN_1_1_1', 'VPD', 'TA_F', 'VPD_F',
               'SW_IN_F', 'SW_IN_F_QC', 'TA_F_QC']

    def test_resolve_fluxnet(self):
        from diive.flux.postprocessingchain import Roles
        got = {m.role: (m.column, m.unit, m.chain_column)
               for m in Roles.fluxnet().resolve(self.COLUMNS)}
        self.assertEqual(got, {
            'ustar': ('USTAR', 'm s-1', 'USTAR'),
            'ta': ('TA', 'degC', 'TA'),  # the unqualified name wins over TA_1_1_1
            'ta_f': ('TA_F', 'degC', 'TA_F'),
            'sw_in': ('SW_IN_1_1_1', 'W m-2', 'SW_IN_1_1_1'),  # one qualified column
            'sw_in_f': ('SW_IN_F', 'W m-2', 'SW_IN_F'),
            'vpd': ('VPD', 'hPa', 'VPD_kPa'),
            'vpd_f': ('VPD_F', 'hPa', 'VPD_F_kPa'),
            'ta_f_qc': ('TA_F_QC', '-', 'TA_F_QC'),
            'sw_in_f_qc': ('SW_IN_F_QC', '-', 'SW_IN_F_QC'),
        })

    def test_set_and_errors(self):
        from diive.flux.postprocessingchain import Roles
        roles = Roles.fluxnet().set(ta='TA_1_1_1', vpd_f=('VPD_F', 'kPa'), vpd=None)
        got = {m.role: (m.column, m.chain_column) for m in roles.resolve(self.COLUMNS)}
        self.assertEqual(got['ta'], ('TA_1_1_1', 'TA_1_1_1'))
        self.assertEqual(got['vpd_f'], ('VPD_F', 'VPD_F'))
        self.assertNotIn('vpd', got)
        self.assertEqual(Roles().set(ta=('T_K', 'K')).resolve(['T_K'])[0].chain_column,
                         'T_K_degC')
        with self.assertRaisesRegex(ValueError,
                                    r"matches 2 columns \['SW_IN_1_1_1', 'SW_IN_1_2_1'\]"):
            Roles.fluxnet().resolve(['SW_IN_1_1_1', 'SW_IN_1_2_1'])
        with self.assertRaisesRegex(KeyError, "'TA_X' is not in the data"):
            Roles().set(ta='TA_X').resolve(self.COLUMNS)
        with self.assertRaisesRegex(ValueError, 'Unknown role'):
            Roles().set(rh='RH')
        with self.assertRaisesRegex(ValueError, "unknown unit 'F'"):
            Roles().set(ta=('TA', 'F'))

    def test_dict_round_trip(self):
        from diive.flux.postprocessingchain import Roles
        roles = Roles.fluxnet().set(ta_f='TA_1_1_1', vpd_f=('VPD_EP', 'hPa'), vpd=None)
        d = roles.to_dict()
        self.assertEqual(d, {'convention': 'fluxnet',
                             'ta_f': {'column': 'TA_1_1_1', 'unit': 'degC'},
                             'vpd': False,
                             'vpd_f': {'column': 'VPD_EP', 'unit': 'hPa'}})
        self.assertEqual(Roles.from_dict(d), roles)
        self.assertEqual(Roles.from_dict({'ta': 'T'}).entries['ta'].unit, 'degC')
        with self.assertRaisesRegex(ValueError, 'Unknown roles convention'):
            Roles.from_dict({'convention': 'icos'})

    def test_init_flux_data(self):
        import pandas as pd
        from diive.flux.postprocessingchain import Roles, init_flux_data
        df = _eddypro_input()
        roles = Roles.fluxnet().set(ta_f='TA_1_1_1', sw_in_f='SW_IN_1_1_1',
                                    vpd_f=('VPD_EP', 'hPa'))
        data = init_flux_data(df=df, fluxcol='FC', site_lat=46.583056, site_lon=9.790639,
                              utc_offset=1, roles=roles)
        self.assertEqual(data.meta.ustarcol, 'USTAR')
        self.assertEqual({m.role: m.chain_column for m in data.meta.roles},
                         {'ustar': 'USTAR', 'ta': 'TA_1_1_1', 'ta_f': 'TA_1_1_1',
                          'sw_in': 'SW_IN_1_1_1', 'sw_in_f': 'SW_IN_1_1_1',
                          'vpd_f': 'VPD_EP_kPa'})
        pd.testing.assert_series_equal(data.full_df['VPD_EP_kPa'],
                                       data.full_df['VPD_EP'] * 0.1, check_names=False)
        self.assertNotIn('VPD_EP_kPa', df.columns)  # the caller's frame is not changed
        df['VPD_EP_kPa'] = 1.0
        with self.assertRaisesRegex(ValueError, "converted column 'VPD_EP_kPa' is already"):
            init_flux_data(df=df, fluxcol='FC', site_lat=46.583056, site_lon=9.790639,
                           utc_offset=1, roles=roles)

    def test_config_with_roles(self):
        from diive.flux.postprocessingchain import FluxConfig, Roles, config_with_roles
        matched = Roles.fluxnet().resolve(self.COLUMNS)
        cfg, filled = config_with_roles(
            FluxConfig(fluxcol='FC', mds_ta='TA_OWN', gapfill_main='mds', gapfill_rf=False),
            matched)
        # MDS only. The given mds_ta wins, and its QC flag is not taken from the roles.
        self.assertEqual(filled, ['mds_swin', 'mds_vpd', 'mds_swin_qc'])
        self.assertEqual((cfg.mds_swin, cfg.mds_ta, cfg.mds_vpd, cfg.mds_swin_qc, cfg.mds_ta_qc),
                         ('SW_IN_F', 'TA_OWN', 'VPD_F_kPa', 'SW_IN_F_QC', None))
        self.assertIsNone(cfg.partition_ta)
        cfg, filled = config_with_roles(
            FluxConfig(fluxcol='FC', gapfill_mds=False, gapfill_rf=True,
                       ustar_detection_mode='bootstrap', partition_method='daytime'), matched)
        self.assertEqual(cfg.gapfilling_features, ['TA_F', 'SW_IN_F', 'VPD_F_kPa'])
        self.assertEqual((cfg.ustar_bootstrap_ta_col, cfg.ustar_bootstrap_swin_col),
                         ('TA', 'SW_IN_1_1_1'))
        self.assertEqual((cfg.partition_ta, cfg.partition_sw_in, cfg.partition_ta_f,
                          cfg.partition_sw_in_f, cfg.partition_vpd_f),
                         ('TA', 'SW_IN_1_1_1', 'TA_F', 'SW_IN_F', 'VPD_F_kPa'))
        self.assertIsNone(cfg.mds_ta)
        cfg, _ = config_with_roles(
            FluxConfig(fluxcol='FC', gapfill_mds=False, gapfill_rf=False,
                       partition_daytime_reddyproc=True, partition_vpd_in_kpa=False), matched)
        self.assertIsNone(cfg.partition_vpd_f)  # the roles give kPa, the config wants hPa
        cfg, filled = config_with_roles(FluxConfig(fluxcol='FC', ustar_nighttime_only=True,
                                                   gapfill_main=None, gapfill_mds=False,
                                                   gapfill_rf=False),
                                        matched)
        self.assertEqual((filled, cfg.ustar_swin_col), (['ustar_swin_col'], 'SW_IN_1_1_1'))


class TestDecisionLog(unittest.TestCase):
    """Log of manual QC decisions (#465)."""

    @staticmethod
    def _df(name='TIMESTAMP_MIDDLE', offset='15min'):
        import numpy as np
        import pandas as pd
        ix = pd.date_range('2021-07-01', periods=48 * 10, freq='30min') + pd.Timedelta(offset)
        ix.name = name
        return pd.DataFrame({'FC': np.arange(len(ix), dtype=float), 'TA': 20.0}, index=ix)

    def test_decision_checks(self):
        from diive.preprocessing import Decision
        cases = {'unknown action': dict(action='drop'),
                 'a reason is required': dict(reason=' '),
                 "'value' is required": dict(action='set_value'),
                 'not allowed otherwise': dict(value=1.0),
                 'is after end': dict(start='2021-07-03', end='2021-07-02')}
        for msg, kw in cases.items():
            args = dict(variable='FC', action='remove', start='2021-07-02', end='2021-07-02',
                        reason='test', **{})
            args.update(kw)
            with self.subTest(msg), self.assertRaisesRegex(ValueError, msg):
                Decision(**args)

    def test_mask_conventions(self):
        from diive.preprocessing import Decision
        d = Decision('FC', 'remove', '2021-07-02', '2021-07-03', 'test')
        for name, offset in (('TIMESTAMP_MIDDLE', '15min'), ('TIMESTAMP_END', '30min'),
                             ('TIMESTAMP_START', '0min')):
            df = self._df(name, offset)
            with self.subTest(name):
                mask = d.mask(df.index)
                self.assertEqual(mask.sum(), 96)  # two whole days
                self.assertEqual(df.index[mask][0].strftime('%d %H:%M'),
                                 {'TIMESTAMP_MIDDLE': '02 00:15', 'TIMESTAMP_END': '02 00:30',
                                  'TIMESTAMP_START': '02 00:00'}[name])
        d = Decision('FC', 'remove', '2021-07-02 10:00', '2021-07-02 12:00', 'test')
        self.assertEqual(d.mask(self._df().index).sum(), 4)

    def test_apply(self):
        from diive.preprocessing import DecisionLog
        df = self._df()
        df.loc['2021-07-05', 'TA'] = float('nan')
        log = (DecisionLog()
               .add('FC', 'remove', '2021-07-02', '2021-07-02', 'window dirty', author='LH')
               .add('TA', 'set_value', '2021-07-05', '2021-07-06', 'sensor test', value=0.0)
               .add('RH', 'remove', '2021-07-01', '2021-07-01', 'not in the data'))
        out, applied = log.apply(df)
        self.assertEqual(int(out['FC'].isna().sum()), 48)
        self.assertEqual(int((out['TA'] == 0).sum()), 96)
        self.assertEqual([a.n_records for a in applied], [48, 48, None])  # TA: 48 had data
        self.assertFalse(df['FC'].isna().any())  # input not changed
        out, applied = log.apply(df, skip=('FC',))
        self.assertFalse(out['FC'].isna().any())
        self.assertEqual(len(applied), 2)
        self.assertEqual([a.n_records for a in log.count(df, 'FC')], [48])
        self.assertEqual(log.remove_dates('TA'), [])
        (lo, hi), = log.remove_dates('FC')
        self.assertEqual((str(lo), str(hi)), ('2021-07-02 00:00:00', '2021-07-02 23:59:59.999999999'))

    def test_toml_round_trip(self):
        import datetime as dt
        import tempfile
        from pathlib import Path
        from diive.preprocessing import DecisionLog
        log = DecisionLog(utc_offset=1).add(
            'FC', 'remove', '2021-07-02', '2021-07-02 12:00', 'window "dirty"', author='LH',
            decided='2021-07-10').add('TA', 'set_value', '2021-07-05', '2021-07-05', 'test',
                                      value=1.5)
        self.assertEqual(log.decisions[1].decided, dt.date.today().isoformat())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'decisions.toml'
            log.write(path)
            self.assertIn('decided = 2021-07-10\n', path.read_text(encoding='utf-8'))
            self.assertEqual(DecisionLog.read(path), log)
            path.write_text('[[decision]]\nvariable = "FC"\naction = "remove"\n'
                            'start = 2021-07-02\nend = 2021-07-02\nreason = "x"\nwho = "LH"\n',
                            encoding='utf-8')
            with self.assertRaisesRegex(ValueError, r"decision 1: unknown key\(s\) \['who'\]"):
                DecisionLog.read(path)
        with self.assertRaisesRegex(ValueError, 'UTC offset 1, the data 2'):
            log.check_utc_offset(2)

    def test_chain(self):
        from diive.flux.postprocessingchain import (
            DecisionLog, init_flux_data, make_level32_detector, run_level2, run_level31,
            run_level32)
        df = _eddypro_input()
        log = (DecisionLog(utc_offset=1)
               .add('FC', 'remove', '2021-07-05', '2021-07-06', 'window dirty')
               .add('TA_1_1_1', 'set_value', '2021-07-10 10:00', '2021-07-10 12:00', 'test',
                    value=-99.0))
        kw = dict(fluxcol='FC', site_lat=46.583056, site_lon=9.790639, utc_offset=1)
        data = init_flux_data(df=df, decisions=log, **kw)
        self.assertEqual(int((data.full_df['TA_1_1_1'] == -99).sum()), 4)
        n_flux = data.meta.decisions[0].n_records
        self.assertGreater(n_flux, 0)
        self.assertTrue(data.fpc_df.loc['2021-07-05', 'FC'].notna().any())  # removed at L3.2
        data = run_level31(run_level2(data, ssitc={'apply': True, 'setflag_timeperiod': None}))
        data, sod = make_level32_detector(data)
        self.assertTrue(any('OUTLIER_MANUAL' in str(c) for c in sod.flags.columns))
        data = run_level32(data, outlier_detector=sod)
        self.assertTrue(data.levels.filteredseries_level32_qcf.loc['2021-07-05':'2021-07-06']
                        .isna().all())
        with self.assertRaisesRegex(ValueError, "only action 'remove'"):
            init_flux_data(df=df, decisions=log.add('FC', 'set_value', '2021-07-01',
                                                    '2021-07-01', 'x', value=0.0), **kw)
        with self.assertRaisesRegex(ValueError, 'UTC offset'):
            init_flux_data(df=df, decisions=DecisionLog(utc_offset=0), **kw)


class TestAnnualBudget(unittest.TestCase):
    """Annual sums with the spread by source (#464)."""

    # Annual sums per method and scenario: u* adds 0/10/20, RF adds 10 (no interaction).
    SUMS = {'mds': {'CUT_16': 10.0, 'CUT_50': 20.0, 'CUT_84': 30.0, 'CUT_REF': 20.0},
            'rf': {'CUT_16': 20.0, 'CUT_50': 30.0, 'CUT_84': 40.0, 'CUT_REF': 30.0}}

    def _data(self, reference_labels=(), outname='NEE'):
        from types import SimpleNamespace
        import pandas as pd
        ix = pd.date_range('2021-01-01 00:15', '2022-12-31 23:45', freq='30min')
        cols, df = {}, {}
        for method, scen_sums in self.SUMS.items():
            cols[method] = {}
            for scen, total in scen_sums.items():
                col = f"NEE_{scen}_gf{method.upper()}"
                s = pd.Series(0.0, index=ix)
                s.iloc[0] = total            # 2021
                s.iloc[-1] = total + 100     # 2022
                df[col] = s
                cols[method][scen] = col
        gpp = {}
        for variant, offset in (('nt_of', 0.0), ('dt_rp', 5.0)):
            gpp[variant] = {}
            for scen, total in self.SUMS['mds'].items():
                col = f"GPP_{variant.upper()}_{scen}"
                s = pd.Series(0.0, index=ix)
                s.iloc[0] = total + offset
                df[col] = s
                gpp[variant][scen] = [col]
        fpc_df = pd.DataFrame(df)
        scenarios = SimpleNamespace(reference_labels=tuple(reference_labels))
        return SimpleNamespace(meta=SimpleNamespace(outname=outname, fluxcol='FC'),
                               fpc_df=fpc_df,
                               levels=SimpleNamespace(ustar_scenarios=scenarios),
                               gapfilled_cols=lambda: cols, partitioned_cols=lambda: gpp,
                               main_gapfill_method=lambda: 'mds')

    def test_table_and_shares(self):
        from diive.flux.postprocessingchain import annual_budget
        b = annual_budget(self._data(), gain=2.0, units='g', methods='all')
        # CUT_REF is one of the versions, so it is not a level of its own
        self.assertEqual(b.levels, {'ustar': ['CUT_16', 'CUT_50', 'CUT_84'],
                                    'gapfilling': ['mds', 'rf']})
        row = b.table.loc[2021]
        self.assertEqual((row['median'], row['min'], row['max'], row['n']), (50, 20, 80, 6))
        # Variance of the members 2 * 2 * 550 / 6, of the u* means 4 * 200 / 3, of the method means 4 * 25
        self.assertAlmostEqual(row['share_ustar'], (800 / 3) / (2200 / 6))
        self.assertAlmostEqual(row['share_gapfilling'], 100 / (2200 / 6))
        self.assertAlmostEqual(row['share_interaction'], 0)
        self.assertTrue(row['complete'])
        self.assertEqual(b.table.loc[2022, 'median'], 250)
        self.assertEqual(b.level_means(2021)['gapfilling'], {'mds': 40, 'rf': 60})
        d = b.to_dict()
        self.assertEqual(d['years']['2021']['shares'],
                         {'ustar': 0.727, 'gapfilling': 0.273, 'interaction': 0.0})
        self.assertEqual(d['levels']['gapfilling'], ['mds', 'rf'])

    def test_choices(self):
        import numpy as np
        from diive.flux.postprocessingchain import annual_budget
        data = self._data(reference_labels=('CUT_16', 'CUT_84'))
        b = annual_budget(data, methods=['rf'])
        self.assertEqual(b.levels, {'ustar': ['CUT_16', 'CUT_84'], 'gapfilling': ['rf']})
        # One method: its share is not defined
        row = b.table.loc[2021]
        self.assertEqual(row['share_ustar'], 1.0)
        self.assertTrue(np.isnan(row['share_gapfilling']) and np.isnan(row['share_interaction']))
        b = annual_budget(data, variable='GPP', scenarios=['CUT_50'])
        self.assertEqual(b.sources, ('ustar', 'partitioning'))
        self.assertEqual(b.table.loc[2021, ['min', 'max']].tolist(), [20, 25])
        self.assertTrue(np.isnan(b.table.loc[2021, 'share_ustar']))
        self.assertAlmostEqual(b.table.loc[2021, 'share_partitioning'], 1.0)
        with self.assertRaisesRegex(ValueError, 'unknown variable'):
            annual_budget(data, variable='LE')
        with self.assertRaisesRegex(ValueError, r"method\(s\) \['xgb'\] did not run"):
            annual_budget(data, methods=['xgb'])
        with self.assertRaisesRegex(ValueError, r"scenario\(s\) \['CUT_99'\]"):
            annual_budget(data, scenarios=['CUT_99'])

    def test_incomplete(self):
        import numpy as np
        from diive.flux.postprocessingchain import annual_budget
        data = self._data()
        data.fpc_df.iloc[5, 0] = np.nan  # one record missing in mds CUT_16, 2021
        b = annual_budget(data, methods='all')
        self.assertFalse(b.table.loc[2021, 'complete'])
        self.assertTrue(b.table.loc[2022, 'complete'])
        self.assertEqual(b.members.query("year == 2021 and ustar == 'CUT_16' and "
                                         "gapfilling == 'mds'")['unfilled'].item(), 1)
        data.fpc_df.iloc[:17520, 0] = np.nan  # mds CUT_16 has no 2021 sum
        row = annual_budget(data, methods='all').table.loc[2021]
        self.assertEqual(row['n'], 5)
        self.assertTrue(np.isnan(row['share_ustar']))

    def test_plot(self):
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib.figure import Figure
        from diive.flux.postprocessingchain import annual_budget
        ax = Figure().add_subplot()
        out = annual_budget(self._data(), units='g', methods='all').plot(ax=ax)
        self.assertIs(out, ax)
        self.assertEqual(len(ax.patches), 3)
        self.assertIn('NEE 2022', ax.get_title(loc='left'))  # the last complete year
        self.assertEqual([round(p.get_width()) for p in ax.patches], [30, 20, 10])

    def test_annual_units(self):
        from types import SimpleNamespace
        import pandas as pd
        from diive.flux.postprocessingchain import annual_units
        ix = pd.date_range('2021-01-01', periods=4, freq='30min')
        data = SimpleNamespace(fpc_df=pd.DataFrame(index=ix), meta=SimpleNamespace(fluxcol='FC'))
        self.assertEqual(annual_units(data), (12.011e-6 * 1800, 'gC m-2'))
        data.meta.fluxcol = 'LE'
        self.assertEqual(annual_units(data), (1e-6 * 1800, 'MJ m-2'))
        data.meta.fluxcol = 'FN2O'
        self.assertIsNone(annual_units(data))


class TestMethodsText(unittest.TestCase):
    """Each sentence of methods_text follows its record value."""

    @staticmethod
    def _record(ustar=None, gapfilling=None, **extra):
        return {'software': {'diive': '9.9.9'}, 'ustar': ustar, 'gapfilling': gapfilling or {},
                **extra}

    SITE = {'daytime_accept_qcf_below': 2, 'nighttime_accept_qcf_below': 2,
            'time_resolution_minutes': 30}

    @staticmethod
    def _storage(**kw):
        st = {'set_storage_to_zero': False, 'storage_col': 'SC_SINGLE',
              'gapfill_storage_term': True, 'screen_storage_term': False,
              'concentration_col': None, 'concentration_valid': False,
              'n_filled': 12, 'n_screened': 3, 'n_discarded': 1}
        st.update(kw)
        return st

    @staticmethod
    def _hampel(**kw):
        h = {'window_length': 624, 'n_sigma': 5.5, 'n_sigma_daytime': 5.5,
             'n_sigma_nighttime': 5.5, 'use_differencing': True, 'separate_day_night': True,
             'repeat': True}
        h.update(kw)
        return {'tests': ['OUTLIER_HAMPEL'], 'hampel': h}

    @staticmethod
    def _ustar(**kw):
        u = {'nighttime_only': False, 'source': 'detected', 'threshold_type': 'cut',
             'percentiles': {'CUT_16': 16, 'CUT_50': 50, 'CUT_84': 84},
             'thresholds': {'CUT_16': 0.07, 'CUT_50': 0.08, 'CUT_84': 0.092},
             'main_labels': ['CUT_16', 'CUT_50', 'CUT_84'], 'n_reference_versions': 0,
             'detection': {'mode': 'oneflux', 'n_iter': 100, 'random_state': 42}}
        u.update(kw)
        return u

    def _text(self, **kw):
        from diive.flux.postprocessingchain import methods_text
        return methods_text(self._record(**kw))

    def test_empty(self):
        from diive.flux.postprocessingchain import methods_text, references
        self.assertEqual(methods_text(self._record()), '')
        self.assertEqual(references(self._record()), [])

    def test_detection_modes(self):
        cases = {
            'oneflux': ('moving point method (Papale et al. 2006) and the change point method '
                        '(Barr et al. 2013) as in ONEFlux 1.3.7', '100 bootstrap draws per method'),
            'oneflux_mp': ('moving point method (Papale et al. 2006) as in ONEFlux 1.3.7',
                           '100 bootstrap draws per year'),
            'oneflux_cp': ('change point method (Barr et al. 2013) as in ONEFlux', 'per year'),
            'reddyproc': ('as in REddyProc 1.3.4 (Wutzler et al. 2018)',
                          '100 bootstrap samples per year'),
        }
        for mode, parts in cases.items():
            with self.subTest(mode):
                text = self._text(ustar=self._ustar(
                    detection={'mode': mode, 'n_iter': 100, 'random_state': 42}))
                for part in parts:
                    self.assertIn(part, text)
        given = self._text(ustar=self._ustar(detection=None))
        self.assertNotIn('detected', given)
        self.assertNotIn('bootstrap', given)
        self.assertIn('Given u* thresholds were used.', given)
        # A CH4 flux with the thresholds of the CO2 flux
        shared = self._text(ustar=self._ustar(detection=None, flux='FC'))
        self.assertNotIn('Given', shared)

    def test_threshold_types(self):
        text = self._text(ustar=self._ustar())
        self.assertIn('constant u* threshold (CUT) was used for all years, at the 16th, 50th '
                      'and 84th percentiles of the bootstrap distribution (0.070, 0.080 and '
                      '0.092 m s-1)', text)
        vut = self._ustar(threshold_type='vut', percentiles={'VUT_50': 50},
                          thresholds={'VUT_50': {'2023': 0.071, '2024': 0.08}},
                          main_labels=['VUT_50'])
        self.assertIn('variable u* threshold (VUT) was used, one per year, at the 50th '
                      'percentile', self._text(ustar=vut))
        self.assertIn('2023: 0.071, 2024: 0.080', self._text(ustar=vut))
        given = self._ustar(threshold_type='constant', percentiles={},
                            thresholds={'CUT_50': 0.1}, main_labels=['CUT_50'], detection=None)
        self.assertIn('Given u* thresholds were used: 0.100 (CUT_50) m s-1.',
                      self._text(ustar=given))
        none = dict(given, thresholds={'CUT_NONE': 0.0}, main_labels=['CUT_NONE'])
        self.assertIn('No u* filter was applied (threshold 0).', self._text(ustar=none))
        self.assertNotIn('u* filter was applied to', self._text(ustar=none))

    def test_nighttime_only_and_reference(self):
        self.assertIn('applied to all records', self._text(ustar=self._ustar()))
        self.assertIn('applied to nighttime records',
                      self._text(ustar=self._ustar(nighttime_only=True)))
        ref = self._ustar(n_reference_versions=40,
                          reference={'label': 'CUT_REF', 'scenario': 'CUT_5125',
                                     'percentile': 51.25, 'threshold': 0.081})
        text = self._text(ustar=ref)
        self.assertIn('reference scenario (CUT_REF) was selected by model efficiency among '
                      '40 threshold percentiles', text)
        self.assertIn('51.25th percentile', text)

    def test_mds_modes(self):
        def mds(mode, fill=True):
            return {'mds': {'mode': mode, 'fill_long_gaps': fill, 'scenarios': ['CUT_50']}}
        self.assertIn('symmetric mean of Vekuri et al. 2023', self._text(gapfilling=mds('diive')))
        self.assertIn('(MDS, Reichstein et al. 2005) as in ONEFlux 1.3.7',
                      self._text(gapfilling=mds('oneflux')))
        self.assertIn('as in REddyProc 1.3.4', self._text(gapfilling=mds('reddyproc')))
        self.assertNotIn('Long gaps', self._text(gapfilling=mds('oneflux')))
        self.assertIn('Long gaps were left missing',
                      self._text(gapfilling=mds('oneflux', fill=False)))

    def test_ml_methods(self):
        def ml(split='gaps', seed=42):
            return {'random_state': seed, 'test_split': split, 'test_size': 0.25,
                    'n_features': 12, 'features': [], 'scenarios': ['CUT_50']}
        text = self._text(gapfilling={'rf': ml(), 'xgb': ml('random', None)})
        self.assertIn('random forest models (Breiman 2001)', text)
        self.assertIn('with 12 features', text)
        self.assertIn('artificial gaps with the lengths of the real gaps (Irvin et al. 2021), '
                      '25% of the measured records (random seed 42).', text)
        self.assertIn('XGBoost models (Chen and Guestrin 2016)', text)
        self.assertIn('on a random 25% of the records.', text)
        self.assertIn('with 12 features selected from 30.',
                      self._text(gapfilling={'rf': dict(ml(), n_candidate_features=30)}))
        self.assertIn('Lloyd-Taylor respiration model (Lloyd and Taylor 1994)',
                      self._text(gapfilling={'xgbwn': ml()}))

    def test_quality_tests(self):
        tests = ['MISSING', 'SSITC', 'COMPLETENESS', 'SCF', 'SIGNAL_STRENGTH', 'VM97_AOA_HF',
                 'VM97_SPIKE_HF', 'VM97_DROPOUT_HF', 'VM97_SKEWKURT_SF', 'VM97_SKEWKURT_HF']
        text = self._text(levels=['L2'], quality_tests=tests, site=self.SITE)
        self.assertIn('quality tests on the steady state and integral turbulence '
                      'characteristics (Mauder and Foken 2004), completeness of the raw data, '
                      'size of the spectral correction factor (Sabbatini et al. 2018), signal '
                      'strength of the gas analyser, angle of attack (Vickers and Mahrt 1997) '
                      'and raw data screening for spikes, dropouts and skewness and kurtosis '
                      '(Vickers and Mahrt 1997).', text)
        self.assertNotIn('missing', text)
        self.assertIn('combined quality flag (0 best, 2 worst) was below 2.', text)
        split = dict(self.SITE, daytime_accept_qcf_below=1)
        self.assertIn('below 1 in daytime and below 2 at night.',
                      self._text(levels=['L2'], quality_tests=['MISSING'], site=split))
        self.assertNotIn('quality tests on',
                         self._text(levels=['L2'], quality_tests=['MISSING'], site=self.SITE))
        self.assertEqual(self._text(quality_tests=['SSITC'], site=self.SITE), '')

    def test_decisions(self):
        site = {**self.SITE, 'fluxcol': 'FC'}
        flux = {'variable': 'FC', 'action': 'remove', 'n_records': 30}
        ta = {'variable': 'TA', 'action': 'set_value', 'n_records': 4}
        # The last two changed nothing: the column is not in the data, or no record in the period
        nothing = [dict(flux, n_records=None), dict(flux, n_records=0)]
        text = self._text(decisions=[flux, dict(flux, n_records=5), ta, ta, *nothing], site=site)
        self.assertIn("Before the outlier tests, 2 periods of the flux were removed by hand "
                      "(35 records with data). The reason for each is in the decision log.", text)
        self.assertIn("Input variables were changed by hand in 2 periods (TA: 2).", text)
        self.assertIn("1 period of the flux was removed",
                      self._text(decisions=[flux], site=site))
        self.assertEqual(self._text(decisions=[], site=site), '')
        self.assertNotIn('by hand', self._text(decisions=nothing, site=site))

    def test_storage(self):
        text = self._text(storage=self._storage())
        self.assertIn('The storage term from measurements at one height (SC_SINGLE) was added', text)
        self.assertIn('filled with a rolling median (12 records).', text)
        self.assertNotIn('Spikes', text)
        self.assertIn('(1 record)', self._text(storage=self._storage(n_filled=1)))
        self.assertNotIn('rolling median',
                         self._text(storage=self._storage(gapfill_storage_term=False)))
        self.assertEqual(self._text(storage=self._storage(set_storage_to_zero=True)),
                         'No storage term was added to the flux. '
                         'The fluxes were processed with diive 9.9.9.')
        screened = self._storage(screen_storage_term=True, storage_screening={
            'window_length': '13D', 'n_sigma': 7, 'repeat': False, 'max_run': 3})
        self.assertIn('Hampel filter on its double differences (7 robust standard deviations, '
                      'window 13D) and replaced by the mean of their block (3 records).',
                      self._text(storage=screened))
        outliers = dict(screen_storage_outliers=True, n_outliers=15, n_interpolated=11,
                        storage_outlier_screening={'iqr_factor': 3.0, 'interpolation_limit': '2h',
                                                   'limits': [-100.0, 70.0]})
        text = self._text(storage=self._storage(**outliers), site={**self.SITE, 'fluxcol': 'FC'})
        self.assertIn('Storage values outside -100 to 70 umol m-2 s-1 or more than 3 '
                      'interquartile ranges from the quartiles of their time of day were removed '
                      '(15 records). Removed storage values were interpolated linearly where the '
                      'valid neighbours were at most 2h apart (11 records), and else filled with '
                      'the rolling median.', text)
        text = self._text(storage=self._storage(**outliers, gapfill_storage_term=False))
        self.assertIn('and else left missing.', text)
        self.assertNotIn('interpolated', self._text(
            storage=self._storage(**{**outliers, 'n_outliers': 0, 'n_interpolated': 0})))
        restart = self._storage(concentration_col='CO2_MOLAR_DENSITY', concentration_valid=True,
                                restart_screening={'n_sigma': 4.0})
        text = self._text(storage=restart)
        self.assertIn('After gaps in the concentration (CO2_MOLAR_DENSITY)', text)
        self.assertIn('within 4 robust standard deviations', text)
        self.assertIn('(1 record).', text)
        self.assertIn('marked as invalid were treated as missing', text)

    def test_outliers(self):
        text = self._text(outliers=self._hampel(), site=self.SITE)
        self.assertIn('Hampel filter on the double differences of the flux (Papale et al. 2006): '
                      'window 13 days, 5.5 robust standard deviations, daytime and nighttime '
                      'records separately, repeated until no more outliers were found.', text)
        text = self._text(outliers=self._hampel(n_sigma_daytime=4, use_differencing=False,
                                                separate_day_night=False, repeat=False,
                                                window_length=100), site=self.SITE)
        self.assertIn('Hampel filter on the flux (Papale et al. 2006): window 100 records, '
                      '4 (daytime) and 5.5 (nighttime) robust standard deviations.', text)
        self.assertIn('window 13D',
                      self._text(outliers=self._hampel(window_length='13D'), site=self.SITE))
        limits = {**self._hampel(), 'tests': ['OUTLIER_ABSLIM', 'OUTLIER_HAMPEL'],
                  'absolute_limits': {'fluxcol': 'FC', 'min': -100.0, 'max': 70.0, 'n_removed': 1}}
        self.assertIn('Records with FC (without the storage term) outside -100 to 70 umol m-2 s-1 '
                      'were removed (1 record). Outliers were removed with a Hampel filter',
                      self._text(outliers=limits, site=self.SITE))
        steps = {'tests': ['OUTLIER_HAMPEL', 'OUTLIER_ZSCORE', 'OUTLIER_ABSLIM']}
        self.assertIn('Outliers were removed with these tests, in this order: Hampel filter, '
                      'z-score and absolute limits.', self._text(outliers=steps, site=self.SITE))
        self.assertEqual(self._text(outliers={'tests': []}, site=self.SITE), '')

    def test_partitioning(self):
        def part(variant, **kw):
            return {variant: {'scenarios': ['CUT_50'], 'gapfill_method': None, **kw}}
        cases = {
            'nt_of': 'nighttime method (Reichstein et al. 2005) as in ONEFlux 1.3.7 '
                     '(Pastorello et al. 2020)',
            'nt_dv': 'nighttime method (Reichstein et al. 2005) as in ONEFlux 1.3.7',
            'nt_rp': 'nighttime method (Reichstein et al. 2005) as in REddyProc 1.3.4 '
                     '(Wutzler et al. 2018)',
            'dt_of': 'daytime method (Lasslop et al. 2010) as in ONEFlux 1.3.7',
            'dt_dv': 'GPP set to 0 where ONEFlux gives no value',
            'dt_rp': 'daytime method (Lasslop et al. 2010) as in REddyProc 1.3.4',
        }
        for variant, part_text in cases.items():
            with self.subTest(variant):
                self.assertIn(part_text, self._text(partitioning=part(variant)))
        self.assertNotIn('GPP set to 0', self._text(partitioning=part('dt_of')))
        self.assertIn('from the NEE gap-filled with MDS.',
                      self._text(partitioning=part('nt_of', gapfill_method='mds')))
        self.assertIn('The reference GPP and RECO (VUT_REF) were selected',
                      self._text(partitioning=part('nt_of', reference='VUT_REF')))
        self.assertNotIn('reference', self._text(partitioning=part('nt_of')))

    def test_all_references_cited(self):
        """A record with every level cites exactly the listed references."""
        from diive.flux.postprocessingchain import references
        from diive.flux.postprocessingchain.record import _CITE, REFERENCES
        record = self._record(
            ustar=self._ustar(), levels=['L2'], site=self.SITE,
            quality_tests=['SSITC', 'SCF', 'VM97_SPIKE_HF'], storage=self._storage(),
            outliers=self._hampel(),
            gapfilling={'mds': {'mode': 'diive', 'fill_long_gaps': True, 'scenarios': []},
                        'xgbwn': {'random_state': 42, 'test_split': 'gaps', 'test_size': 0.25,
                                  'n_features': 3, 'features': [], 'scenarios': []},
                        'rf': {'random_state': 42, 'test_split': 'gaps', 'test_size': 0.25,
                               'n_features': 3, 'features': [], 'scenarios': []}},
            partitioning={'nt_rp': {'scenarios': [], 'gapfill_method': 'rf'},
                          'dt_of': {'scenarios': [], 'gapfill_method': None}})
        from diive.flux.postprocessingchain import methods_text
        text = methods_text(record)
        cited = {k for k, c in _CITE.items() if c in text}
        self.assertEqual(cited | {'diive'}, set(REFERENCES))
        self.assertEqual(set(references(record)), set(REFERENCES.values()))

    def test_references_match_citations(self):
        from diive.flux.postprocessingchain import references
        from diive.flux.postprocessingchain.record import _CITE, REFERENCES
        record = self._record(ustar=self._ustar(), gapfilling={
            'mds': {'mode': 'diive', 'fill_long_gaps': True, 'scenarios': []}})
        refs = references(record)
        self.assertEqual(refs, sorted(refs))
        text = self._text(ustar=record['ustar'], gapfilling=record['gapfilling'])
        cited = {k for k, c in _CITE.items() if c in text}
        self.assertEqual(set(refs), {REFERENCES[k] for k in cited | {'diive'}})
        self.assertIn('processed with diive 9.9.9', text)



class TestRecordDiagnostics(unittest.TestCase):
    """Level 2 rejections, ML test scores and partitioning fit windows in the
    run record, checked against the level objects. The example month is moved
    to January, so the ONEFlux daytime method reports the parameters of every
    accepted window (it places them by position in the year)."""

    @classmethod
    def setUpClass(cls):
        import matplotlib
        matplotlib.use('Agg')
        import warnings
        import pandas as pd
        from diive.configs.exampledata import load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN
        from diive.core.ml.feature_engineer import FeatureEngineer
        from diive.flux.postprocessingchain import (
            init_flux_data, run_level2, run_level31, make_level32_detector, run_level32,
            run_level33_constant_ustar, run_level41_xgb, run_level42_daytime_oneflux,
            run_level42_daytime_reddyproc, run_level42_nighttime_oneflux,
            run_level42_nighttime_reddyproc, run_record)

        df, _ = load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN()
        df = df.drop(columns=[c for c in ('SW_IN_POT', 'DAYTIME', 'NIGHTTIME') if c in df.columns])
        df['TA_F'] = df['TA_1_1_1'].bfill()
        df['SW_IN_F'] = df['SW_IN_1_1_1'].bfill()
        df['VPD_F'] = df['VPD_EP'].bfill().multiply(0.1)  # hPa -> kPa
        df.index = df.index - (df.index[0] - pd.Timestamp('2021-01-01 00:15'))
        df.index.freq = '30min'
        data = init_flux_data(df=df, fluxcol='FC', site_lat=46.583056, site_lon=9.790639,
                              utc_offset=1)
        data = run_level2(data, ssitc={'apply': True, 'setflag_timeperiod': None},
                          gas_completeness={'apply': True},
                          spectral_correction_factor={'apply': True})
        data = run_level31(data, gapfill_storage_term=True)
        data, sod = make_level32_detector(data)
        sod.flag_outliers_abslim_test(minval=-50, maxval=50, showplot=False, verbose=False)
        sod.addflag()
        data = run_level32(data, outlier_detector=sod)
        data = run_level33_constant_ustar(data, thresholds=[0.1], threshold_labels=['CUT_50'],
                                          showplot=False, verbose=False)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            data = run_level41_xgb(data, features=['TA_F', 'SW_IN_F', 'VPD_F'],
                                   engineer=FeatureEngineer(target_col='x',
                                                            vectorize_timestamps=True),
                                   n_estimators=20)
            drivers = dict(ta_f='TA_F', sw_in_f='SW_IN_F', vpd_f='VPD_F', verbose=0)
            data = run_level42_daytime_oneflux(data, ta='TA_1_1_1', sw_in='SW_IN_1_1_1',
                                               **drivers)
            data = run_level42_daytime_reddyproc(data, **drivers)
            for func in (run_level42_nighttime_oneflux, run_level42_nighttime_reddyproc):
                data = func(data, ta='TA_1_1_1', sw_in='SW_IN_1_1_1', ta_f='TA_F',
                            gapfill_method='xgb', verbose=0)
        cls.data = data
        cls.record = run_record(data)

    def test_quality_rejections(self):
        qcf = self.data.levels.level2_qcf
        flags = qcf.flags
        measured = flags[qcf.series_name].notna()
        night = qcf.nighttime == 1
        q = self.record['quality_rejections']
        self.assertEqual(q['measured'], int(measured.sum()))
        self.assertEqual(q['rejected'], int((measured & (qcf.flagqcf == 2)).sum()))
        self.assertEqual(q['rejected_night'],
                         int((measured & (qcf.flagqcf == 2) & night).sum()))
        self.assertEqual(q['rejected_day'] + q['rejected_night'], q['rejected'])
        self.assertEqual(list(q['tests']), ['SSITC', 'COMPLETENESS', 'SCF'])
        ssitc = flags['FLAG_L2_FC_SSITC_TEST']
        t = q['tests']['SSITC']
        self.assertEqual(t['fail'], int((measured & (ssitc == 2)).sum()))
        self.assertEqual(t['warn'], int((measured & (ssitc == 1)).sum()))
        self.assertEqual(t['fail_night'], int((measured & (ssitc == 2) & night).sum()))
        self.assertGreater(t['fail'], 0)

    def test_gapfilling_scores(self):
        model = self.data.levels.level41_xgb['CUT_50']
        s = self.record['gapfilling_scores']
        self.assertEqual(list(s), ['xgb'])
        self.assertEqual(s['xgb']['test_split'], model.test_split)
        self.assertEqual(s['xgb']['test_split'], 'gaps')
        year = s['xgb']['scenarios']['CUT_50']['years']['2021']
        key = next(k for k in model.scores_traintest_ if str(k) == '2021')
        source = model.scores_traintest_[key]
        for k in ('r2', 'rmse', 'mae'):
            self.assertEqual(year[k], source[k])
        test_df = model.results_yearly_[key].test_df
        self.assertEqual(year['n_test'], int(test_df[model.target_col].notna().sum()))
        row = model.scores_traintest_by_class_.loc[('all', 'all')]
        a = s['xgb']['scenarios']['CUT_50']['all']
        self.assertEqual(a['n_test'], int(row['n']))
        self.assertEqual(a['bias'], float(row['bias']))
        self.assertEqual(a['rmse'], float(row['RMSE']))

    def test_partitioning_windows(self):
        w = self.record['partitioning_windows']
        self.assertEqual(set(w), {'dt_of', 'dt_rp', 'nt_of', 'nt_rp'})
        for variant in w:
            inst = getattr(self.data.levels, f'level42_{variant}')['CUT_50']
            y = dict(w[variant]['CUT_50']['2021'])
            removed = y.pop('removed_days', None)
            self.assertEqual(y, inst.window_counts[2021])
            self.assertEqual(y['windows'], y['skipped'] + y['rejected'] + y['accepted'])
            self.assertGreater(y['accepted'], 0)
            if variant == 'dt_of':
                self.assertEqual(removed, [list(r) for r in inst.removed_days[2021]])
        # The daytime methods report the parameters of an accepted window at
        # its central record. ONEFlux accepts windows whose central record is
        # after the last record, and reports nothing for them.
        inst = self.data.levels.level42_dt_rp['CUT_50']
        self.assertEqual(inst.window_counts[2021]['accepted'],
                         int(inst.results['BETA_DT_RP'].notna().sum()))
        inst = self.data.levels.level42_dt_of['CUT_50']
        self.assertGreaterEqual(inst.window_counts[2021]['accepted'],
                                int(inst.results['BETA_DT_OF'].notna().sum()))
        # ONEFlux daytime: 182 windows per year, also for one month of data.
        self.assertEqual(w['dt_of']['CUT_50']['2021']['windows'], 182)
        # REddyProc daytime: one month gives 15 windows of 4 days, 2 days apart.
        self.assertEqual(w['dt_rp']['CUT_50']['2021']['windows'], 15)

    def test_summary(self):
        from diive.flux.postprocessingchain.summary import level_summary
        text = dict(level_summary(self.record))
        q = self.record['quality_rejections']
        ssitc = q['tests']['SSITC']
        self.assertIn(f"SSITC {ssitc['fail']} (day {ssitc['fail_day']}, "
                      f"night {ssitc['fail_night']})", text['L2'])
        self.assertIn(f"QCF rejected {q['rejected']}", text['L2'])
        year = self.record['gapfilling_scores']['xgb']['scenarios']['CUT_50']['years']['2021']
        self.assertIn(f"XGBoost test scores (artificial gaps): CUT_50 2021 R2 "
                      f"{year['r2']:.3g}, RMSE {year['rmse']:.3g}; all years",
                      text['L4.1'])
        y = self.record['partitioning_windows']['dt_of']['CUT_50']['2021']
        self.assertIn(f"Light-response windows CUT_50: 2021 {y['accepted']} of 182 accepted, "
                      f"{y['rejected']} rejected, {y['skipped']} skipped", text['L4.2'])
        y = self.record['partitioning_windows']['nt_rp']['CUT_50']['2021']
        self.assertIn(f"E0 windows CUT_50: 2021 {y['accepted']} of {y['windows']} accepted",
                      text['L4.2'])


class TestCompareRecords(unittest.TestCase):
    """compare_records lists what changed between two run records."""

    @staticmethod
    def _rec(**kw):
        rec = {'record_version': 1, 'created': '2026-12-20T10:00:00',
               'software': {'diive': '0.93.0', 'numpy': '2.4.6'},
               'inputs': [{'path': 'a.csv', 'bytes': 10, 'sha256': 'aaa'}],
               'site': {'fluxcol': 'FC', 'utc_offset': 1}, 'preset': None,
               'config': {'fluxcol': 'FC'}, 'records': {'L2': 700, 'L3.3': {'CUT_50': 600}},
               'ustar': {'thresholds': {'CUT_50': 0.1}}, 'gapfilling': {}}
        rec.update(kw)
        return rec

    def test_no_changes(self):
        from diive.flux.postprocessingchain import compare_records, format_changes
        changes = compare_records(self._rec(), self._rec(created='2026-12-21T09:00:00'))
        self.assertEqual(changes, [])
        self.assertEqual(format_changes(changes), 'No changes.')

    def test_changes(self):
        from diive.flux.postprocessingchain import RecordChange, compare_records, format_changes
        new = self._rec(software={'diive': '0.94.0', 'numpy': '2.4.6'},
                        inputs=[{'path': 'a.csv', 'bytes': 11, 'sha256': 'bbb'}],
                        preset='diive', config={'fluxcol': 'FC', 'mds_mode': 'oneflux'},
                        records={'L2': 700, 'L3.3': {'CUT_50': 590}},
                        ustar={'thresholds': {'CUT_50': 0.12}})
        changes = compare_records(self._rec(), new)
        self.assertEqual(changes, [
            RecordChange('FC', 'config.mds_mode', None, 'oneflux'),
            RecordChange('FC', 'inputs.a.csv', 'aaa', 'bbb'),
            RecordChange('FC', 'preset', None, 'diive'),
            RecordChange('FC', 'records.L3.3.CUT_50', 600, 590),
            RecordChange('FC', 'software.diive', '0.93.0', '0.94.0'),
            RecordChange('FC', 'ustar.thresholds.CUT_50', 0.1, 0.12),
        ])
        text = format_changes(changes)
        self.assertIn('FC  config.mds_mode: default -> "oneflux"', text)
        self.assertIn('FC  preset: missing -> "diive"', text)
        self.assertIn('FC  records.L3.3.CUT_50: 600 -> 590', text)

    def test_changes_of_rejections_scores_and_windows(self):
        from diive.flux.postprocessingchain import RecordChange, compare_records

        def rec(fail, rmse, accepted):
            return self._rec(
                quality_rejections={'rejected': 30, 'tests': {'SSITC': {'fail': fail}}},
                gapfilling_scores={'xgb': {'test_split': 'gaps', 'scenarios': {
                    'CUT_50': {'years': {'2021': {'rmse': rmse, 'n_test': 177}}}}}},
                partitioning_windows={'dt_of': {'CUT_50': {'2021': {
                    'accepted': accepted, 'windows': 182, 'removed_days': []}}}})

        self.assertEqual(compare_records(rec(30, 4.7, 150), rec(30, 4.7, 150)), [])
        self.assertEqual(compare_records(rec(30, 4.7, 150), rec(31, 4.8, 149)), [
            RecordChange('FC', 'gapfilling_scores.xgb.scenarios.CUT_50.years.2021.rmse',
                         4.7, 4.8),
            RecordChange('FC', 'partitioning_windows.dt_of.CUT_50.2021.accepted', 150, 149),
            RecordChange('FC', 'quality_rejections.tests.SSITC.fail', 30, 31),
        ])

    def test_files_and_fluxes(self):
        import json
        import tempfile
        from pathlib import Path
        from diive.flux.postprocessingchain import RecordChange, compare_records, read_records
        h = self._rec(site={'fluxcol': 'H', 'utc_offset': 1})
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp) / 'old.diive'
            old.mkdir()
            (old / 'record.json').write_text(json.dumps({'FC': self._rec(), 'H': h}),
                                             encoding='utf-8')
            new = Path(tmp) / 'record.json'
            new.write_text(json.dumps(self._rec()), encoding='utf-8')
            self.assertEqual(list(read_records(old)), ['FC', 'H'])
            self.assertEqual(list(read_records(new)), ['FC'])
            self.assertEqual(compare_records(old, new),
                             [RecordChange('H', 'record', 'present', None)])
            from diive.cli import main
            self.assertEqual(main(['fluxchain', 'diff', str(old), str(new)]), 0)
            self.assertEqual(main(['fluxchain', 'diff', str(old), str(Path(tmp) / 'nope.diive')]), 1)


if __name__ == '__main__':
    unittest.main()
