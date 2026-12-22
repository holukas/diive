"""Tests for the level store: save each level of the flux chain, load it, continue.

A run that is saved and loaded after every level must give the same result as
one live run.
"""
import tempfile
import unittest
import warnings
from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal

SITE = dict(fluxcol='FC', site_lat=46.583056, site_lon=9.790639, utc_offset=1)


def _eddypro_input():
    """EddyPro example data without the columns init_flux_data computes."""
    from diive.configs.exampledata import load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN
    df, _ = load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN()
    df = df.drop(columns=[c for c in ('SW_IN_POT', 'DAYTIME', 'NIGHTTIME') if c in df.columns])
    df['TA_1_1_1'] = df['TA_1_1_1'].bfill()
    df['SW_IN_1_1_1'] = df['SW_IN_1_1_1'].bfill()
    df['VPD_kPa'] = df['VPD_EP'].bfill().multiply(0.1)  # hPa -> kPa for MDS
    return df


def _config():
    from diive.flux.postprocessingchain import FluxConfig
    return FluxConfig(fluxcol='FC', ustar_thresholds=[0.1], ustar_labels=['CUT_50'],
                      gapfill_main='mds', gapfill_rf=False, mds_swin='SW_IN_1_1_1',
                      mds_ta='TA_1_1_1', mds_vpd='VPD_kPa')


# One step per level, as run_chain calls the level functions.

def _l2(data):
    from diive.flux.postprocessingchain.container import DEFAULT_LEVEL2_TEST_SETTINGS
    from diive.flux.postprocessingchain.levels import run_level2
    return run_level2(data, **DEFAULT_LEVEL2_TEST_SETTINGS)


def _l31(data):
    from diive.flux.postprocessingchain.levels import run_level31
    return run_level31(data)


def _l32(data):
    from diive.flux.postprocessingchain.levels import make_level32_detector, run_level32
    data, sod = make_level32_detector(data)
    sod.flag_outliers_hampel_test(showplot=False, verbose=False)
    sod.addflag()
    return run_level32(data, outlier_detector=sod)


def _l33(data):
    from diive.flux.postprocessingchain.levels import run_level33_constant_ustar
    return run_level33_constant_ustar(data, thresholds=[0.1], threshold_labels=['CUT_50'],
                                      showplot=False, verbose=False)


def _l41(data):
    from diive.flux.postprocessingchain.levels import run_level41_mds
    return run_level41_mds(data, swin='SW_IN_1_1_1', ta='TA_1_1_1', vpd='VPD_kPa')


STEPS = [('L2', _l2), ('L3.1', _l31), ('L3.2', _l32), ('L3.3', _l33)]

_SERIES_FIELDS = ('filteredseries_level2_qcf', 'filteredseries_hq', 'filteredseries_level31_qcf',
                  'filteredseries_level32_qcf')
_DICT_FIELDS = ('filteredseries_level33_qcf', 'filteredseries_level33_hq')
_QCF_FIELDS = ('level2_qcf', 'level31_qcf', 'level32_qcf')


def _quiet():
    """Console at error level, warnings off. Returns what _loud() needs to set them back."""
    from diive.core.utils.console import VERBOSE_ERROR, get_verbosity, set_verbosity
    previous = get_verbosity(), warnings.filters[:]
    set_verbosity(VERBOSE_ERROR)
    warnings.simplefilter('ignore')
    return previous


def _loud(previous):
    """Set back the console and the warnings of _quiet(), for the tests of other files."""
    from diive.core.utils.console import set_verbosity
    set_verbosity(previous[0])
    warnings.filters[:] = previous[1]


class _Compare(unittest.TestCase):

    def assert_same_data(self, a, b):
        """The parts of two containers that later levels and the record read."""
        assert_frame_equal(a.fpc_df, b.fpc_df, check_exact=True)
        assert_frame_equal(a.full_df, b.full_df, check_exact=True)
        self.assertEqual(a.fpc_df.index.freq, b.fpc_df.index.freq)
        self.assertEqual(a.full_df.index.freq, b.full_df.index.freq)
        if a.filteredseries is None or b.filteredseries is None:
            self.assertIs(a.filteredseries, b.filteredseries)
        else:
            assert_series_equal(a.filteredseries, b.filteredseries, check_exact=True)
        self.assertEqual(a.level_ids, b.level_ids)
        self.assertEqual(a.added_columns, b.added_columns)
        self.assertEqual(a.meta, b.meta)
        la, lb = a.levels, b.levels
        for f in _SERIES_FIELDS:
            sa, sb = getattr(la, f), getattr(lb, f)
            if sa is None or sb is None:
                self.assertIs(sa, sb, f)
            else:
                assert_series_equal(sa, sb, check_exact=True, obj=f)
        for f in _DICT_FIELDS:
            da, db = getattr(la, f), getattr(lb, f)
            self.assertEqual(list(da), list(db), f)
            for k in da:
                assert_series_equal(da[k], db[k], check_exact=True, obj=f"{f}[{k}]")
        self.assertEqual(la.flux_corrected_col, lb.flux_corrected_col)
        self.assertEqual(la.ustar_scenarios, lb.ustar_scenarios)
        qa = [getattr(la, f) for f in _QCF_FIELDS] + list(la.level33_qcf.values())
        qb = [getattr(lb, f) for f in _QCF_FIELDS] + list(lb.level33_qcf.values())
        self.assertEqual(list(la.level33_qcf), list(lb.level33_qcf))
        for x, y in zip(qa, qb):
            if x is None or y is None:
                self.assertIs(x, y)
                continue
            assert_frame_equal(x.flags, y.flags, check_exact=True)
            assert_frame_equal(x.df, y.df, check_exact=True)
        self._assert_objects(la, lb)

    def _assert_objects(self, la, lb):
        """The level objects: the values the record, the review and the user read."""
        for f in ('level2', 'level31', 'level32', 'level33'):
            self.assertIs(getattr(la, f) is None, getattr(lb, f) is None, f)
            if getattr(la, f) is not None:
                self.assertIs(type(getattr(la, f)), type(getattr(lb, f)), f)
        if la.level2 is not None:
            assert_frame_equal(la.level2.results, lb.level2.results, check_exact=True)
            assert_frame_equal(la.level2.dfin, lb.level2.dfin, check_exact=True)
        if la.level31 is not None:
            a, b = la.level31, lb.level31
            assert_frame_equal(a.results, b.results, check_exact=True)
            for k in ('strgcol', 'flux_corrected_col', 'gapfilled_strgcol', 'flag_isgapfilled',
                      'set_storage_to_zero', 'gapfill_storage_term', 'screen_storage_term',
                      'storage_screening', '_screening_repeat', '_screening_max_run',
                      'screen_storage_outliers', 'storage_outlier_screening',
                      'concentration_col', 'restart_screening', 'concentration_valid'):
                self.assertEqual(getattr(a, k), getattr(b, k), k)
            for k in ('storage_outliers_', 'storage_replaced_', 'storage_restarts_',
                      'storage_discarded_', 'storage_invalid_', 'storage_out_of_range_',
                      'storage_iqr_outliers_', 'storage_interpolated_'):
                self.assertTrue(getattr(a, k).equals(getattr(b, k)), k)
        if la.level32 is not None:
            a, b = la.level32, lb.level32
            assert_frame_equal(a.flags, b.flags, check_exact=True)
            assert_frame_equal(a.dfin, b.dfin, check_exact=True)
            assert_series_equal(a.series_hires_cleaned, b.series_hires_cleaned, check_exact=True)
            assert_series_equal(a.series_hires_orig, b.series_hires_orig, check_exact=True)
            assert_series_equal(a.night, b.night, check_exact=True)
            assert_series_equal(a.last_flag, b.last_flag, check_exact=True)
            self.assertEqual(a.flag_pending, b.flag_pending)
        if la.level33 is not None:
            a, b = la.level33, lb.level33
            assert_frame_equal(a.results, b.results, check_exact=True)
            self.assertEqual(a.nighttime_only, b.nighttime_only)
            self.assertEqual(getattr(a, 'thresholds', None), getattr(b, 'thresholds', None))
            self.assertEqual(getattr(a, 'threshold_labels', None),
                             getattr(b, 'threshold_labels', None))

    def assert_same_record(self, a, b, config):
        from diive.flux.postprocessingchain.record import run_record
        ra, rb = run_record(a, config=config), run_record(b, config=config)
        ra.pop('created')
        rb.pop('created')
        self.assertEqual(ra, rb)


class TestLevelStore(_Compare):
    """Save after every level, load in a fresh object, continue with the next level."""

    @classmethod
    def setUpClass(cls):
        cls._previous = _quiet()
        from diive.flux.postprocessingchain import init_flux_data
        from diive.flux.postprocessingchain.levelstore import save_level, save_start
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.df = _eddypro_input()

        # Live run, saved after each level to its own folder
        cls.live = {}
        cls.live_folder = cls.tmp / 'live'
        data = init_flux_data(df=cls.df, **SITE)
        save_start(data, cls.live_folder)
        for level, step in STEPS:
            data = step(data)
            save_level(data, level, cls.live_folder)
            cls.live[level] = data
        cls.live['L4.1'] = _l41(data)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()
        _loud(cls._previous)

    def test_continued_run_equals_live_run(self):
        from diive.flux.postprocessingchain import init_flux_data
        from diive.flux.postprocessingchain.levelstore import load_levels, save_level, save_start
        folder = self.tmp / 'continued'
        save_start(init_flux_data(df=self.df, **SITE), folder)
        data = load_levels(folder)
        self.assertEqual(data.level_ids, [])
        for level, step in STEPS:
            data = step(data)
            save_level(data, level, folder)
            data = load_levels(folder)
            self.assertEqual(data.level_ids[-1], level)
            self.assert_same_data(data, self.live[level])
        data = _l41(data)
        self.assert_same_data(data, self.live['L4.1'])
        assert_frame_equal(data.levels.level41_mds['CUT_50'].get_gapfilled_target(full=True).to_frame(),
                           self.live['L4.1'].levels.level41_mds['CUT_50']
                           .get_gapfilled_target(full=True).to_frame(), check_exact=True)
        self.assert_same_record(data, self.live['L4.1'], _config())

    def test_load_each_level_equals_live(self):
        from diive.flux.postprocessingchain.levelstore import load_levels
        for level, _ in STEPS:
            with self.subTest(level=level):
                self.assert_same_data(load_levels(self.live_folder, until=level), self.live[level])

    def test_record_after_load_equals_live(self):
        from diive.flux.postprocessingchain.levelstore import load_levels
        loaded = load_levels(self.live_folder)
        self.assert_same_record(loaded, self.live['L3.3'], _config())

    def test_storage_outlier_screen_settings(self):
        """Settings and results of the storage outlier screen come back, also an off switch (L492)."""
        from diive.flux.postprocessingchain.levels import run_level31
        from diive.flux.postprocessingchain.levelstore import load_levels, save_level, save_start
        for kw in ({'storage_interpolation_limit': '1h'}, {'storage_interpolation_limit': None},
                   {'screen_storage_outliers': False}):
            with self.subTest(**kw), tempfile.TemporaryDirectory() as folder:
                save_start(self.live['L2'], folder)
                save_level(self.live['L2'], 'L2', folder)
                live = run_level31(self.live['L2'], **kw)
                save_level(live, 'L3.1', folder)
                loaded = load_levels(folder)
                self.assertEqual(loaded.levels.level31.screen_storage_outliers,
                                 kw.get('screen_storage_outliers', True))
                self._assert_objects(live.levels, loaded.levels)
                self.assert_same_record(live, loaded, None)

    def test_until_l31(self):
        from diive.flux.postprocessingchain.levelstore import load_levels
        data = load_levels(self.live_folder, until='L3.1')
        self.assertEqual(data.level_ids, ['L2', 'L3.1'])
        self.assertIsNone(data.levels.level32)
        self.assertIsNone(data.levels.level32_qcf)
        self.assertEqual(data.levels.level33_qcf, {})
        self.assertNotIn('L3.2', data.added_columns)
        self.assertFalse(any(c.startswith('__') for c in data.fpc_df.columns))
        assert_series_equal(data.filteredseries, self.live['L3.1'].filteredseries, check_exact=True)
        # The loaded data continue as the live data
        self.assert_same_data(_l32(data), self.live['L3.2'])

    def test_save_level_deletes_later_levels(self):
        import shutil
        from diive.flux.postprocessingchain.levelstore import load_levels, save_level, saved_levels
        folder = self.tmp / 'rerun'
        shutil.copytree(self.live_folder, folder)
        self.assertEqual(saved_levels(folder), ['L2', 'L3.1', 'L3.2', 'L3.3'])
        save_level(self.live['L3.2'], 'L3.2', folder)
        self.assertEqual(saved_levels(folder), ['L2', 'L3.1', 'L3.2'])
        with self.assertRaises(FileNotFoundError):
            load_levels(folder, until='L3.3')

    def test_start_data_from_shared_table(self):
        """Without init.parquet the levels are the same, read from the table with the results."""
        import shutil
        from diive.flux.postprocessingchain.levelstore import keep_start, load_levels, share_start
        folder, table = self.tmp / 'shared' / 'chain' / 'FC', self.tmp / 'shared' / 'data.parquet'
        shutil.copytree(self.live_folder, folder)
        init = folder / 'init.parquet'
        live = self.live['L3.3']
        before = load_levels(folder)

        # A table without the same start data is not used
        self.assertEqual(share_start([folder], table), [])  # no file
        live.full_df.drop(columns='TA_1_1_1').to_parquet(table)
        self.assertEqual(share_start([folder], table), [])
        live.full_df.assign(TA_1_1_1=live.full_df['TA_1_1_1'] + 1).to_parquet(table)
        self.assertEqual(share_start([folder], table), [])
        live.full_df.rename_axis('OTHER').to_parquet(table)
        self.assertEqual(share_start([folder], table), [])
        self.assertTrue(init.is_file())

        # Other columns and another column order do not matter
        both = pd.concat([live.fpc_df[live.added_columns['L2']], live.full_df], axis=1)
        both[both.columns[::-1]].to_parquet(table)
        self.assertEqual(share_start([folder], table), [folder])
        self.assertFalse(init.is_file())
        self.assertEqual(share_start([folder], table), [folder])  # again: no change
        loaded = load_levels(folder)
        self.assert_same_data(loaded, before)
        assert_frame_equal(loaded.full_df, before.full_df, check_exact=True, check_freq=True)
        self.assertEqual(loaded.full_df.attrs, before.full_df.attrs)
        # The result folder can move
        shutil.move(self.tmp / 'shared', self.tmp / 'moved')
        folder, table = self.tmp / 'moved' / 'chain' / 'FC', self.tmp / 'moved' / 'data.parquet'
        self.assert_same_data(load_levels(folder), before)

        # The table changed: a clear error, or the start data that the caller has
        live.full_df.assign(TA_1_1_1=0.0).to_parquet(table)
        with self.assertRaisesRegex(ValueError, 'no longer has the start data'):
            load_levels(folder)
        with self.assertRaisesRegex(ValueError, 'no longer has the start data'):
            load_levels(folder, start=live.full_df.assign(TA_1_1_1=0.0))
        self.assert_same_data(load_levels(folder, start=live.full_df), before)
        keep_start(folder, live.full_df)
        self.assertTrue((folder / 'init.parquet').is_file())
        self.assert_same_data(load_levels(folder), before)

    def test_errors(self):
        from diive.flux.postprocessingchain.levelstore import save_level
        with self.assertRaisesRegex(ValueError, 'cannot be saved'):
            save_level(self.live['L4.1'], 'L5', self.live_folder)  # not a level
        with self.assertRaisesRegex(ValueError, 'did not run'):
            save_level(self.live['L2'], 'L3.1', self.live_folder)
        with self.assertRaises(FileNotFoundError):
            save_level(self.live['L2'], 'L2', self.tmp / 'no_start')

    def test_vut_nighttime_only(self):
        """Variable thresholds per year, given, nighttime only: hidden swin and threshold series."""
        from diive.flux.postprocessingchain.levels import run_level33_ustar_detection
        from diive.flux.postprocessingchain.levelstore import load_levels, save_level
        import shutil
        folder = self.tmp / 'vut'
        shutil.copytree(self.live_folder, folder)
        live = run_level33_ustar_detection(
            self.live['L3.2'], thresholds={2021: {16: 0.08, 50: 0.1, 84: 0.12}}, mode='vut',
            nighttime_only=True, swin_col='SW_IN_1_1_1', showplot=False, verbose=False)
        save_level(live, 'L3.3', folder)
        loaded = load_levels(folder)
        self.assert_same_data(loaded, live)
        a, b = loaded.levels.level33, live.levels.level33
        assert_series_equal(a.swin, b.swin, check_exact=True)
        self.assertEqual(list(a.threshold_series), list(b.threshold_series))
        for k in b.threshold_series:
            assert_series_equal(a.threshold_series[k], b.threshold_series[k], check_exact=True)
        self.assert_same_data(_l41(loaded), _l41(live))

    def test_driver_added_after_start(self):
        from diive.flux.postprocessingchain import init_flux_data
        from diive.flux.postprocessingchain.container import add_driver
        from diive.flux.postprocessingchain.levelstore import load_levels, save_level, save_start
        folder = self.tmp / 'driver'
        data = init_flux_data(df=self.df, **SITE)
        save_start(data, folder)
        data = add_driver(data, data.full_df['TA_1_1_1'] + 273.15, name='TA_K')
        data = _l2(data)
        save_level(data, 'L2', folder)
        loaded = load_levels(folder)
        assert_frame_equal(loaded.full_df, data.full_df, check_exact=True)
        self.assert_same_data(_l31(loaded), _l31(data))


class TestLevelStoreUstarDetection(_Compare):
    """Level 3.3 with the ONEFlux u* detection, on one year of CH-LAE data.

    The one month of the EddyPro example has too few night records for any
    detection mode, so this test uses the CH-LAE example (2017).
    """

    @classmethod
    def setUpClass(cls):
        cls._previous = _quiet()
        from diive.configs.exampledata import load_exampledata_parquet_lae
        df = load_exampledata_parquet_lae().loc['2017']
        cls.df = df.rename(columns={
            'NEE_L3.1_L3.2_QCF_IRGA72': 'FC', 'USTAR_IRGA72': 'USTAR',
            'TA_T1_47_1_gfXG_IRGA72': 'TA', 'SW_IN_T1_47_1_gfXG_IRGA72': 'SW_IN'})[
            ['FC', 'USTAR', 'TA', 'SW_IN']]
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()
        _loud(cls._previous)

    @staticmethod
    def _steps():
        from diive.flux.postprocessingchain.levels import run_level2, run_level31, \
            run_level33_ustar_detection

        def l33(data):
            return run_level33_ustar_detection(
                data, ta_col='TA', swin_col='SW_IN', detection_mode='oneflux', n_iter=10,
                showplot=False, verbose=False)

        return [('L2', run_level2), ('L3.1', lambda d: run_level31(d, set_storage_to_zero=True)),
                ('L3.2', _l32), ('L3.3', l33)]

    def test_continued_run_equals_live_run(self):
        import numpy as np
        from diive.flux.postprocessingchain import FluxConfig, init_flux_data
        from diive.flux.postprocessingchain.levelstore import load_levels, save_level, save_start
        site = dict(fluxcol='FC', site_lat=47.478333, site_lon=8.364389, utc_offset=1)
        live = init_flux_data(df=self.df, **site)
        for _, step in self._steps():
            live = step(live)

        folder = self.tmp / 'lae'
        save_start(init_flux_data(df=self.df, **site), folder)
        data = load_levels(folder)
        for level, step in self._steps():
            data = step(data)
            save_level(data, level, folder)
            data = load_levels(folder)
        self.assert_same_data(data, live)
        config = FluxConfig(fluxcol='FC', ustar_detection_mode='bootstrap',
                            ustar_bootstrap_ta_col='TA', ustar_bootstrap_swin_col='SW_IN',
                            ustar_bootstrap_n_iter=10, set_storage_to_zero=True)
        self.assert_same_record(data, live, config)

        a, b = data.levels.ustar_detection, live.levels.ustar_detection
        self.assertIsNotNone(a.annual_stats_)
        assert_frame_equal(a.annual_stats_, b.annual_stats_, check_exact=True)
        assert_frame_equal(a.df, b.df, check_exact=True)
        self.assertEqual(a.get_cut_threshold(), b.get_cut_threshold())
        self.assertEqual(a.summary(), b.summary())
        self.assertEqual(a.failures_, b.failures_)
        self.assertEqual(list(a.samples_), list(b.samples_))
        for year in a.samples_:
            for m in b.samples_[year]:
                np.testing.assert_array_equal(a.samples_[year][m], b.samples_[year][m])
                self.assertEqual(a.samples_[year][m].dtype, b.samples_[year][m].dtype)
        for year in b.vut_samples_:
            np.testing.assert_array_equal(a.vut_samples_[year], b.vut_samples_[year])
        np.testing.assert_array_equal(a.cut_samples_, b.cut_samples_)
        for k in ('mode', 'n_iter', 'percentiles', 'random_state', 'years_'):
            self.assertEqual(getattr(a, k), getattr(b, k), k)


if __name__ == '__main__':
    unittest.main()
