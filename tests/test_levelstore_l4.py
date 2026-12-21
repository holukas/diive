"""Tests for the level store at Level 4.1 and Level 4.2.

A run that is saved and loaded after every level, and continued from the
loaded data, must give the same result as one live run: the data, the level
objects, the record, the budgets, the review queue, the level summary and the
report figures.
"""
import dataclasses
import json
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal

SITE = dict(fluxcol='FC', site_lat=46.583056, site_lon=9.790639, utc_offset=1)
FEATURES = ['TA_1_1_1', 'SW_IN_1_1_1', 'VPD_kPa']


def _eddypro_input():
    """EddyPro example data (CH-AWS, one month) without the columns init_flux_data computes."""
    from diive.configs.exampledata import load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN
    df, _ = load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN()
    df = df.drop(columns=[c for c in ('SW_IN_POT', 'DAYTIME', 'NIGHTTIME') if c in df.columns])
    df['TA_1_1_1'] = df['TA_1_1_1'].bfill()
    df['SW_IN_1_1_1'] = df['SW_IN_1_1_1'].bfill()
    df['VPD_kPa'] = df['VPD_EP'].bfill().multiply(0.1)  # hPa -> kPa for MDS
    return df


def _config(**kw):
    from diive.flux.postprocessingchain import FluxConfig
    base = dict(fluxcol='FC', ustar_thresholds=[0.1], ustar_labels=['CUT_50'],
                gapfill_main='mds', mds_swin='SW_IN_1_1_1', mds_ta='TA_1_1_1',
                mds_vpd='VPD_kPa', partition_method='nighttime', partition_mode='diive',
                partition_ta='TA_1_1_1', partition_sw_in='SW_IN_1_1_1',
                partition_ta_f='TA_1_1_1')
    base.update(kw)
    return FluxConfig(**base)


def _ref_thresholds():
    """Given thresholds for the 40 ONEFlux REF percentiles and 16, 50, 84."""
    from diive.flux.lowres.ustar_reference import ONEFLUX_REF_PERCENTILES
    thr = {16: 0.10, 50: 0.15, 84: 0.20}
    thr.update({p: 0.05 + 0.002 * p for p in ONEFLUX_REF_PERCENTILES})
    return thr


def _quiet():
    from diive.core.utils.console import VERBOSE_ERROR, set_verbosity
    set_verbosity(VERBOSE_ERROR)
    warnings.simplefilter('ignore')


def _run(data, config, level):
    """One level, as run_chain runs it. None if the config does not run the level."""
    from diive.flux.postprocessingchain import run_chain_level
    try:
        return run_chain_level(data, config, level)
    except ValueError as err:
        if 'does not run' in str(err):
            return None
        raise


def _record(data, config) -> str:
    from diive.flux.postprocessingchain import run_record
    r = run_record(data, config=config)
    r.pop('created')
    return json.dumps(r, sort_keys=True, default=str)


def assert_same(test, a, b, path='value'):
    """Exact equality of two values, also of the fields of objects.

    A value the level store does not save (``NotSaved``) is skipped.
    """
    from diive.flux.postprocessingchain.levelstore import NotSaved
    if isinstance(a, NotSaved) or isinstance(b, NotSaved):
        test.assertIsInstance(a if isinstance(a, NotSaved) else b, NotSaved, path)
        return
    test.assertIs(type(a), type(b), path)
    if isinstance(a, pd.DataFrame):
        assert_frame_equal(a, b, check_exact=True, obj=path)
        test.assertEqual(getattr(a.index, 'freq', None), getattr(b.index, 'freq', None), path)
        test.assertEqual(a.attrs.keys(), b.attrs.keys(), path)
    elif isinstance(a, pd.Series):
        assert_series_equal(a, b, check_exact=True, obj=path)
        test.assertEqual(getattr(a.index, 'freq', None), getattr(b.index, 'freq', None), path)
    elif isinstance(a, pd.Index):
        test.assertTrue(a.equals(b) and a.dtype == b.dtype and a.names == b.names, path)
    elif isinstance(a, np.ndarray):
        test.assertEqual(a.dtype, b.dtype, path)
        np.testing.assert_array_equal(a, b, err_msg=path)
    elif isinstance(a, dict):
        test.assertEqual(list(a), list(b), path)
        for k in a:
            assert_same(test, a[k], b[k], f'{path}[{k!r}]')
    elif isinstance(a, (list, tuple)):
        test.assertEqual(len(a), len(b), path)
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            assert_same(test, x, y, f'{path}[{i}]')
    elif isinstance(a, type):
        test.assertIs(a, b, path)
    elif dataclasses.is_dataclass(a):
        for f in dataclasses.fields(a):
            assert_same(test, getattr(a, f.name), getattr(b, f.name), f'{path}.{f.name}')
    elif isinstance(a, float) and np.isnan(a):
        test.assertTrue(np.isnan(b), path)
    elif hasattr(a, '__dict__') and not isinstance(a, (str, int, float, bool)):
        if type(a).__module__.split('.')[0] in ('sklearn', 'xgboost'):
            return  # a trained model on one side is NotSaved on the other, checked above
        test.assertEqual(list(vars(a)), list(vars(b)), path)
        for k in vars(a):
            assert_same(test, vars(a)[k], vars(b)[k], f'{path}.{k}')
    else:
        test.assertEqual(a, b, path)


class _ChainCase(unittest.TestCase):
    """Live run vs a run saved and loaded after every level. Subclasses set ``CONFIG``."""

    CONFIG: dict = {}

    @classmethod
    def config(cls):
        return _config(**cls.CONFIG)

    @classmethod
    def setUpClass(cls):
        if cls is _ChainCase:
            raise unittest.SkipTest("Base class of the cases.")
        _quiet()
        from diive.flux.postprocessingchain import CHAIN_LEVELS, init_flux_data
        from diive.flux.postprocessingchain.levelstore import load_levels, save_level, save_start
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.start = init_flux_data(df=_eddypro_input(), **SITE)
        cfg = cls.config()

        cls.live, data = {}, cls.start
        for level in CHAIN_LEVELS:
            out = _run(data, cfg, level)
            if out is not None:
                cls.live[level] = data = out
        cls.levels = list(cls.live)
        cls.last = cls.live[cls.levels[-1]]

        cls.folder = cls.tmp / 'continued'
        save_start(cls.start, cls.folder)
        cls.continued, data = {}, load_levels(cls.folder)
        for level in cls.levels:
            data = _run(data, cfg, level)
            save_level(data, level, cls.folder)
            data = load_levels(cls.folder)
            cls.continued[level] = data

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def assert_same_data(self, a, b):
        assert_frame_equal(a.fpc_df, b.fpc_df, check_exact=True)
        assert_frame_equal(a.full_df, b.full_df, check_exact=True)
        self.assertEqual(a.fpc_df.index.freq, b.fpc_df.index.freq)
        self.assertEqual(a.level_ids, b.level_ids)
        self.assertEqual(a.added_columns, b.added_columns)
        self.assertEqual(list(a.added_columns), list(b.added_columns))
        self.assertEqual(_record(a, self.config()), _record(b, self.config()))

    def test_each_level_equals_live(self):
        for level in self.levels:
            with self.subTest(level=level):
                self.assert_same_data(self.continued[level], self.live[level])

    def test_level_objects_equal_live(self):
        from diive.flux.postprocessingchain.levelstore import _LEVEL41_FIELDS, _LEVEL42_FIELDS
        a, b = self.continued[self.levels[-1]].levels, self.last.levels
        for f in _LEVEL41_FIELDS + _LEVEL42_FIELDS:
            assert_same(self, getattr(a, f), getattr(b, f), f)

    def test_chain_readers_equal_live(self):
        from diive.flux.postprocessingchain import run_record
        from diive.flux.postprocessingchain.budget import chain_budgets
        from diive.flux.postprocessingchain.review import review_queue, review_table
        from diive.flux.postprocessingchain.summary import level_summary
        a, b = self.continued[self.levels[-1]], self.last
        cfg = self.config()
        self.assertEqual(a.gapfilled_cols(), b.gapfilled_cols())
        self.assertEqual(a.nongapfilled_cols(), b.nongapfilled_cols())
        self.assertEqual(a.partitioned_cols(), b.partitioned_cols())
        self.assertEqual(a.main_gapfill_method(), b.main_gapfill_method())
        budgets_a, budgets_b = chain_budgets(a), chain_budgets(b)
        self.assertTrue(budgets_b)
        assert_same(self, budgets_a, budgets_b, 'chain_budgets')
        self.assertEqual(json.dumps({k: v.to_dict() for k, v in budgets_a.items()}, default=str),
                         json.dumps({k: v.to_dict() for k, v in budgets_b.items()}, default=str))
        assert_frame_equal(review_table(review_queue(a)), review_table(review_queue(b)),
                           check_exact=True)
        self.assertEqual(level_summary(run_record(a, config=cfg)),
                         level_summary(run_record(b, config=cfg)))

    def test_report_figures_equal_live(self):
        import matplotlib
        matplotlib.use('Agg')
        from diive.flux.postprocessingchain.site import _flux_figures
        a, b = self.continued[self.levels[-1]], self.last
        out_a, out_b = self.tmp / 'figures_loaded', self.tmp / 'figures_live'
        figs_a, figs_b = _flux_figures(a, 'FC', out_a), _flux_figures(b, 'FC', out_b)
        self.assertTrue(figs_b)
        self.assertEqual(figs_a, figs_b)
        for _, rel in figs_b:
            self.assertEqual((out_a / rel).read_bytes(), (out_b / rel).read_bytes(), rel)

    def test_continue_from_loaded_l41(self):
        """Load L4.1 from the folder, run L4.2: the same as the live L4.2."""
        from diive.flux.postprocessingchain.levelstore import load_levels
        if 'L4.1' not in self.levels or 'L4.2' not in self.levels:
            self.skipTest("The config does not run L4.1 and L4.2.")
        data = load_levels(self.folder, until='L4.1')
        self.assertEqual(data.level_ids[-1], 'L4.1')
        self.assertFalse(data.levels.has_level42())
        data = _run(data, self.config(), 'L4.2')
        self.assert_same_data(data, self.live['L4.2'])
        a, b = data.levels, self.live['L4.2'].levels
        for f in ('level42_nt_of', 'level42_nt_rp', 'level42_dt_rp', 'level42_dt_of',
                  'level42_nt_dv', 'level42_dt_dv'):
            assert_same(self, getattr(a, f), getattr(b, f), f)


class TestMdsNighttimeDiive(_ChainCase):
    """MDS (mode diive) and nighttime partitioning, mode diive."""
    CONFIG = {}

    def test_mds_full_fill(self):
        a = self.continued['L4.2'].levels.level41_mds['CUT_50']
        b = self.live['L4.2'].levels.level41_mds['CUT_50']
        assert_series_equal(a.get_gapfilled_target(full=True), b.get_gapfilled_target(full=True),
                            check_exact=True)
        assert_series_equal(a.get_qc(full=True), b.get_qc(full=True), check_exact=True)
        assert_series_equal(a.long_gap_mask_, b.long_gap_mask_, check_exact=True)
        self.assertEqual(a.scores_, b.scores_)
        assert_frame_equal(a.quality_breakdown(), b.quality_breakdown(), check_exact=True)

    def test_saved_folders(self):
        from diive.flux.postprocessingchain.levelstore import saved_levels
        self.assertEqual(saved_levels(self.folder), ['L2', 'L3.1', 'L3.2', 'L3.3', 'L4.1', 'L4.2'])
        state = json.loads((self.folder / 'L4.1' / 'state.json').read_text(encoding='utf-8'))
        self.assertEqual(list(state['added_keys']), ['L4.1_mds'])
        self.assertEqual(state['level_ids'], ['L2', 'L3.1', 'L3.2', 'L3.3', 'L4.1'])
        frame = pd.read_parquet(self.folder / 'L4.1' / 'data.parquet')
        self.assertTrue(set(self.live['L4.1'].added_columns['L4.1_mds']) <= set(frame.columns))

    def test_resave_l41_deletes_l42(self):
        import shutil
        from diive.flux.postprocessingchain.levelstore import load_levels, save_level, saved_levels
        folder = self.tmp / 'resave'
        shutil.copytree(self.folder, folder)
        with self.assertRaisesRegex(ValueError, 'later level'):
            save_level(self.live['L4.2'], 'L4.1', folder)
        save_level(self.live['L4.1'], 'L4.1', folder)
        self.assertEqual(saved_levels(folder), ['L2', 'L3.1', 'L3.2', 'L3.3', 'L4.1'])
        self.assertFalse((folder / 'L4.2').exists())
        with self.assertRaises(FileNotFoundError):
            load_levels(folder, until='L4.2')
        self.assert_same_data(load_levels(folder), self.live['L4.1'])


class TestMdsOnefluxNighttimeReddyprocDaytimeOneflux(_ChainCase):
    """MDS mode oneflux (long gaps removed from the output), nighttime REddyProc
    and daytime ONEFlux (days removed after a failed fit)."""
    CONFIG = dict(mds_mode='oneflux', partition_mode='reddyproc', partition_daytime_oneflux=True,
                  partition_sw_in_f='SW_IN_1_1_1', partition_vpd_f='VPD_kPa')


class TestXgbWithMds(_ChainCase):
    """XGBoost as the main method, MDS as an extra method, nighttime partitioning on XGBoost."""
    CONFIG = dict(gapfill_main='xgb', gapfilling_features=FEATURES, gapfill_reduce_features=False,
                  gapfill_mds=True)

    def test_ml_results_equal_live(self):
        from diive.flux.postprocessingchain.reports import (
            report_model_overview, report_traintest_scores_by_gap_length,
        )
        a, b = self.continued['L4.2'], self.live['L4.2']
        ia, ib = a.levels.level41_xgb['CUT_50'], b.levels.level41_xgb['CUT_50']
        assert_frame_equal(ia.scores_traintest_by_class_, ib.scores_traintest_by_class_,
                           check_exact=True)
        assert_frame_equal(ia.feature_importance_per_year, ib.feature_importance_per_year,
                           check_exact=True)
        self.assertEqual(ia.scores_traintest_, ib.scores_traintest_)
        self.assertEqual(list(ia.yearpools), list(ib.yearpools))
        for year, mb in ib.results_yearly_.items():
            ma = ia.results_yearly_[year]
            assert_frame_equal(ma.train_df, mb.train_df, check_exact=True)
            assert_frame_equal(ma.test_df, mb.test_df, check_exact=True)
            assert_frame_equal(ma.model_df, mb.model_df, check_exact=True)
        assert_frame_equal(report_model_overview(a), report_model_overview(b), check_exact=True)
        assert_frame_equal(report_traintest_scores_by_gap_length(a),
                           report_traintest_scores_by_gap_length(b), check_exact=True)

    def test_model_not_saved(self):
        inst = self.continued['L4.2'].levels.level41_xgb['CUT_50']
        year = next(iter(inst.results_yearly_))
        model = inst.results_yearly_[year]
        X = model.test_df.drop(columns=[inst.target_col])
        with self.assertRaisesRegex(RuntimeError, 'trained model is not saved.*Run L4.1 again'):
            model.model_.predict(X)
        with self.assertRaisesRegex(RuntimeError, 'Run L4.1 again'):
            inst.traintest_details_[year]['model'].predict(X)
        # The live model is there.
        live = self.live['L4.2'].levels.level41_xgb['CUT_50'].results_yearly_[year]
        self.assertEqual(len(live.model_.predict(X)), len(X))


class TestReference(_ChainCase):
    """REF of NEE (40 versions, MDS mode oneflux) and REF of GPP and RECO (nighttime ONEFlux)."""
    CONFIG = dict(ustar_thresholds=_ref_thresholds(), ustar_labels=None, ustar_reference=True,
                  gapfill_mds=True, mds_mode='oneflux', partition_mode='oneflux',
                  partition_reference=True)

    def test_reference_results(self):
        from diive.flux.postprocessingchain.levelstore import NotSaved
        a, b = self.continued['L4.2'].levels, self.live['L4.2'].levels
        self.assertEqual(len(b.level41_mds), 43)
        self.assertEqual(a.ustar_reference.result.summary(), b.ustar_reference.result.summary())
        ra, rb = a.partitioning_reference['nt_of'], b.partitioning_reference['nt_of']
        for prod in ('GPP', 'RECO'):
            self.assertEqual(ra.results[prod].summary(), rb.results[prod].summary())
        self.assertIsInstance(ra.instances, NotSaved)
        with self.assertRaisesRegex(RuntimeError, 'REF versions is not saved.*Run L4.2 again'):
            ra.instances['CUT_50']


class TestDaytimeWithoutGapfilling(_ChainCase):
    """L4.2 right after L3.3: daytime REddyProc without a gap-filling method."""
    CONFIG = dict(gapfill_main=None, partition_method='daytime', partition_mode='reddyproc',
                  partition_ta=None, partition_sw_in=None, partition_sw_in_f='SW_IN_1_1_1',
                  partition_vpd_f='VPD_kPa')

    def test_levels(self):
        from diive.flux.postprocessingchain.levelstore import load_levels, saved_levels
        self.assertEqual(self.levels, ['L2', 'L3.1', 'L3.2', 'L3.3', 'L4.2'])
        self.assertEqual(saved_levels(self.folder), ['L2', 'L3.1', 'L3.2', 'L3.3', 'L4.2'])
        self.assertEqual(load_levels(self.folder, until='L4.2').level_ids, self.levels)
        with self.assertRaises(FileNotFoundError):
            load_levels(self.folder, until='L4.1')

    def test_chain_readers_equal_live(self):
        self.skipTest("No Level 4.1: no budget of a gap-filled flux.")

    def test_report_figures_equal_live(self):
        self.skipTest("No Level 4.1: no figures.")


if __name__ == '__main__':
    unittest.main()
