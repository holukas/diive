"""Tests for the main gap-filling method of the flux chain (#472)."""
import dataclasses
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd


def _example_data():
    from diive.configs.exampledata import load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN
    from diive.flux.postprocessingchain import init_flux_data
    df, _ = load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN()
    df = df.drop(columns=[c for c in ('SW_IN_POT', 'DAYTIME', 'NIGHTTIME') if c in df.columns])
    df['TA_1_1_1'] = df['TA_1_1_1'].bfill()
    df['SW_IN_1_1_1'] = df['SW_IN_1_1_1'].bfill()
    df['VPD_kPa'] = df['VPD_EP'].bfill().multiply(0.1)  # hPa -> kPa
    return init_flux_data(df=df, fluxcol='FC', site_lat=46.583056, site_lon=9.790639,
                          utc_offset=1)


#: Fields shared by the configs of these tests.
_BASE = dict(fluxcol='FC', ustar_thresholds=[0.1], ustar_labels=['CUT_50'],
             level2_test_settings={'ssitc': {'apply': True, 'setflag_timeperiod': None}})
_MDS = dict(mds_swin='SW_IN_1_1_1', mds_ta='TA_1_1_1', mds_vpd='VPD_kPa')
_FEATURES = ['TA_1_1_1', 'SW_IN_1_1_1', 'VPD_kPa']
_PARTITION = dict(partition_method='nighttime', partition_ta='TA_1_1_1',
                  partition_sw_in='SW_IN_1_1_1', partition_ta_f='TA_1_1_1')


class TestConfig(unittest.TestCase):

    def test_defaults(self):
        from diive.flux.postprocessingchain import FluxConfig
        cfg = FluxConfig(fluxcol='FC')
        self.assertEqual(cfg.gapfill_main, 'xgb')
        self.assertFalse(cfg.gapfill_mds or cfg.gapfill_rf or cfg.gapfill_xgb
                         or cfg.gapfill_xgb_wetnight)
        self.assertIsNone(cfg.partition_gapfill_method)

    def test_presets(self):
        from diive.flux.postprocessingchain import FluxConfig, apply_preset
        base = FluxConfig(fluxcol='FC')
        for name, main, part in (('oneflux-1.3.7', 'mds', 'mds'),
                                 ('reddyproc-1.3.4', 'mds', 'mds'),
                                 ('diive', 'xgb', None)):
            with self.subTest(preset=name):
                cfg = apply_preset(base, name)
                self.assertEqual((cfg.gapfill_main, cfg.partition_gapfill_method), (main, part))
                # A preset sets no extra method.
                self.assertFalse(cfg.gapfill_mds or cfg.gapfill_rf or cfg.gapfill_xgb)
        # A main method set by the user wins over the preset.
        cfg = apply_preset(FluxConfig(fluxcol='FC', gapfill_main='rf'), 'oneflux-1.3.7')
        self.assertEqual(cfg.gapfill_main, 'rf')

    def test_toml_round_trip(self):
        import tempfile
        from pathlib import Path
        from diive.flux.postprocessingchain import FluxConfig
        with tempfile.TemporaryDirectory() as tmp:
            for main in (None, 'mds', 'xgb', 'xgbwn'):
                with self.subTest(gapfill_main=main):
                    cfg = FluxConfig(fluxcol='FC', gapfill_main=main, gapfill_rf=True,
                                     partition_gapfill_method='rf' if main is None else None)
                    path = Path(tmp) / 'cfg.toml'
                    text = cfg.to_toml(path)
                    if main is None:
                        self.assertIn('gapfill_main = "none"', text)
                    elif main == 'xgb':
                        self.assertNotIn('gapfill_main', text)  # the default is not written
                    self.assertEqual(FluxConfig.from_toml(path), cfg)


class TestPrepareChain(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.data = _example_data()

    def _prepare(self, **kw):
        from diive.flux.postprocessingchain import FluxConfig, prepare_chain
        preset = kw.pop('preset', None)
        until = kw.pop('until', None)
        return prepare_chain(self.data, FluxConfig(**{**_BASE, **kw}), preset=preset,
                             until=until)

    def test_default_main_is_xgb(self):
        prep = self._prepare(gapfilling_features=_FEATURES, **_PARTITION)
        cfg = prep['config']
        self.assertTrue(cfg.gapfill_xgb)
        self.assertFalse(cfg.gapfill_mds or cfg.gapfill_rf)
        self.assertEqual(cfg.partition_gapfill_method, 'xgb')
        self.assertIn('L4.1', prep['levels'])

    def test_main_needs_its_inputs(self):
        with self.assertRaisesRegex(ValueError, 'gapfilling_features'):
            self._prepare()
        with self.assertRaisesRegex(ValueError, 'mds_swin'):
            self._prepare(gapfill_main='mds')
        # Up to L3.3 the gap-filling settings are not checked.
        self.assertNotIn('L4.1', self._prepare(until='L3.3')['levels'])

    def test_extra_methods(self):
        cfg = self._prepare(gapfill_main='mds', gapfill_rf=True, gapfilling_features=_FEATURES,
                            **_MDS)['config']
        self.assertTrue(cfg.gapfill_mds and cfg.gapfill_rf)
        self.assertFalse(cfg.gapfill_xgb)

    def test_partition_gapfill_method(self):
        # A method set by the user wins over the main method, and must run.
        with self.assertRaisesRegex(ValueError, r'gapfill_mds=True \(required'):
            self._prepare(gapfilling_features=_FEATURES, partition_gapfill_method='mds',
                          **_PARTITION)
        cfg = self._prepare(gapfilling_features=_FEATURES, partition_gapfill_method='mds',
                            gapfill_mds=True, **_MDS, **_PARTITION)['config']
        self.assertEqual(cfg.partition_gapfill_method, 'mds')
        # Without a main method, nighttime partitioning needs the method named.
        with self.assertRaisesRegex(ValueError, r'partition_gapfill_method \(gapfill_main=None'):
            self._prepare(gapfill_main=None, gapfill_mds=True, **_MDS, **_PARTITION)

    def test_no_main_method(self):
        prep = self._prepare(gapfill_main=None)
        self.assertNotIn('L4.1', prep['levels'])
        cfg = self._prepare(gapfill_main=None, gapfill_mds=True, **_MDS)['config']
        self.assertFalse(cfg.gapfill_xgb)

    def test_unknown_main_method(self):
        with self.assertRaisesRegex(ValueError, 'gapfill_main must be one of'):
            self._prepare(gapfill_main='lstm')

    def test_reference_needs_mds(self):
        from diive.flux.lowres.ustar_reference import ONEFLUX_REF_PERCENTILES
        thr = {p: 0.1 for p in (16, 50, 84, *ONEFLUX_REF_PERCENTILES)}
        kw = {**_BASE, 'ustar_thresholds': thr, 'ustar_reference': True,
              'gapfilling_features': _FEATURES}
        from diive.flux.postprocessingchain import FluxConfig, prepare_chain
        with self.assertRaisesRegex(ValueError, 'gapfill_mds=True'):
            prepare_chain(self.data, FluxConfig(**kw))
        cfg = prepare_chain(self.data, FluxConfig(**kw, gapfill_mds=True, **_MDS))['config']
        self.assertEqual(cfg.gapfill_main, 'xgb')

    def test_oneflux_preset_keeps_mds(self):
        # No given thresholds: the preset detects them (given ones would win, see presets.py)
        prep = self._prepare(preset='oneflux-1.3.7', ustar_thresholds=None, ustar_labels=None,
                             ustar_bootstrap_ta_col='TA_1_1_1',
                             ustar_bootstrap_swin_col='SW_IN_1_1_1', **_MDS, **_PARTITION)
        cfg = prep['config']
        self.assertEqual((cfg.gapfill_main, cfg.partition_gapfill_method), ('mds', 'mds'))
        self.assertTrue(cfg.gapfill_mds)
        self.assertFalse(cfg.gapfill_xgb or cfg.gapfill_rf)


class TestMainGapfillMethod(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.data = _example_data()

    def _with(self, gapfill_main=None, **methods):
        from diive.flux.postprocessingchain.container import LevelResults
        levels = LevelResults(gapfill_main=gapfill_main,
                              **{f'level41_{m}': {'CUT_50': object()} for m in methods})
        return dataclasses.replace(self.data, levels=levels)

    def test_stored_method(self):
        self.assertEqual(self._with('mds', mds=1, xgb=1).main_gapfill_method(), 'mds')

    def test_fallback_order(self):
        self.assertIsNone(self._with().main_gapfill_method())
        self.assertEqual(self._with(mds=1, xgb=1, rf=1).main_gapfill_method(), 'xgb')
        self.assertEqual(self._with(rf=1, mds=1).main_gapfill_method(), 'mds')
        self.assertEqual(self._with(xgbwn=1, rf=1).main_gapfill_method(), 'rf')
        # A stored method that did not run is not the main method.
        self.assertEqual(self._with('xgb', mds=1).main_gapfill_method(), 'mds')

    def test_rerun_clears_main(self):
        from diive.flux.postprocessingchain.levels._rerun import _ADDITIVE_FIELDS
        self.assertIn('gapfill_main', _ADDITIVE_FIELDS)


class TestRunChain(unittest.TestCase):
    """One run up to L4.1: XGBoost main, MDS as extra method."""

    @classmethod
    def setUpClass(cls):
        from diive.flux.postprocessingchain import FluxConfig, run_chain
        cls.config = FluxConfig(**_BASE, **_MDS, gapfilling_features=_FEATURES,
                                gapfill_mds=True, gapfill_reduce_features=False)
        cls.data = run_chain(_example_data(), cls.config)

    def test_main_stored(self):
        self.assertEqual(self.data.levels.gapfill_main, 'xgb')
        self.assertEqual(self.data.main_gapfill_method(), 'xgb')
        self.assertEqual(list(self.data.gapfilled_cols()), ['mds', 'xgb'])

    def test_record_and_methods_text(self):
        from diive.flux.postprocessingchain import methods_text, run_record
        record = run_record(self.data, config=self.config)
        self.assertEqual(record['gapfill_main'], 'xgb')
        text = methods_text(record)
        self.assertIn('Gaps were filled with XGBoost models', text)
        self.assertIn('For comparison, gaps were also filled with marginal distribution '
                      'sampling', text)
        self.assertLess(text.index('XGBoost models'), text.index('marginal distribution'))
        sums = record['budget']['NEE']['method_sums']
        self.assertEqual(sums['scenario'], 'CUT_50')
        self.assertEqual(set(next(iter(sums['years'].values()))), {'mds', 'xgb'})

    def test_budget_main_only(self):
        from diive.flux.postprocessingchain import annual_budget, chain_budgets
        b = chain_budgets(self.data)['NEE']
        self.assertEqual(b.levels['gapfilling'], ['xgb'])
        self.assertEqual(list(b.method_sums.columns), ['mds', 'xgb'])
        # The main method's sum in method_sums is the budget member of that scenario.
        year = b.table.index[0]
        member = b.members[(b.members['year'] == year) & (b.members['ustar'] == 'CUT_50')]
        self.assertAlmostEqual(b.method_sums.loc[year, 'xgb'], member['sum'].iloc[0])
        b_all = annual_budget(self.data, methods='all')
        self.assertEqual(b_all.levels['gapfilling'], ['mds', 'xgb'])


class TestBudgetDouble(unittest.TestCase):
    """Budget method choice on a stand-in result with known sums."""

    SUMS = {'mds': {'CUT_16': 10.0, 'CUT_50': 20.0, 'CUT_84': 30.0},
            'xgb': {'CUT_16': 20.0, 'CUT_50': 30.0, 'CUT_84': 40.0},
            'rf': {'CUT_50': 50.0}}

    def _data(self, main='xgb', sums=None):
        ix = pd.date_range('2021-01-01 00:15', '2021-12-31 23:45', freq='30min')
        cols, df = {}, {}
        for method, scen_sums in (sums or self.SUMS).items():
            cols[method] = {}
            for scen, total in scen_sums.items():
                col = f"NEE_{scen}_gf{method.upper()}"
                s = pd.Series(0.0, index=ix)
                s.iloc[0] = total
                df[col] = s
                cols[method][scen] = col
        scenarios = SimpleNamespace(reference_labels=(),
                                    percentiles={'CUT_16': 16, 'CUT_50': 50, 'CUT_84': 84})
        return SimpleNamespace(meta=SimpleNamespace(outname='NEE', fluxcol='FC'),
                               fpc_df=pd.DataFrame(df),
                               levels=SimpleNamespace(ustar_scenarios=scenarios,
                                                      ustar_reference=None),
                               gapfilled_cols=lambda: cols, main_gapfill_method=lambda: main)

    def test_default_is_main(self):
        from diive.flux.postprocessingchain import annual_budget
        b = annual_budget(self._data())
        self.assertEqual(b.levels, {'ustar': ['CUT_16', 'CUT_50', 'CUT_84'],
                                    'gapfilling': ['xgb']})
        self.assertEqual(b.table.loc[2021, ['min', 'median', 'max']].tolist(), [20, 30, 40])
        self.assertTrue(np.isnan(b.table.loc[2021, 'share_gapfilling']))
        # Annual sums of every method at the scenario nearest to the 50th percentile.
        self.assertEqual(b.method_sums_scenario, 'CUT_50')
        self.assertEqual(b.method_sums.loc[2021].to_dict(), {'mds': 20, 'xgb': 30, 'rf': 50})
        self.assertEqual(b.to_dict()['method_sums'],
                         {'scenario': 'CUT_50',
                          'years': {'2021': {'mds': 20.0, 'xgb': 30.0, 'rf': 50.0}}})

    def test_all_methods(self):
        from diive.flux.postprocessingchain import annual_budget
        b = annual_budget(self._data(), methods='all')
        # RF has only CUT_50, so that is the one scenario common to all methods.
        self.assertEqual(b.levels, {'ustar': ['CUT_50'], 'gapfilling': ['mds', 'xgb', 'rf']})
        b = annual_budget(self._data(), methods=['mds', 'xgb'])
        self.assertEqual(b.levels['gapfilling'], ['mds', 'xgb'])

    def test_no_common_scenario(self):
        from diive.flux.postprocessingchain import annual_budget
        b = annual_budget(self._data(sums={'xgb': {'CUT_16': 1.0}, 'mds': {'CUT_84': 2.0}}))
        self.assertIsNone(b.method_sums)
        self.assertNotIn('method_sums', b.to_dict())

    def test_random_member_uses_main(self):
        from diive.flux.postprocessingchain.budget import _random_member
        data = self._data(main='mds')
        ref = _random_member(data, None, ['CUT_16', 'CUT_50', 'CUT_84'], ['xgb', 'mds'])
        self.assertEqual(ref, {'ustar': 'CUT_50', 'gapfilling': 'mds'})
        ref = _random_member(self._data(main='rf'), None, ['CUT_50'], ['xgb', 'mds'])
        self.assertEqual(ref['gapfilling'], 'xgb')  # main not a member: first method


class TestMethodsText(unittest.TestCase):

    GAPFILLING = {
        'mds': {'scenarios': ['CUT_50'], 'mode': 'diive', 'fill_long_gaps': True},
        'rf': {'scenarios': ['CUT_50'], 'random_state': 42, 'test_split': 'gaps',
               'test_size': 0.25, 'n_features': 10, 'n_candidate_features': 10},
        'xgb': {'scenarios': ['CUT_50'], 'random_state': 42, 'test_split': 'gaps',
                'test_size': 0.25, 'n_features': 12, 'n_candidate_features': 30},
    }

    def _text(self, main):
        from diive.flux.postprocessingchain import methods_text
        record = {'software': {'diive': '9.9.9'}, 'gapfilling': self.GAPFILLING}
        if main != 'missing':
            record['gapfill_main'] = main
        return methods_text(record)

    def test_main_first_then_comparison(self):
        text = self._text('xgb')
        self.assertTrue(text.startswith('Gaps were filled with XGBoost models'))
        self.assertIn('For comparison, gaps were also filled with marginal distribution', text)
        self.assertIn('For comparison, gaps were also filled with random forest models', text)
        self.assertLess(text.index('marginal distribution'), text.index('random forest'))
        self.assertEqual(text.count('Gaps were filled with'), 1)

    def test_one_year_and_more_scenarios(self):
        from diive.flux.postprocessingchain import methods_text
        labels = ['CUT_16', 'CUT_50', 'CUT_84']
        xgb = {**self.GAPFILLING['xgb'], 'scenarios': labels, 'test_scenario': 'CUT_50'}

        def text(n_years):
            return methods_text({'software': {'diive': '9.9.9'}, 'gapfill_main': 'xgb',
                                 'gapfilling': {'xgb': {**xgb, 'n_years': n_years}}})
        self.assertIn('trained on the data of the year, with 12 features', text(1))
        self.assertNotIn('neighbouring', text(1))
        self.assertIn('that year and its neighbouring years', text(2))
        # 25 % is right only for the scenario that the test records are drawn from (L511)
        self.assertIn('25% of the measured records of the u* scenario CUT_50, and on the same '
                      'test records for the other u* scenarios (random seed 42).', text(1))

    def test_mds_main(self):
        text = self._text('mds')
        self.assertTrue(text.startswith('Gaps were filled with marginal distribution'))
        self.assertIn('For comparison, gaps were also filled with XGBoost models', text)

    def test_record_without_main(self):
        # Records written before #472 have no gapfill_main: the old text.
        for main in ('missing', None):
            text = self._text(main)
            self.assertEqual(text.count('Gaps were filled with'), 3)
            self.assertNotIn('For comparison', text)


if __name__ == '__main__':
    unittest.main()
