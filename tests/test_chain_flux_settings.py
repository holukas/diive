"""Tests for settings of the flux chain that depend on the flux: partitioning only for
CO2 (L493), the random forest limits (L494), decisions on converted drivers (L497), the
storage column (L498) and the u* filter of the energy fluxes (L499)."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from test_run_chain_level import _config, _eddypro_input


def _start(fluxcol='FC', df=None):
    from diive.flux.postprocessingchain import init_flux_data
    return init_flux_data(df=_eddypro_input() if df is None else df, fluxcol=fluxcol,
                          site_lat=46.583056, site_lon=9.790639, utc_offset=1)


class TestPartitioningOnlyCO2(unittest.TestCase):

    def test_flux_names(self):
        from diive.flux.lowres.common import is_co2_flux
        for name in ('FC', 'co2_flux', 'my_flux'):
            self.assertTrue(is_co2_flux(name), name)
        for name in ('LE', 'H', 'ET', 'FH2O', 'FCH4', 'FN2O', 'ch4_flux'):
            self.assertFalse(is_co2_flux(name), name)

    def test_presets(self):
        from diive.flux.postprocessingchain.container import FluxConfig
        from diive.flux.postprocessingchain.presets import PRESETS, apply_preset
        for preset in PRESETS:
            self.assertEqual(apply_preset(FluxConfig(fluxcol='FC'), preset).partition_method,
                             'nighttime')
            le = apply_preset(FluxConfig(fluxcol='LE'), preset)
            self.assertIsNone(le.partition_method)
            self.assertFalse(le.partition_reference)
            self.assertEqual(le.gapfill_main, PRESETS[preset].fields['gapfill_main'])

    def test_no_ustar_detection_for_ch4(self):
        """CH4 and N2O fluxes use the u* thresholds of the CO2 flux."""
        from diive.flux.postprocessingchain import run_chain, run_level33_ustar_detection
        from diive.flux.postprocessingchain.run_chain import prepare_chain
        df = _eddypro_input()
        df['FCH4'], df['SCH4_SINGLE'] = df['FC'] * 0.01, 0.0
        df['CH4_NR'], df['FCH4_SSITC_TEST'], df['FCH4_SCF'] = df['CO2_NR'], df['FC_SSITC_TEST'], df['FC_SCF']
        df['CH4_VM97_TEST'] = df['CO2_VM97_TEST']
        data = _start('FCH4', df)
        kw = dict(fluxcol='FCH4', partition_method=None)
        with self.assertRaisesRegex(ValueError, 'only for a CO2 flux, not for FCH4.*report of the CO2'):
            prepare_chain(data, _config(**kw, ustar_detection_mode='bootstrap'))
        given = _config(**kw, ustar_thresholds=[0.1], ustar_labels=['CUT_50'])
        self.assertIn('L3.3', prepare_chain(data, given)['levels'])
        done = run_chain(data, given, until='L3.2')
        with self.assertRaisesRegex(ValueError, 'of the CO2 flux as thresholds='):
            run_level33_ustar_detection(done, ta_col='TA_1_1_1', swin_col='SW_IN_1_1_1')

    def test_own_setting_is_an_error(self):
        from diive.flux.postprocessingchain.run_chain import prepare_chain
        le = dict(fluxcol='LE', ustar_thresholds=[0], ustar_labels=['CUT_NONE'])
        for kw in ({}, {'partition_method': None, 'partition_daytime_diive': True}):
            with self.assertRaisesRegex(ValueError, 'only for a CO2 flux'):
                prepare_chain(_start('LE'), _config(**le, **kw))
        # Not an error when the run stops before the partitioning
        prep = prepare_chain(_start('LE'), _config(**le), until='L4.1')
        self.assertNotIn('L4.2', prep['levels'])

    def test_level42_function(self):
        from diive.flux.postprocessingchain import run_chain, run_level42_partitioning
        config = _config(fluxcol='LE', ustar_thresholds=[0], ustar_labels=['CUT_NONE'],
                         partition_method=None)
        data = run_chain(_start('LE'), config)
        with self.assertRaisesRegex(ValueError, 'only for a CO2 flux'):
            run_level42_partitioning(data, method='nighttime', ta='TA_1_1_1',
                                     sw_in='SW_IN_1_1_1', ta_f='TA_1_1_1',
                                     gapfill_method='mds')

    def test_site_run_from_l42_keeps_the_energy_flux(self):
        """--level L4.2 with FC and LE: LE has no L4.2 and stays in the result folder."""
        from diive.configs.exampledata import DIR_PATH
        from diive.flux.postprocessingchain import run_site
        from test_stepwise_run import PARTITIONING, SITE
        (csv,) = Path(DIR_PATH).glob('exampledata_EDDYPRO-FLUXNET-CSV-30MIN_CH-AWS_*.csv')
        text = SITE.format(pattern=csv.as_posix())
        mds = text[text.index('gapfill_main'):]
        text += PARTITIONING + ('\n[flux.LE]\nustar_thresholds = [0]\n'
                                'ustar_labels = ["CUT_NONE"]\nset_storage_to_zero = true\n') + mds
        with tempfile.TemporaryDirectory() as tmp:
            site, out = Path(tmp) / 'site.toml', Path(tmp) / 'out.diive'
            site.write_text(text, encoding='utf-8')
            run_site(site, outdir=out, figures=False)

            def records():
                got = json.loads((out / 'record.json').read_text(encoding='utf-8'))
                return {k: {n: v for n, v in r.items() if n != 'created'}
                        for k, r in got.items()}

            before = records()
            self.assertEqual(before['FC']['levels'][-1], 'L4.2')
            self.assertEqual(before['LE']['levels'][-1], 'L4.1')
            run_site(site, outdir=out, figures=False, level='L4.2')
            self.assertEqual(records(), before)
            with self.assertRaisesRegex(ValueError, 'LE: the settings do not run L4.2'):
                run_site(site, outdir=out, figures=False, level='L4.2', fluxes=['LE'])


class TestDecisionsOnCalculatedColumns(unittest.TestCase):
    """A decision on a column also changes the columns calculated from it."""

    DAY = {'start': '2021-07-03', 'end': '2021-07-03', 'reason': 'test'}

    def _full(self, log, **kw):
        from diive.flux.postprocessingchain import init_flux_data
        df = _eddypro_input()
        df['VPD_F'] = df['VPD_EP']
        df['VPD_X'] = df['VPD_EP'] * 0.1 + 2
        data = init_flux_data(df=df, fluxcol='FC', site_lat=46.583056, site_lon=9.790639,
                              utc_offset=1, decisions=log, **kw)
        self.assertEqual([a.n_records for a in data.meta.decisions if a.n_records is None], [])
        return data.full_df

    def test_remove_and_set_value(self):
        from diive.flux.postprocessingchain import DecisionLog, Roles
        kw = {'roles': Roles.fluxnet(),
              'derived': {'VPD_X': {'from': 'VPD_F', 'factor': 0.1, 'offset': 2.0}}}
        before = self._full(DecisionLog(), **kw)
        day = before.index.normalize() == '2021-07-03'
        self.assertGreater(before.loc[day, 'VPD_F_kPa'].notna().sum(), 0)

        after = self._full(DecisionLog().add('VPD_F', 'remove', **self.DAY), **kw)
        for col in ('VPD_F', 'VPD_F_kPa', 'VPD_X'):
            self.assertTrue(after.loc[day, col].isna().all(), col)
            self.assertTrue(after.loc[~day, col].equals(before.loc[~day, col]), col)
        self.assertTrue(after['VPD_EP'].equals(before['VPD_EP']))

        after = self._full(DecisionLog().add('VPD_F', 'set_value', value=5, **self.DAY), **kw)
        for col, value in (('VPD_F', 5), ('VPD_F_kPa', 0.5), ('VPD_X', 2.5)):
            self.assertTrue((after.loc[day, col] - value).abs().max() < 1e-12, col)

        # A decision on the calculated column itself does not change its source
        after = self._full(DecisionLog().add('VPD_F_kPa', 'remove', **self.DAY), **kw)
        self.assertTrue(after.loc[day, 'VPD_F_kPa'].isna().all())
        self.assertTrue(after['VPD_F'].equals(before['VPD_F']))

    def test_site_file_with_derived_column(self):
        """A role on a derived column: the decision goes from the source to both columns."""
        from diive.configs.exampledata import DIR_PATH
        from diive.flux.postprocessingchain import load_site_input, read_site_file
        from diive.flux.postprocessingchain.stepwise import open_flux
        from test_stepwise_run import SITE
        (csv,) = Path(DIR_PATH).glob('exampledata_EDDYPRO-FLUXNET-CSV-30MIN_CH-AWS_*.csv')
        text = SITE.format(pattern=csv.as_posix()).replace(
            '[input.derived]', 'decisions = "decisions.toml"\n\n[input.derived]')
        text = text.replace('[flux.FC]', '[roles]\nvpd_f = { column = "VPD_kPa", unit = "hPa" }'
                                         '\n\n[flux.FC]')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'site.toml'
            path.write_text(text, encoding='utf-8')
            (Path(tmp) / 'decisions.toml').write_text(
                '[[decision]]\nvariable = "VPD_EP"\naction = "remove"\nstart = "2021-07-03"\n'
                'end = "2021-07-03"\nreason = "test"\n', encoding='utf-8')
            site = read_site_file(path)
            df, _ = load_site_input(site)
            full = open_flux(site, 'FC', df, Path(tmp) / 'out.diive').data.full_df
        day = full.index.normalize() == '2021-07-03'
        for col in ('VPD_EP', 'VPD_kPa', 'VPD_kPa_kPa'):
            self.assertTrue(full.loc[day, col].isna().all(), col)
            self.assertGreater(full.loc[~day, col].notna().sum(), 0, col)


class TestCheckedBeforeTheRun(unittest.TestCase):
    """Problems that stopped the run only at Level 3.1 or 3.3."""

    def test_storage_column(self):
        from diive.flux.postprocessingchain.run_chain import prepare_chain
        start = _start(df=_eddypro_input().drop(columns='SC_SINGLE'))
        with self.assertRaisesRegex(KeyError, "storage_col='SC_SINGLE'.*set_storage_to_zero"):
            prepare_chain(start, _config())
        prepare_chain(start, _config(), until='L2')
        prepare_chain(start, _config(set_storage_to_zero=True))
        with self.assertRaisesRegex(KeyError, "storage_col='MY_SC'"):
            prepare_chain(_start(), _config(storage_col='MY_SC'))
        with self.assertRaisesRegex(KeyError, "storage_concentration_col='NO_CO2'"):
            prepare_chain(_start(), _config(storage_concentration_col='NO_CO2'))

    def test_ustar_filter_of_energy_fluxes(self):
        from diive.flux.postprocessingchain.run_chain import prepare_chain
        off = {'partition_method': None}
        for flux in ('LE', 'H'):
            start = _start(flux)
            for kw in ({'ustar_thresholds': [0.1], 'ustar_labels': ['CUT_50']},
                       {'ustar_thresholds': {50: 0.1}},
                       {'ustar_thresholds': None, 'ustar_detection_mode': 'bootstrap'}):
                with self.assertRaisesRegex(ValueError, r'ustar_thresholds = \[0\]'):
                    prepare_chain(start, _config(fluxcol=flux, **kw, **off))
                prepare_chain(start, _config(fluxcol=flux, **kw, **off), until='L3.2')
            prepare_chain(start, _config(fluxcol=flux, ustar_thresholds=[0],
                                         ustar_labels=['CUT_NONE'], **off))


class TestRandomForestLimits(unittest.TestCase):

    def test_settings_reach_the_model(self):
        import importlib
        module = importlib.import_module('diive.flux.postprocessingchain.run_chain')
        features = ['TA_1_1_1', 'SW_IN_1_1_1', 'VPD_kPa']
        config = _config(gapfill_main=None, gapfill_rf=True, gapfilling_features=features,
                         partition_method=None)
        data = module.run_chain(_start(), config, until='L3.3')
        with mock.patch.object(module, 'run_level41_rf', side_effect=lambda d, **kw: d) as rf:
            module.run_chain_level(data, config, 'L4.1')
        kwargs = rf.call_args.kwargs
        self.assertEqual((kwargs['max_depth'], kwargs['shap_max_rows']), (15, 500))


if __name__ == '__main__':
    unittest.main()
