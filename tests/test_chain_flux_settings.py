"""Tests for settings of the flux chain that depend on the flux: partitioning only for
CO2 (L493), the random forest limits (L494)."""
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
