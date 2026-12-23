"""Tests for CH4 and N2O fluxes that use the u* thresholds of the CO2 flux of the same run."""
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from test_stepwise_run import _project_data, _record, _steps

SITE = """
[site]
id = "CH-LAE"
lat = 47.478333
lon = 8.364389
utc_offset = 1

[input]
files = ["data.parquet"]
filetype = "PARQUET"

[roles]
convention = "fluxnet"
ta = "TA"
sw_in = "SW_IN"
ta_f = "TA"
sw_in_f = "SW_IN"
vpd_f = {{ column = "VPD_kPa", unit = "kPa" }}

[flux.FCH4]
gapfill_main = "mds"
set_storage_to_zero = true
{ch4}
[flux.FC]
gapfill_main = "mds"
set_storage_to_zero = true
{fc}
"""
# Few draws of one method, so that the detection takes about a second
DETECT = ('ustar_detection_mode = "bootstrap"\nustar_bootstrap_detection_mode = "oneflux_mp"\n'
          'ustar_bootstrap_n_iter = 5\n')
CHANGED = DETECT.replace('= 5', '= 4') + 'outlier_sigma_nighttime = 3.0\n'  # other thresholds


def _data() -> pd.DataFrame:
    """One year with a CO2 flux that is lower below a u* of about 0.3 m s-1."""
    index = pd.date_range('2023-01-01 00:15', '2023-12-31 23:45', freq='30min',
                          name='TIMESTAMP_MIDDLE')
    rng = np.random.default_rng(42)
    hour, day = index.hour + index.minute / 60, index.dayofyear
    sw = np.clip(np.sin((hour - 6) / 12 * np.pi), 0, None) * (500 - 300 * np.cos(day / 58.1))
    ta = 10 - 9 * np.cos(day / 58.1) + 4 * np.sin((hour - 9) / 12 * np.pi) + rng.normal(0, 1, len(day))
    ustar = rng.gamma(2, 0.17, len(day))
    reco = 3 * np.exp(0.06 * ta) * np.clip(ustar / 0.3, 0.1, 1)
    fc = reco - 0.02 * sw + rng.normal(0, 0.4, len(day))
    df = pd.DataFrame({'USTAR': ustar, 'TA': ta, 'SW_IN': sw, 'VPD_kPa': 0.1 + 0.002 * sw}, index=index)
    for flux, gas, values in (('FC', 'CO2', fc), ('FCH4', 'CH4', fc * 0.01 + 0.05)):
        df[flux] = values
        df[f'{flux}_SSITC_TEST'], df[f'{flux}_SCF'] = 0.0, 1.1
        df[f'{gas}_NR'], df[f'{gas}_VM97_TEST'] = 36000.0, 800000000.0
    df['EXPECT_NR'] = 36000.0
    return df


class TestThresholdsOfTheCO2Flux(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.tmp = Path(cls._tmp.name)
        _data().to_parquet(cls.tmp / 'data.parquet')

    def _site(self, fc=DETECT, ch4='', name=None):
        path = self.tmp / f'{name or self._testMethodName}.toml'
        path.write_text(SITE.format(fc=fc, ch4=ch4), encoding='utf-8')
        return path

    def _run(self, site, out=None, **kw):
        """Run the site file. Returns the levels that ran and the console text."""
        from diive.core.utils import console
        from diive.flux.postprocessingchain import run_site
        from diive.flux.postprocessingchain.stepwise import FluxRun
        ran, run_level = [], FluxRun.run_level

        def spy(run, level):
            ran.append((run.name, level))
            return run_level(run, level)

        self.out = self.tmp / f'{out or self._testMethodName}.diive'
        with mock.patch.object(FluxRun, 'run_level', spy), console.console.capture() as shown:
            run_site(site, outdir=self.out, figures=False, **kw)
        return ran, ' '.join(shown.get().split())

    def _assert_shared(self):
        fc, ch4 = (_record(self.out, f)['ustar'] for f in ('FC', 'FCH4'))
        self.assertEqual(ch4['thresholds'], fc['thresholds'])
        self.assertEqual(ch4['percentiles'], fc['percentiles'])
        self.assertEqual(ch4['threshold_type'], fc['threshold_type'])
        self.assertEqual((ch4['source'], ch4['flux']), ('given', 'FC'))
        self.assertNotIn('flux', fc)
        return fc['thresholds']

    def test_detected_thresholds(self):
        site = self._site()
        ran, _ = self._run(site)
        self.assertEqual(ran[6:8], [('FC', 'L3.3'), ('FCH4', 'L3.3')])  # FC first at L3.3
        self.assertEqual(ran[0], ('FCH4', 'L2'))
        first = self._assert_shared()
        self.assertEqual(list(first), ['CUT_16', 'CUT_50', 'CUT_84'])
        self.assertTrue(all(0.05 < v < 1 for v in first.values()), first)
        self.assertIn('The u* thresholds are those of the CO2 flux (FC)',
                      (self.out / 'report.md').read_text(encoding='utf-8'))
        self.assertEqual(self._run(site)[0], [])  # up to date

        # Another detection of FC: FCH4 runs again from L3.3, with the results of a full run
        site = self._site(CHANGED)
        ran, shown = self._run(site)
        self.assertEqual(ran, [('FC', 'L3.2'), ('FC', 'L3.3'), ('FCH4', 'L3.3'),
                               ('FCH4', 'L4.1'), ('FC', 'L4.1')])
        self.assertIn('FCH4: L2 to L3.2 are up to date, runs L3.3 to L4.1, because L3.3 of FC runs', shown)
        self.assertNotEqual(self._assert_shared(), first)
        partial = self.out
        self._run(site, out='full', fresh=True)
        pd.testing.assert_frame_equal(_project_data(partial), _project_data(self.out), check_exact=True)
        self.assertEqual(_record(partial, 'FCH4'), _record(self.out, 'FCH4'))
        self.assertEqual({k: v['settings_hash'] for k, v in _steps(partial, 'FCH4')['levels'].items()},
                         {k: v['settings_hash'] for k, v in _steps(self.out, 'FCH4')['levels'].items()})

    def test_one_flux(self):
        from diive.flux.postprocessingchain.resultview import check_site, load_flux, read_result
        site = self._site()
        with self.assertRaisesRegex(ValueError, 'FCH4 uses the u.* thresholds of FC.*--flux FC --flux FCH4'):
            self._run(site, fluxes=['FCH4'], until='L3.3')
        self.assertEqual(self._run(site, fluxes=['FCH4'], until='L3.2')[0][-1], ('FCH4', 'L3.2'))
        self._run(site, until='L3.3')
        self._assert_shared()
        self.assertEqual(self._run(site, fluxes=['FCH4'])[0], [('FCH4', 'L4.1')])
        self.assertEqual(self._run(site, fluxes=['FCH4'], level='L3.3', until='L4.1')[0],
                         [('FCH4', 'L3.3'), ('FCH4', 'L4.1')])
        self._assert_shared()

        def check():
            result = read_result(self.out)
            flux = result.fluxes['FCH4']
            return check_site(result, flux, load_flux(flux))
        self.assertEqual((check().problem, check().out_of_date), (None, []))
        site = self._site(CHANGED)
        self.assertEqual(check().out_of_date, ['L3.3', 'L4.1'])
        self.assertEqual(check().changed, {'L3.3': ['u* thresholds of FC']})
        with self.assertRaisesRegex(ValueError, 'not up to date. Run both'):
            self._run(site, fluxes=['FCH4'])
        shown = self._run(site, fluxes=['FC'])[1]
        self.assertIn('FCH4 did not run and has other u* thresholds than its flux FC now', shown)
        self.assertEqual(self._run(site, fluxes=['FCH4'])[0], [('FCH4', 'L3.3'), ('FCH4', 'L4.1')])
        self._assert_shared()

    def test_step(self):
        site = self._site()
        self._run(site, until='L3.2')
        answers = iter('rc')

        def ask(level):
            if level == 'L3.3':
                self._site(DETECT + 'ustar_bootstrap_percentiles = [30, 70]\n')
                return next(answers)
            return 'c'
        ran, _ = self._run(site, level='L3.3', until='L4.1', ask=ask)
        self.assertEqual(ran, [('FC', 'L3.3'), ('FCH4', 'L3.3')] * 2
                         + [('FCH4', 'L4.1'), ('FC', 'L4.1')])
        self.assertEqual(list(self._assert_shared()), ['CUT_30', 'CUT_70'])
        self.assertEqual(self._run(site)[0], [])

    def test_thresholds_per_year(self):
        self._run(self._site(DETECT + 'ustar_threshold_type = "vut"\n'), until='L3.3')
        self.assertEqual(list(self._assert_shared()['VUT_50']), ['2023'])
        self.assertEqual(self._run(self._site(DETECT + 'ustar_threshold_type = "vut"\n'),
                                   until='L3.3')[0], [])

    def test_given_thresholds(self):
        from diive.flux.postprocessingchain.site import read_site_file
        fc = 'ustar_thresholds = [0.2, 0.3]\nustar_labels = ["CUT_16", "CUT_50"]\n'
        self._run(self._site(fc), until='L3.3')
        self.assertEqual(self._assert_shared(), {'CUT_16': 0.2, 'CUT_50': 0.3})
        own = 'ustar_thresholds = [0.1]\nustar_labels = ["CUT_50"]\n'
        spec = read_site_file(self._site(fc, own)).fluxes['FCH4']
        self.assertEqual((spec.ustar_from, spec.config.ustar_thresholds), (None, [0.1]))

    def test_check(self):
        from diive.flux.postprocessingchain.site import plan_site
        plan = plan_site(self._site())
        self.assertTrue(plan.ok, plan.text())
        self.assertIn('L3.3: u* thresholds of FC\n', plan.text())
        for preset in ('diive', 'oneflux-1.3.7', 'reddyproc-1.3.4'):
            with self.subTest(preset=preset):
                line = f'preset = "{preset}"\n'
                path = self._site(line, line)
                path.write_text(path.read_text(encoding='utf-8').replace('gapfill_main = "mds"\n', ''),
                                encoding='utf-8')
                plan = plan_site(path)
                self.assertTrue(plan.ok, plan.text())
                self.assertNotIn('ustar_', ' '.join(plan.fluxes['FCH4'].notes))
        # Without a table for FC, the thresholds must be given
        path = self._site('', 'preset = "diive"\n')
        text = path.read_text(encoding='utf-8')
        path.write_text(text[:text.index('[flux.FC]')], encoding='utf-8')
        self.assertIn('In a site file with a [flux.FC] table', plan_site(path).text())

    def test_unknown_thresholds_cannot_run(self):
        """The config of the site file alone does not run with thresholds that are not known."""
        from diive.flux.postprocessingchain import init_flux_data, load_site_input, read_site_file
        from diive.flux.postprocessingchain.run_chain import prepare_chain
        site = read_site_file(self._site())
        config = site.fluxes['FCH4'].config
        self.assertTrue(all(math.isnan(v) for v in config.ustar_thresholds.values()))
        df, _ = load_site_input(site)
        data = init_flux_data(df=df, fluxcol='FCH4', site_lat=site.lat, site_lon=site.lon,
                              utc_offset=site.utc_offset, roles=site.roles)
        with self.assertRaisesRegex(ValueError, 'u.* thresholds must be numbers'):
            prepare_chain(data, config)

    def test_reference_percentiles(self):
        from diive.flux.lowres.ustar_reference import ONEFLUX_REF_PERCENTILES as REF
        from diive.flux.postprocessingchain.container import FluxConfig, UstarScenarios
        from diive.flux.postprocessingchain.ustarshare import detected_thresholds, with_co2_thresholds
        labels = ['CUT_0125', 'CUT_50', 'CUT_9875']
        scenarios = UstarScenarios('detected', 'cut', dict(zip(labels, (1.25, 50.0, 98.75), strict=True)),
                                   dict(zip(labels, (0.1, 0.2, 0.3), strict=True)),
                                   ('CUT_0125', 'CUT_9875'), ('CUT_50',))
        for ref, want in ((False, {50: 0.2}), (True, {1.25: 0.1, 50: 0.2, 98.75: 0.3})):
            config = FluxConfig(fluxcol='FCH4', ustar_reference=ref)
            self.assertEqual(detected_thresholds(config, scenarios).ustar_thresholds, want)
            co2 = FluxConfig(fluxcol='FC', ustar_reference=True,
                             ustar_thresholds={**dict.fromkeys(REF, 0.1), 50: 0.2})
            self.assertEqual(len(with_co2_thresholds(config, co2).ustar_thresholds), 41 if ref else 1)


if __name__ == '__main__':
    unittest.main()
