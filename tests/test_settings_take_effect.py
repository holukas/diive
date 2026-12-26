"""Tests that each setting and decision has the effect that check and the report say, and that
the results of a flux that did not run have a warning if they are out of date (third review of
the command line, R1 to R8)."""
import json
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from test_chain_safety import _SiteCase
from test_input_warnings import ROLES
from test_stepwise_run import _record, _steps
from test_ustar_of_co2 import DETECT, SITE, _data

FLUX_LE = '\n[flux.LE]\nustar_thresholds = [0]\nustar_labels = ["CUT_NONE"]\n'
DECISION = ('[[decision]]\nvariable = "{}"\naction = "remove"\nstart = "{}"\nend = "{}"\n'
            'reason = "test"\n')


class TestDetectionInput(_SiteCase):
    """R1: the u* detection gets only the records that Level 2 to Level 3.2 kept."""

    def setUp(self):
        super().setUp()
        df = _data()
        bad = df.index[100:2000:7]
        df.loc[bad, 'FC_SSITC_TEST'] = 2.0  # Level 2 rejects these
        df.loc[bad, 'FC'] = 60.0
        self.spikes = df.index[5000:5600:50]
        df.loc[self.spikes, 'FC'] = -500.0  # outside the limits of Level 3.2
        df.iloc[:6000].to_parquet(self.tmp / 'data.parquet')
        self.bad = bad
        self.text = SITE.format(fc=DETECT, ch4='')

    def test_rejected_records_are_not_in_the_input(self):
        from diive.flux.postprocessingchain import run_level33_ustar_detection
        from diive.flux.postprocessingchain.levelstore import load_levels
        out = self._run('a.diive', fluxes=['FC'], until='L3.2')
        data = load_levels(out / 'chain' / 'FC')
        flux = data.levels.flux_corrected_col
        self.assertTrue(data.fpc_df.loc[self.bad, flux].notna().all())  # the column has them
        seen = {}

        class Stop(Exception):
            pass

        def detection(df, **kw):
            seen.update(df=df, nee=kw['nee_col'])
            raise Stop
        with mock.patch('diive.flux.lowres.ustar_detection.UstarThresholdDetection', detection), \
                self.assertRaises(Stop):
            run_level33_ustar_detection(data, ta_col='TA', swin_col='SW_IN', showplot=False)
        nee = seen['df'][seen['nee']]
        pd.testing.assert_series_equal(nee, data.levels.filteredseries_level32_qcf,
                                       check_names=False)
        self.assertFalse(nee[self.bad].notna().any())
        self.assertFalse(nee[self.spikes].notna().any())
        self.assertEqual(len(seen['df']), len(data.full_df))

    def test_saved_thresholds_of_an_older_version_are_out_of_date(self):
        from diive.flux.postprocessingchain.stepwise import first_level_to_run
        saved = {'L3.3': {'ustar_detection_mode': 'bootstrap'}}
        now = {'L3.3': {**saved['L3.3'], 'ustar_detection_input': 'records that L2 to L3.2 kept'}}
        self._run('a.diive', fluxes=['FC'], until='L3.2')
        folder = self.tmp / 'a.diive' / 'chain' / 'FC'
        steps = _steps(self.tmp / 'a.diive')
        steps['levels']['L3.3'] = {'settings': saved['L3.3']}
        (folder / 'steps.json').write_text(json.dumps(steps), encoding='utf-8')
        with mock.patch('diive.flux.postprocessingchain.levelstore.saved_levels',
                        return_value=['L3.3']):
            level, reason = first_level_to_run(folder, plan=['L3.3'], settings=now,
                                               input_hash_now=steps['input_hash'])
        self.assertEqual(level, 'L3.3')
        self.assertIn('ustar_detection_input', reason)


class TestLevel2Settings(_SiteCase):
    """R3: check and run agree on the quality tests."""

    def _with(self, line):
        return self._site(self.text.replace('[flux.FC]\n', f'[flux.FC]\n{line}\n'))

    def test_test_without_apply_runs(self):
        kept = {}
        for name, value in (('no_apply', '{ ssitc = {} }'), ('true', '{ ssitc = { apply = true } }'),
                            ('false', '{ ssitc = { apply = false } }')):
            site = self._with(f'level2_test_settings = {value}')
            code, shown = self._cli('check', site)
            self.assertEqual(code, 0, shown)
            self.assertIn('quality tests none' if name == 'false' else 'quality tests ssitc', shown)
            self._cli('run', site, '--out', self.tmp / name, '--until', 'L2', '--no-figures')
            kept[name] = _record(self.tmp / name)['records']['L2']
        self.assertEqual(kept['no_apply'], kept['true'])
        self.assertNotEqual(kept['no_apply'], kept['false'])

    def test_wrong_names_and_values(self):
        for value, text in (
                ('{ sitc = { apply = true } }', "sitc: unknown test. Did you mean 'ssitc'?"),
                ('{ ssitc = { aply = true } }', "ssitc: unknown setting(s) aply. Did you mean 'apply'?"),
                ('{ ssitc = true }', 'ssitc must be a table, for example ssitc = { apply = true }'),
                ('{ ssitc = { apply = "yes" } }', "apply must be true or false, got 'yes'"),
                ('{ raw_data_screening_vm97 = { spikes = true } }', 'missing setting(s) amplitude'),
                ('{ ssitc = { setflag_timeperiod = { 2 = [1, 11, 30] } } }',
                 'setflag_timeperiod must give')):
            with self.subTest(value):
                site = self._with(f'level2_test_settings = {value}')
                for command in ('check', 'run'):
                    code, shown = self._cli(command, site)
                    self.assertEqual(code, 1)
                    self.assertIn(text, shown)
                self.assertFalse((self.tmp / 'CH-AWS_fluxchain.diive' / 'chain').exists())

    def test_periods_of_a_toml_table(self):
        from diive.flux.postprocessingchain.levels.level2 import check_level2_settings
        periods = {'2': [[1, '2021-07-01', '2021-07-05']]}
        settings = {'ssitc': {'setflag_timeperiod': periods}, 'gas_completeness': None}
        self.assertEqual(check_level2_settings(settings), {
            'ssitc': {'apply': True, 'setflag_timeperiod': {2: [[1, '2021-07-01', '2021-07-05']]}}})
        self.assertEqual(settings['ssitc'], {'setflag_timeperiod': periods})  # not changed


class TestMainMethods(_SiteCase):
    """R4 and R5: the main gap-filling and partitioning methods."""

    def test_main_method_switched_off(self):
        for lines, text in (
                ('preset = "diive"\ngapfill_xgb = false', 'gapfill_main = "xgb", from the preset'),
                ('gapfill_xgb = false', 'gapfill_main = "xgb", the default'),
                ('gapfill_main = "mds"\ngapfill_mds = false', 'Set gapfill_main to another method, '
                                                             'for example gapfill_main = "xgb"'),
                ('preset = "diive"\npartition_nighttime_diive = false',
                 'this is the main partitioning method')):
            with self.subTest(lines):
                text_ = '\n'.join(line for line in self.text.splitlines()
                                  if not line.startswith('gapfill_'))
                code, shown = self._cli('check', self._site(
                    text_.replace('[flux.FC]', f'[flux.FC]\n{lines}')))
                self.assertEqual(code, 1)
                self.assertIn(text, shown)
                self.assertNotIn('Ready to run', shown)

    def test_main_partitioning_variant(self):
        import tomllib
        from diive.flux.postprocessingchain.container import LevelResults
        levels = LevelResults(level42_nt_rp={'CUT_50': 1}, level42_nt_dv={'CUT_50': 2})
        self.assertEqual(list(levels.level42_variants()), ['nt_rp', 'nt_dv'])
        levels = LevelResults(level42_nt_rp={'CUT_50': 1}, level42_nt_dv={'CUT_50': 2},
                              partition_main='nt_dv')
        self.assertEqual(list(levels.level42_variants()), ['nt_dv', 'nt_rp'])
        # In a run: nighttime REddyProc is the first of the fixed order
        text = self.text
        if '[roles]' not in text:
            text = text.replace('[flux.FC]\n', ROLES)
        site = self._site(text)
        tables = tomllib.loads(site.read_text(encoding='utf-8'))
        if 'partition_method' not in tables['flux']['FC']:
            text = text.replace('[flux.FC]\n', '[flux.FC]\npartition_method = "nighttime"\n')
        one = self._run('one.diive', text)
        two = self._run('two.diive', text.replace(
            '[flux.FC]\n', '[flux.FC]\npartition_nighttime_reddyproc = true\n'))
        a, b = _record(one)['budget'], _record(two)['budget']
        self.assertEqual(b['GPP']['main_member']['partitioning'], 'nt_dv')
        self.assertEqual(b['GPP']['levels']['partitioning'], ['nt_dv', 'nt_rp'])
        for name in ('GPP', 'RECO'):
            self.assertEqual({y: v['main'] for y, v in a[name]['years'].items()},
                             {y: v['main'] for y, v in b[name]['years'].items()})
        # The saved levels have it too
        from diive.flux.postprocessingchain.levelstore import load_levels
        self.assertEqual(load_levels(two / 'chain' / 'FC').levels.partition_main, 'nt_dv')


class TestKeptFlux(_SiteCase):
    """R6: a flux that did not run has a warning if its results are out of date."""

    def _check(self, change, reason, decisions=None, args=('--until', 'L3.1', '--no-figures')):
        from diive.flux.postprocessingchain.resultview import check_site, load_flux, read_result
        text = self.text.replace('[input.derived]', 'decisions = "decisions.toml"\n\n'
                                                    '[input.derived]') + FLUX_LE
        path = self.tmp / 'decisions.toml'
        path.write_text('', encoding='utf-8')
        site = self._site(text)
        out = self.tmp / 'CH-AWS_fluxchain.diive'
        code, shown = self._cli('run', site, *args)
        self.assertEqual(code, 0, shown)
        self.assertNotIn('out_of_date', _record(out, 'LE'))
        changed = change(text)
        self.assertTrue(changed != text or decisions)
        self._site(changed)
        path.write_text(decisions or '', encoding='utf-8')
        code, shown = self._cli('run', site, *args, '--flux', 'FC')
        self.assertEqual(code, 0, shown)
        self.assertRegex(shown, f'LE did not run, and its results are out of date: .*{reason}')
        report = (out / 'report.md').read_text(encoding='utf-8')
        self.assertRegex(report, f'WARNING: They are out of date: .*{reason}')
        self.assertRegex(self._cli('summary', site)[1], f'WARNING: out of date: .*{reason}')
        if '[flux.LE]' not in changed:
            return
        result = read_result(out)
        flux = result.fluxes['LE']
        self.assertEqual(check_site(result, flux, load_flux(flux)).out_of_date, flux.saved)
        # A full run makes all of it new again
        code, shown = self._cli('run', site, *args)
        self.assertEqual(code, 0, shown)
        self.assertNotIn('out of date', shown)
        self.assertNotIn('out_of_date', _record(out, 'LE'))
        self.assertIn('Nothing to run', self._cli('run', site, *args)[1])

    def test_init(self):
        self._check(lambda t: t.replace('nighttime_threshold = 20', 'nighttime_threshold = 50'),
                    'settings of L2 changed: nighttime_threshold')

    def test_site(self):
        self._check(lambda t: t.replace('lat = 46.', 'lat = 47.'), 'settings of L2 changed: lat')

    def test_decision_on_a_driver(self):
        self._check(lambda t: t, 'settings of L2 changed: decisions',
                    DECISION.format('SW_IN_1_1_1', '2021-07-05', '2021-07-06'))

    def test_removed_table(self):
        self._check(lambda t: t.replace(FLUX_LE, ''), r'the site file has no \[flux.LE\] table')

    def test_no_warning_without_a_change(self):
        site = self._site(self.text + FLUX_LE)
        self._cli('run', site, '--until', 'L3.1', '--no-figures')
        _, shown = self._cli('run', site, '--until', 'L3.1', '--no-figures', '--flux', 'FC', '--fresh')
        self.assertIn('Kept from the earlier run', shown)
        self.assertNotIn('out of date', shown)


class TestDecisions(_SiteCase):
    """R7: a decision that does nothing."""

    def setUp(self):
        super().setUp()
        self.text = self.text.replace('[input.derived]', 'decisions = "decisions.toml"\n\n'
                                                         '[input.derived]')

    def _decision(self, *args):
        (self.tmp / 'decisions.toml').write_text(DECISION.format(*args), encoding='utf-8')

    def test_variable_that_is_not_in_the_data(self):
        site = self._site(self.text + FLUX_LE)
        for name, hint in (('NEE', 'NEE is calculated from the column FC: write variable = "FC".'),
                           ('SW_IN_1_1', "Did you mean 'SW_IN_1_1_1'")):
            self._decision(name, '2021-07-05', '2021-07-08')
            for command in ('check', 'run'):
                with self.subTest((name, command)):
                    code, shown = self._cli(command, site)
                    self.assertEqual(code, 1)
                    self.assertIn(hint, shown)
                    if command == 'check':
                        self.assertEqual(shown.count('so the decision does nothing'), 1)
                        self.assertNotIn('Ready to run', shown)

    def test_period_without_data(self):
        self._decision('FC', '2020-07-05', '2020-07-08')
        site = self._site()
        code, shown = self._cli('check', site)
        self.assertEqual(code, 0)
        text = "Decision on 'FC' (2020-07-05 to 2020-07-08) changes no record with data"
        self.assertEqual(shown.count(text), 1)
        self.assertIn(f'WARNING: {text}', shown)
        code, shown = self._cli('run', site, '--until', 'L3.2', '--no-figures')
        self.assertIn(text, shown)
        report = self.tmp / 'CH-AWS_fluxchain.diive' / 'report.md'
        self.assertNotIn('by hand', report.read_text(encoding='utf-8'))
        self._decision('FC', '2021-07-05', '2021-07-08')
        self._cli('run', site, '--until', 'L3.2', '--no-figures')
        self.assertIn('removed by hand', report.read_text(encoding='utf-8'))

    def test_effect(self):
        from diive.preprocessing import DecisionLog
        df = pd.DataFrame({'TA': [np.nan] * 48},
                          index=pd.date_range('2021-07-01 00:15', periods=48, freq='30min',
                                              name='TIMESTAMP_MIDDLE'))
        log = (DecisionLog().add('TA', 'remove', '2021-07-01', '2021-07-01', 'x')
               .add('TA', 'set_value', '2021-07-01', '2021-07-01', 'x', value=0.0)
               .add('RH', 'remove', '2021-07-01', '2021-07-01', 'x'))
        self.assertEqual([a.has_effect for a in log.apply(df)[1]], [False, True, False])


class TestStep(_SiteCase):
    """R8: --step without a terminal changes nothing."""

    def test_no_terminal(self):
        out = self._run('a.diive', until='L3.2')
        files = {p: p.read_bytes() for p in out.rglob('*') if p.is_file()}
        with mock.patch('diive.cli._has_terminal', return_value=False):
            code, shown = self._cli('run', self._site(), '--out', out, '--step')
        self.assertEqual(code, 1)
        self.assertIn('Nothing ran', shown)
        self.assertEqual({p: p.read_bytes() for p in out.rglob('*') if p.is_file()}, files)


if __name__ == '__main__':
    unittest.main()
