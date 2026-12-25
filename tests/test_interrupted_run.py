"""Tests of the result folder after a run that did not finish, of two runs at the same time,
and of text values in the input: they must not give wrong results without a message."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from test_chain_safety import _chain_files, _SiteCase
from test_stepwise_run import _project_data, _record, _steps

FLUX_H = ('\n[flux.H]\nustar_thresholds = [0]\nustar_labels = ["CUT_NONE"]\n'
          'set_storage_to_zero = true\n')


def _fail(flux, level):
    """The run of ``level`` of ``flux`` stops with an error."""
    from diive.flux.postprocessingchain.run_chain import run_chain_level

    def func(data, config, lv, **kw):
        if lv == level and data.meta.fluxcol == flux:
            raise ValueError('no memory left')
        return run_chain_level(data, config, lv, **kw)
    return mock.patch('diive.flux.postprocessingchain.run_chain.run_chain_level', func)


class TestInterruptedRun(_SiteCase):

    def setUp(self):
        super().setUp()
        self.text += FLUX_H
        # All levels of both fluxes must run again
        self.changed = (self.text.replace('ustar_thresholds = [0.1]', 'ustar_thresholds = [0.3]')
                        .replace('nighttime_threshold = 20', 'nighttime_threshold = 10'))

    def _records(self, out):
        return json.loads((out / 'record.json').read_text(encoding='utf-8'))

    def test_finished_flux_gets_a_new_record(self):
        """FC finished in a run that stopped at H. The next run of H only must not write the
        new FC data with the old FC record."""
        out = self._run('run.diive', until='L3.3')
        old = _record(out)
        with _fail('H', 'L3.3'), self.assertRaises(ValueError):
            self._run('run.diive', self.changed, until='L3.3')
        self.assertEqual(_record(out), old)
        self.assertIs(_steps(out)['in_report'], False)
        self._run('run.diive', self.changed, fluxes=['H'], until='L3.3')
        full = self._run('full.diive', self.changed, until='L3.3')
        self.assertNotEqual(_record(out), old)
        self.assertEqual(_record(out), _record(full))
        self.assertEqual(_record(out, 'H'), _record(full, 'H'))
        got, want = _project_data(out), _project_data(full)
        self.assertEqual(sorted(got.columns), sorted(want.columns))  # FC did not run: it is last
        pd.testing.assert_frame_equal(got[want.columns], want, check_exact=True)
        self.assertNotIn('in_report', _steps(out))

    def test_flux_that_did_not_finish_is_left_out(self):
        out = self._run('run.diive', until='L3.3')
        with _fail('FC', 'L3.3'), self.assertRaises(ValueError):
            self._run('run.diive', self.changed, until='L3.3')
        site = self._site()  # the settings of the saved levels are other ones now
        code, text = self._cli('run', site, '--out', out, '--flux', 'H', '--until', 'L3.3',
                               '--no-figures')
        self.assertEqual(code, 0)
        self.assertRegex(text, r'FC: its last run did not finish, so it is not in the new result'
                               r'.*To finish it: diive fluxchain run .*--flux FC')
        self.assertEqual(list(self._records(out)), ['H'])
        self.assertFalse([c for c in _project_data(out) if c.startswith('NEE_L')])
        # A full run brings it back
        self._run('run.diive', until='L3.3')
        self.assertEqual(list(self._records(out)), ['FC', 'H'])
        full = self._run('full.diive', until='L3.3')
        pd.testing.assert_frame_equal(_project_data(out)[_project_data(full).columns],
                                      _project_data(full), check_exact=True)

    def test_flux_that_stopped_has_its_new_levels_only(self):
        out = self._run('run.diive', until='L3.3')
        with _fail('FC', 'L3.3'), self.assertRaises(ValueError):
            self._run('run.diive', self.changed, until='L3.3')
        code, text = self._cli('run', self.tmp / 'CH-AWS.toml', '--out', out, '--flux', 'H',
                               '--until', 'L3.3', '--no-figures')
        self.assertEqual(code, 0)
        self.assertIn('The new result has FC only up to L3.2. To finish it: diive', text)
        records = self._records(out)
        self.assertEqual(records['FC']['levels'], ['L2', 'L3.1', 'L3.2'])
        self.assertEqual(records['H']['levels'], ['L2', 'L3.1', 'L3.2', 'L3.3'])
        self.assertFalse([c for c in _project_data(out) if 'CUT_50' in c])

    def test_error_before_a_level_is_saved_keeps_the_flux(self):
        out = self._run('run.diive', until='L3.2')
        before = _record(out)
        with _fail('FC', 'L2'), self.assertRaises(ValueError):
            self._run('run.diive', until='L3.2', fresh=True)
        self._run('run.diive', fluxes=['H'], until='L3.2', fresh=True)
        self.assertEqual(_record(out), before)

    def test_until_after_an_interrupted_run(self):
        """The levels up to --until are up to date, but the record is from the run before."""
        out = self._run('run.diive', until='L3.3')
        with _fail('H', 'L3.3'), self.assertRaises(ValueError):
            self._run('run.diive', self.changed, until='L3.3')
        self._run('run.diive', self.changed, until='L3.2')
        full = self._run('full.diive', self.changed, until='L3.2')
        self.assertEqual(_record(out), _record(full))
        pd.testing.assert_frame_equal(_project_data(out), _project_data(full), check_exact=True)

    def test_kept_flux_has_only_the_levels_of_its_record(self):
        out = self._run('run.diive', until='L3.3')
        path = out / 'record.json'
        records = self._records(out)
        records['FC']['levels'] = records['FC']['levels'][:-1]  # L3.3 is saved later
        path.write_text(json.dumps(records), encoding='utf-8')
        self._run('run.diive', fluxes=['H'], until='L3.3', fresh=True)
        self.assertFalse([c for c in _project_data(out) if 'CUT_50' in c])


class TestSettingsOfASavedLevel(_SiteCase):

    def test_steps_file_that_cannot_be_written(self):
        """steps.json is written before the level. A level never gets the settings of
        another run, and an error leaves the saved levels as they are."""
        from diive.flux.postprocessingchain import stepwise
        out = self._run('run.diive', until='L3.3')
        files = _chain_files(out)
        changed = self.text.replace('ustar_thresholds = [0.1]', 'ustar_thresholds = [0.3]')
        real = stepwise.os.replace

        def locked(src, dst):
            if Path(dst).name == 'steps.json':
                raise PermissionError(13, 'in use')
            return real(src, dst)

        with mock.patch.object(stepwise.os, 'replace', locked), \
                mock.patch.object(stepwise.time, 'sleep'):
            with self.assertRaisesRegex(ValueError, 'Cannot write .*steps.json.*Close the program'):
                self._run('run.diive', changed, until='L3.3')
        self.assertEqual(_chain_files(out), files)

        # An error between steps.json and the level: the level runs again
        with mock.patch('diive.flux.postprocessingchain.levelstore.save_level',
                        side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self._run('run.diive', changed, until='L3.3')
        self.assertNotIn('L3.3', _steps(out)['levels'])
        self._run('run.diive', changed, until='L3.3')
        full = self._run('full.diive', changed, until='L3.3')
        self.assertEqual(_record(out), _record(full))


class TestFolderLock(_SiteCase):

    def test_two_runs_in_one_folder(self):
        from diive.flux.postprocessingchain.stepwise import folder_lock
        out = self._run('run.diive', until='L2')
        self.assertFalse((out / 'run.lock').exists())
        files = _chain_files(out)
        with folder_lock(out):
            code, text = self._cli('run', self._site(), '--out', out, '--until', 'L2', '--fresh')
            self.assertEqual(code, 1)
            self.assertRegex(text, r'Another run uses the result folder .*started \d{4}-.*--out')
            self.assertEqual(_chain_files(out), files)
            self._run('other.diive', until='L2')  # another folder is free
        self._run('run.diive', until='L2', fresh=True)

    def test_folder_of_a_run_that_writes_nothing(self):
        from diive.flux.postprocessingchain.stepwise import folder_lock
        with folder_lock(self.tmp / 'a' / 'b'):
            self.assertTrue((self.tmp / 'a' / 'b' / 'run.lock').is_file())
        self.assertFalse((self.tmp / 'a').exists())
        # A file of a run that was killed does not block the folder
        (self.tmp / 'c').mkdir()
        (self.tmp / 'c' / 'run.lock').write_text('started 2020-01-01', encoding='utf-8')
        with folder_lock(self.tmp / 'c'):
            pass


class TestTextValues(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name) / 'meteo.csv'
        self.index = pd.date_range('2021-01-01', periods=600, freq='30min')

    def _write(self, sep, **columns):
        df = pd.DataFrame({'TIME': self.index.strftime('%Y-%m-%d %H:%M'), **columns})
        df.to_csv(self.file, sep=sep, index=False)

    def _config(self):
        from diive.flux.postprocessingchain.inputsource import InputSource, csv_config
        source = InputSource(where='', files=(self.file.name,), timestamp=('TIME',),
                             timestamp_is='end')
        return csv_config(source, self.file)

    def test_decimal_comma(self):
        """In each delimiter, also after the first 200 rows of whole numbers."""
        for sep in ('\t', ';', ','):
            for value in ('5,3', '-0,25', '1,2E-3'):
                with self.subTest(sep=sep, value=value):
                    self._write(sep, TA=['5'] * 599 + [value])
                    with self.assertRaisesRegex(ValueError, f'decimal comma .*{value}'):
                        self._config()
            self._write(sep, TA=['5.3'] * 600, NOTE=['a, b'] * 600)
            self._config()

    def test_message_for_text_values(self):
        from diive.flux.postprocessingchain.inputsource import read_files
        self._write(',', TA=['5.3'] * 598 + ['#DIV/0!', ' '], NAME=['raw.ghg'] * 600,
                    RH=['', '-9999'] * 300)
        data, messages, _ = read_files([self.file], config=self._config())
        self.assertEqual(len(messages), 1, messages)
        self.assertRegex(messages[0], r"meteo.csv: 1 value\(s\) in column\(s\) TA are text .*DIV")
        self.assertEqual(data['TA'].notna().sum(), 598)
        self._write(',', TA=['5.3'] * 600, NAME=['raw.ghg'] * 600)
        self.assertEqual(read_files([self.file], config=self._config())[1], [])


if __name__ == '__main__':
    unittest.main()
