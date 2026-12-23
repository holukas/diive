"""Tests for the console text of diive fluxchain run and check, run.log and the first page of
the report."""
import io
import tempfile
import unittest
import warnings
from pathlib import Path

from rich.console import Console

import diive.core.utils.console as con
from test_run_changed_levels import LE
from test_stepwise_run import PARTITIONING, SITE


class TestQuietConsole(unittest.TestCase):

    def _run(self, func, **kw):
        """Console text and log of ``func(log)`` in a quiet block."""
        with con.console.capture() as capture, con.quiet_console(**kw) as log:
            func(log)
            text = log.text()
        return capture.get(), text

    def test_shown_and_logged(self):
        def work(_log):
            con.rule('a rule')
            con.info('an info')
            con.warn('a warning')
            con.error('an error')
            con.show('a line with [brackets]')
        shown, log = self._run(work)
        self.assertEqual(shown.splitlines(), ['  ! a warning', '  x an error',
                                              'a line with [brackets]'])
        for text in ('a rule', 'an info', 'a warning', 'an error', 'a line with [brackets]'):
            self.assertIn(text, log)
        self.assertIn('an info', self._run(work, verbose=True)[0])

    def test_ends_after_an_error_and_nested(self):
        with con.console.capture() as capture:
            with self.assertRaises(ValueError), con.quiet_console() as outer:
                with con.quiet_console() as inner:
                    self.assertIs(inner, outer)
                con.info('still quiet')
                raise ValueError
            con.info('normal again')
        self.assertEqual(capture.get(), '  > normal again\n')

    def test_mirrors_get_all_text(self):
        mirror = Console(file=io.StringIO())
        con.add_console_sink(mirror)
        self.addCleanup(con.remove_console_sink, mirror)
        self._run(lambda _: con.info('for the mirror'))
        self.assertIn('for the mirror', mirror.file.getvalue())

    def test_python_warnings(self):
        def work(_log):
            warnings.simplefilter('always')
            for category, file in ((UserWarning, con.__file__), (RuntimeWarning, con.__file__),
                                   (UserWarning, warnings.__file__)):
                warnings.warn_explicit(f'{category.__name__} {Path(file).name}', category, file, 1)
        before = warnings.showwarning
        shown, log = self._run(work)
        self.assertEqual(shown, '  ! UserWarning console.py\n')  # diive, for the user
        self.assertIn('RuntimeWarning console.py', log)
        self.assertIn('UserWarning warnings.py', log)
        self.assertIs(warnings.showwarning, before)

    def test_held_warnings(self):
        def work(log):
            con.warn(r'\[site] is held')
            self.assertEqual(log.held, ['[site] is held'])
        self.assertEqual(self._run(work, hold=True)[0], '')

    def test_status_line_on_a_terminal(self):
        file, old = io.StringIO(), con.console
        self.addCleanup(setattr, con, 'console', old)
        con.console = con._TeeConsole(file=file, force_terminal=True, width=40, color_system=None,
                                      legacy_windows=False)
        with con.quiet_console() as log:
            log.start('FC  L4.1')
            con.status('XGBoost, scenario 2 of 3')
            con.warn('look')
            log.stop()
            con.show('done')
            self.assertNotIn('scenario', log.text())
        text = file.getvalue()
        self.assertIn('\rFC  L4.1  XGBoost, scenario 2 of 3, 0', text)
        self.assertLessEqual(max(map(len, text.replace('\n', '\r').split('\r'))), 40)
        self.assertRegex(text, r'\r +\r  ! look\n')   # the line is cleared before other text
        self.assertRegex(text, r'\r +\rdone\n$')

    def test_status_line_elsewhere(self):
        """No status line for a short step in a file or a pipe."""
        def work(log):
            log.start('FC  L4.1')
            con.status('XGBoost, scenario 2 of 3')
            log.stop()
        self.assertEqual(self._run(work)[0], '')


class TestRunOutput(unittest.TestCase):
    """One run of two fluxes with figures, shared by the tests."""

    @classmethod
    def setUpClass(cls):
        from diive.configs.exampledata import DIR_PATH
        cls._tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.tmp = Path(cls._tmp.name)
        (csv,) = Path(DIR_PATH).glob('exampledata_EDDYPRO-FLUXNET-CSV-30MIN_CH-AWS_*.csv')
        cls.site = cls.tmp / 'CH-AWS.toml'
        cls.text = SITE.format(pattern=csv.as_posix()) + PARTITIONING + LE
        cls.site.write_text(cls.text, encoding='utf-8')
        cls.out = cls.tmp / 'run.diive'
        cls.code, cls.shown = cls._cli('run', cls.site, '--out', cls.out)

    @staticmethod
    def _cli(*args):
        from diive.cli import main
        with con.console.capture() as capture:
            code = main(['fluxchain', *map(str, args)])
        return code, capture.get()

    def test_one_line_per_flux_and_level(self):
        self.assertEqual(self.code, 0)
        lines = self.shown.splitlines()
        levels = [line.split()[:2] for line in lines if line.startswith(('FC  ', 'LE  '))]
        both = ('L2', 'L3.1', 'L3.2', 'L3.3', 'L4.1')
        self.assertEqual(levels, [[f, lv] for lv in both for f in ('FC', 'LE')] + [['FC', 'L4.2']])
        self.assertRegex(self.shown, r'FC  L2    quality tests  778 of 811 records kept +\d+ s\n')
        self.assertRegex(self.shown, r'FC  L3.3  u\* filter +CUT_50 706 kept +\d+ s\n')
        self.assertRegex(self.shown, r'FC  L4.2  partitioning +nighttime diive +\d+ s\n')
        self.assertLess(len(lines), 40)
        self.assertNotIn('Summary per level', self.shown)
        self.assertNotIn('PerformanceWarning', self.shown)
        self.assertIn(f"Log of the run: {self.out.resolve() / 'run.log'}", self.shown)

    def test_log_and_verbose(self):
        log = (self.out / 'run.log').read_text(encoding='utf-8')
        out = self.tmp / 'verbose.diive'
        code, shown = self._cli('run', self.site, '--out', out, '--flux', 'LE', '--no-figures',
                                '--verbose')
        self.assertEqual(code, 0)
        for text in (log, shown):
            for part in ('Input: 1 file(s), 1488 records', 'Level 2: Quality Flag Expansion',
                         'Level 4.1: Gap-Filling (MDS)', 'Summary per level: LE', 'Results\n'):
                self.assertIn(part, text)

    def test_error_in_the_log(self):
        from unittest import mock
        from diive.flux.postprocessingchain.stepwise import FluxRun
        out = self.tmp / 'error.diive'
        with mock.patch.object(FluxRun, 'run_level', side_effect=ValueError('no [data] here')):
            code, shown = self._cli('run', self.site, '--out', out)
        self.assertEqual(code, 1)
        self.assertIn('no [data] here', shown)
        self.assertNotIn('Traceback', shown)
        log = (out / 'run.log').read_text(encoding='utf-8')
        self.assertIn('Traceback', log)
        self.assertIn('ValueError: no [data] here', log)
        self.assertEqual(self._cli('run', self.site, '--out', out, '--until', 'L2')[0], 0)

    def test_check_is_short(self):
        code, shown = self._cli('check', self.site)
        self.assertEqual(code, 0)
        self.assertTrue(shown.startswith('Site CH-AWS:'), shown[:200])
        self.assertEqual(shown.count('timestamp cannot be read'), 1)
        self.assertNotIn('Initializing flux data', shown)
        self.assertIn('Initializing flux data', self._cli('check', self.site, '--verbose')[1])

    def test_report_starts_with_the_results(self):
        text = (self.out / 'report.md').read_text(encoding='utf-8')
        parts = ['# diive fluxchain run: CH-AWS', '## Results', '### FC', '| Year | NEE (gC m-2) |',
                 '| 2021 * | 8.74 |', '| All records | 1488 |  |', '| Measured | 811 | 54.5% |',
                 '| After L3.3 (u* filter), CUT_50 | 706 | 47.4% |', 'FC_cumulative.png', '### LE',
                 'LE_cumulative.png', '## Run', '## Input', '## Flux FC', 'FC_budget_',
                 '## Flux LE']
        at = [text.index(p) for p in parts]
        self.assertEqual(at, sorted(at))
        self.assertEqual(text.count('](figures/FC_cumulative.png)'), 1)
        self.assertIn('<h3>FC</h3>', (self.out / 'report.html').read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
