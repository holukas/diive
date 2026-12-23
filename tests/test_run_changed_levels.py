"""Tests for diive fluxchain run without --level: it runs only the levels that changed, with
the same results as a run of all levels, and it writes results.csv."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from test_stepwise_run import PARTITIONING, SITE, _project_data, _record, _steps

LE = ('\n[flux.LE]\ngapfill_main = "mds"\nmds_swin = "SW_IN_1_1_1"\nmds_ta = "TA_1_1_1"\n'
      'mds_vpd = "VPD_kPa"\n')
DECISION = ('[[decision]]\nvariable = "{var}"\naction = "remove"\nstart = "2021-07-20"\n'
            'end = "2021-07-21"\nreason = "{why}"\n')


class TestRunChangedLevels(unittest.TestCase):

    def setUp(self):
        from diive.configs.exampledata import DIR_PATH
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        (csv,) = Path(DIR_PATH).glob('exampledata_EDDYPRO-FLUXNET-CSV-30MIN_CH-AWS_*.csv')
        self.text = SITE.format(pattern=csv.as_posix()).replace(
            'filetype =', 'decisions = "decisions.toml"\nfiletype =')
        self.decisions = self.tmp / 'decisions.toml'
        self.decisions.write_text('', encoding='utf-8')
        self.site = self.tmp / 'CH-AWS.toml'

    def _run(self, out, text, **kw):
        """Run the site file, and return the levels that ran, as (flux, level)."""
        from diive.flux.postprocessingchain import run_site
        from diive.flux.postprocessingchain.stepwise import FluxRun
        self.site.write_text(text, encoding='utf-8')
        ran, run_level = [], FluxRun.run_level

        def spy(run, level):
            ran.append((run.name, level))
            return run_level(run, level)

        with mock.patch.object(FluxRun, 'run_level', spy):
            run_site(self.site, outdir=self.tmp / out, **{'figures': False, **kw})
        return ran

    def _levels(self, *levels, flux='FC'):
        return [(flux, lv) for lv in levels]

    def _assert_same(self, a, b, fluxes=('FC',)):
        a, b = self.tmp / a, self.tmp / b
        pd.testing.assert_frame_equal(_project_data(a), _project_data(b), check_exact=True)
        for flux in fluxes:
            self.assertEqual(_record(a, flux), _record(b, flux))
            self.assertEqual({lv: v['settings_hash'] for lv, v in _steps(a, flux)['levels'].items()},
                             {lv: v['settings_hash'] for lv, v in _steps(b, flux)['levels'].items()})
        for name in ('results.csv', 'results_columns.csv'):
            self.assertEqual((a / name).read_bytes(), (b / name).read_bytes())

    def test_a_change_at_each_level_equals_a_full_run(self):
        text = self.text + PARTITIONING
        all_levels = ('L2', 'L3.1', 'L3.2', 'L3.3', 'L4.1', 'L4.2')
        self.assertEqual(self._run('run', text), self._levels(*all_levels))
        files = {p: p.stat().st_mtime_ns for p in (self.tmp / 'run').rglob('*') if p.is_file()}
        self.assertEqual(self._run('run', text), [])  # nothing changed, nothing is written
        self.assertEqual(files, {p: p.stat().st_mtime_ns for p in files})
        for add, first in (('partition_mode = "reddyproc"', 'L4.2'), ('mds_mode = "oneflux"', 'L4.1'),
                           (None, 'L3.3'), ('outlier_sigma_daytime = 4.0', 'L3.2'),
                           ('gapfill_storage_term = false', 'L3.1')):
            with self.subTest(level=first):
                text = text.replace('[0.1]', '[0.12]') if add is None else f'{text}{add}\n'
                self.assertEqual(self._run('run', text),
                                 self._levels(*all_levels[all_levels.index(first):]))
                self.assertEqual(self._run('full', text, fresh=True), self._levels(*all_levels))
                self._assert_same('run', 'full')
        text = text.replace('nighttime_threshold = 20', 'nighttime_threshold = 10')
        self.assertEqual(self._run('run', text), self._levels(*all_levels))
        # Without partitioning: L4.2 is removed, and no level runs
        self.assertEqual(self._run('run', text.replace('partition_method = "nighttime"\n', '')), [])
        self.assertEqual(_record(self.tmp / 'run')['levels'], list(all_levels[:-1]))
        self.assertFalse((self.tmp / 'run' / 'chain' / 'FC' / 'L4.2').exists())
        self._run('full', text.replace('partition_method = "nighttime"\n', ''), fresh=True)
        self._assert_same('run', 'full')

    def test_decisions(self):
        text = self.text + LE
        fluxes = ('FC', 'LE')
        self._run('run', text)
        later = ('L3.2', 'L3.3', 'L4.1')
        # A decision on FC: L3.2 of FC. It is an input decision for LE, so LE runs from L2
        self.decisions.write_text(DECISION.format(var='FC', why='x'), encoding='utf-8')
        ran = self._run('run', text)
        self.assertEqual([lv for f, lv in ran if f == 'FC'], list(later))
        self.assertEqual([lv for f, lv in ran if f == 'LE'][0], 'L2')
        self._run('full', text, fresh=True)
        self._assert_same('run', 'full', fluxes)
        # Another reason changes no result, but the record
        self.decisions.write_text(DECISION.format(var='FC', why='rain'), encoding='utf-8')
        self.assertEqual(self._run('run', text), [])
        self.assertIn('rain', (self.tmp / 'run' / 'record.json').read_text(encoding='utf-8'))
        self._run('full', text, fresh=True)
        self._assert_same('run', 'full', fluxes)
        self.decisions.write_text(DECISION.format(var='TA_1_1_1', why='x'), encoding='utf-8')
        self.assertEqual(self._run('run', text)[:2], [('FC', 'L2'), ('LE', 'L2')])
        self._run('full', text, fresh=True)
        self._assert_same('run', 'full', fluxes)

    def test_only_the_changed_flux_runs(self):
        text = self.text + LE
        self._run('run', text)
        le = _record(self.tmp / 'run', 'LE')
        changed = text.replace('[0.1]', '[0.12]')
        self.assertEqual(self._run('run', changed), self._levels('L3.3', 'L4.1'))
        self.assertEqual(_record(self.tmp / 'run', 'LE'), le)
        self._run('full', changed, fresh=True)
        self._assert_same('run', 'full', ('FC', 'LE'))
        # A flux that is not in the site file any more is left out
        self.assertEqual(self._run('run', self.text.replace('[0.1]', '[0.12]')), [])
        records = json.loads((self.tmp / 'run' / 'record.json').read_text(encoding='utf-8'))
        self.assertEqual(list(records), ['FC'])

    def test_until(self):
        run = self.tmp / 'run'
        self.assertEqual(self._run('run', self.text, until='L3.1'), self._levels('L2', 'L3.1'))
        self.assertEqual(self._run('run', self.text), self._levels('L3.2', 'L3.3', 'L4.1'))
        # Up to date until L3.3: the later levels stay
        before = _record(run)
        self.assertEqual(self._run('run', self.text, until='L3.3'), [])
        self.assertEqual(_record(run), before)
        self.assertTrue((run / 'chain' / 'FC' / 'L4.1').is_dir())
        # A change before: the later levels do not fit any more and are removed
        changed = self.text.replace('[0.1]', '[0.12]')
        self.assertEqual(self._run('run', changed, until='L3.3'), self._levels('L3.3'))
        self.assertEqual(_record(run)['levels'][-1], 'L3.3')
        self.assertFalse((run / 'chain' / 'FC' / 'L4.1').exists())
        with self.assertRaisesRegex(ValueError, 'not both'):
            self._run('run', self.text, level='L3.3', fresh=True)

    def test_damaged_result_folder(self):
        run = self.tmp / 'run'
        self._run('run', self.text, until='L3.2')
        # A missing file is written again without a run of a level
        (run / 'report.html').unlink()
        self.assertEqual(self._run('run', self.text, until='L3.2'), [])
        self.assertTrue((run / 'report.html').is_file())
        # A saved level that cannot be read: all levels run
        (run / 'chain' / 'FC' / 'L3.1' / 'data.parquet').write_bytes(b'x')
        self.assertEqual(self._run('run', self.text, until='L3.2'), self._levels('L2', 'L3.1', 'L3.2'))
        # Another diive version: all levels run
        steps = run / 'chain' / 'FC' / 'steps.json'
        steps.write_text(steps.read_text(encoding='utf-8').replace('"diive_version": "', '"diive_version": "x'),
                         encoding='utf-8')
        self.assertEqual(self._run('run', self.text, until='L3.2')[0], ('FC', 'L2'))

    def test_results_csv(self):
        text = (self.text.replace('[0.1]', '[0.08, 0.1, 0.12]').replace('["CUT_50"]',
                                                                       '["CUT_16", "CUT_50", "CUT_84"]')
                + PARTITIONING + LE)
        self._run('run', text)
        run = self.tmp / 'run'
        table = pd.read_csv(run / 'results.csv', index_col=0, parse_dates=True,
                            float_precision='round_trip')
        columns = pd.read_csv(run / 'results_columns.csv').set_index('column')
        self.assertEqual(list(table.columns), list(columns.index))
        # CUT_50 first, then the other scenarios
        self.assertEqual(list(table.columns[:6]), ['NEE_CUT_50', 'NEE_F_CUT_50', 'NEE_F_CUT_50_QC',
                                                   'GPP_NT_CUT_50', 'RECO_NT_CUT_50', 'NEE_CUT_16'])
        self.assertEqual(list(table.columns[-3:]), ['LE', 'LE_F', 'LE_F_QC'])
        data = _project_data(run)
        for short, row in columns.iterrows():
            if not short.endswith('_QC'):
                self.assertTrue((table[short].to_numpy() == data[row['name_in_data']].to_numpy())
                                [table[short].notna()].all(), short)
        self.assertEqual(columns.loc['LE_F', 'unit'], 'W m-2')
        self.assertEqual(columns.loc['GPP_NT_CUT_50', 'content'],
                         'GPP, nighttime method, u* scenario CUT_50')
        self.assertTrue(table['NEE_F_CUT_50_QC'].isin([0, 1, 2, 3]).all())


if __name__ == '__main__':
    unittest.main()
