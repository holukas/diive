"""Tests that a result folder does not mislead: no false extra year, the changes since a run
with the same levels, no old CSV files, and decisions that apply to one flux (L513 to L518)."""
import unittest

import pandas as pd

from test_chain_safety import DECISION, _SiteCase
from test_run_changed_levels import LE
from test_stepwise_run import PARTITIONING, _project_data, _record


class TestShortYears(_SiteCase):

    def test_years(self):
        from diive.flux.postprocessingchain.budget import short_years

        def years(start, end):
            return short_years(pd.date_range(start, end, freq='30min'))
        self.assertEqual(years('2024-01-01 00:15', '2025-01-01 00:45'), {2025: 2})
        self.assertEqual(years('2023-12-31 23:15', '2024-12-31 23:45'), {2023: 2})
        self.assertEqual(years('2024-01-01 00:15', '2025-01-01 23:45'), {})  # one full day
        self.assertEqual(years('2024-01-01 00:15', '2024-01-01 05:45'), {})
        self.assertEqual(years('2023-12-31 20:15', '2024-01-01 05:45'), {})  # both are short

    def test_run_over_new_year(self):
        """The last file of a year holds two records of the next year."""
        df = pd.read_csv(self.csv, dtype=str, encoding='utf-8')
        for col in ('TIMESTAMP_START', 'TIMESTAMP_END'):
            time = pd.to_datetime(df[col], format='%Y%m%d%H%M', errors='coerce')
            df[col] = (time + pd.Timedelta(days=153, hours=1)).dt.strftime('%Y%m%d%H%M').fillna('x')
        df.to_csv(self.tmp / 'ny.csv', index=False)
        text = (self.text + PARTITIONING).replace(self.csv.as_posix(), 'ny.csv')
        out = self._run('ny.diive', text)
        record = _record(out)
        self.assertEqual(record['short_years'], {'2022': 2})
        for var in ('NEE', 'GPP', 'RECO'):
            self.assertEqual(list(record['budget'][var]['years']), ['2021'])
        self.assertNotIn("'2022'", str(record['partitioning_windows']))
        code, shown = self._cli('summary', out)
        self.assertNotIn('2022:', shown)
        report = (out / 'report.md').read_text(encoding='utf-8')
        self.assertIn('The data also have 2 records of 2022, less than one day.', report)
        self.assertNotIn('| 2022', report)
        self.assertEqual(_project_data(out).index[-1].year, 2022)  # the records stay

    def test_ustar_note(self):
        from diive.flux.postprocessingchain import plan_site
        text = self.text.replace('ustar_thresholds = [0.1]', '').replace(
            'ustar_labels = ["CUT_50"]', 'preset = "diive"\nustar_bootstrap_ta_col = "TA_1_1_1"\n'
            'ustar_bootstrap_swin_col = "SW_IN_1_1_1"') + PARTITIONING
        notes = ' '.join(plan_site(self._site(text)).fluxes['FC'].notes)
        self.assertRegex(notes, r'few nighttime records with a flux value \(2021: \d+\)')


class TestChanges(_SiteCase):

    def _changes(self, out):
        return (out / 'changes.txt').read_text(encoding='utf-8')

    def test_after_a_partial_run(self):
        text = self.text + PARTITIONING
        out = self._run('run.diive', text)
        changed = text + 'outlier_sigma_daytime = 4\n'
        self._run('run.diive', changed, until='L3.3')
        shown = self._changes(out)
        self.assertIn('Changes since the previous run', shown)
        self.assertIn('config.outlier_sigma_daytime: default -> 4', shown)
        self.assertNotIn('missing', shown)
        self._run('run.diive', changed)
        shown = self._changes(out)
        self.assertIn('Changes since the last run with these levels', shown)
        self.assertIn('config.outlier_sigma_daytime: default -> 4', shown)
        self.assertRegex(shown, r'budget\.NEE\.years\.2021\.median: \S+ -> ')
        self.assertNotIn('missing', shown)
        self.assertIn('## Changes since the last run with these levels',
                      (out / 'report.md').read_text(encoding='utf-8'))

    def test_first_run_was_partial(self):
        out = self._run('run.diive', until='L3.3')
        self._run('run.diive')
        shown = self._changes(out).splitlines()
        self.assertIn('Changes since the previous run', shown[0])
        self.assertEqual(len(shown), 2)  # only the levels
        self.assertIn('levels: ', shown[1])


class TestOldCsvFiles(_SiteCase):

    def test_export_is_renamed(self):
        from diive.flux.postprocessingchain.export import export_csv
        out = self._run('run.diive', until='L3.3')
        export_csv(out, level='L3.3')
        self.assertFalse((out / 'data.csv').exists())
        export_csv(out)
        before = (out / 'data.csv').read_bytes()
        self._run('run.diive', until='L3.3')  # nothing to run: the file is still right
        self.assertEqual((out / 'data.csv').read_bytes(), before)
        self._run('run.diive', self.text.replace('[0.1]', '[0.12]'), until='L3.3')
        self.assertEqual(sorted(p.name for p in out.glob('*.csv')),
                         ['chain_FC_L3.3_old.csv', 'data_old.csv', 'results.csv',
                          'results_columns.csv'])
        self.assertEqual((out / 'data_old.csv').read_bytes(), before)
        export_csv(out)  # the name is free again


class TestDecisionsPerFlux(_SiteCase):

    def setUp(self):
        super().setUp()
        self.text = self.text.replace('[input.derived]',
                                      'decisions = "decisions.toml"\n\n[input.derived]') + LE
        self.decisions = self.tmp / 'decisions.toml'
        self.decisions.write_text('', encoding='utf-8')

    def _names(self, text, name):
        from diive.flux.postprocessingchain import read_site_file
        from diive.flux.postprocessingchain.site import flux_decisions
        return [d.variable for d in flux_decisions(read_site_file(self._site(text)), name).decisions]

    def test_which_decisions(self):
        self.decisions.write_text(DECISION + DECISION.replace('"FC"', '"LE"')
                                  + DECISION.replace('"FC"', '"TA_1_1_1"'), encoding='utf-8')
        self.assertEqual(self._names(self.text, 'FC'), ['FC', 'TA_1_1_1'])
        self.assertEqual(self._names(self.text, 'LE'), ['LE', 'TA_1_1_1'])
        # A flux that is a driver of the other one, or the source of a derived column
        driver = self.text.replace('[flux.FC]', '[flux.FC]\ngapfilling_features = ["LE", "TA_1_1_1"]')
        self.assertEqual(self._names(driver, 'FC'), ['FC', 'LE', 'TA_1_1_1'])
        derived = self.text.replace('[input.derived]', '[input.derived]\nLE2 = { from = "LE" }')
        self.assertEqual(self._names(derived, 'FC'), ['FC', 'LE', 'TA_1_1_1'])
        from diive.flux.postprocessingchain import plan_site
        plan = plan_site(self._site(self.text))
        self.assertEqual([a.decision.variable for a in plan.decisions], ['FC', 'LE', 'TA_1_1_1'])

    def test_step_and_level_take_the_decision(self):
        asked = []

        def ask(level):
            asked.append(level)
            if asked == ['L2', 'L3.1', 'L3.2']:
                self.decisions.write_text(DECISION, encoding='utf-8')
                return 'r'
            return 'c'

        out = self._run('step.diive', until='L3.3', ask=ask)
        self.assertEqual(asked, ['L2', 'L3.1', 'L3.2', 'L3.2', 'L3.3'])
        full = self._run('full.diive', until='L3.3')
        pd.testing.assert_frame_equal(_project_data(out), _project_data(full), check_exact=True)
        self.decisions.write_text('', encoding='utf-8')
        self._run('step.diive', level='L3.2', until='L3.3')
        self.assertEqual(_record(out)['decisions'], [])

    def test_run_viewer_check(self):
        """The run viewer finds the same first level as a run."""
        from diive.flux.postprocessingchain.resultview import check_site, load_flux, read_result
        result = read_result(self._run('run.diive', until='L3.3'))

        def out_of_date(name):
            flux = result.fluxes[name]
            return check_site(result, flux, load_flux(flux)).out_of_date
        self.assertEqual((out_of_date('FC'), out_of_date('LE')), ([], []))
        self.decisions.write_text(DECISION, encoding='utf-8')
        self.assertEqual((out_of_date('FC'), out_of_date('LE')), (['L3.2', 'L3.3'], []))
        self.decisions.write_text(DECISION.replace('"FC"', '"TA_1_1_1"'), encoding='utf-8')
        self.assertEqual(out_of_date('LE'), ['L2', 'L3.1', 'L3.2', 'L3.3'])


class TestEmptyTimestamp(_SiteCase):

    def test_one_empty_timestamp(self):
        from diive.core.io.filereader import MultiDataFileReader
        df = pd.read_csv(self.csv, dtype=str, encoding='utf-8')
        bad = pd.to_datetime(df['TIMESTAMP_END'], format='%Y%m%d%H%M', errors='coerce').isna()
        self.assertEqual(int(bad.sum()), 1)
        df.loc[bad, 'TIMESTAMP_END'] = ''
        df.to_csv(self.tmp / 'empty.csv', index=False)
        frames = [MultiDataFileReader(filepaths=[str(p)], filetype='EDDYPRO-FLUXNET-CSV-30MIN')
                  for p in (self.csv, self.tmp / 'empty.csv')]
        self.assertTrue(frames[0].data_df.index.equals(frames[1].data_df.index))
        self.assertIn('1 record(s) removed', frames[1].messages_[0])


if __name__ == '__main__':
    unittest.main()
