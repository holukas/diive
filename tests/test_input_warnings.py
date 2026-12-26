"""Tests that input data that give misleading results have a warning, and that the report, the
results and diff say what the numbers are (group B of the second review of the command line)."""
import copy
import json
import unittest

import pandas as pd

from test_chain_safety import _SiteCase
from test_input_source import METEO, _SourceCase
from test_stepwise_run import _record


ROLES = '''[roles]
ta = "TA_1_1_1"
ta_f = "TA_1_1_1"
sw_in = "SW_IN_1_1_1"
sw_in_f = "SW_IN_1_1_1"
vpd_f = { column = "VPD_EP", unit = "hPa" }

[flux.FC]
partition_method = "nighttime"
'''


class TestDrivers(_SourceCase):

    def setUp(self):
        super().setUp()
        self.text, self.whole = (t.replace('[flux.FC]\n', ROLES) for t in (self.text, self.whole))

    def _check(self, text=None):
        code, shown = self._cli('check', self._site(self._text() if text is None else text))
        self.assertEqual(code, 0, shown)
        return shown

    def test_missing_records_and_impossible_values(self):
        self._meteo()
        self.assertNotRegex(self._check(), 'are missing|not possible|night records')
        self._meteo(rows=slice(700, None))
        shown = self._check()
        self.assertRegex(shown, r'WARNING: TA_1_1_1: 70\d of 1488 records are missing \(47%\). '
                                r'There, the gap-filling of the flux is less accurate and GPP and '
                                r'RECO have no values')
        self.assertIn('Read the WARNING lines first', shown)
        self.meteo.loc[[5, 9], 'TA_1_1_1'] = '-7999'
        self.meteo.loc[7, 'SW_IN_1_1_1'] = '99999'
        self._meteo()
        shown = self._check()
        self.assertRegex(shown, r'TA_1_1_1: 2 of \d+ values are not possible \(outside -90 to 60 '
                                r'degC\), for example -7999')
        self.assertRegex(shown, r'SW_IN_1_1_1: 1 of \d+ values are not possible')
        # The run shows the same warnings
        code, shown = self._cli('run', self.tmp / 'CH-AWS.toml', '--no-figures')
        self.assertEqual(code, 0, shown)
        self.assertRegex(shown, r'TA_1_1_1: 2 of \d+ values are not possible')

    def test_sums_of_different_records(self):
        """NEE has all records, GPP and RECO only those with the drivers."""
        self._meteo(rows=slice(700, None))
        code, shown = self._cli('run', self._site(self._text()), '--no-figures')
        self.assertEqual(code, 0, shown)
        out = self.tmp / 'CH-AWS_fluxchain.diive'
        record = _record(out)
        n = record['unfilled']['GPP'] - record['unfilled']['NEE']
        self.assertGreater(n, 600)
        text = (f'GPP and RECO have no value for {n} records for which NEE has one, because a '
                f'driver is missing.')
        self.assertIn(text, shown)
        self.assertIn(text, (out / 'report.md').read_text(encoding='utf-8'))

    def test_radiation_at_night(self):
        """The timestamps of the meteo file are 6 h off, the coordinates are correct."""
        self._meteo(shift='6h')
        shown = self._check()
        self.assertRegex(shown, r'night records have more than 20 W m-2 .* Check the timestamps '
                                r'of the files in \[\[input.source\]\] first')
        shown = self._check(self.whole.replace('utc_offset = 1', 'utc_offset = 8'))
        self.assertIn('Check lat, lon and utc_offset in [site].', shown)


class TestFiles(_SourceCase):

    def test_same_timestamp_twice(self):
        self._meteo()
        whole = (self.tmp / 'meteo.csv').read_text(encoding='utf-8')
        rows = whole.splitlines()[100:140]
        (self.tmp / 'meteo.csv').write_text(whole + '\n'.join(rows) + '\n', encoding='utf-8')
        code, shown = self._cli('check', self._site(self._text()))
        self.assertNotIn('same timestamp', shown)  # equal rows
        more = [row.split(',', 2) for row in rows]
        more = ''.join(f'{time},33.3,{rest}\n' for time, _, rest in more)
        (self.tmp / 'meteo.csv').write_text(whole + more, encoding='utf-8')
        code, shown = self._cli('check', self._site(self._text()))
        self.assertEqual(code, 0, shown)
        self.assertIn('WARNING: meteo.csv: 40 record(s) have the same timestamp as a later record '
                      'in the file, with other values (TA_1_1_1). The last one is used.', shown)
        self.assertEqual((self._load(self._text())['TA_1_1_1'] == 33.3).sum(), 40)

    def test_file_without_records(self):
        header = (self.tmp / 'fluxes.csv').read_text(encoding='utf-8').splitlines()[0]
        for content in ('', header + '\n'):
            with self.subTest(size=len(content)):
                (self.tmp / 'fluxes_2.csv').write_text(content, encoding='utf-8')
                self._meteo()
                text = self._text().replace('fluxes.csv', 'fluxes*.csv')
                code, shown = self._cli('check', self._site(text))
                self.assertEqual(code, 0, shown)
                self.assertIn('WARNING: fluxes_2.csv: no records. The file is empty or not '
                              'complete', shown)

    def test_column_in_two_tables(self):
        """Two loggers with another date format: one table each, for other records."""
        n = len(self.meteo) // 2
        self._meteo('m_1.csv', rows=slice(None, n))
        self._meteo('m_2.csv', rows=slice(n, None), fmt='%d.%m.%Y %H:%M')
        first = self._text(files='m_1.csv')
        second = self._text('timestamp_format = "%d.%m.%Y %H:%M"', files='m_2.csv')
        table = second[second.index('[[input.source]]'):second.index('[init]')]
        text = first.replace('[init]', table + '[init]')
        self._check_same(text)
        code, shown = self._cli('check', self._site(text))
        self.assertIn(f'{", ".join(sorted(METEO))} also from another input, for other records', shown)
        self._meteo('m_2.csv', rows=slice(n - 1, None), fmt='%d.%m.%Y %H:%M')
        with self.assertRaisesRegex(ValueError, 'with values at the same timestamps'):
            self._load(text)


class TestStorage(_SiteCase):

    def setUp(self):
        super().setUp()
        raw = pd.read_csv(self.csv, dtype=str, keep_default_na=False)
        raw['SC_SINGLE'] = '-9999'
        raw.to_csv(self.tmp / 'fluxes.csv', index=False)
        self.whole, self.text = self.text, self.text.replace(self.csv.as_posix(), 'fluxes.csv')

    def test_storage_without_values(self):
        code, shown = self._cli('check', self._site())
        self.assertEqual(code, 0, shown)
        self.assertIn('WARNING: The storage term SC_SINGLE has no values. The run adds no storage '
                      'term to FC.', shown)
        from diive.flux.postprocessingchain.record import methods_text
        from diive.flux.postprocessingchain.summary import level_summary
        record = _record(self._run('run.diive', until='L3.1'))
        text = dict(level_summary(record))['L3.1']
        self.assertIn('No storage term added, because SC_SINGLE has no values.', text)
        self.assertNotIn('filled', text)
        methods = methods_text(record)
        self.assertIn('No storage term was added to the flux, because', methods)
        self.assertNotIn('rolling median', methods)
        # Without the gap-filling of the storage term all records are lost
        code, shown = self._cli('check', self._site(self.text.replace(
            '[flux.FC]\n', '[flux.FC]\ngapfill_storage_term = false\n')))
        self.assertIn('The run removes all records of FC.', shown)

    def test_methods_text(self):
        from diive.flux.postprocessingchain.record import _sentences_storage
        st = _record(self._run('run.diive', self.whole, until='L3.1'))['storage']
        self.assertIn('measurements at one height (SC_SINGLE)', _sentences_storage(st, 'FC')[0][0])
        st = {**st, 'storage_col': 'SC_PROFILE', 'gapfill_storage_term': False}
        text = ' '.join(t for t, _ in _sentences_storage(st, 'FC'))
        self.assertIn('The storage term (SC_PROFILE) was added', text)
        self.assertIn('Records without a storage value were removed.', text)


class TestResults(_SourceCase):

    def test_diff_shows_the_input_settings(self):
        from diive.flux.postprocessingchain import run_site
        from diive.flux.postprocessingchain.record import compare_records
        from diive.flux.postprocessingchain.summary import format_diff
        self._meteo()

        def run(name, text):
            return run_site(self._site(text), outdir=self.tmp / name, figures=False, until='L2')
        a = run('a.diive', self._text())
        b = run('b.diive', self._text(stamp='timestamp = "TIME"\ntimestamp_is = "start"')
                .replace('factor = 0.1', 'factor = 0.105'))
        text = format_diff(a, b)
        self.assertIn('input.source.1.timestamp_is: "end" -> "start"', text)
        self.assertIn('input.derived.VPD_kPa.factor: 0.1 -> 0.105', text)
        # A record of an older version does not have the settings
        old = {'FC': _record(a)}
        new = copy.deepcopy(old)
        for record in (old['FC'], new['FC']):
            record['created'] = ''
        del old['FC']['input'], old['FC']['unfilled']
        self.assertEqual(compare_records(old, new), [])

    def test_kept_flux_with_other_input(self):
        self.text = self.whole + ('\n[flux.LE]\nustar_thresholds = [0]\n'
                                  'ustar_labels = ["CUT_NONE"]\n')
        site = self._site(self.text.replace(self.csv.as_posix(), 'in_*.csv'))
        raw = pd.read_csv(self.csv, dtype=str, keep_default_na=False)
        raw.iloc[:900].to_csv(self.tmp / 'in_1.csv', index=False)
        args = ('run', site, '--until', 'L3.1', '--no-figures')
        self.assertEqual(self._cli(*args)[0], 0)
        _, shown = self._cli(*args, '--flux', 'FC', '--fresh')
        self.assertNotIn('out of date', shown)
        raw.iloc[900:].to_csv(self.tmp / 'in_2.csv', index=False)
        code, shown = self._cli(*args, '--flux', 'FC')
        self.assertEqual(code, 0, shown)
        self.assertRegex(shown, r'LE did not run, and its results are out of date: the input data '
                                r'changed. Run it again: diive fluxchain run .*--flux LE')
        report = (self.tmp / 'CH-AWS_fluxchain.diive' / 'report.md').read_text(encoding='utf-8')
        self.assertIn('WARNING: They are out of date: the input data changed.', report)


class TestFigures(_SiteCase):

    def test_no_figures_of_an_earlier_run(self):
        site = self._site(self.text + '\n[flux.LE]\nustar_thresholds = [0]\n'
                                      'ustar_labels = ["CUT_NONE"]\nset_storage_to_zero = true\n'
                                      'gapfill_main = "mds"\ngapfill_xgb = false\ngapfill_rf = false\n'
                                      'mds_swin = "SW_IN_1_1_1"\nmds_ta = "TA_1_1_1"\n'
                                      'mds_vpd = "VPD_kPa"\n')
        args = ('run', site, '--until', 'L4.1')
        figures = self.tmp / 'CH-AWS_fluxchain.diive' / 'figures'

        def names():
            return sorted(p.name for p in figures.glob('*.png'))
        code, shown = self._cli(*args)
        self.assertEqual((code, names()), (0, ['FC_cumulative.png', 'LE_cumulative.png']), shown)
        site.write_text(site.read_text(encoding='utf-8').replace('[0.1]', '[0.3]'), encoding='utf-8')
        self._cli(*args, '--no-figures', '--flux', 'FC')
        self.assertEqual(names(), ['LE_cumulative.png'])
        report = figures.parent / 'report.md'
        self.assertNotIn('FC_cumulative', report.read_text(encoding='utf-8'))
        # The next run makes them again
        self._cli(*args)
        self.assertEqual(names(), ['FC_cumulative.png', 'LE_cumulative.png'])
        self.assertIn('FC_cumulative', report.read_text(encoding='utf-8'))


class TestSumNotes(unittest.TestCase):

    def test_daytime_and_other_gap_filling(self):
        from diive.flux.postprocessingchain.summary import _sum_notes
        budget = {'NEE': {}, 'GPP': {'main_member': {'ustar': 'CUT_50', 'partitioning': 'dt_dv'}}}
        r = {'site': {'outname': 'NEE'}, 'budget': budget, 'gapfill_main': 'mds'}
        self.assertEqual(_sum_notes(r), ['The daytime method calculates GPP and RECO with a model, '
                                         'so NEE is not RECO minus GPP.'])
        budget['GPP']['main_member']['partitioning'] = 'nt_dv'
        r['partitioning'] = {'nt_dv': {'gapfill_method': 'mds'}}
        self.assertEqual(_sum_notes(r), [])
        r['partitioning']['nt_dv']['gapfill_method'] = 'rf'
        self.assertEqual(_sum_notes(r), ['GPP and RECO are from the NEE gap-filled with random '
                                         'forest, and the sum of NEE is from MDS.'])
        json.dumps(r)


if __name__ == '__main__':
    unittest.main()
