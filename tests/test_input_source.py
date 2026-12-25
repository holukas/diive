"""Tests of the [[input.source]] tables of a site file: files in another format next to the
files of [input]."""
import unittest

import pandas as pd

from test_chain_safety import _SiteCase
from test_stepwise_run import _project_data, _record

METEO = ['TA_1_1_1', 'SW_IN_1_1_1', 'RH_1_1_1']


class _SourceCase(_SiteCase):
    """The CH-AWS example file, with the meteo columns in a file of their own."""

    def setUp(self):
        super().setUp()
        raw = pd.read_csv(self.csv, dtype=str, keep_default_na=False)
        # The example file has one row with an unreadable timestamp
        end = pd.to_datetime(raw['TIMESTAMP_END'], format='%Y%m%d%H%M', errors='coerce').dropna()
        self.end = end.reset_index(drop=True)
        self.meteo = raw.loc[end.index, METEO].reset_index(drop=True)
        raw.drop(columns=METEO).to_csv(self.tmp / 'fluxes.csv', index=False)
        self.whole = self.text
        self.text = self.text.replace(self.csv.as_posix(), 'fluxes.csv')

    def _meteo(self, name='meteo.csv', fmt='%Y-%m-%d %H:%M', shift='0min', rows=None,
               units=False, **kw):
        out = self.meteo.copy()
        out.insert(0, 'TIME', (self.end + pd.Timedelta(shift)).dt.strftime(fmt))
        if rows is not None:
            out = out.iloc[rows]
        if units:
            out = pd.concat([pd.DataFrame([['', 'K', 'W m-2', '%']], columns=out.columns), out])
        out.to_csv(self.tmp / name, index=False, **kw)

    def _text(self, more='', files='meteo.csv', stamp='timestamp = "TIME"\ntimestamp_is = "end"'):
        return self.text.replace(
            '[init]', f'[[input.source]]\nfiles = ["{files}"]\n{stamp}\n{more}\n\n[init]')

    def _load(self, text=None):
        from diive.flux.postprocessingchain import load_site_input, read_site_file
        return load_site_input(read_site_file(self._site(text)))[0]

    def _check_same(self, text):
        want = self._load(self.whole)
        got = self._load(text)
        self.assertEqual(got.index.freqstr, want.index.freqstr)
        pd.testing.assert_frame_equal(got[want.columns], want, check_exact=True)
        self.assertEqual(set(got.columns), set(want.columns))


class TestRead(_SourceCase):

    def test_formats(self):
        """Each way to write the same meteo data gives the same input."""
        end = 'timestamp = "TIME"\ntimestamp_is = "end"'
        for kw, stamp in (
                ({}, end),
                ({'fmt': '%Y-%m-%dT%H:%M:%S'}, end),
                ({'fmt': '%Y%m%d%H%M'}, end),
                ({'fmt': '%Y-%m-%d %H%M', 'units': True}, end),  # EddyPro biomet file
                ({'units': True}, end),
                ({'units': True, 'fmt': '%Y%m%d%H%M'}, end),
                ({'sep': ';'}, end),
                ({'sep': '\t', 'encoding': 'utf-8-sig'}, end),
                ({'encoding': 'utf-8-sig'}, end),
                ({'fmt': '%d.%m.%Y %H:%M'}, end + '\ntimestamp_format = "%d.%m.%Y %H:%M"'),
                ({'shift': '-30min'}, end.replace('"end"', '"start"')),
                ({'shift': '-15min'}, end.replace('"end"', '"middle"'))):
            with self.subTest(kw=kw, stamp=stamp):
                self._meteo(**kw)
                self._check_same(self._text(stamp=stamp))

    def test_date_and_time_columns(self):
        out = self.meteo.assign(DATE=self.end.dt.strftime('%Y-%m-%d'),
                                TIME=self.end.dt.strftime('%H:%M'))
        out.to_csv(self.tmp / 'meteo.csv', index=False)
        self._check_same(self._text(stamp='timestamp = ["DATE", "TIME"]\ntimestamp_is = "end"'))

    def test_two_files_and_two_tables(self):
        n = len(self.meteo) // 2
        self._meteo('m_1.csv', rows=slice(None, n))
        self._meteo('m_2.csv', rows=slice(n, None))
        self._check_same(self._text(files='m_*.csv'))
        self._meteo('m_1.csv')
        text = self._text('columns = ["TA_1_1_1", "RH_1_1_1"]', files='m_1.csv')
        both = self._text('columns = ["SW_IN_1_1_1"]', files='m_1.csv')
        extra = both[both.index('[[input.source]]'):both.index('[init]')]
        self._check_same(text.replace('[init]', extra + '[init]'))

    def test_parquet(self):
        from diive.core.io.files import save_parquet
        whole = self._load(self.whole)
        save_parquet(filename='meteo', data=whole[METEO], outpath=str(self.tmp))
        self._check_same(self._text(files='meteo.parquet', stamp='filetype = "PARQUET"'))

    def test_period_of_the_input(self):
        """Records before and after [input] are not used, and missing ones stay empty. (Row 99 is
        record 100, because the row without a readable timestamp is not in the meteo file.)"""
        self._meteo(rows=slice(99, None), shift='10D')
        got = self._load(self._text())
        want = self._load(self.whole)
        self.assertTrue(got.index.equals(want.index))
        shifted = want['TA_1_1_1'].shift(480)
        shifted.iloc[:580] = float('nan')
        pd.testing.assert_series_equal(got['TA_1_1_1'], shifted, check_freq=False)
        from diive.flux.postprocessingchain import plan_site
        text = plan_site(self._site(self._text())).text()
        self.assertIn(f'values in {len(want) - 580} of {len(want)} records (480 records outside '
                      f'the period of [input] are not used)', text)


class TestProblems(_SourceCase):

    def _problem(self, pattern, text=None):
        with self.assertRaisesRegex(ValueError, pattern) as cm:
            self._load(self._text() if text is None else text)
        self.assertIn('[[input.source]]', str(cm.exception))

    def test_site_file(self):
        for text, pattern in (
                (self._text(stamp=''), 'give timestamp and timestamp_is'),
                (self._text('filetype = "PARQUET"'), 'not both'),
                (self._text(stamp='timestamp = "TIME"'), 'timestamp_is must be'),
                (self._text(stamp='filetype = "PARKET"'), "Did you mean 'PARQUET'"),
                (self._text('column = ["TA"]'), "Did you mean 'columns'"),
                (self._text('columns = []'), 'columns must be a list'),
                (self._text('timestamp_format = "ISO"'), 'timestamp_format must be'),
                (self._text(files=''), 'files: give at least one'),
                (self._text().replace('[[input.source]]', '[input.source]'), 'two brackets')):
            with self.subTest(pattern):
                self._problem(pattern, text)

    def test_files(self):
        self._meteo(fmt='%d.%m.%Y %H:%M')
        self._problem('the timestamps cannot be read.*Give their format')
        self._meteo()
        self._problem("no column 'TIMES' for the timestamp.*Did you mean 'TIME'",
                      self._text(stamp='timestamp = "TIMES"\ntimestamp_is = "end"'))
        self._problem('15 min off .*Check timestamp_is',
                      self._text(stamp='timestamp = "TIME"\ntimestamp_is = "middle"'))
        self._problem("no column 'TA' in the files", self._text('columns = ["TA"]'))
        self._meteo(shift='4000D')
        self._problem('no values in the period')
        self._meteo(rows=slice(None, None, 2))
        self._problem('time resolution is 60 min, but .input. has 30 min')
        self.meteo['TA_1_1_1'] = '1,5'
        self._meteo(sep=';')
        self._problem('decimal comma')
        self.meteo['TA_1_1_1'] = '1.5'
        self._meteo('m_1.csv')
        self._meteo('m_2.csv', fmt='%Y%m%d%H%M')
        self._problem('one .* table per format', self._text(files='m_*.csv'))

    def test_column_in_two_inputs(self):
        self.meteo['FC'] = '1'
        self._meteo()
        self._problem('FC are also in another input.*columns = ')
        self._check_same(self._text(f'columns = {METEO}'))

    def test_check_command(self):
        """The check shows the pattern without a file and goes on."""
        code, text = self._cli('check', self._site(self._text()))
        self.assertNotEqual(code, 0)
        self.assertIn('meteo.csv: NO FILE FOUND', text)
        self._meteo()
        code, text = self._cli('check', self._site(self._text()))
        self.assertEqual(code, 0, text)
        self.assertIn('3 column(s) from meteo.csv', text)


class TestRun(_SourceCase):

    def test_run_equals_one_file(self):
        """Fluxes and meteo data in two files give the results of one file. Changed
        meteo data run the chain again."""
        self._meteo()
        out = self._run('two.diive', self._text(), until='L4.1')
        one = self._run('one.diive', self.whole, until='L4.1')
        want = _project_data(one)
        pd.testing.assert_frame_equal(_project_data(out)[want.columns], want, check_exact=True)
        inputs = str(_record(out))
        self.assertIn('meteo.csv', inputs)
        self.assertIn('meteo.csv: CSV, timestamp TIME is the end',
                      (out / 'report.md').read_text(encoding='utf-8').replace('\\', ''))
        # Not a constant shift: MDS uses only differences of the temperature
        self.meteo['TA_1_1_1'] = (self.meteo['TA_1_1_1'].astype(float) * 3).astype(str)
        self._meteo()
        again = _project_data(self._run('two.diive', self._text(), until='L4.1'))
        self.assertFalse(again['TA_1_1_1'].equals(want['TA_1_1_1']))
        col = next(c for c in want.columns if c.endswith('_gfMDS'))
        self.assertFalse(again[col].equals(want[col]))


class TestSiteSetup(_SourceCase):

    def test_preview_and_problem_key(self):
        import tomllib
        from diive.flux.postprocessingchain.siteedit import check_setup, read_input, set_values
        self._meteo()
        text = self._text()
        path = self._site(text)
        inp = tomllib.loads(text)['input']
        preview = read_input(path, inp['files'], inp['filetype'], inp['derived'], inp['source'])
        self.assertIn('SW_IN_1_1_1', preview.columns)
        self.assertEqual(len(preview.files), 2)
        with self.assertRaisesRegex(ValueError, 'timestamp_is'):
            read_input(path, inp['files'], inp['filetype'], None, [{'files': ['meteo.csv'],
                                                                   'timestamp': 'TIME'}])
        self.assertEqual(check_setup(path).problems, ())
        for bad in (text.replace('"end"', '"last"'), text.replace('"end"', '"middle"')):
            self.assertIn('input.source', [p.key for p in check_setup(path, bad).problems])
        # An edit of [input] keeps the table
        changed = tomllib.loads(set_values(text, 'input', {'decisions': 'd.toml'}))['input']
        self.assertEqual(changed['source'], inp['source'])
        self.assertEqual(changed['decisions'], 'd.toml')


if __name__ == '__main__':
    unittest.main()
