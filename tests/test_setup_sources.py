"""Tests of diive fluxchain setup --data with files of more than one format: fluxes of EddyPro
and meteo data (postprocessingchain/setupsources.py)."""
import tomllib
import unittest

import pandas as pd

from test_chain_safety import _SiteCase

METEO = ['TA_1_1_1', 'SW_IN_1_1_1', 'RH_1_1_1']


class TestDriverColumns(unittest.TestCase):

    def test_names(self):
        from diive.flux.postprocessingchain.setupsources import driver_columns
        names = ['TIMESTAMP_END', 'Rg_1_1_1', 'SWin_1_1_1', 'SW_IN_LAE_MS', 'SW_IN_DIFF_LAE_MS',
                 'SW_IN_POT', 'SW_IN_F', 'SW_IN_F_QC', 'FLAG_SW_IN_ISFILLED', 'SW_IN_T1_1_1_gfXG',
                 'SW_OUT', 'Ta_1_1_1', 'TAU', 'TA_ERA', 'TA_MIN', 'VPD', 'VPD_F']
        self.assertEqual(driver_columns('sw_in', names),
                         (['Rg_1_1_1', 'SWin_1_1_1', 'SW_IN_LAE_MS'],
                          ['SW_IN_F', 'SW_IN_T1_1_1_gfXG']))
        self.assertEqual(driver_columns('ta', names), (['Ta_1_1_1'], []))
        self.assertEqual(driver_columns('vpd', names), (['VPD'], ['VPD_F']))


class TestSetup(_SiteCase):

    def setUp(self):
        super().setUp()
        raw = pd.read_csv(self.csv, dtype=str, keep_default_na=False)
        end = pd.to_datetime(raw['TIMESTAMP_END'], format='%Y%m%d%H%M', errors='coerce').dropna()
        self.end, self.meteo = end, raw.loc[end.index, METEO]
        self.data = self.tmp / 'data'
        self.data.mkdir()
        self.fluxes = raw.drop(columns=METEO)
        self.fluxes.to_csv(self.data / 'eddypro_CH-AWS_fluxnet_1.csv', index=False)

    def _write(self, name, stamp, fmt='%Y-%m-%d %H:%M', shift='0min', units=None, **columns):
        """A meteo file with the time column ``stamp`` and ``{new name: column}``."""
        out = pd.DataFrame({new: self.meteo[old] for new, old in columns.items()})
        out.insert(0, stamp, (self.end + pd.Timedelta(shift)).dt.strftime(fmt))
        if units:
            out = pd.concat([pd.DataFrame([units], columns=out.columns), out])
        out.to_csv(self.data / name, index=False)

    def _setup(self, data=None):
        from diive.flux.postprocessingchain.sitetemplate import write_site_from_data
        setup = write_site_from_data(self.tmp, data or f'{self.data.as_posix()}/*.csv', force=True)
        text = setup.paths[0].read_text(encoding='utf-8')
        return setup, tomllib.loads(text), text

    def _plan(self, setup):
        from diive.flux.postprocessingchain.site import plan_site
        plan = plan_site(setup.paths[0])
        self.assertTrue(plan.ok, plan.text())
        return {m.role: m.column for m in plan.roles}

    def test_ready_without_an_edit(self):
        """The name of the time column tells the part of the period."""
        self._write('meteo.csv', 'TIMESTAMP_END', TA_X='TA_1_1_1', SW_IN_X='SW_IN_1_1_1',
                    RH='RH_1_1_1')
        setup, raw, text = self._setup()
        self.assertEqual(setup.missing, ())
        self.assertEqual(raw['input']['files'], ['data/*_fluxnet_*.csv'])
        self.assertEqual(raw['input']['source'], [{
            'files': ['data/meteo.csv'], 'timestamp': 'TIMESTAMP_END', 'timestamp_is': 'end',
            'columns': ['TA_X', 'SW_IN_X']}])
        self.assertIn('# Also in the files: RH\n', text)
        self.assertIn('Check the column', text)
        roles = self._plan(setup)
        self.assertEqual((roles['ta'], roles['sw_in_f'], roles['vpd_f']),
                         ('TA_X', 'SW_IN_X', 'VPD_EP'))

    def test_choice_of_the_column(self):
        """Never the reflected radiation or the soil temperature, and the console names the
        choice."""
        self.meteo = self.meteo.copy()
        self._write('meteo.csv', 'TIMESTAMP_END', RG_OUT='SW_IN_1_1_1', TA_SOIL='TA_1_1_1',
                    Rg_TOWER='SW_IN_1_1_1', Rg='SW_IN_1_1_1', T_AIR='TA_1_1_1')
        path = self.data / 'meteo.csv'
        meteo = pd.read_csv(path, dtype=str)
        meteo.loc[3:40, ['Rg', 'T_AIR']] = ''  # the others have more values
        meteo.to_csv(path, index=False)
        setup, raw, _ = self._setup()
        self.assertEqual((raw['roles']['sw_in'], raw['roles']['ta']), ('Rg', 'T_AIR'))
        self.assertIn('Check these columns', setup.text())
        self.assertIn('sw_in = Rg (also in the files: Rg_TOWER)', setup.text())

    def test_two_loggers(self):
        """Two files with another date format: one table each. A column that is only in the
        second file of a format is found too."""
        n = len(self.meteo) // 2
        end, meteo = self.end, self.meteo
        self.end, self.meteo = end.iloc[:n], meteo.iloc[:n]
        self._write('m1.csv', 'TIMESTAMP_END', TA='TA_1_1_1', SW_IN='SW_IN_1_1_1')
        self.end, self.meteo = end.iloc[n:], meteo.iloc[n:]
        self._write('m2.csv', 'TIMESTAMP_END', fmt='%d.%m.%Y %H:%M', TA='TA_1_1_1',
                    SW_IN='SW_IN_1_1_1')
        setup, raw, _ = self._setup()
        self.assertNotIn('Not used', setup.text())
        self.assertEqual([s['files'] for s in raw['input']['source']],
                         [['data/m1.csv'], ['data/m2.csv']])
        from diive.flux.postprocessingchain.site import plan_site
        plan = plan_site(setup.paths[0])
        self.assertTrue(plan.ok, plan.text())
        self.assertIn(', 1 missing', plan.role_values['sw_in'])
        # The same records in both files: the reason names the columns
        self.end, self.meteo = end.iloc[:n], meteo.iloc[:n]
        self._write('m2.csv', 'TIMESTAMP_END', fmt='%d.%m.%Y %H:%M', TA='TA_1_1_1',
                    SW_IN='SW_IN_1_1_1')
        setup, raw, _ = self._setup()
        self.assertEqual(len(raw['input']['source']), 1)
        self.assertRegex(setup.text(), 'Not used: m2.csv: its column.* have values at the same '
                                       'timestamps as m1.csv')
        # A second file of one format with one more column
        self._write('m2.csv', 'TIMESTAMP_END', RH='RH_1_1_1')
        self._write('m1.csv', 'TIMESTAMP_END', TA='TA_1_1_1')
        self.end, self.meteo = end.iloc[n:], meteo.iloc[n:]
        self._write('m2.csv', 'TIMESTAMP_END', TA='TA_1_1_1', SW_IN='SW_IN_1_1_1')
        setup, raw, _ = self._setup()
        self.assertEqual(raw['roles']['sw_in'], 'SW_IN')

    def test_part_of_the_period(self):
        """Middle is seen from the times. Start or end stays for the user."""
        self._write('meteo.csv', 'TIME', shift='-15min', SW_IN='SW_IN_1_1_1')
        setup, raw, _ = self._setup()
        self.assertEqual(raw['input']['source'][0]['timestamp_is'], 'middle')
        self._plan(setup)
        self._write('meteo.csv', 'TIME', units=['yyyy', 'W+1m-2'], Rg_1_1_1='SW_IN_1_1_1')
        setup, raw, text = self._setup()
        self.assertEqual(raw['input']['source'][0]['timestamp_is'], '')
        self.assertIn('timestamp_is = ""  # MISSING: write "start" or "end"', text)
        self.assertEqual(len(setup.missing), 1)
        self.assertIn('meteo.csv: write timestamp_is', setup.missing[0])
        code, shown = self._cli('check', setup.paths[0])
        self.assertEqual(code, 1)
        self.assertIn('timestamp_is must be', shown)
        setup.paths[0].write_text(text.replace('timestamp_is = ""', 'timestamp_is = "end"'),
                                  encoding='utf-8')
        self.assertEqual(self._plan(setup)['sw_in'], 'Rg_1_1_1')

    def test_date_and_time_and_day_first(self):
        out = self.meteo.assign(date=self.end.dt.strftime('%Y-%m-%d'),
                                time=self.end.dt.strftime('%H:%M'))
        out[['date', 'time', 'SW_IN_1_1_1']].to_csv(self.data / 'meteo.csv', index=False)
        self.assertEqual(self._setup()[1]['input']['source'][0]['timestamp'], ['date', 'time'])
        self._write('meteo.csv', 'TIMESTAMP_END', fmt='%d.%m.%Y %H:%M', SW_IN='SW_IN_1_1_1')
        setup, raw, _ = self._setup()
        self.assertEqual(raw['input']['source'][0]['timestamp_format'], '%d.%m.%Y %H:%M')
        self._plan(setup)

    def test_same_format_as_the_fluxes(self):
        """A meteo file in the EddyPro format does not extend the period of the fluxes."""
        self._write('meteo.csv', 'TIMESTAMP_END', fmt='%Y%m%d%H%M', shift='5D',
                    SW_IN_1_1_1='SW_IN_1_1_1')
        setup, raw, _ = self._setup()
        self.assertEqual(raw['input']['source'][0]['filetype'], 'EDDYPRO-FLUXNET-CSV-30MIN')
        from diive.flux.postprocessingchain import load_site_input, read_site_file
        df, _ = load_site_input(read_site_file(setup.paths[0]))
        self.assertEqual(len(df), 1488)

    def test_gap_filled_column_and_parquet(self):
        from diive.core.io.files import save_parquet
        from diive.flux.postprocessingchain import load_site_input, read_site_file
        df, _ = load_site_input(read_site_file(self._site()))
        save_parquet(filename='meteo', outpath=str(self.data), data=pd.DataFrame({
            'SW_IN': df['SW_IN_1_1_1'], 'SW_IN_gfXG': df['SW_IN_1_1_1'].fillna(0)}))
        setup, raw, _ = self._setup([str(self.data / '*.csv'), str(self.data / '*.parquet')])
        self.assertEqual(raw['input']['files'], ['data/*.csv'])
        self.assertEqual(raw['input']['source'], [{
            'files': ['data/*.parquet'], 'filetype': 'PARQUET',
            'columns': ['SW_IN', 'SW_IN_gfXG']}])
        roles = self._plan(setup)
        self.assertEqual((roles['sw_in'], roles['sw_in_f']), ('SW_IN', 'SW_IN_gfXG'))

    def test_files_that_are_not_used(self):
        """Each file that is not used has a note with the reason."""
        self._write('rain.csv', 'TIMESTAMP_END', PREC='RH_1_1_1')
        (self.data / 'info.csv').write_text('name,value\nheight,2\n', encoding='utf-8')
        self._write('fast.csv', 'TIMESTAMP_END', SW_IN='SW_IN_1_1_1')
        slow = pd.read_csv(self.data / 'fast.csv', dtype=str).iloc[1::2]
        slow.to_csv(self.data / 'fast.csv', index=False)
        setup, raw, _ = self._setup()
        self.assertNotIn('source', raw['input'])
        notes = '\n'.join(setup.notes)
        self.assertRegex(notes, 'Not used: rain.csv. No column')
        self.assertRegex(notes, 'Not used: info.csv')
        self.assertRegex(notes, 'Not used: fast.csv: the time resolution is 60 min')
        self.assertIn('SW_IN', ' '.join(setup.missing))

    def test_errors(self):
        from diive.flux.postprocessingchain.sitetemplate import write_site_from_data
        own = self.fluxes[['TIMESTAMP_START', 'FC', 'USTAR']]
        own.to_csv(self.data / 'own.csv', index=False)
        self._write('meteo.csv', 'TIMESTAMP_END', fmt='%Y%m%d%H%M', SW_IN='SW_IN_1_1_1')
        with self.assertRaisesRegex(ValueError, 'own.csv: the file type is not known'):
            write_site_from_data(self.tmp, [self.data / 'own.csv', self.data / 'meteo.csv'])

    def test_empty_column_in_the_flux_file(self):
        """A column without values in the flux file does not hide the one of the meteo file."""
        self.fluxes.assign(SW_IN_1_1_1='-9999').to_csv(
            self.data / 'eddypro_CH-AWS_fluxnet_1.csv', index=False)
        self._write('meteo.csv', 'TIMESTAMP_END', SW_IN_1_1_1='SW_IN_1_1_1')
        setup, raw, _ = self._setup()
        self.assertEqual(raw['input']['source'][0]['columns'], ['SW_IN_1_1_1'])
        self.assertEqual(self._plan(setup)['sw_in'], 'SW_IN_1_1_1')


if __name__ == '__main__':
    unittest.main()
