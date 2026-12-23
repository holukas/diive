import unittest


class TestSiteTemplate(unittest.TestCase):
    """Site file templates for a new site (diive fluxchain setup)."""

    def setUp(self):
        import tempfile
        from pathlib import Path
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_writes_three_files(self):
        from diive.flux.postprocessingchain.sitetemplate import write_site_template
        folder = self.tmp / 'new' / 'site'
        paths = write_site_template(folder)
        self.assertEqual([p.name for p in paths], ['site.toml', 'decisions.toml', 'README.md'])
        self.assertTrue(all(p.is_file() and p.parent == folder for p in paths))
        self.assertIn('id = ""', paths[0].read_text(encoding='utf-8'))
        paths = write_site_template(self.tmp / 'aws', site_id='CH-AWS')
        self.assertEqual([p.name for p in paths], ['CH-AWS.toml', 'decisions.toml', 'README.md'])
        self.assertIn('id = "CH-AWS"', paths[0].read_text(encoding='utf-8'))
        readme = paths[2].read_text(encoding='utf-8')
        self.assertIn('diive fluxchain check CH-AWS.toml', readme)
        self.assertIn('CH-AWS_fluxchain.diive', readme)
        with self.assertRaises(ValueError):
            write_site_template(self.tmp / 'bad', site_id='CH/AWS')

    def test_existing_files(self):
        from diive.flux.postprocessingchain.sitetemplate import write_site_template
        paths = write_site_template(self.tmp)
        paths[0].write_text('changed', encoding='utf-8')
        paths[2].unlink()
        with self.assertRaisesRegex(FileExistsError, r"site\.toml.*decisions\.toml"):
            write_site_template(self.tmp)
        self.assertEqual(paths[0].read_text(encoding='utf-8'), 'changed')
        self.assertFalse(paths[2].exists())
        write_site_template(self.tmp, force=True)
        self.assertIn('[site]', paths[0].read_text(encoding='utf-8'))
        self.assertTrue(paths[2].is_file())

    def test_templates_parse(self):
        import math
        import tomllib
        from diive.preprocessing.decisions import DecisionLog
        from diive.flux.postprocessingchain.sitetemplate import write_site_template
        site, decisions, _ = write_site_template(self.tmp)
        raw = tomllib.loads(site.read_text(encoding='utf-8'))
        self.assertEqual(raw['workflow'], 'fluxchain')
        self.assertEqual(raw['site']['id'], '')
        self.assertTrue(all(math.isnan(raw['site'][k]) for k in ('lat', 'lon', 'utc_offset')))
        self.assertEqual(raw['input']['files'], [])
        self.assertEqual(raw['input']['decisions'], 'decisions.toml')
        self.assertEqual(raw['roles'], {'convention': 'fluxnet'})
        self.assertEqual(raw['flux'], {'FC': {'preset': 'diive'}})
        self.assertEqual(len(DecisionLog.read(decisions).decisions), 0)

    def test_flux_keys_are_fluxconfig_fields(self):
        import dataclasses
        import re
        import tomllib
        from diive.flux.postprocessingchain.container import FluxConfig
        from diive.flux.postprocessingchain.presets import get_preset
        from diive.flux.postprocessingchain.sitetemplate import SITE_TEMPLATE
        valid = {f.name for f in dataclasses.fields(FluxConfig)} | {'preset'}
        text = SITE_TEMPLATE.format(site_id='""')
        raw = tomllib.loads(text)
        for table in raw['flux'].values():
            self.assertLessEqual(set(table), valid)
            get_preset(table['preset'])
        flux_part = text[text.index('[flux.FC]'):]
        commented = [line[2:] for line in flux_part.splitlines()
                     if re.match(r'^# [A-Za-z_]\w* = ', line)]
        self.assertGreaterEqual(len(commented), 8)
        for line in commented:
            (key,) = tomllib.loads(line)  # each commented setting is valid TOML
            self.assertIn(key, valid, line)
        self.assertIn('# [flux.LE]', flux_part)

    def test_filled_template_is_ready(self):
        from pathlib import Path
        from diive.configs.exampledata import DIR_PATH
        from diive.flux.postprocessingchain.site import plan_site
        from diive.flux.postprocessingchain.sitetemplate import write_site_template
        site, _, _ = write_site_template(self.tmp, site_id='CH-AWS')
        pattern = (Path(DIR_PATH) / 'exampledata_EDDYPRO-FLUXNET-CSV-30MIN_CH-AWS_*.csv').as_posix()
        text = site.read_text(encoding='utf-8')
        for old, new in (('lat = nan', 'lat = 46.583056'), ('lon = nan', 'lon = 9.790639'),
                         ('utc_offset = nan', 'utc_offset = 1'),
                         ('files = []', f'files = ["{pattern}"]'),
                         ('convention = "fluxnet"\n',
                          'convention = "fluxnet"\nta = "TA_1_1_1"\nta_f = "TA_1_1_1"\n'
                          'sw_in = "SW_IN_1_1_1"\nsw_in_f = "SW_IN_1_1_1"\n'
                          'vpd_f = { column = "VPD_EP", unit = "hPa" }\n')):
            self.assertEqual(text.count(old), 1, old)
            text = text.replace(old, new)
        site.write_text(text, encoding='utf-8')
        plan = plan_site(site)
        self.assertTrue(plan.ok, plan.text())

    def test_untouched_template_is_rejected(self):
        from diive.flux.postprocessingchain.site import read_site_file
        from diive.flux.postprocessingchain.sitetemplate import write_site_template
        site, _, _ = write_site_template(self.tmp)
        with self.assertRaises(ValueError) as cm:
            read_site_file(site)
        for key in ('id', 'lat', 'lon', 'utc_offset', 'files'):
            self.assertIn(key, str(cm.exception))



class TestSetupFromData(unittest.TestCase):
    """diive fluxchain setup --data: the site file is filled in from the input files."""

    @classmethod
    def setUpClass(cls):
        import tempfile
        from pathlib import Path
        import pandas as pd
        from diive.configs.exampledata import DIR_PATH
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name).resolve()
        cls.example = next(Path(DIR_PATH).glob('exampledata_EDDYPRO-FLUXNET-CSV-30MIN_CH-AWS_*.csv'))
        # As text, so that the values of the file stay as they are
        cls.df = pd.read_csv(cls.example, dtype=str)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _folder(self, name, **files):
        """A site folder with ``data/<file>.csv`` per table."""
        folder = self.tmp / name
        (folder / 'data').mkdir(parents=True)
        for file, df in files.items():
            df.to_csv(folder / 'data' / f'{file}.csv', index=False)
        return folder

    def test_example_file_is_ready(self):
        import os
        import shutil
        import tomllib
        from diive.flux.postprocessingchain.site import plan_site
        from diive.flux.postprocessingchain.sitetemplate import write_site_from_data
        folder = self._folder('ready')
        shutil.copy(self.example, folder / 'data')
        old = os.getcwd()
        os.chdir(self.tmp)  # the pattern is relative to the current folder
        try:
            setup = write_site_from_data('ready', 'ready/data/*.csv')
        finally:
            os.chdir(old)
        self.assertEqual([p.name for p in setup.paths],
                         ['CH-AWS.toml', 'decisions.toml', 'README.md'])
        text = setup.paths[0].read_text(encoding='utf-8')
        raw = tomllib.loads(text)
        self.assertEqual(raw['site']['id'], 'CH-AWS')
        self.assertAlmostEqual(raw['site']['lat'], 46.583056, places=3)
        self.assertAlmostEqual(raw['site']['lon'], 9.790639, places=3)
        self.assertEqual(raw['site']['utc_offset'], 1)
        self.assertEqual(raw['input'], {'files': ['data/*.csv'], 'decisions': 'decisions.toml',
                                        'filetype': 'EDDYPRO-FLUXNET-CSV-30MIN'})
        self.assertEqual(raw['roles'], {
            'convention': 'fluxnet', 'ta': 'TA_1_1_1', 'ta_f': 'TA_1_1_1', 'sw_in': 'SW_IN_1_1_1',
            'sw_in_f': 'SW_IN_1_1_1', 'vpd': 'VPD_EP', 'vpd_f': 'VPD_EP'})
        no_filter = {'ustar_thresholds': [0], 'ustar_labels': ['CUT_NONE']}
        self.assertEqual(raw['flux'], {'FC': {'preset': 'diive'}, 'LE': no_filter, 'H': no_filter})
        self.assertIn('lat = 46.5831  # from BADM_LOCATION_LAT', text)
        self.assertNotIn('MISSING:', text)
        self.assertEqual(setup.missing, ())
        self.assertIn('31 days', ' '.join(setup.notes))
        plan = plan_site(setup.paths[0])
        self.assertTrue(plan.ok, plan.text())

    def test_missing_values_stay_for_the_user(self):
        import math
        import tomllib
        from diive.flux.postprocessingchain.sitetemplate import write_site_from_data
        df = self.df.drop(columns=['SW_IN_1_1_1', 'TA_1_1_1', 'BADM_LOCATION_LAT',
                                   'SLE_SINGLE']).assign(FCH4='0.01', H='-9999')
        folder = self._folder('missing', eddypro_fluxnet=df)
        setup = write_site_from_data(folder, [folder / 'data' / 'eddypro_fluxnet.csv'])
        self.assertEqual(setup.paths[0].name, 'site.toml')
        text = setup.paths[0].read_text(encoding='utf-8')
        raw = tomllib.loads(text)
        self.assertEqual(raw['site']['id'], '')
        self.assertTrue(all(math.isnan(raw['site'][k]) for k in ('lat', 'lon', 'utc_offset')))
        self.assertEqual(raw['input']['files'], ['data/eddypro_fluxnet.csv'])
        self.assertEqual(raw['roles']['ta_f'], 'TA_EP')
        self.assertNotIn('sw_in', raw['roles'])
        self.assertIn('# MISSING: incoming shortwave radiation', text)
        self.assertNotIn('SW_IN_POT', text)  # not a measured column
        self.assertEqual(list(raw['flux']), ['FC', 'LE', 'FCH4'])
        self.assertEqual(raw['flux']['FCH4'],  # the u* thresholds come from FC
                         {'preset': 'diive', 'set_storage_to_zero': True})
        self.assertTrue(raw['flux']['LE']['set_storage_to_zero'])
        self.assertNotIn('set_storage_to_zero', raw['flux']['FC'])
        missing = ' '.join(setup.missing)
        for word in ('site ID', 'UTC offset', 'SW_IN'):
            self.assertIn(word, missing)
        self.assertIn('--until L3.2', ' '.join(setup.notes))

    def test_radiation_from_a_second_file(self):
        from diive.flux.postprocessingchain.site import plan_site
        from diive.flux.postprocessingchain.sitetemplate import write_site_from_data
        folder = self._folder('meteo', **{
            'eddypro_CH-AWS_fluxnet': self.df.drop(columns='SW_IN_1_1_1'),
            'meteo': self.df[['TIMESTAMP_END', 'SW_IN_1_1_1']]})
        setup = write_site_from_data(folder, f"{folder.as_posix()}/data/*.csv")
        self.assertEqual(setup.missing, ())
        plan = plan_site(setup.paths[0])
        self.assertTrue(plan.ok, plan.text())
        self.assertIn('SW_IN_1_1_1', [m.column for m in plan.roles])

    def test_utc_offset_and_units(self):
        import numpy as np
        import pandas as pd
        from diive.flux.postprocessingchain.sitetemplate import _role_lines, _utc_offset
        from diive.variables.radiation import potrad
        idx = pd.date_range('2024-05-01 00:15', periods=48 * 20, freq='30min')
        for offset in (-8, 0, 10):
            df = pd.DataFrame({'SW_IN_POT': potrad(idx, 47.0, 8.0, offset) * 1.02})
            self.assertEqual(_utc_offset(df, 47.0, 8.0)[0], offset)
        # An offset of +5:30 fits +5 h and +6 h equally
        half = potrad(idx - pd.Timedelta('30min'), 20.0, 80.0, 5).to_numpy()
        offset, source = _utc_offset(pd.DataFrame({'SW_IN_POT': half}, index=idx), 20.0, 80.0)
        self.assertIsNone(offset)
        self.assertIn('+5 h', source)
        self.assertIn('+6 h', source)
        ta = pd.Series(np.linspace(5, 25, len(idx)), index=idx)
        vpd = 6.11 * np.exp(17.27 * ta / (ta + 237.3)) * 0.5  # hPa at 50 % humidity
        df = pd.DataFrame({'TA_EP': ta, 'RH_EP': 50.0, 'TA_1_1_1': ta + 273.15,
                           'TA_1_2_1': ta.iloc[5:] + 273.15, 'VPD_1_1_1': vpd * 100})
        gaps = {}
        ta_lines = _role_lines(df, 'ta', gaps)[0]
        self.assertTrue(all('"TA_1_1_1"' in line and '"K"' in line for line in ta_lines), ta_lines)
        self.assertIn('TA_1_2_1', ta_lines[0])
        self.assertIn('"Pa"', _role_lines(df, 'vpd', gaps)[0][0])
        self.assertEqual(gaps, {})
        df['VPD_1_1_1'] = vpd
        self.assertTrue(_role_lines(df, 'vpd', gaps)[0][0].startswith('vpd = "VPD_1_1_1"  #'))

    def test_errors_write_nothing(self):
        from diive.flux.postprocessingchain.sitetemplate import (write_site_from_data,
                                                                 write_site_template)
        folder = self._folder('errors', a=self.df[['TIMESTAMP_START', 'FC']].head(5))
        with self.assertRaisesRegex(FileNotFoundError, 'No file matches'):
            write_site_from_data(folder, str(folder / 'nothing*.csv'))
        with self.assertRaisesRegex(ValueError, 'is a folder'):
            write_site_from_data(folder, folder / 'data')
        with self.assertRaisesRegex(ValueError, 'file type is not known'):
            write_site_from_data(folder, folder / 'data' / 'a.csv')
        full = next(self.example.parent.glob('exampledata_EDDYPRO-FULL-OUTPUT-*.csv'))
        with self.assertRaisesRegex(ValueError, 'full output of EddyPro'):
            write_site_from_data(folder, full)
        self.assertEqual([p.name for p in folder.iterdir()], ['data'])
        decisions = write_site_template(folder)[1]
        decisions.write_text('# mine', encoding='utf-8')
        with self.assertRaises(FileExistsError):
            write_site_from_data(folder, self.example)
        setup = write_site_from_data(folder, self.example, site_id='CH-X', force=True)
        self.assertEqual([p.name for p in setup.paths], ['CH-X.toml', 'README.md'])
        self.assertEqual(decisions.read_text(encoding='utf-8'), '# mine')

    def test_command(self):
        from diive import cli
        from diive.core.utils import console
        folder = self.tmp / 'command'
        with console.console.capture() as shown:
            code = cli.main(['fluxchain', 'setup', str(folder), '--data', str(self.example)])
        self.assertEqual(code, 0)
        self.assertIn('utc_offset = 1  (from SW_IN_POT', shown.get())
        self.assertTrue((folder / 'CH-AWS.toml').is_file())


class TestSettings(unittest.TestCase):
    """diive fluxchain settings: the settings with value, default and meaning."""

    def test_text(self):
        import dataclasses
        import tempfile
        from pathlib import Path
        from diive.flux.postprocessingchain.container import FluxConfig
        from diive.flux.postprocessingchain.siteedit import settings_text
        text = settings_text()
        for f in dataclasses.fields(FluxConfig):
            if f.name != 'fluxcol':
                self.assertIn(f'\n  {f.name} = ', text)
        self.assertLessEqual(max(map(len, text.splitlines())), 100)
        self.assertIn('outlier_sigma_daytime = 5.5  (default)', text)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'site.toml'
            path.write_text('[site]\nid = ""\n[flux.FC]\npreset = "oneflux-1.3.7"\n'
                            'outlier_sigma_daytime = 4\n[flux.LE]\nustar_thresholds = [0]\n',
                            encoding='utf-8')
            text = settings_text(path, 'l3.2')
            self.assertIn('outlier_sigma_daytime = 4  (site file, default 5.5)', text)
            self.assertNotIn('L3.3', text)
            self.assertIn('[flux.LE]', text)
            text = settings_text(path, 'gapfill_main', fluxes=['FC'])
            self.assertIn('gapfill_main = "mds"  (preset, default "xgb")', text)
            self.assertNotIn('[flux.LE]', text)
            with self.assertRaisesRegex(ValueError, r"No \[flux\.\*\] table for \['XX'\].*Valid: FC, LE"):
                settings_text(path, fluxes=['XX'])
            # A name in lower case, and a table without u* lines
            path.write_text('[flux.LE]\npreset = "oneflux-1.3.7"\n', encoding='utf-8')
            text = settings_text(path, 'ustar_thresholds', fluxes=['le'])
            self.assertIn('ustar_thresholds = [0]  (no u* filter for this flux, default not set)', text)
        with self.assertRaisesRegex(ValueError, 'Did you mean .*gapfill_main'):
            settings_text(what='gapfil_main')
        with self.assertRaises(FileNotFoundError):
            settings_text('nothing.toml')

    def test_command(self):
        from diive import cli
        from diive.core.utils import console
        with console.console.capture() as shown:
            self.assertEqual(cli.main(['fluxchain', 'settings', 'L3.2']), 0)
        self.assertIn('outlier_window_length', shown.get())
        self.assertNotIn('gapfill_main', shown.get())
        with console.console.capture():
            self.assertEqual(cli.main(['fluxchain', 'settings', 'nothing.toml']), 1)
            self.assertEqual(cli.main(['fluxchain', 'settings', 'no_such_setting']), 1)


class TestWorkflow(unittest.TestCase):
    """The commands are grouped by workflow, and a site file names its workflow."""

    def setUp(self):
        import tempfile
        from pathlib import Path
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _site(self, workflow_line):
        path = self.tmp / 'CH-X.toml'
        path.write_text(workflow_line + '\n[site]\nid = "CH-X"\nlat = 47.0\nlon = 8.0\n'
                        'utc_offset = 1\n[input]\nfiles = ["*.parquet"]\nfiletype = "PARQUET"\n'
                        '[flux.FC]\nustar_thresholds = [0.1]\nustar_labels = ["CUT_50"]\n',
                        encoding='utf-8')
        return path

    def test_site_file_names_its_workflow(self):
        from diive.flux.postprocessingchain.site import read_site_file, result_folder
        self.assertEqual(read_site_file(self._site('workflow = "fluxchain"')).site_id, 'CH-X')
        self.assertEqual(read_site_file(self._site('')).site_id, 'CH-X')  # without the key
        with self.assertRaisesRegex(ValueError, "workflow = 'meteoscreening'.*fluxchain"):
            read_site_file(self._site('workflow = "meteoscreening"'))
        self.assertEqual(result_folder(self.tmp / 'CH-X.toml').name, 'CH-X_fluxchain.diive')

    def test_command_without_its_group_gives_the_new_command(self):
        from unittest import mock
        from diive import cli
        with mock.patch('diive.core.utils.console.error') as shown:
            self.assertEqual(cli.main(['run', 'CH-X.toml', '--until', 'L2']), 2)
        self.assertIn('Use: diive fluxchain run CH-X.toml --until L2', shown.call_args.args[0])
        with self.assertRaises(SystemExit):
            cli.main(['nogroup'])


if __name__ == '__main__':
    unittest.main()
