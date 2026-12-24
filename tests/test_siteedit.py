"""Tests of diive.flux.postprocessingchain.siteedit: edit and check a site file
for the site setup of the run viewer."""
import tomllib
import unittest
from pathlib import Path


def _aws_pattern() -> str:
    from diive.configs.exampledata import DIR_PATH
    return (Path(DIR_PATH) / 'exampledata_EDDYPRO-FLUXNET-CSV-30MIN_CH-AWS_*.csv').as_posix()


class TestSetValues(unittest.TestCase):
    """set_values, add_flux and remove_flux keep comments and key order."""

    TEXT = ('# head\n'
            'workflow = "fluxchain"\n'
            '\n'
            '[site]\n'
            '# the ID\n'
            'id = ""\n'
            'lat = nan  # required\n'
            'lon = nan\n'
            '\n'
            '[input]\n'
            'files = [\n'
            '    "a.csv",\n'
            '    "b.csv",\n'
            ']\n'
            'filetype = "PARQUET"\n'
            '\n'
            '# One table per flux\n'
            '[flux.FC]\n'
            'preset = "diive"\n'
            '# gapfill_mds = true\n')

    def test_replace_keeps_comments_and_order(self):
        from diive.flux.postprocessingchain.siteedit import set_values
        text = set_values(self.TEXT, 'site', {'id': 'CH-AWS', 'lat': 46.5, 'utc_offset': 1})
        raw = tomllib.loads(text)
        self.assertEqual(raw['site'], {'id': 'CH-AWS', 'lat': 46.5, 'lon': raw['site']['lon'],
                                       'utc_offset': 1})
        self.assertIn('lat = 46.5  # required\n', text)  # comment at the end of the line stays
        self.assertIn('# the ID\nid = "CH-AWS"\n', text)
        # The new key goes after the last key of the table
        self.assertIn('lon = nan\nutc_offset = 1\n\n[input]', text)
        self.assertTrue(text.startswith('# head\n'))

    def test_multiline_value(self):
        from diive.flux.postprocessingchain.siteedit import set_values
        text = set_values(self.TEXT, 'input', {'files': ['c.csv']})
        self.assertIn('files = ["c.csv"]\nfiletype = "PARQUET"', text)
        self.assertNotIn('a.csv', text)
        self.assertEqual(tomllib.loads(text)['input']['files'], ['c.csv'])

    def test_source_tables(self):
        from diive.flux.postprocessingchain.siteedit import set_source
        text = self.TEXT.replace('# One table', '[[input.source]]\nfiles = ["m.csv"]\n'
                                 'timestamp_is = ""  # MISSING: write "start" or "end"\n\n'
                                 '[[input.source]]\nfiles = ["n.csv"]  # second\n\n# One table')
        new = set_source(text, 0, {'timestamp_is': 'end', 'columns': ['TA']})
        self.assertIn('timestamp_is = "end"\ncolumns = ["TA"]\n\n[[input.source]]', new)
        new = set_source(new, 1, {'files': ['o.csv']})
        self.assertIn('files = ["o.csv"]  # second\n\n# One table per flux\n[flux.FC]', new)
        self.assertEqual([s['files'] for s in tomllib.loads(new)['input']['source']],
                         [['m.csv'], ['o.csv']])
        with self.assertRaisesRegex(ValueError, 'no .* table 3'):
            set_source(text, 2, {'columns': None})

    def test_remove_key_and_flux_table(self):
        from diive.flux.postprocessingchain.siteedit import set_values
        text = set_values(self.TEXT, 'flux.FC', {'preset': None, 'gapfill_mds': True})
        raw = tomllib.loads(text)
        self.assertEqual(raw['flux']['FC'], {'gapfill_mds': True})
        self.assertIn('# gapfill_mds = true', text)  # the comment stays

    def test_missing_table_is_added_before_the_fluxes(self):
        from diive.flux.postprocessingchain.siteedit import set_values
        text = set_values(self.TEXT, 'roles', {'convention': 'fluxnet', 'ta_f': 'TA_1_1_1'})
        raw = tomllib.loads(text)
        self.assertEqual(raw['roles'], {'convention': 'fluxnet', 'ta_f': 'TA_1_1_1'})
        self.assertLess(text.index('[roles]'), text.index('# One table per flux'))
        text = set_values(text, 'flux.LE', {'set_storage_to_zero': True})
        self.assertTrue(text.rstrip().endswith('[flux.LE]\nset_storage_to_zero = true'))
        # Removing a key of a missing table changes nothing
        self.assertEqual(set_values(text, 'init', {'nighttime_threshold': None}), text)

    def test_key_defined_as_table(self):
        from diive.flux.postprocessingchain.siteedit import set_values
        text = self.TEXT + '[flux.FC.level2_test_settings]\nssitc = {apply = true}\n'
        with self.assertRaisesRegex(ValueError, 'is a table'):
            set_values(text, 'flux.FC', {'level2_test_settings': {}})

    def test_add_and_remove_flux(self):
        from diive.flux.postprocessingchain.siteedit import add_flux, remove_flux
        text = add_flux(self.TEXT, 'LE', preset='diive')
        self.assertEqual(tomllib.loads(text)['flux']['LE'], {'preset': 'diive'})
        with self.assertRaisesRegex(ValueError, 'already'):
            add_flux(text, 'LE')
        with self.assertRaisesRegex(ValueError, 'Unknown preset'):
            add_flux(text, 'H', preset='nope')
        text = remove_flux(text, 'FC')
        raw = tomllib.loads(text)
        self.assertEqual(list(raw['flux']), ['LE'])
        self.assertNotIn('# One table per flux', text)
        self.assertIn('[input]', text)
        with self.assertRaises(ValueError):
            remove_flux(text, 'FC')

    def test_save_keeps_line_ends(self):
        import tempfile
        from diive.flux.postprocessingchain.siteedit import read_site_text, save_site_text
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'x.toml'
            path.write_bytes(self.TEXT.replace('\n', '\r\n').encode('utf-8'))
            text = read_site_text(path)
            self.assertNotIn('\r', text)
            save_site_text(path, text.replace('id = ""', 'id = "X"'))
            self.assertIn(b'id = "X"\r\n', path.read_bytes())
            with self.assertRaises(ValueError):
                save_site_text(path, 'id = ')
            self.assertIn(b'id = "X"', path.read_bytes())


class TestRolesAndFields(unittest.TestCase):

    def test_role_rows(self):
        from diive.flux.postprocessingchain.siteedit import role_rows
        columns = ['USTAR', 'TA_1_1_1', 'TA_1_2_1', 'SW_IN_1_1_1', 'VPD_EP']
        rows = {r.role: r for r in role_rows(
            {'convention': 'fluxnet', 'sw_in_f': 'SW_IN_1_1_1',
             'vpd_f': {'column': 'VPD_EP', 'unit': 'hPa'}, 'vpd': False}, columns)}
        self.assertEqual(rows['ustar'].found, 'USTAR')
        self.assertEqual(rows['ustar'].column, '')
        self.assertIn('matches 2 columns', rows['ta'].problem)  # TA_1_1_1 and TA_1_2_1
        self.assertEqual(rows['sw_in_f'].found, 'SW_IN_1_1_1')
        self.assertEqual((rows['vpd_f'].column, rows['vpd_f'].unit), ('VPD_EP', 'hPa'))
        self.assertIsNone(rows['vpd'].column)
        self.assertEqual(rows['vpd'].found, '')
        self.assertEqual(rows['ta_f'].convention_name, 'TA_F')
        rows = {r.role: r for r in role_rows({'ta_f': 'XX'}, columns)}
        self.assertIn("'XX' is not in the data", rows['ta_f'].problem)
        self.assertEqual(rows['ta_f'].default_unit, 'degC')
        self.assertEqual(role_rows(None)[0].found, '')  # without columns: not matched

    def test_role_value(self):
        from diive.flux.postprocessingchain.siteedit import role_value
        self.assertIsNone(role_value('ta_f', '', None, 'fluxnet'))
        self.assertEqual(role_value('ta_f', 'TA_1_1_1', 'degC', 'fluxnet'), 'TA_1_1_1')
        self.assertEqual(role_value('ta_f', 'T', 'K', 'fluxnet'), {'column': 'T', 'unit': 'K'})
        self.assertEqual(role_value('vpd_f', 'VPD_EP', 'hPa', 'fluxnet'), 'VPD_EP')
        self.assertEqual(role_value('vpd_f', 'VPD_EP', 'hPa', None),
                         {'column': 'VPD_EP', 'unit': 'hPa'})
        self.assertIs(role_value('vpd', False, None, 'fluxnet'), False)
        self.assertIsNone(role_value('vpd', False, None, None))

    def test_flux_rows(self):
        from diive.flux.postprocessingchain.run_chain import config_fields_by_level
        from diive.flux.postprocessingchain.siteedit import flux_rows
        rows = {r.name: r for r in flux_rows('FC', {'preset': 'oneflux-1.3.7',
                                                     'ustar_threshold_type': 'cut',
                                                     'outlier_sigma_daytime': 4.0})}
        self.assertNotIn('fluxcol', rows)
        expected = sum(len(f) for f in config_fields_by_level().values()) - 1
        self.assertEqual(len(rows), expected)
        r = rows['ustar_threshold_type']
        self.assertEqual((r.level, r.value, r.preset, r.default, r.effective),
                         ('L3.3', 'cut', 'vut', 'cut', 'cut'))
        r = rows['mds_mode']
        self.assertEqual((r.value, r.preset, r.effective), (None, 'oneflux', 'oneflux'))
        self.assertEqual(rows['outlier_sigma_daytime'].effective, 4.0)
        self.assertTrue(rows['mds_mode'].help.endswith('.'))
        # A value that is not valid: the simple rule
        rows = {r.name: r for r in flux_rows('FC', {'outlier_sigma_daytime': 'x'})}
        self.assertEqual(rows['outlier_sigma_daytime'].effective, 'x')


class TestCheckSetup(unittest.TestCase):
    """check_setup connects each problem of diive fluxchain check to its key."""

    def setUp(self):
        import tempfile
        from diive.flux.postprocessingchain.sitetemplate import write_site_template
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.path = write_site_template(self.tmp, site_id='CH-AWS')[0]

    def tearDown(self):
        self._tmp.cleanup()

    def _filled(self) -> str:
        from diive.flux.postprocessingchain.siteedit import read_site_text, set_values
        text = read_site_text(self.path)
        text = set_values(text, 'site', {'lat': 46.583056, 'lon': 9.790639, 'utc_offset': 1})
        return set_values(text, 'input', {'files': [_aws_pattern()]})

    def test_template_problems_have_keys(self):
        from diive.flux.postprocessingchain.siteedit import check_setup, read_site_text, set_values
        text = set_values(read_site_text(self.path), 'site', {'lat': 146.0})
        check = check_setup(self.path, text)
        self.assertFalse(check.ok)
        self.assertEqual({p.key for p in check.problems},
                         {'site.lat', 'site.lon', 'site.utc_offset', 'input.files'})
        self.assertIn('-90 to 90', check.for_key('site.lat')[0])
        self.assertNotIn('check-', check.text)  # no name of the temporary file
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir()),
                         ['CH-AWS.toml', 'README.md', 'decisions.toml'])
        # The file itself is not changed
        self.assertIn('lat = nan', self.path.read_text(encoding='utf-8'))

    def test_flux_and_role_problems(self):
        from diive.flux.postprocessingchain.siteedit import check_setup, set_values
        text = self._filled()
        check = check_setup(self.path, text)
        keys = {p.key for p in check.problems}
        self.assertIn('flux.FC.gapfilling_features', keys)
        self.assertIn('flux.FC.partition_ta_f', keys)
        self.assertIn('roles.ta_f', keys)
        self.assertIn('Input:', check.text)
        text = set_values(text, 'roles', {'ta_f': 'XX'})
        check = check_setup(self.path, text)
        (text_,) = check.for_key('roles.ta_f')
        self.assertIn("Role 'ta_f': column 'XX' is not in the data. The data have", text_)
        text = set_values(text, 'flux.FC', {'foo': 1})
        check = check_setup(self.path, text)
        (problem,) = check.problems
        self.assertEqual(problem.key, 'flux.FC')
        self.assertIn("unknown setting(s) ['foo']", problem.text)
        text = set_values(text, 'input', {'filetype': 'NOPE'})
        self.assertEqual([p.key for p in check_setup(self.path, text).problems],
                         ['input.filetype', 'flux.FC'])
        # A suggested name is not the key of the problem
        text = set_values(text, 'flux.FC', {'foo': None, 'mds_mod': 'diive', 'mds_mode': 5})
        problems = check_setup(self.path, text).problems
        self.assertEqual([p.key for p in problems],
                         ['input.filetype', 'flux.FC', 'flux.FC.mds_mode'])
        self.assertIn("Did you mean 'mds_mode'?", problems[1].text)

    def test_ready_with_roles(self):
        from diive.flux.postprocessingchain.siteedit import check_setup, role_value, set_values
        text = set_values(self._filled(), 'roles', {
            'ta': role_value('ta', 'TA_1_1_1', None, 'fluxnet'),
            'ta_f': role_value('ta_f', 'TA_1_1_1', None, 'fluxnet'),
            'sw_in': 'SW_IN_1_1_1', 'sw_in_f': 'SW_IN_1_1_1',
            'vpd_f': role_value('vpd_f', 'VPD_EP', 'hPa', 'fluxnet')})
        check = check_setup(self.path, text, until='L3.3')
        self.assertTrue(check.ok, check.text)
        self.assertIn('Ready to run.', check.text)

    def test_read_input(self):
        from diive.flux.postprocessingchain.siteedit import read_input, relative_pattern
        preview = read_input(self.path, [_aws_pattern()], 'EDDYPRO-FLUXNET-CSV-30MIN',
                             derived={'VPD_kPa': {'from': 'VPD_EP', 'factor': 0.1}})
        self.assertEqual(len(preview.files), 1)
        self.assertEqual(preview.records, 1488)
        self.assertIn('FC', preview.columns)
        self.assertIn('VPD_kPa', preview.columns)
        self.assertNotIn('SW_IN_POT', preview.columns)  # calculated by the chain
        self.assertIn('1,488 records', preview.text())
        with self.assertRaises(FileNotFoundError):
            read_input(self.path, ['nothing_*.csv'], 'PARQUET')
        with self.assertRaises(ValueError):
            read_input(self.path, [], 'PARQUET')
        self.assertEqual(relative_pattern(self.path, self.tmp / 'data' / 'a.csv'), 'data/a.csv')
        self.assertEqual(relative_pattern(self.path, preview.files[0]),
                         Path(preview.files[0]).resolve().as_posix())

    def test_setup_target(self):
        from diive.flux.postprocessingchain.siteedit import setup_target, site_files
        self.assertEqual(setup_target(None).kind, 'new')
        self.assertEqual(setup_target(self.path).kind, 'site')
        target = setup_target(self.tmp)
        self.assertEqual((target.kind, target.path), ('site', self.path.resolve()))
        self.assertEqual(site_files(self.tmp), [self.path])  # not decisions.toml
        empty = self.tmp / 'empty'
        empty.mkdir()
        self.assertEqual((setup_target(empty).kind, setup_target(empty).path),
                         ('new', empty.resolve()))
        (self.tmp / 'chain' / 'FC').mkdir(parents=True)
        self.assertEqual(setup_target(self.tmp).kind, 'result')
        with self.assertRaises(FileNotFoundError):
            setup_target(self.tmp / 'missing')


if __name__ == '__main__':
    unittest.main()
