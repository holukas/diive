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
