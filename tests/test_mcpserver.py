"""Tests for the local MCP server for AI assistants (#470)."""
import asyncio
import dataclasses
import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

HAS_MCP = importlib.util.find_spec('mcp') is not None
FILETYPE = 'EDDYPRO-FLUXNET-CSV-30MIN'


def _example_csv() -> str:
    from diive.configs.exampledata import DIR_PATH
    return str(next(Path(DIR_PATH).glob(f'exampledata_{FILETYPE}_CH-AWS_*.csv')))


SITE = """
[site]
id = "CH-AWS"
lat = 46.583056
lon = 9.790639
utc_offset = 1

[input]
files = ["{pattern}"]
filetype = "EDDYPRO-FLUXNET-CSV-30MIN"

[flux.FC]
ustar_thresholds = [0.1]
ustar_labels = ["CUT_50"]
gapfill_main = "mds"
mds_swin = "SW_IN_1_1_1"
mds_ta = "TA_1_1_1"
mds_vpd = "VPD_kPa"
"""


class TestTools(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _site(self, extra=''):
        path = self.tmp / 'CH-AWS.toml'
        path.write_text(SITE.format(pattern=Path(_example_csv()).as_posix()) + extra,
                        encoding='utf-8')
        return str(path)

    def test_filetypes_and_inspect(self):
        from diive.mcpserver import inspect_file, list_filetypes
        types = list_filetypes()
        self.assertEqual(types[0], 'PARQUET')
        self.assertIn(FILETYPE, types)
        info = inspect_file(_example_csv(), FILETYPE)
        self.assertEqual((info['records'], info['time_resolution']), (1488, '30min'))
        self.assertIn('FC', info['flux_columns'])
        self.assertEqual(info['roles']['ta'], {'column': 'TA_1_1_1', 'unit': 'degC'})
        self.assertEqual(info['roles']['ustar'], {'column': 'USTAR', 'unit': 'm s-1'})
        with self.assertRaisesRegex(ValueError, 'filetype is needed'):
            inspect_file(_example_csv())
        with self.assertRaisesRegex(ValueError, "Unknown filetype 'X'"):
            inspect_file(_example_csv(), 'X')
        with self.assertRaises(FileNotFoundError):
            inspect_file(str(self.tmp / 'nope.csv'), FILETYPE)

    def test_inspect_parquet_ambiguous_roles(self):
        from diive.mcpserver import inspect_file
        ix = pd.date_range('2021-07-01 00:15', periods=96, freq='30min', name='TIMESTAMP_MIDDLE')
        df = pd.DataFrame({'FC': 1.0, 'TA_1_1_1': 20.0, 'TA_1_2_1': 21.0, 'VPD_F': 5.0},
                          index=ix)
        path = self.tmp / 'data.parquet'
        df.to_parquet(path)
        info = inspect_file(str(path))
        self.assertEqual(info['roles_ambiguous'], {'ta': ['TA_1_1_1', 'TA_1_2_1']})
        self.assertEqual(info['roles']['vpd_f'], {'column': 'VPD_F', 'unit': 'hPa'})
        self.assertNotIn('ta', info['roles'])

    def test_config_fields(self):
        from diive.flux.postprocessingchain import FluxConfig
        from diive.mcpserver import config_fields
        cf = config_fields()
        names = [f.name for f in dataclasses.fields(FluxConfig)]
        self.assertEqual(list(cf['flux_table_fields']), names)
        self.assertEqual(cf['flux_table_fields']['gapfill_main']['default'], 'xgb')
        self.assertTrue(cf['flux_table_fields']['mds_vpd']['description'].startswith('VPD column'))
        documented = [n for n, f in cf['flux_table_fields'].items() if f['description']]
        self.assertGreater(len(documented), 0.9 * len(names))
        self.assertIn('oneflux-1.3.7', cf['presets'])
        self.assertIn('[flux.FC]', cf['site_file_format'])

    def test_setup_site(self):
        from diive.mcpserver import check_site_file, setup_site
        out = setup_site(str(self.tmp / 'new'), site_id='CH-XYZ')
        self.assertEqual(out['site_file'], str(self.tmp / 'new' / 'CH-XYZ.toml'))
        self.assertEqual([Path(f).name for f in out['files']],
                         ['CH-XYZ.toml', 'decisions.toml', 'README.md'])
        self.assertTrue(all(Path(f).is_file() for f in out['files']))
        self.assertIn('check_site_file', out['next_steps'])
        with self.assertRaisesRegex(ValueError, r'fill in or correct(.|\n)*\[site\] lat = nan'):
            check_site_file(out['site_file'])  # the check names the empty placeholders
        with self.assertRaises(FileExistsError):
            setup_site(str(self.tmp / 'new'), site_id='CH-XYZ')
        self.assertEqual(len(setup_site(str(self.tmp / 'new'), site_id='CH-XYZ',
                                        force=True)['files']), 2)  # keeps decisions.toml
        with self.assertRaisesRegex(ValueError, 'full path'):
            setup_site('relative/folder')

    def test_plan_run_read_diff(self):
        from diive.mcpserver import diff_runs, check_site_file, read_results, run_site_file
        site = self._site('\n[input.derived]\nVPD_kPa = { from = "VPD_EP", factor = 0.1 }\n')
        plan = check_site_file(site)
        self.assertTrue(plan['ok'], plan['plan'])
        self.assertIn('L4.1: gap-filling MDS (diive) (main)', plan['plan'])
        self.assertTrue(check_site_file(site, fluxes=['FC'], until='L3.3')['ok'])
        bad = check_site_file(self._site())  # no VPD_kPa column
        self.assertFalse(bad['ok'])
        self.assertIn('VPD_kPa', bad['plan'])
        site = self._site('\n[input.derived]\nVPD_kPa = { from = "VPD_EP", factor = 0.1 }\n')
        result = run_site_file(site, until='L3.3')
        folder = result['folder']
        fc = result['fluxes']['FC']
        self.assertEqual(fc['levels'], ['L2', 'L3.1', 'L3.2', 'L3.3'])
        self.assertEqual(fc['ustar_thresholds'], {'CUT_50': 0.1})
        self.assertIn('u* threshold', fc['methods'])
        self.assertEqual(read_results(folder), {'fluxes': result['fluxes']})
        self.assertEqual(diff_runs(folder, folder), 'No changes.')
        with self.assertRaisesRegex(FileNotFoundError, 'No record.json'):
            read_results(str(self.tmp))

    def test_levels_and_summary(self):
        from diive.flux.postprocessingchain.stepwise import StaleResultError
        from diive.mcpserver import run_site_file, run_site_levels, summarize_levels
        site = self._site('\n[input.derived]\nVPD_kPa = { from = "VPD_EP", factor = 0.1 }\n')
        with self.assertRaisesRegex(StaleResultError, 'no saved result of L3.1.*run_site_levels'):
            run_site_levels(site, 'L3.2')  # nothing saved yet
        folder = run_site_file(site, until='L3.1')['folder']
        summary = summarize_levels(folder)
        self.assertEqual(list(summary['fluxes']['FC']), ['L2', 'L3.1'])
        self.assertIn('Summary per level: FC', summary['text'])
        self.assertEqual(summarize_levels(folder, fluxes=['FC']), summary)
        with self.assertRaisesRegex(ValueError, "No record for flux \\['LE'\\]"):
            summarize_levels(folder, fluxes=['LE'])
        out = run_site_levels(site, 'L3.2', until='L3.3')
        self.assertEqual(out['folder'], folder)
        self.assertEqual(list(out['levels']['FC']), ['L3.2', 'L3.3'])
        self.assertIn('L3.3', out['text'])
        self.assertNotIn('L2 ', out['text'])
        self.assertEqual(list(summarize_levels(folder)['fluxes']['FC']),
                         ['L2', 'L3.1', 'L3.2', 'L3.3'])
        self.assertEqual(list(run_site_levels(site, 'L3.3')['levels']['FC']), ['L3.3'])
        Path(site).write_text(Path(site).read_text(encoding='utf-8').replace(
            'ustar_thresholds = [0.1]', 'ustar_thresholds = [0.2]'), encoding='utf-8')
        with self.assertRaisesRegex(StaleResultError, 'L3.3'):
            run_site_levels(site, 'L4.1')  # the u* threshold of L3.3 changed

    def test_import_stays_light(self):
        code = "import sys, diive.mcpserver; print('mcp' in sys.modules)"
        out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True,
                             check=True)
        self.assertEqual(out.stdout.strip(), 'False')


@unittest.skipUnless(HAS_MCP, 'needs the mcp extra')
class TestServer(unittest.TestCase):

    def test_tools_and_errors(self):
        from mcp.server.mcpserver.exceptions import ToolError
        from diive.mcpserver import TOOLS, build_server
        server = build_server()
        tools = asyncio.run(server.list_tools())
        self.assertEqual([t.name for t in tools], [f.__name__ for f in TOOLS])
        self.assertTrue(all(t.description for t in tools))
        result = asyncio.run(server.call_tool('list_filetypes', {}))
        self.assertFalse(result.is_error)
        self.assertEqual(result.content[0].text, 'PARQUET')
        with self.assertRaisesRegex(ToolError, "FileNotFoundError: No record.json in 'nope'"):
            asyncio.run(server.call_tool('read_results', {'folder': 'nope'}))
        with self.assertRaisesRegex(ToolError, "ValueError: folder must be a full path"):
            asyncio.run(server.call_tool('setup_site', {'folder': 'x'}))


if __name__ == '__main__':
    unittest.main()
