"""Tests of the messages and the input that the flux chain commands accept: TOML errors with
the line, suggested names, missing settings as lines of the site file, all problems at once,
records per input file, short forms of levels and fluxes, and fluxes without a u* filter."""
import codecs
import json
import unittest
from unittest import mock

import pandas as pd

from test_chain_safety import DECISION, _SiteCase
from test_stepwise_run import _project_data, _record

ROLES = ('\n[roles]\nconvention = "fluxnet"\nta_f = "TA_1_1_1"\nsw_in_f = "SW_IN_1_1_1"\n'
         'vpd_f = { column = "VPD_EP", unit = "hPa" }\n')


class TestTomlFiles(_SiteCase):

    def _error(self, old, new, text=None):
        from diive.core.io.tomlfile import TomlError
        from diive.flux.postprocessingchain import read_site_file
        text = self.text if text is None else text
        self.assertIn(old, text)
        with self.assertRaises(TomlError) as cm:
            read_site_file(self._site(text.replace(old, new, 1)))
        return str(cm.exception)

    def test_line_and_hint(self):
        number = self.text.split('\n').index('id = "CH-AWS"') + 1
        text = self._error('id = "CH-AWS"', 'id = CH-AWS')
        self.assertIn(f'CH-AWS.toml: line {number} is not valid TOML', text)
        self.assertIn(f'    {number} | id = CH-AWS\n', text)
        self.assertIn('Text needs quotes: "CH-AWS"', text)
        for old, new, hint in (
                ('id = "CH-AWS"', 'id = "CH-AWS', 'quote at the start or at the end'),
                ('lat = 46.583056', 'lat = 46,583056', 'with a point: 46.583056'),
                ('factor = 0.1', 'factor = 0,1', 'with a point: 0.1'),
                (f'"{self.csv.as_posix()}"', r'"C:\Users\x\*.csv"', 'Write a path with /'),
                ('["CUT_50"]', '[CUT_50]', 'Text needs quotes: "CUT_50"'),
                ('gapfill_rf = false', 'gapfill_rf = False', 'in lower case')):
            with self.subTest(new):
                self.assertIn(hint, self._error(old, new))

    def test_backslash_that_is_valid_toml(self):
        from diive.flux.postprocessingchain import read_site_file
        text = self.text.replace(self.csv.as_posix(), r'data\temp\new.csv')
        self.assertIn(r'\temp', text)
        with self.assertRaisesRegex(ValueError, r'\[input\] files: a backslash'):
            read_site_file(self._site(text.replace(r'data\temp', r'\temp')))

    def test_decision_file(self):
        from diive.preprocessing.decisions import DecisionLog
        path = self.tmp / 'decisions.toml'
        one = DECISION.replace('[[decision]]', '[decision]')
        for text, line in ((one, 1), (DECISION + one, 7), (one + one, 7)):
            path.write_text(text, encoding='utf-8')
            with self.assertRaisesRegex(ValueError, rf'decisions\.toml: line {line}(.|\n)*'
                                                    r'\[\[decision\]\] with two brackets'):
                DecisionLog.read(path)
        path.write_text(DECISION.replace('"test"', 'test it'), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Text needs quotes: "test it"'):
            DecisionLog.read(path)

    def test_byte_order_mark(self):
        """A file with a byte order mark is read, and an edit keeps the mark."""
        from diive.flux.postprocessingchain import read_site_file
        from diive.flux.postprocessingchain.site import set_decision_file, set_flux_settings
        from diive.flux.postprocessingchain.siteedit import (read_site_text, save_site_text,
                                                              site_files)
        from diive.preprocessing.decisions import DecisionLog, add_decision, remove_decision
        decisions = self.tmp / 'decisions.toml'
        decisions.write_bytes(codecs.BOM_UTF8 + DECISION.encode('utf-8'))
        site = self.tmp / 'CH-AWS.toml'
        # The first line is a table header, so the mark is in front of it
        site.write_bytes(codecs.BOM_UTF8 + self.text.lstrip().encode('utf-8'))

        def bom(path):
            data = path.read_bytes()
            return data.startswith(codecs.BOM_UTF8) and data.count(codecs.BOM_UTF8) == 1

        self.assertEqual(read_site_file(site).site_id, 'CH-AWS')
        self.assertEqual(site_files(self.tmp), [site])
        set_flux_settings(site, 'FC', {'ustar_thresholds': [0.2]})
        self.assertTrue(bom(site))
        set_decision_file(site, decisions)
        self.assertTrue(bom(site))
        text = read_site_text(site)
        self.assertTrue(text.startswith('[site]'))
        save_site_text(site, text.replace('"CH-AWS"', '"CH-X"'))
        self.assertTrue(bom(site))
        found = read_site_file(site)
        self.assertEqual((found.site_id, found.fluxes['FC'].config.ustar_thresholds),
                         ('CH-X', [0.2]))

        self.assertEqual(len(DecisionLog.read(decisions).decisions), 1)
        add_decision(decisions, 'LE', 'remove', '2021-07-05', '2021-07-06', 'test')
        self.assertTrue(bom(decisions))
        self.assertEqual(len(remove_decision(decisions, 0).decisions), 1)
        self.assertTrue(bom(decisions))

    def test_not_utf8(self):
        from diive.flux.postprocessingchain import read_site_file
        site = self.tmp / 'CH-AWS.toml'
        site.write_bytes(self.text.encode('utf-16'))
        with self.assertRaisesRegex(ValueError, 'not saved as UTF-8'):
            read_site_file(site)


class TestSuggestions(_SiteCase):

    def test_did_you_mean(self):
        from diive.core.utils.names import did_you_mean
        columns = ['TAU', 'TA_1_1_1', 'SW_IN_1_1_1', *(f'X{i}' for i in range(20))]
        self.assertEqual(did_you_mean('ta_1_1_1', columns), "Did you mean 'TA_1_1_1'?")
        self.assertIn("Did you mean 'TA_1_1_1'", did_you_mean('TA', columns))
        self.assertEqual(did_you_mean('nothing', columns, 'See the file.'), 'See the file.')
        self.assertEqual(did_you_mean('nothing', ['a', 'b']), 'Valid: a, b.')
        self.assertEqual(did_you_mean(['x', 'aple'], ['apple', 'pear']),
                         "For 'aple', did you mean 'apple'? Valid: apple, pear.")

    def test_names_of_the_site_file(self):
        """Each problem of all tables shows at once, with a suggestion."""
        text = (self.text.replace('CSV-30MIN"', 'CSV-30MN"').replace('utc_offset = 1', '')
                .replace('nighttime_threshold', 'nighttime_treshold')
                .replace('mds_ta =', 'mds_t_a =').replace('gapfill_rf = false', 'gapfill_rf = 1')
                + 'preset = "oneflux"\n'
                + '\n[roles]\nta_ff = "X"\nvpd = { column = "V", unit = "hpa" }\n[outputs]\nx = 1\n')
        code, shown = self._cli('check', self._site(text))
        self.assertEqual(code, 1)
        for part in ("unknown key(s) ['outputs']. Did you mean 'output'?",
                     "[site]: missing key(s) ['utc_offset']",
                     "Did you mean 'EDDYPRO-FLUXNET-CSV-30MIN'",
                     "[init]: unknown key(s) ['nighttime_treshold']. Did you mean "
                     "'nighttime_threshold'?",
                     "Unknown role 'ta_ff'. Did you mean 'ta_f'?",
                     "unknown unit 'hpa'. Did you mean 'hPa'?",
                     "[flux.FC]: unknown setting(s) ['mds_t_a']. Did you mean 'mds_ta'",
                     "[flux.FC]: wrong type of value: gapfill_rf = 1 (needs true or false)",
                     "Unknown preset 'oneflux'. Did you mean 'oneflux-1.3.7'?"):
            self.assertIn(' '.join(part.split()), shown)

    def test_columns(self):
        text = (self.text.replace('"TA_1_1_1"', '"TA_1_1"') + '\n[flux.LEE]\n'
                + '\n[roles]\nta = "TA_1_1_X"\nsw_in = "NOTHING"\n')
        problems = self._problems(text)
        self.assertIn("Role 'ta': column 'TA_1_1_X' is not in the data. Did you mean 'TA_1_1_1'",
                      problems['FC'])
        self.assertIn("Role 'sw_in': column 'NOTHING' is not in the data. The data have",
                      problems['FC'])
        problems = self._problems(text[:text.index('[roles]')])
        self.assertIn('the chain needs columns that are not in the input data', problems['FC'])
        self.assertIn("mds_ta='TA_1_1'. Did you mean 'TA_1_1_1'", problems['FC'])
        self.assertRegex(problems['LEE'], r"not found in the data: \['LEE'\]. Did you mean 'LE'")
        self.assertNotIn('FluxConfig', ''.join(problems.values()))
        # The run gives the same text, without the quotes of a KeyError
        code, shown = self._cli('run', self._site(text[:text.index('[flux.LEE]')]),
                                '--out', self.tmp / 'x.diive')
        self.assertEqual(code, 1)
        self.assertIn("FC: the chain needs columns that are not in the input data: - mds_ta="
                      "'TA_1_1'. Did you mean 'TA_1_1_1'", shown)

    def _problems(self, text):
        from diive.flux.postprocessingchain import plan_site
        plan = plan_site(self._site(text))
        return {name: '\n'.join(f.problems) for name, f in plan.fluxes.items()}


class TestMissingSettings(_SiteCase):

    def test_lines_to_add(self):
        """The lines of the message make the site file ready."""
        from diive.flux.postprocessingchain import plan_site, run_site
        text = self.text[:self.text.index('ustar_thresholds')]
        text = (text.replace('[flux.FC]', '[roles]\nconvention = "fluxnet"\n\n[flux.FC]')
                + 'partition_method = "nighttime"\ngapfill_main = "mds"\n')
        (problem,) = plan_site(self._site(text)).fluxes['FC'].problems
        self.assertTrue(problem.startswith('settings are missing.'))
        self.assertNotIn('init_flux_data', problem)
        roles, _, flux = problem.partition('[flux.FC]')
        self.assertIn('under [roles]', roles)
        with self.assertRaisesRegex(ValueError, 'FC: settings are missing'):
            run_site(self._site(text), outdir=self.tmp / 'x.diive')

        def lines(part):
            return ''.join(line.strip() + '\n' for line in part.splitlines() if ' = ' in line
                           and line.startswith('      '))
        text = text.replace('convention = "fluxnet"\n', 'convention = "fluxnet"\n' + lines(roles))
        text += lines(flux) + 'ustar_labels = ["CUT_50"]\n'
        plan = plan_site(self._site(text))
        self.assertTrue(plan.ok, plan.text())

    def test_python_text_stays(self):
        from diive.flux.postprocessingchain import (FluxConfig, init_flux_data, load_site_input,
                                                    prepare_chain, read_site_file)
        df, _ = load_site_input(read_site_file(self._site()))
        data = init_flux_data(df, 'FC', site_lat=46.6, site_lon=9.8, utc_offset=1)
        with self.assertRaisesRegex(ValueError, r'FluxConfig is missing field\(s\)(.|\n)*'
                                                r'init_flux_data\(roles=...\)'):
            prepare_chain(data, FluxConfig(fluxcol='FC'))


class TestRecordsPerFile(_SiteCase):

    def test_records_and_gaps(self):
        from diive.flux.postprocessingchain import plan_site
        df = pd.read_csv(self.csv, dtype=str, encoding='utf-8')
        df.iloc[:500].to_csv(self.tmp / 'a.csv', index=False)
        # 10 and 30 half hours are missing
        df.iloc[[*range(500, 600), *range(610, 700), *range(730, 900)]].to_csv(
            self.tmp / 'b.csv', index=False)
        text = self.text.replace(f'"{self.csv.as_posix()}"', '"a.csv", "*.csv"') + ROLES
        with mock.patch('diive.core.io.filereader.ReadFileType._readfile', autospec=True,
                        side_effect=_readfile()) as read:
            plan = plan_site(self._site(text))
        self.assertEqual(read.call_count, 2)  # each file is read once
        a, b = plan.file_records
        self.assertEqual((a['path'].name, a['records'], a['gaps']), ('a.csv', 499, 1))  # one timestamp cannot be read
        self.assertEqual((b['records'], b['gaps'], b['missing'], b['longest']),
                         (360, 2, 40, pd.Timedelta(hours=15)))
        shown = plan.text()
        self.assertRegex(shown, r'    b\.csv: 360 records, .*, 2 gap\(s\) with 40 missing '
                                r'record\(s\), the longest 15 h')
        self.assertEqual(shown.count('    a.csv: 499 records'), 1)

    def test_parquet_and_many_files(self):
        from diive.core.io.filereader import file_records
        from diive.core.io.files import load_parquet_many
        from diive.flux.postprocessingchain.site import _file_lines
        index = pd.date_range('2024-01-01 00:30', periods=100, freq='30min', name='TIMESTAMP_END')
        df = pd.DataFrame({'A': range(100)}, index=index, dtype=float)
        df.iloc[20:25] = float('nan')
        df.to_parquet(self.tmp / 'a.parquet')
        records = []
        load_parquet_many([self.tmp / 'a.parquet'], records=records)
        self.assertEqual((records[0]['records'], records[0]['gaps'], records[0]['missing']),
                         (95, 1, 5))
        self.assertEqual(file_records(pd.DataFrame(), 'x.csv')['records'], 0)
        full = file_records(df.iloc[:10], 'x.csv')
        lines = _file_lines([full] * 40 + records)
        self.assertEqual(len(lines), 2)
        self.assertIn('a.parquet: 95 records', lines[0])
        self.assertIn('40 file(s) without gaps', lines[1])


def _readfile():
    from diive.core.io.filereader import ReadFileType
    return ReadFileType._readfile


class TestLooserInput(_SiteCase):

    def test_level_and_flux_names(self):
        from diive.cli import _level, _parser
        from diive.flux.postprocessingchain.site import select_fluxes
        for text in ('L3.3', 'l3.3', '3.3'):
            self.assertEqual(_level(text), 'L3.3')
        args = _parser().parse_args(['fluxchain', 'run', 'x.toml', '--level', '3.2', '--until',
                                     'l4.1'])
        self.assertEqual((args.level, args.until), ('L3.2', 'L4.1'))
        with self.assertRaises(SystemExit):
            _parser().parse_args(['fluxchain', 'run', 'x.toml', '--until', '5'])
        names = ['FC', 'LE', 'H']
        self.assertEqual(select_fluxes(None, names), names)
        self.assertEqual(select_fluxes(['fc'], names), ['FC'])
        self.assertEqual(select_fluxes(['H, le', 'LE'], names), ['H', 'LE'])
        self.assertEqual(select_fluxes(['fc'], ['FC', 'fc']), ['fc'])
        with self.assertRaisesRegex(ValueError, r"Unknown flux \['LEE'\]. Did you mean 'LE'"):
            select_fluxes(['FC,LEE'], names)

    def test_site_file_for_the_result_folder(self):
        site = self._site(self.text + '\n[flux.LE]\ngapfill_main = "mds"\nmds_swin = "SW_IN_1_1_1"'
                                      '\nmds_ta = "TA_1_1_1"\nmds_vpd = "VPD_kPa"\n')
        code, shown = self._cli('summary', site)
        self.assertEqual(code, 1)
        self.assertIn('has no result folder CH-AWS_fluxchain.diive yet', shown)
        self.assertEqual(self._cli('run', site, '--until', 'l2', '--flux', 'fc,le',
                                   '--no-figures')[0], 0)
        folder = self.tmp / 'CH-AWS_fluxchain.diive'
        self.assertEqual(list(json.loads((folder / 'record.json').read_text(encoding='utf-8'))),
                         ['FC', 'LE'])
        code, shown = self._cli('summary', site, '--flux', 'le')
        self.assertEqual(code, 0)
        self.assertIn('Summary per level: LE', shown)
        self.assertNotIn('FC (NEE)', shown)
        code, shown = self._cli('diff', site, folder)
        self.assertEqual((code, 'No changes.' in shown), (0, True))
        self.assertEqual(self._cli('export', site, '--flux', 'fc', '--level', '2')[0], 0)
        self.assertTrue((folder / 'chain_FC_L2.csv').is_file())


class TestNoUstarFilter(_SiteCase):
    """A water or heat flux without u* lines has no u* filter, also with a preset."""

    LINES = 'ustar_thresholds = [0]\nustar_labels = ["CUT_NONE"]\n'

    def _text(self, preset, lines='', flux='LE'):
        text = self.text[:self.text.index('[flux.FC]')] + ROLES
        return text + f'\n[flux.{flux}]\n' + (f'preset = "{preset}"\n' if preset else '') + lines

    def test_the_same_as_the_documented_lines(self):
        from diive.flux.postprocessingchain import plan_site, read_site_file
        for preset in (None, 'diive', 'oneflux-1.3.7', 'reddyproc-1.3.4'):
            for flux in ('LE', 'H'):
                with self.subTest(preset=preset, flux=flux):
                    a = read_site_file(self._site(self._text(preset, flux=flux))).fluxes[flux]
                    b = read_site_file(self._site(self._text(preset, self.LINES, flux)))
                    self.assertEqual(a, b.fluxes[flux])
                    self.assertEqual((a.config.ustar_thresholds, a.config.ustar_labels,
                                      a.config.ustar_threshold_type, a.config.ustar_reference),
                                     ([0], ['CUT_NONE'], 'cut', False))
            plan = plan_site(self._site(self._text(preset)))
            self.assertTrue(plan.ok, plan.text())
            self.assertIn('L3.3: no u* filter (CUT_NONE)', plan.text())
            self.assertNotIn('ustar_', plan.text())

    def test_other_fluxes_and_own_lines(self):
        """CO2, CH4 and N2O, and a table with its own u* lines, stay as they are."""
        from diive.flux.postprocessingchain import FluxConfig
        from diive.flux.postprocessingchain.presets import (PRESETS, apply_preset, preset_overrides,
                                                             with_ustar_lines)
        for flux in ('FC', 'FCH4', 'FN2O', 'my_flux'):
            self.assertEqual(with_ustar_lines(flux, {'preset': 'diive'}), {'preset': 'diive'})
        own = {'ustar_detection_mode': 'bootstrap'}
        self.assertEqual(with_ustar_lines('LE', own), own)
        for name, preset in PRESETS.items():
            for thresholds in ([0], [0.1]):
                config = FluxConfig(fluxcol='FC', ustar_thresholds=thresholds)
                self.assertEqual({**dict(preset.fields), 'ustar_detection_mode': 'constant'},
                                 {f: getattr(apply_preset(config, name), f) for f in preset.fields})
            # Thresholds per year of LE still get the VUT of the preset
            per_year = FluxConfig(fluxcol='LE', ustar_thresholds={2021: {50: 0}})
            self.assertIn('ustar_threshold_type', preset_overrides(per_year, name))

    def test_run_with_the_oneflux_preset(self):
        from diive.flux.postprocessingchain import run_site
        folders = [run_site(self._site(self._text('oneflux-1.3.7', lines)), figures=False,
                            outdir=self.tmp / name)
                   for name, lines in (('a.diive', ''), ('b.diive', self.LINES))]
        a, b = map(_project_data, folders)
        pd.testing.assert_frame_equal(a, b, check_exact=True)
        record = _record(folders[0], 'LE')
        self.assertEqual(record['records']['L3.3'], {'CUT_NONE': record['records']['L3.2']})
        self.assertEqual(record['gapfilling']['mds']['mode'], 'oneflux')


if __name__ == '__main__':
    unittest.main()
