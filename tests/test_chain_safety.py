"""Tests that the flux chain commands do not lose user files or saved levels, use the current
decisions, and report input that gives wrong results (L500 to L509)."""
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from test_stepwise_run import SITE, _project_data, _record

DECISION = ('[[decision]]\nvariable = "FC"\naction = "remove"\nstart = "2021-07-01"\n'
            'end = "2021-07-04"\nreason = "test"\n')


def _chain_files(folder):
    return {p.relative_to(folder).as_posix(): p.read_bytes()
            for p in sorted((folder / 'chain').rglob('*')) if p.is_file()}


class _SiteCase(unittest.TestCase):

    def setUp(self):
        from diive.configs.exampledata import DIR_PATH
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        (self.csv,) = Path(DIR_PATH).glob('exampledata_EDDYPRO-FLUXNET-CSV-30MIN_CH-AWS_*.csv')
        self.text = SITE.format(pattern=self.csv.as_posix())

    def _site(self, text=None, name='CH-AWS.toml'):
        path = self.tmp / name
        path.write_text(self.text if text is None else text, encoding='utf-8')
        return path

    def _run(self, out, text=None, **kw):
        from diive.flux.postprocessingchain import run_site
        return run_site(self._site(text), outdir=self.tmp / out, figures=False, **kw)

    def _cli(self, *args):
        """Exit code and console text of a ``diive fluxchain`` command."""
        from diive.cli import main
        from diive.core.utils import console
        with console.console.capture() as capture:
            code = main(['fluxchain', *map(str, args)])
        return code, ' '.join(capture.get().split())


class TestDecisionsFromLevel32(_SiteCase):

    def setUp(self):
        super().setUp()
        self.text = self.text.replace('[input.derived]',
                                      'decisions = "decisions.toml"\n\n[input.derived]')
        self.decisions = self.tmp / 'decisions.toml'
        self.decisions.write_text('', encoding='utf-8')

    def test_new_and_deleted_decision_on_the_flux(self):
        out = self._run('steps.diive', until='L3.3')
        self.decisions.write_text(DECISION, encoding='utf-8')
        self._run('steps.diive', level='L3.2')
        self._run('steps.diive', level='L3.3')  # the saved decisions are the new ones
        full = self._run('full.diive', until='L3.3')
        self.assertEqual(len(_record(full)['decisions']), 1)
        pd.testing.assert_frame_equal(_project_data(out), _project_data(full), check_exact=True)
        self.assertEqual(_record(out), _record(full))
        from diive.flux.postprocessingchain.levelstore import load_levels
        self.assertEqual(len(load_levels(out / 'chain' / 'FC').meta.decisions), 1)
        # and a deleted decision
        self.decisions.write_text('', encoding='utf-8')
        self._run('steps.diive', level='L3.2', until='L3.3')
        full = self._run('full.diive', until='L3.3')
        pd.testing.assert_frame_equal(_project_data(out), _project_data(full), check_exact=True)

    def test_decision_during_step(self):
        asked = []

        def ask(level):
            asked.append(level)
            if asked == ['L2', 'L3.1', 'L3.2']:
                self.decisions.write_text(DECISION, encoding='utf-8')
                return 'r'
            return 'c'

        out = self._run('step.diive', until='L3.2', ask=ask)
        full = self._run('full.diive', until='L3.2')
        pd.testing.assert_frame_equal(_project_data(out), _project_data(full), check_exact=True)

    def test_only_iso_dates(self):
        from diive.preprocessing.decisions import DecisionLog
        log = DecisionLog()
        for start in ('2021-07-03', '2021-07-03 12:30', '2021-07-03T12:30:00',
                      str(pd.Timestamp('2021-07-03 12:30'))):
            log.add('FC', 'remove', start=start, end='2021-07-04', reason='test')
        for start in ('03.07.2021', '3.7.2021', '07/03/2021', '2021-13-01', '2021-07', '1 July 2021'):
            with self.assertRaisesRegex(ValueError, 'not a valid date. Write YYYY-MM-DD'):
                log.add('FC', 'remove', start=start, end='2021-12-31', reason='test')
        self.decisions.write_text(DECISION.replace('2021-07-04', '04.07.2021'), encoding='utf-8')
        code, text = self._cli('check', self._site())
        self.assertEqual(code, 1)
        self.assertIn("'04.07.2021' is not a valid date", text)


class TestUserFiles(_SiteCase):

    def test_result_folder_with_other_files(self):
        folder = self.tmp / 'mine'
        folder.mkdir()
        (folder / 'data.parquet').write_bytes(b'my data')
        (folder / 'chain' / 'FC' / 'L2').mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, 'is not a result folder .*data.parquet'):
            self._run('mine', until='L2')
        self.assertEqual((folder / 'data.parquet').read_bytes(), b'my data')
        self.assertEqual(sorted(p.name for p in folder.iterdir()), ['chain', 'data.parquet'])
        with self.assertRaisesRegex(ValueError, 'is a file'):
            self._run('mine/data.parquet', until='L2')

    def test_input_file_in_the_result_folder(self):
        from diive.flux.postprocessingchain import load_site_input, read_site_file, run_site
        folder = self._run('run.diive', until='L2')
        df, _ = load_site_input(read_site_file(self._site()))
        df.drop(columns='VPD_kPa').to_parquet(folder / 'data.parquet')
        before = (folder / 'data.parquet').read_bytes()
        site = self._site(self.text.replace(self.csv.as_posix(), 'run.diive/data.parquet')
                          .replace('EDDYPRO-FLUXNET-CSV-30MIN', 'PARQUET'))
        with self.assertRaisesRegex(ValueError, r'its own input file\(s\) data.parquet'):
            run_site(site, outdir=folder, until='L2', figures=False)
        self.assertEqual((folder / 'data.parquet').read_bytes(), before)

    def test_other_site_and_locked_file(self):
        self._run('run.diive', until='L2')
        with self.assertRaisesRegex(ValueError, 'results of the site CH-AWS, and .* CH-XYZ'):
            self._run('run.diive', self.text.replace('"CH-AWS"', '"CH-XYZ"'), until='L2')
        files = _chain_files(self.tmp / 'run.diive')
        with mock.patch('diive.flux.postprocessingchain.site._can_replace',
                        lambda path: path.name != 'report.html'):
            with self.assertRaisesRegex(ValueError, 'Cannot write report.html'):
                self._run('run.diive', until='L2')
        self.assertEqual(_chain_files(self.tmp / 'run.diive'), files)

    def test_step_hint(self):
        """The hint after --step has --out and --flux, so it does not go to another result."""
        with (mock.patch('builtins.input', return_value='q'),
              mock.patch('diive.cli._has_terminal', return_value=True)):
            code, text = self._cli('run', self._site(), '--out', self.tmp / 'my run', '--flux', 'FC',
                                   '--step', '--no-figures')
        self.assertEqual(code, 0)
        self.assertRegex(text, r'Continue with: diive fluxchain run \S*CH-AWS\.toml --out "[^"]*my run"'
                               r' --flux FC --level L3\.1 --step')

    def test_setup_keeps_the_decisions(self):
        from diive.flux.postprocessingchain import write_site_template
        site, decisions, _ = write_site_template(self.tmp / 'new')
        site.write_text('changed', encoding='utf-8')
        decisions.write_text(DECISION, encoding='utf-8')
        with self.assertRaisesRegex(FileExistsError, 'keeps decisions.toml'):
            write_site_template(self.tmp / 'new')
        written = write_site_template(self.tmp / 'new', force=True)
        self.assertEqual([p.name for p in written], ['site.toml', 'README.md'])
        self.assertIn('[site]', site.read_text(encoding='utf-8'))
        self.assertEqual(decisions.read_text(encoding='utf-8'), DECISION)


class TestUnfinishedRun(_SiteCase):

    def test_failed_run(self):
        from diive.flux.postprocessingchain.resultview import read_result
        from diive.flux.postprocessingchain.run_chain import run_chain_level
        out = self._run('run.diive', until='L3.3')
        files = _chain_files(out)

        def fail_at(level):
            def func(data, config, lv, **kw):
                if lv == level:
                    raise ValueError('no memory left')
                return run_chain_level(data, config, lv, **kw)
            return mock.patch('diive.flux.postprocessingchain.run_chain.run_chain_level', func)

        # An error in L2 keeps all saved levels
        args = ('run', self._site(), '--out', out, '--until', 'L3.3', '--no-figures', '--fresh')
        with fail_at('L2'):
            self.assertEqual(self._cli(*args)[0], 1)
        self.assertEqual(_chain_files(out), files)

        # A later error: each command says that the last run did not finish
        with fail_at('L3.2'):
            code, text = self._cli(*args)
        self.assertEqual(code, 1)
        self.assertRegex(text, r'no memory left .*continue with: diive fluxchain run .*run\.diive '
                               r'--until L3\.3(?! --fresh)')
        for command in (('summary', out), ('diff', out, out)):
            code, text = self._cli(*command)
            self.assertEqual(code, 0)
            self.assertRegex(text, r'did not finish. It stopped at L3\.2 of FC: no memory left')
        self.assertIn('did not finish', read_result(out).unfinished)

        # The run continues as the message says
        self._run('run.diive', until='L3.3')
        self.assertIsNone(read_result(out).unfinished)
        self.assertNotIn('did not finish', self._cli('summary', out)[1])

    def test_first_run_failed(self):
        text = self.text.replace('ustar_thresholds = [0.1]', 'ustar_thresholds = [9]')
        self.assertNotEqual(text, self.text)
        site, out = self._site(text), self.tmp / 'new.diive'
        code, shown = self._cli('run', site, '--out', out, '--no-figures')
        self.assertEqual(code, 1)
        self.assertIn('no records are left after the u* filter CUT_50', shown)
        code, shown = self._cli('summary', out)
        self.assertEqual(code, 1)
        self.assertIn('There is no report and no data.parquet yet.', shown)
        self._run('new.diive', level='L3.3', until='L4.1')  # with the threshold corrected


class TestCheckFindsWrongInput(_SiteCase):

    ROLES = ('\n[roles]\nconvention = "fluxnet"\nta_f = "TA_1_1_1"\n'
             'sw_in_f = "SW_IN_1_1_1"\nvpd_f = { column = "VPD_EP", unit = "hPa" }\n')

    def setUp(self):
        super().setUp()
        for line in ('gapfill_main = "mds"', 'mds_swin = "SW_IN_1_1_1"', 'mds_ta = "TA_1_1_1"',
                     'mds_vpd = "VPD_kPa"'):
            self.assertIn(line, self.text)
            self.text = self.text.replace(line, '')

    def _plan(self, text=None, **kw):
        from diive.flux.postprocessingchain import plan_site
        return plan_site(self._site(self.text + self.ROLES if text is None else text), **kw)

    def _changed_csv(self, name, flux):
        df = pd.read_csv(self.csv, dtype=str, encoding='utf-8')
        df['FC'] = flux
        df.to_csv(self.tmp / name, index=False)

    def test_ready_with_values(self):
        plan = self._plan()
        self.assertTrue(plan.ok, plan.text())
        self.assertRegex(plan.text(), r'vpd_f = VPD_EP -> VPD_EP_kPa: \S+ to \S+ kPa, 1 missing')
        # The example file has one record without a readable timestamp
        self.assertEqual(len(plan.warnings), 1)
        self.assertIn('1 record(s) removed, because their timestamp cannot be read',
                      plan.warnings[0])
        self.assertIn('Ready to run. Read the WARNING lines first', plan.text())

    def test_missing_drivers(self):
        from diive.flux.postprocessingchain import run_site
        text = self.text + '\n[roles]\nconvention = "fluxnet"\nta_f = "TA_1_1_1"\n'
        plan = self._plan(text)
        (problem,) = plan.fluxes['FC'].problems
        self.assertIn('no incoming radiation (sw_in_f), VPD (vpd_f)', problem)
        self.assertIn('sw_in_f = "SW_IN_1_1_1"', problem)
        self.assertTrue(self._plan(text, until='L3.3').ok)
        with self.assertRaisesRegex(ValueError, 'no incoming radiation'):
            run_site(self._site(text), outdir=self.tmp / 'x.diive')
        self.assertFalse((self.tmp / 'x.diive').exists())
        own = text.replace('[flux.FC]', '[flux.FC]\ngapfilling_features = ["TA_1_1_1"]')
        self.assertTrue(self._plan(own).ok, self._plan(own).text())

    def test_flux_without_values(self):
        self._changed_csv('empty.csv', '-9999')
        plan = self._plan((self.text + self.ROLES).replace(self.csv.as_posix(), 'empty.csv'))
        self.assertIn('the flux column FC has no values.', plan.fluxes['FC'].problems)

    def test_wrong_place_and_offset(self):
        text = self.text + self.ROLES
        lat, lon = 'lat = 46.583056', 'lon = 9.790639'
        self.assertIn(lat, text)
        self.assertIn(lon, text)
        plan = self._plan(text.replace(lat, 'lat = 9.790639').replace(lon, 'lon = 46.583056'))
        found = '\n'.join(plan.warnings)
        self.assertIn('[site] lat = 9.79064, but the input files have 46.5831', found)
        self.assertIn('Check lat, lon and utc_offset', found)
        plan = self._plan(text.replace('utc_offset = 1', 'utc_offset = -5'))
        self.assertIn('Check lat, lon and utc_offset', '\n'.join(plan.warnings))

    def test_overlapping_files(self):
        self._changed_csv('b.csv', '55')
        shutil.copyfile(self.csv, self.tmp / 'a.csv')
        shutil.copyfile(self.csv, self.tmp / 'c.csv')
        both = (self.text + self.ROLES).replace(f'"{self.csv.as_posix()}"', '"a.csv", "b.csv"')
        self.assertIn('b.csv', both)
        found = '\n'.join(self._plan(both).warnings)
        self.assertRegex(found, r'b\.csv: \d+ of its records are also in an earlier file, with other')
        same = '\n'.join(self._plan(both.replace('b.csv', 'c.csv')).warnings)
        self.assertNotIn('earlier file', same)

    def test_one_column_for_two_roles(self):
        """VPD in hPa for the roles vpd and vpd_f."""
        from diive.flux.postprocessingchain.roles import Roles, add_role_columns, role_links
        text = self.text + self.ROLES + 'vpd = { column = "VPD_EP", unit = "hPa" }\n'
        self.assertTrue(self._plan(text).ok, self._plan(text).text())
        df = pd.DataFrame({'V': [10.0, 20.0]})
        matched = Roles().set(vpd=('V', 'hPa'), vpd_f=('V', 'hPa')).resolve(df.columns)
        self.assertEqual(add_role_columns(df, matched)['V_kPa'].tolist(), [1.0, 2.0])
        self.assertEqual(len(role_links(matched)['V']), 1)
        other = Roles().set(vpd=('V', 'hPa'), vpd_f=('V', 'Pa')).resolve(df.columns)
        with self.assertRaisesRegex(ValueError, 'already in the data'):
            add_role_columns(df, other)

    def test_folder_as_site_file(self):
        site = self._site()
        code, text = self._cli('check', self.tmp)
        self.assertEqual(code, 1)
        self.assertRegex(text, 'is a folder. Give the site file .*CH-AWS.toml')
        out = self._run('run.diive', self.text + self.ROLES, until='L2')
        code, text = self._cli('run', out)
        self.assertEqual(code, 1)
        self.assertRegex(text, 'is a result folder. Give the site file .*CH-AWS.toml')
        code, text = self._cli('check', site.with_name('nothing.toml'))
        self.assertEqual(code, 1)
        self.assertIn('Site file not found', text)


if __name__ == '__main__':
    unittest.main()
