"""Tests for diive fluxchain run level by level: saved levels, staleness checks, --level and --step."""
import dataclasses
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from diive.flux.postprocessingchain.levelstore import LEVELS as STORE_LEVELS

SITE = """
[site]
id = "CH-AWS"
lat = 46.583056
lon = 9.790639
utc_offset = 1

[input]
files = ["{pattern}"]
filetype = "EDDYPRO-FLUXNET-CSV-30MIN"

[input.derived]
VPD_kPa = {{ from = "VPD_EP", factor = 0.1 }}

[init]
nighttime_threshold = 20

[flux.FC]
ustar_thresholds = [0.1]
ustar_labels = ["CUT_50"]
gapfill_main = "mds"
gapfill_rf = false
mds_swin = "SW_IN_1_1_1"
mds_ta = "TA_1_1_1"
mds_vpd = "VPD_kPa"
"""

PARTITIONING = ('partition_method = "nighttime"\npartition_ta = "TA_1_1_1"\n'
                'partition_sw_in = "SW_IN_1_1_1"\npartition_ta_f = "TA_1_1_1"\n')

_L4_REASON = "the level store cannot save L4.1 and L4.2 yet"


def _record(folder, flux='FC') -> dict:
    record = json.loads((Path(folder) / 'record.json').read_text(encoding='utf-8'))[flux]
    record.pop('created')
    return record


def _project_data(folder) -> pd.DataFrame:
    from diive.core.io.project import load_project
    return load_project(folder).data


def _steps(folder, flux='FC') -> dict:
    return json.loads((Path(folder) / 'chain' / flux / 'steps.json').read_text(encoding='utf-8'))


class TestConfigFieldsByLevel(unittest.TestCase):

    def test_every_field_in_one_level(self):
        from diive.flux.postprocessingchain import FluxConfig
        from diive.flux.postprocessingchain.run_chain import CHAIN_LEVELS, config_fields_by_level
        by_level = config_fields_by_level()
        self.assertEqual(tuple(by_level), CHAIN_LEVELS)
        listed = [f for fields in by_level.values() for f in fields]
        self.assertEqual(len(listed), len(set(listed)), 'a field is in more than one level')
        self.assertEqual(sorted(listed), sorted(f.name for f in dataclasses.fields(FluxConfig)))
        self.assertIn('fluxcol', by_level['L2'])
        self.assertIn('ustar_reference', by_level['L3.3'])  # earliest level that uses it

    def test_settings_hashes(self):
        from diive.flux.postprocessingchain.stepwise import settings_hashes
        a = {'L2': {'x': 1}, 'L3.1': {'y': 2}, 'L3.2': {'z': 3}}
        b = {'L2': {'x': 1}, 'L3.1': {'y': 5}, 'L3.2': {'z': 3}}
        ha, hb = settings_hashes(a), settings_hashes(b)
        self.assertEqual(ha['L2'], hb['L2'])
        self.assertNotEqual(ha['L3.1'], hb['L3.1'])
        self.assertNotEqual(ha['L3.2'], hb['L3.2'])  # includes the earlier levels
        self.assertEqual(list(settings_hashes({'L2': {}, 'L4.2': {}})), ['L2', 'L4.2'])


class TestStepwiseRun(unittest.TestCase):
    """diive fluxchain run with saved levels, --level and --step (CH-AWS example data)."""

    def setUp(self):
        from diive.configs.exampledata import DIR_PATH
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        (self.csv,) = Path(DIR_PATH).glob('exampledata_EDDYPRO-FLUXNET-CSV-30MIN_CH-AWS_*.csv')
        self.site_text = SITE.format(pattern=self.csv.as_posix())

    def tearDown(self):
        self._tmp.cleanup()

    def _site(self, text=None, name='CH-AWS.toml'):
        path = self.tmp / name
        path.write_text(text if text is not None else self.site_text, encoding='utf-8')
        return path

    def _run(self, out, text=None, **kw):
        from diive.flux.postprocessingchain import run_site
        return run_site(self._site(text), outdir=self.tmp / out, figures=False, **kw)

    def test_full_run_writes_chain(self):
        from diive.core.io.project import DiiveProject, save_project
        from diive.flux.postprocessingchain import (
            init_flux_data,
            load_site_input,
            read_site_file,
            run_chain,
            run_record,
        )
        from diive.flux.postprocessingchain.levelstore import saved_levels
        from diive.flux.postprocessingchain.roles import config_with_roles
        folder = self._run('full.diive')
        chain = folder / 'chain' / 'FC'
        self.assertTrue((chain / 'init.json').is_file())
        saved = saved_levels(chain)
        self.assertEqual(saved[:4], ['L2', 'L3.1', 'L3.2', 'L3.3'])
        steps = _steps(folder)
        self.assertEqual(list(steps['levels']), saved)
        from diive import __version__
        self.assertEqual(steps['diive_version'], __version__)
        self.assertEqual(steps['levels']['L3.2']['settings']['outlier_sigma_daytime'], None)
        self.assertEqual(steps['levels']['L2']['settings']['nighttime_threshold'], 20)

        # The same results as run_chain in one call
        site = read_site_file(self._site())
        df, _ = load_site_input(site)
        data = init_flux_data(df=df, fluxcol='FC', site_lat=site.lat, site_lon=site.lon,
                              utc_offset=site.utc_offset, **site.init)
        config = site.fluxes['FC'].config
        data = run_chain(data, config)
        combined = data.full_df.copy()
        new = [c for c in data.fpc_df.columns if c not in combined.columns]
        combined = pd.concat([combined, data.fpc_df[new]], axis=1)
        save_project(self.tmp / 'ref.diive', DiiveProject(name='CH-AWS', data=combined))
        pd.testing.assert_frame_equal(_project_data(folder), _project_data(self.tmp / 'ref.diive'),
                                      check_exact=True)
        config, _ = config_with_roles(config, data.meta.roles)
        from diive.flux.postprocessingchain.site import _input_format
        ref = run_record(data, config=config, inputs=site.input_paths(),
                         input_format=_input_format(site))
        ref.pop('created')
        self.assertEqual(_record(folder), json.loads(json.dumps(ref)))

    def test_level_by_level_equals_full_run(self):
        full = self._run('full.diive', until='L3.3')
        out = self.tmp / 'steps.diive'
        self._run(out, until='L3.1')
        self.assertEqual(_record(out)['levels'], ['L2', 'L3.1'])
        self._run(out, level='L3.2')
        self.assertEqual(_record(out)['levels'], ['L2', 'L3.1', 'L3.2'])
        self._run(out, level='L3.3')
        pd.testing.assert_frame_equal(_project_data(out), _project_data(full), check_exact=True)
        self.assertEqual(_record(out), _record(full))
        self.assertEqual(list(_steps(out)['levels']), ['L2', 'L3.1', 'L3.2', 'L3.3'])
        self.assertEqual(_steps(out)['levels']['L3.3']['settings_hash'],
                         _steps(full)['levels']['L3.3']['settings_hash'])
        self.assertTrue((out / 'changes.txt').is_file())
        history = [p.name.split('_')[0] for p in (out / 'history').iterdir()]
        self.assertEqual(sorted(history), ['record'] * 2 + ['report'] * 4)  # .html and .md
        # --level with --until runs from LEVEL to UNTIL
        self._run(out, level='L3.2', until='L3.3')
        self.assertEqual(_record(out), _record(full))
        with self.assertRaisesRegex(ValueError, r'The last level \(L3\.1\) is before the first '
                                                r'level \(L3\.2\)'):
            self._run(out, level='L3.2', until='L3.1')

    def test_changed_settings(self):
        from diive.cli import main
        from diive.flux.postprocessingchain.levelstore import saved_levels
        from diive.flux.postprocessingchain.stepwise import StaleResultError
        out = self.tmp / 'run.diive'
        self._run(out, until='L3.3')
        changed = self.site_text + 'outlier_sigma_daytime = 4.0\n'
        msg = (r"FC: Settings of L3\.2 changed since the saved run \(outlier_sigma_daytime\)\. "
               r"Run --level L3\.2 first\.")
        with self.assertRaisesRegex(StaleResultError, msg):
            self._run(out, changed, level='L3.3')
        self.assertEqual(main(['fluxchain', 'run', str(self._site(changed)), '--out', str(out), '--level',
                               'L3.3', '--no-figures']), 1)
        self.assertTrue((out / 'chain' / 'FC' / 'L3.3').is_dir())  # nothing changed
        self._run(out, changed, level='L3.2')
        chain = out / 'chain' / 'FC'
        self.assertFalse((chain / 'L3.3').exists())
        self.assertEqual(saved_levels(chain), ['L2', 'L3.1', 'L3.2'])
        self.assertEqual(_steps(out)['levels']['L3.2']['settings']['outlier_sigma_daytime'], 4.0)
        self.assertEqual(_record(out)['levels'], ['L2', 'L3.1', 'L3.2'])
        self._run(out, changed, level='L3.3')
        self.assertEqual(saved_levels(chain)[:4], ['L2', 'L3.1', 'L3.2', 'L3.3'])
        # An [init] value is a setting of L2
        with self.assertRaisesRegex(StaleResultError, r"Settings of L2 changed since the saved "
                                                      r"run \(nighttime_threshold\)"):
            self._run(out, changed.replace('nighttime_threshold = 20', 'nighttime_threshold = 10'),
                      level='L3.3')
        # No saved level before
        with self.assertRaisesRegex(StaleResultError, r"FC: no saved result of L3\.1\. Run L3\.1 "
                                                      r"first \(diive fluxchain run .*CH-AWS\.toml"
                                                      r" --out .*new\.diive --level L3\.1, or "):
            self._run('new.diive', level='L3.2')

    def test_changed_input_and_version(self):
        from diive.flux.postprocessingchain.stepwise import StaleResultError
        data = self.tmp / 'data'
        data.mkdir()
        csv = data / self.csv.name
        shutil.copyfile(self.csv, csv)
        text = SITE.format(pattern=f'data/{self.csv.name}')
        out = self.tmp / 'run.diive'
        self._run(out, text, until='L3.1')
        # Another diive version made the saved results
        steps_path = out / 'chain' / 'FC' / 'steps.json'
        steps = json.loads(steps_path.read_text(encoding='utf-8'))
        version = steps['diive_version']
        steps['diive_version'] = '0.0.1'
        steps_path.write_text(json.dumps(steps), encoding='utf-8')
        with self.assertRaisesRegex(StaleResultError, re_escape(
                f"made with diive 0.0.1, this is diive {version}. Run again from L2")):
            self._run(out, text, level='L3.2')
        steps['diive_version'] = version
        steps_path.write_text(json.dumps(steps), encoding='utf-8')
        self._run(out, text, level='L3.2')
        # One value of the input file changed
        lines = csv.read_text(encoding='utf-8').splitlines(keepends=True)
        header = lines[0].strip().split(',')
        row = lines[-1].rstrip('\r\n').split(',')
        row[header.index('TAU')] = '-0.5'
        lines[-1] = ','.join(row) + '\n'
        csv.write_text(''.join(lines), encoding='utf-8')
        with self.assertRaisesRegex(StaleResultError, re_escape(
                "FC: The input changed since the saved run. Run again from L2.")):
            self._run(out, text, level='L3.3')
        self._run(out, text, until='L3.3')  # a run from L2 is always possible

    def test_step(self):
        from diive.flux.postprocessingchain.levelstore import saved_levels
        out = self.tmp / 'step.diive'
        site = self._site()
        asked = []
        storage_off = self.site_text + 'gapfill_storage_term = false\n'

        def ask(level):
            asked.append(level)
            n = len(asked)
            if n == 2:  # an L2 setting changed: L3.1 cannot run again, ask again
                site.write_text(self.site_text.replace('nighttime_threshold = 20',
                                                       'nighttime_threshold = 10'),
                                encoding='utf-8')
                return 'r'
            if n == 3:  # an L3.1 setting changed: L3.1 runs again
                site.write_text(storage_off, encoding='utf-8')
                return 'r'
            return {1: 'c', 4: 'x', 5: 'q'}[n]

        from diive.flux.postprocessingchain import run_site
        run_site(site, outdir=out, figures=False, ask=ask)
        self.assertEqual(asked, ['L2', 'L3.1', 'L3.1', 'L3.1', 'L3.1'])
        record = _record(out)
        self.assertEqual(record['levels'], ['L2', 'L3.1'])
        self.assertFalse(record['storage']['gapfill_storage_term'])
        chain = out / 'chain' / 'FC'
        self.assertEqual(saved_levels(chain), ['L2', 'L3.1'])
        steps = _steps(out)
        self.assertEqual(list(steps['levels']), ['L2', 'L3.1'])
        self.assertFalse(steps['levels']['L3.1']['settings']['gapfill_storage_term'])
        self.assertTrue((out / 'report.md').is_file())
        # Continue later from L3.2, step by step, until L3.3. A setting of L3.3
        # changed after L3.2 ran is read on 'c'.
        asked.clear()

        def ask_continue(level):
            asked.append(level)
            if level == 'L3.2':
                site.write_text(storage_off.replace('[0.1]', '[0.12]'), encoding='utf-8')
            return 'c'

        run_site(site, outdir=out, figures=False, level='L3.2', until='L3.3', ask=ask_continue)
        self.assertEqual(asked, ['L3.2', 'L3.3'])
        record = _record(out)
        self.assertEqual(record['levels'], ['L2', 'L3.1', 'L3.2', 'L3.3'])
        self.assertEqual(record['ustar']['thresholds'], {'CUT_50': 0.12})
        self.assertEqual(_steps(out)['levels']['L3.3']['settings']['ustar_thresholds'], [0.12])

    def test_step_cli(self):
        from unittest import mock
        from diive.cli import main
        out = self.tmp / 'cli.diive'
        terminal = mock.patch('diive.cli._has_terminal', return_value=True)
        with mock.patch('builtins.input', side_effect=['c', 'c']) as answers, terminal:
            code = main(['fluxchain', 'run', str(self._site()), '--out', str(out), '--step', '--until', 'L3.1',
                         '--no-figures'])
        self.assertEqual(code, 0)
        self.assertEqual(answers.call_count, 2)
        self.assertIn('After L2: [c]ontinue, [r]e-run this level, [q]uit:',
                      answers.call_args_list[0].args[0])
        self.assertEqual(_record(out)['levels'], ['L2', 'L3.1'])
        with mock.patch('builtins.input', side_effect=EOFError), terminal:  # end of input: quit
            self.assertEqual(main(['fluxchain', 'run', str(self._site()), '--out', str(out), '--step',
                                   '--level', 'L3.2', '--no-figures']), 0)
        self.assertEqual(_record(out)['levels'], ['L2', 'L3.1', 'L3.2'])

    @unittest.skipUnless('L4.1' in STORE_LEVELS, _L4_REASON)
    def test_l4_levels(self):
        from diive.flux.postprocessingchain.levelstore import saved_levels
        text = self.site_text + PARTITIONING
        full = self._run('full.diive', text)
        self.assertEqual(list(_steps(full)['levels']),
                         ['L2', 'L3.1', 'L3.2', 'L3.3', 'L4.1', 'L4.2'])
        out = self.tmp / 'steps.diive'
        self._run(out, text, until='L3.3')
        self._run(out, text, level='L4.1')
        self._run(out, text, level='L4.2')
        pd.testing.assert_frame_equal(_project_data(out), _project_data(full), check_exact=True)
        self.assertEqual(_record(out), _record(full))
        # A re-run of L4.1 deletes the saved L4.2
        self._run(out, text, level='L4.1')
        chain = out / 'chain' / 'FC'
        self.assertFalse((chain / 'L4.2').exists())
        self.assertEqual(saved_levels(chain)[-1], 'L4.1')
        self.assertEqual(list(_steps(out)['levels'])[-1], 'L4.1')
        self._run(out, text, level='L4.2')
        self.assertEqual(_record(out), _record(full))

    @unittest.skipUnless('L4.1' in STORE_LEVELS, _L4_REASON)
    def test_l4_changed_settings(self):
        from diive.flux.postprocessingchain.stepwise import StaleResultError
        text = self.site_text + PARTITIONING
        out = self._run('l4.diive', text)
        changed = text.replace('mds_vpd = "VPD_kPa"', 'mds_vpd = "VPD_kPa"\nmds_mode = "oneflux"')
        with self.assertRaisesRegex(StaleResultError, r"Settings of L4\.1 changed since the "
                                                      r"saved run \(mds_mode\)"):
            self._run(out, changed, level='L4.2')
        self._run(out, changed, level='L4.1', until='L4.2')
        self.assertEqual(_record(out)['gapfilling']['mds']['mode'], 'oneflux')

    def test_l4_model_file_missing(self):
        """A missing or changed model file of L4.1 stops a run that continues after L4.1."""
        from diive.flux.postprocessingchain.stepwise import StaleResultError
        text = self.site_text.replace(
            'gapfill_main = "mds"',
            'gapfill_main = "xgb"\ngapfilling_features = ["TA_1_1_1", "SW_IN_1_1_1", "VPD_kPa"]\n'
            'gapfill_reduce_features = false') + PARTITIONING
        out = self._run('models.diive', text, until='L4.1')
        models = sorted((out / 'chain' / 'FC' / 'L4.1' / 'models').iterdir())
        self.assertEqual([m.suffix for m in models], ['.ubj', '.ubj'])
        models[0].unlink()
        with self.assertRaisesRegex(StaleResultError, r"model file .* is missing\. Run L4\.1 "
                                                      r"again: diive fluxchain run .*CH-AWS\.toml"
                                                      r" --out .*models\.diive --level L4\.1"):
            self._run(out, text, level='L4.2')
        self._run(out, text, level='L4.1', until='L4.2')
        self.assertEqual(_record(out)['levels'][-1], 'L4.2')

    def test_output_save_models_false(self):
        """[output] save_models = false: no model files, the run continues after L4.1."""
        from diive.flux.postprocessingchain import read_site_file
        text = self.site_text.replace(
            'gapfill_main = "mds"',
            'gapfill_main = "xgb"\ngapfilling_features = ["TA_1_1_1", "SW_IN_1_1_1", "VPD_kPa"]\n'
            'gapfill_reduce_features = false') + PARTITIONING
        self.assertTrue(read_site_file(self._site(text)).save_models)
        off = text + '\n[output]\nsave_models = false\n'
        self.assertFalse(read_site_file(self._site(off)).save_models)
        with self.assertRaisesRegex(ValueError, r'\[output\]: save_models must be true or false'):
            read_site_file(self._site(off.replace('save_models = false', 'save_models = "no"')))
        with self.assertRaisesRegex(ValueError, r'\[output\]'):
            read_site_file(self._site(off.replace('save_models', 'keep_models')))
        out = self._run('no_models.diive', off, until='L4.1')
        chain = out / 'chain' / 'FC'
        self.assertTrue((chain / 'L4.1' / 'state.json').is_file())
        self.assertFalse((chain / 'L4.1' / 'models').exists())
        self._run(out, off, level='L4.2')
        self.assertEqual(_record(out)['levels'][-1], 'L4.2')

    def test_flux_keeps_the_other_fluxes(self):
        """diive fluxchain run --flux H runs only H and keeps FC in the result folder."""
        import importlib
        from unittest import mock
        site_module = importlib.import_module('diive.flux.postprocessingchain.site')
        text = self.site_text + ('\n[flux.H]\nustar_thresholds = [0]\n'
                                 'ustar_labels = ["CUT_NONE"]\nset_storage_to_zero = true\n')
        out = self._run('two.diive', text, until='L3.2')
        before, fc_record = _project_data(out), _record(out, 'FC')
        with mock.patch.object(site_module, 'warn') as warn:
            self._run('two.diive', text, fluxes=['H'], until='L3.1', fresh=True)
        after = _project_data(out)
        records = json.loads((out / 'record.json').read_text(encoding='utf-8'))
        self.assertEqual(list(records), ['FC', 'H'])
        self.assertEqual(_record(out, 'FC'), fc_record)
        # Only the L3.2 columns of H are gone; all other columns are the same
        gone = [c for c in before.columns if c not in after.columns]
        self.assertTrue(gone)
        self.assertTrue(all('L3.2' in c and 'H' in c for c in gone), gone)
        pd.testing.assert_frame_equal(after, before[list(after.columns)], check_exact=True)
        # The removed level of H is named, the old record and report are kept
        messages = [c.args[0] for c in warn.call_args_list]
        self.assertTrue(any(m.startswith('H: this run removes the saved level(s) L3.2')
                            for m in messages), messages)
        history = sorted(p.name for p in (out / 'history').iterdir())
        self.assertEqual([n.split('_')[0] for n in history], ['record', 'report', 'report'])
        report = (out / 'report.md').read_text(encoding='utf-8')
        self.assertEqual(report.count('Not run in this run'), 1)
        from diive.flux.postprocessingchain.resultview import read_result
        self.assertEqual(list(read_result(out).fluxes), ['FC', 'H'])

        # A run without --flux follows the site file: a flux that is not in it is left out
        self._run('two.diive', self.site_text, until='L3.1')
        records = json.loads((out / 'record.json').read_text(encoding='utf-8'))
        self.assertEqual(list(records), ['FC'])

    def test_input_is_stored_once(self):
        """The start data of the fluxes is in data.parquet only, unless it is not the same there."""
        import importlib
        from unittest import mock
        from diive.core.io.project import load_project, save_project
        from diive.flux.postprocessingchain.levelstore import load_levels
        module = importlib.import_module('diive.flux.postprocessingchain.stepwise')
        data = self.tmp / 'data'
        data.mkdir()
        csv = data / self.csv.name
        shutil.copyfile(self.csv, csv)
        text = SITE.format(pattern=f'data/{self.csv.name}') + (
            '\n[flux.H]\nustar_thresholds = [0]\n'
            'ustar_labels = ["CUT_NONE"]\nset_storage_to_zero = true\n')

        def copies(folder):
            return [p.parent.name for p in sorted(folder.glob('chain/*/init.parquet'))]

        def levels(folder, flux):
            return load_levels(folder / 'chain' / flux)

        def assert_same(a, b):
            for frame in ('full_df', 'fpc_df'):
                pd.testing.assert_frame_equal(getattr(a, frame), getattr(b, frame),
                                              check_exact=True, check_freq=True)

        with mock.patch.object(module, 'write_table', lambda outdir, write, starts: write()):
            own = self._run('own.diive', text, until='L3.2')  # as before: one copy per flux
        self.assertEqual(copies(own), ['FC', 'H'])
        out = self._run('once.diive', text, until='L3.2')
        self.assertEqual(copies(out), [])
        for flux in ('FC', 'H'):
            assert_same(levels(out, flux), levels(own, flux))
        # A folder with the copies goes on, and loses them
        for folder in (own, out):
            self._run(folder, text, level='L3.2')
            self.assertEqual(copies(folder), [])
        assert_same(levels(own, 'FC'), levels(out, 'FC'))

        # The desktop app saves the project with a new column, then without an input column
        project = load_project(out)
        project.data['NEW'] = 1.0
        save_project(out, project)
        assert_same(levels(out, 'H'), levels(own, 'H'))
        project.data = project.data.drop(columns='TAU')
        save_project(out, project)
        with self.assertRaisesRegex(ValueError, 'no longer has the start data'):
            levels(out, 'H')
        self._run(out, text, level='L3.2')  # the input files are the same
        for flux in ('FC', 'H'):
            assert_same(levels(out, flux), levels(own, flux))

        # New input for one flux only: the other flux keeps the input of its results
        lines = csv.read_text(encoding='utf-8').splitlines(keepends=True)
        row = lines[-1].rstrip('\r\n').split(',')
        row[lines[0].strip().split(',').index('TAU')] = '-0.5'
        lines[-1] = ','.join(row) + '\n'
        csv.write_text(''.join(lines), encoding='utf-8')
        self._run(out, text, fluxes=['FC'], until='L3.2')
        self.assertEqual(copies(out), ['H'])
        assert_same(levels(out, 'H'), levels(own, 'H'))
        self.assertEqual(levels(out, 'FC').full_df['TAU'].iloc[-1], -0.5)
        # A flux that is no longer in the site file still loads
        self._run(own, text.split('\n[flux.H]')[0], until='L3.1')
        self.assertEqual(copies(own), ['H'])
        self.assertEqual(levels(own, 'H').level_ids, ['L2', 'L3.1', 'L3.2'])
        self._run(out, text, until='L3.1')
        self.assertEqual(copies(out), [])


def re_escape(text: str) -> str:
    import re
    return re.escape(text)


if __name__ == '__main__':
    unittest.main()
