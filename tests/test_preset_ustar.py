import unittest


class TestPresetGivenUstar(unittest.TestCase):
    """Given u* thresholds win over the u* detection of a preset."""

    SITE = """
[site]
id = "CH-AWS"
lat = 46.583056
lon = 9.790639
utc_offset = 1

[input]
files = ["{pattern}"]
filetype = "EDDYPRO-FLUXNET-CSV-30MIN"

[roles]
convention = "fluxnet"
ta = "TA_1_1_1"
ta_f = "TA_1_1_1"
sw_in = "SW_IN_1_1_1"
sw_in_f = "SW_IN_1_1_1"
vpd_f = {{ column = "VPD_EP", unit = "hPa" }}

[flux.FC]
preset = "{preset}"
{ustar}
"""
    LIST = 'ustar_thresholds = [0.1]\nustar_labels = ["CUT_50"]'

    def setUp(self):
        import tempfile
        from pathlib import Path
        from diive.configs.exampledata import DIR_PATH
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.pattern = (Path(DIR_PATH)
                        / 'exampledata_EDDYPRO-FLUXNET-CSV-30MIN_CH-AWS_*.csv').as_posix()

    def tearDown(self):
        self._tmp.cleanup()

    def _plan(self, preset, ustar):
        from diive.flux.postprocessingchain.site import plan_site
        path = self.tmp / f'{preset}.toml'
        path.write_text(self.SITE.format(pattern=self.pattern, preset=preset, ustar=ustar),
                        encoding='utf-8')
        return plan_site(path).fluxes['FC']

    def test_given_thresholds_keep_constant_mode(self):
        from diive.flux.postprocessingchain import FluxConfig
        from diive.flux.postprocessingchain.presets import PRESETS, apply_preset, preset_overrides
        for name, preset in PRESETS.items():
            with self.subTest(preset=name):
                cfg = FluxConfig(fluxcol='FC', ustar_thresholds=[0.1], ustar_labels=['CUT_50'])
                self.assertNotIn('ustar_detection_mode', preset_overrides(cfg, name))
                out = apply_preset(cfg, name)
                self.assertEqual(out.ustar_detection_mode, 'constant')
                self.assertEqual(out.ustar_thresholds, [0.1])
                # The preset still sets the other fields
                for field in ('ustar_threshold_type', 'ustar_reference', 'gapfill_main',
                              'partition_reference'):
                    self.assertEqual(getattr(out, field), preset.fields[field])

    def test_without_thresholds_preset_detects(self):
        from diive.flux.postprocessingchain import FluxConfig
        from diive.flux.postprocessingchain.presets import PRESETS, apply_preset
        for name in PRESETS:
            for thresholds in (None, [], {}):
                with self.subTest(preset=name, thresholds=thresholds):
                    cfg = FluxConfig(fluxcol='FC', ustar_thresholds=thresholds)
                    self.assertEqual(apply_preset(cfg, name).ustar_detection_mode, 'bootstrap')

    def test_kept_mode_is_reported(self):
        plan = self._plan('diive', self.LIST)
        self.assertEqual(plan.problems, (), plan.problems)
        (note,) = [n for n in plan.notes if 'instead of the preset' in n]
        self.assertIn('ustar_detection_mode = "constant" (preset: "bootstrap")', note)

    def test_site_file_key_with_default_value_wins(self):
        from diive.flux.postprocessingchain.site import read_site_file
        plan = self._plan('oneflux-1.3.7', 'ustar_threshold_type = "cut"')
        self.assertEqual(plan.problems, (), plan.problems)
        config = read_site_file(self.tmp / 'oneflux-1.3.7.toml').fluxes['FC'].config
        self.assertEqual(config.ustar_threshold_type, 'cut')  # the FluxConfig default
        self.assertEqual(config.ustar_detection_mode, 'bootstrap')  # from the preset
        self.assertTrue(config.ustar_reference)
        (l33,) = [text for level, text in plan.steps if level == 'L3.3']
        self.assertIn('u* detection oneflux, CUT, percentiles 16, 50, 84', l33)
        (note,) = [n for n in plan.notes if 'instead of the preset' in n]
        self.assertIn('ustar_threshold_type = "cut" (preset: "vut")', note)

    def test_apply_preset_keep(self):
        from diive.flux.postprocessingchain import FluxConfig
        from diive.flux.postprocessingchain.presets import apply_preset
        cfg = FluxConfig(fluxcol='FC')
        self.assertEqual(apply_preset(cfg, 'oneflux-1.3.7').ustar_threshold_type, 'vut')
        kept = apply_preset(cfg, 'oneflux-1.3.7', keep=['ustar_threshold_type'])
        self.assertEqual(kept.ustar_threshold_type, 'cut')
        self.assertEqual(kept.mds_mode, 'oneflux')

    def test_few_night_records_note(self):
        plan = self._plan('diive', '')
        self.assertEqual(plan.problems, (), plan.problems)
        (note,) = [n for n in plan.notes if n.startswith('u* detection')]
        self.assertIn('few nighttime records with a flux value (2021:', note)
        self.assertIn('ustar_thresholds and ustar_labels', note)
        # Given thresholds: no detection, no note
        plan = self._plan('diive', self.LIST)
        self.assertFalse([n for n in plan.notes if n.startswith('u* detection')])

    def test_diive_preset_with_list_is_ready(self):
        plan = self._plan('diive', self.LIST)
        self.assertEqual(plan.problems, (), plan.problems)
        self.assertIn(('L3.3', 'given u* thresholds 0.1 (CUT_50)'), plan.steps)

    def test_vut_presets_with_list_raise(self):
        for preset in ('oneflux-1.3.7', 'reddyproc-1.3.4'):
            with self.subTest(preset=preset):
                plan = self._plan(preset, self.LIST)
                (problem,) = plan.problems
                self.assertIn("ustar_threshold_type='vut'", problem)
                self.assertIn('ustar_thresholds per year', problem)
                self.assertIn(f"The preset '{preset}' sets ustar_threshold_type='vut'", problem)

    def test_oneflux_preset_needs_the_40_ref_percentiles(self):
        # The REF check runs before the run, not after L2 to L3.2
        plan = self._plan('oneflux-1.3.7',
                          'ustar_thresholds = { 2021 = { 16 = 0.08, 50 = 0.1, 84 = 0.12 } }')
        (problem,) = plan.problems
        self.assertIn('40 ONEFlux percentiles', problem)
        self.assertIn('40 are missing, for example 1.25', problem)

    def test_reddyproc_preset_with_thresholds_per_year_is_ready(self):
        plan = self._plan('reddyproc-1.3.4',
                          'ustar_thresholds = { 2022 = { 5 = 0.08, 50 = 0.1, 95 = 0.12 } }')
        self.assertEqual(plan.problems, (), plan.problems)
        (l33,) = [text for level, text in plan.steps if level == 'L3.3']
        self.assertEqual(l33, 'given u* thresholds per year (2022) for percentiles 5, 50, 95')


class TestUstarDetectionError(unittest.TestCase):
    """A u* detection without a threshold gives a short error, also in the CLI."""

    def test_message_names_the_reasons(self):
        import pandas as pd
        from diive.flux.postprocessingchain.levels.level33 import (
            UstarDetectionError,
            _detected_values,
        )

        class Detection:
            failures_ = {2021: {'cp': 'Too few selected change points: 0/400'}, 2022: {}}

            def get_cut_threshold(self):
                return {}

        index = pd.date_range('2021-07-01', periods=3, freq='30min')
        with self.assertRaises(UstarDetectionError) as ctx:
            _detected_values(Detection(), [16, 50, 84], ['CUT_16', 'CUT_50', 'CUT_84'],
                             'cut', index)
        text = str(ctx.exception)
        self.assertIn('no threshold for percentile 16', text)
        self.assertIn('2021: CP Too few selected change points: 0/400', text)
        self.assertIn('ustar_thresholds and ustar_labels', text)
        self.assertIsInstance(ctx.exception, RuntimeError)

    def test_cli_shows_the_message(self):
        from unittest import mock
        from diive import cli
        from diive.flux.postprocessingchain.levels.level33 import UstarDetectionError
        error = UstarDetectionError("no threshold for percentile 16")
        with mock.patch('diive.flux.postprocessingchain.site.run_site', side_effect=error), \
                mock.patch('diive.core.utils.console.error') as shown:
            self.assertEqual(cli.main(['fluxchain', 'run', 'site.toml']), 1)
        self.assertIn('no threshold for percentile 16', shown.call_args.args[0])


if __name__ == '__main__':
    unittest.main()
