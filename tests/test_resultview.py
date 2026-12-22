"""Tests of reading a result folder of diive fluxchain run (postprocessingchain/resultview.py)
and of the ``diive fluxchain view`` command."""
import tempfile
import unittest
from pathlib import Path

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


class TestResultView(unittest.TestCase):
    """Read a result folder of a run of the CH-AWS example data to L4.1."""

    @classmethod
    def setUpClass(cls):
        import matplotlib
        matplotlib.use('Agg')
        from diive.configs.exampledata import DIR_PATH
        from diive.flux.postprocessingchain.resultview import load_flux, read_result
        from diive.flux.postprocessingchain.site import run_site
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        files = Path(DIR_PATH) / 'exampledata_EDDYPRO-FLUXNET-CSV-30MIN_CH-AWS_*.csv'
        site = cls.tmp / 'CH-AWS.toml'
        site.write_text(SITE.format(pattern=files.as_posix()), encoding='utf-8')
        cls.out = run_site(site, outdir=cls.tmp / 'run.diive', until='L4.1', figures=False)
        cls.result = read_result(cls.out)
        cls.data = load_flux(cls.result.fluxes['FC'])

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_read_result(self):
        r = self.result
        self.assertEqual(r.site_id, 'CH-AWS')
        self.assertEqual(list(r.fluxes), ['FC'])
        self.assertTrue(r.site_file.endswith('CH-AWS.toml'))
        self.assertIsNotNone(r.started)
        self.assertEqual(r.report, self.out / 'report.html')
        flux = r.fluxes['FC']
        self.assertEqual(flux.saved, ['L2', 'L3.1', 'L3.2', 'L3.3', 'L4.1'])
        self.assertEqual(flux.settings['L2']['nighttime_threshold'], 20)
        self.assertEqual(list(flux.summary), flux.saved)
        from diive import __version__
        self.assertEqual(flux.diive_version, __version__)
        self.assertEqual(r.site['name'], 'CH-AWS')
        self.assertEqual(r.site['utc_offset'], 1)

    def test_not_a_result_folder(self):
        from diive.flux.postprocessingchain.resultview import read_result
        empty = self.tmp / 'empty'
        empty.mkdir(exist_ok=True)
        with self.assertRaises(ValueError):
            read_result(empty)
        with self.assertRaises(FileNotFoundError):
            read_result(self.tmp / 'nope')

    def test_views_quality_and_outliers(self):
        from diive.flux.postprocessingchain.resultview import REMOVED, level_views
        lvl = self.data.levels
        (l2,) = level_views(self.data, 'L2')
        self.assertEqual(l2.marks, REMOVED)
        self.assertTrue(l2.values.equals(lvl.filteredseries_level2_qcf.rename('L2')))
        self.assertTrue(l2.reference.equals(self.data.fpc_df['FC'].rename('input')))
        self.assertLess(l2.values.count(), l2.reference.count())
        (l31,) = level_views(self.data, 'L3.1')
        self.assertIsNone(l31.reference)
        (l32,) = level_views(self.data, 'L3.2')
        self.assertTrue(l32.reference.equals(lvl.filteredseries_level31_qcf.rename('L3.1')))
        self.assertLessEqual(l32.values.count(), l32.reference.count())

    def test_views_ustar_and_gapfilling(self):
        from diive.flux.postprocessingchain.resultview import FILLED, level_views
        l33 = level_views(self.data, 'L3.3')
        self.assertEqual([v.title for v in l33], ["Flux after the u* filter, CUT_50"])
        l41 = level_views(self.data, 'L4.1')
        self.assertTrue(l41[0].title.startswith('Gap-filled flux, MDS, CUT_50'))
        self.assertEqual(l41[0].marks, FILLED)
        self.assertGreater(l41[0].values.count(), l41[0].reference.count())
        self.assertEqual(level_views(self.data, 'L4.2'), [])  # did not run

    def test_invalid_level(self):
        from diive.flux.postprocessingchain.resultview import level_views
        with self.assertRaises(ValueError):
            level_views(self.data, 'L5')

    def _edited_site(self, values):
        """Edit the site file of the run, return the old bytes to restore."""
        from diive.flux.postprocessingchain.site import set_flux_settings
        old = Path(self.result.site_file).read_bytes()
        set_flux_settings(self.result.site_file, 'FC', values)
        return old

    def test_check_site_unchanged(self):
        from diive.flux.postprocessingchain.resultview import check_site
        check = check_site(self.result, self.result.fluxes['FC'], self.data)
        self.assertEqual((check.changed, check.out_of_date, check.problem), ({}, [], None))
        flux = self.result.fluxes['FC']
        self.assertEqual(check.settings['L3.2'], flux.settings['L3.2'])

    def test_check_site_after_edit(self):
        from diive.flux.postprocessingchain.resultview import check_site
        flux = self.result.fluxes['FC']
        old = self._edited_site({'outlier_sigma_daytime': 4.5})
        try:
            check = check_site(self.result, flux, self.data)
        finally:
            Path(self.result.site_file).write_bytes(old)
        self.assertEqual(check.changed, {'L3.2': ['outlier_sigma_daytime']})
        self.assertEqual(check.out_of_date, ['L3.2', 'L3.3', 'L4.1'])
        self.assertEqual(check.settings['L3.2']['outlier_sigma_daytime'], 4.5)

    def test_check_site_init_and_bad_value(self):
        from diive.flux.postprocessingchain.resultview import check_site
        flux = self.result.fluxes['FC']
        path = Path(self.result.site_file)
        old = path.read_bytes()
        try:
            path.write_bytes(old.replace(b'nighttime_threshold = 20', b'nighttime_threshold = 10'))
            check = check_site(self.result, flux, self.data)
            self.assertIn('[init]', check.changed['L2'])
            self.assertEqual(check.out_of_date, flux.saved)
            path.write_bytes(old)
            self._edited_site({'gapfill_main': 'nope'})  # keys are checked, values not
            check = check_site(self.result, flux, self.data)
            self.assertIn('gapfill_main', check.problem)
            self.assertEqual(check.out_of_date, [])
        finally:
            path.write_bytes(old)

    def test_rerun_args(self):
        from diive.flux.postprocessingchain.resultview import rerun_args
        self.assertEqual(rerun_args(self.result, 'L3.2'),
                         ['fluxchain', 'run', self.result.site_file, '--out', str(self.out),
                          '--level', 'L3.2', '--until', 'L4.1'])
        self.assertEqual(rerun_args(self.result, 'L4.2')[-1], 'L4.2')
        with self.assertRaises(ValueError):
            rerun_args(self.result, 'L5')

    def test_view_command_errors(self):
        from diive.cli import main
        self.assertEqual(main(['fluxchain', 'view', str(self.tmp / 'nope')]), 1)
        empty = self.tmp / 'empty2'
        empty.mkdir(exist_ok=True)
        self.assertEqual(main(['fluxchain', 'view', str(self.out), '--compare', str(empty)]), 1)

    def test_view_command_opens_the_site_setup(self):
        from unittest import mock
        from diive.cli import main
        empty = self.tmp / 'empty3'
        empty.mkdir(exist_ok=True)
        with mock.patch('diive.gui.runviewer.run_viewer', return_value=0) as viewer:
            self.assertEqual(main(['fluxchain', 'view', str(empty)]), 0)
            viewer.assert_called_with(site_file=None, setup_folder=empty.resolve())
            self.assertEqual(main(['fluxchain', 'view']), 0)
            viewer.assert_called_with(site_file=None, setup_folder=None)
            self.assertEqual(main(['fluxchain', 'view', self.result.site_file]), 0)
            viewer.assert_called_with(site_file=Path(self.result.site_file).resolve(),
                                      setup_folder=None)
            self.assertEqual(main(['fluxchain', 'view', str(self.out)]), 0)
            viewer.assert_called_with(self.out.resolve(), compare=None)

    def test_compare_views(self):
        from diive.flux.postprocessingchain.resultview import (compare_views, load_flux,
                                                               pair_stats)
        pairs = compare_views(self.data, self.data, 'L3.3')
        self.assertEqual([p.title for p in pairs], ["Flux after the u* filter, CUT_50"])
        self.assertTrue(pair_stats(pairs[0]).same)
        # The other run has no L3.3
        before = load_flux(self.result.fluxes['FC'], until='L3.2')
        pairs = compare_views(self.data, before, 'L3.3')
        self.assertIsNone(pairs[0].other)
        stats = pair_stats(pairs[0])
        self.assertEqual(stats.only_this, pairs[0].this.count())
        self.assertEqual((stats.n_other, stats.n_changed), (0, 0))
        # Only the other run has L3.3
        pairs = compare_views(before, self.data, 'L3.3')
        self.assertEqual(len(pairs), 1)
        self.assertIsNone(pairs[0].this)
        self.assertIsNotNone(pairs[0].other)
        self.assertEqual(compare_views(self.data, None, 'L4.1')[0].other, None)
        with self.assertRaises(ValueError):
            compare_views(self.data, None, 'L5')

    def test_level_frame(self):
        from diive.flux.postprocessingchain.resultview import level_frame
        flux = self.result.fluxes['FC']
        full = self.data.merged_df(verbose=0)
        # The last saved level gives all columns of the run
        last = level_frame(flux, 'L4.1')
        self.assertEqual(list(last.columns), list(full.columns))
        # An earlier level has the input and the columns up to that level only
        frame = level_frame(flux, 'L3.2')
        self.assertEqual(list(frame.columns[:len(self.data.full_df.columns)]),
                         list(self.data.full_df.columns))
        self.assertTrue(set(frame.columns) < set(full.columns))
        later = self.data.added_columns.get('L3.3', []) + self.data.added_columns.get('L4.1_mds', [])
        self.assertTrue(later)
        self.assertFalse(set(later) & set(frame.columns))
        self.assertTrue(set(self.data.added_columns['L3.2']) <= set(frame.columns))
        self.assertEqual(len(frame), len(full))
        with self.assertRaises(ValueError):
            level_frame(flux, 'L4.2')


class TestPairStats(unittest.TestCase):
    """Count the records that are not the same in two runs."""

    def test_counts_and_difference(self):
        import numpy as np
        import pandas as pd
        from diive.flux.postprocessingchain.resultview import (ViewPair, pair_difference,
                                                               pair_stats)
        idx = pd.date_range('2024-01-01', periods=5, freq='30min')
        this = pd.Series([1.0, 2.0, np.nan, 4.0, 5.0], index=idx)
        other = pd.Series([1.0, 3.0, 5.0, np.nan], index=idx[:4])
        stats = pair_stats(ViewPair('x', this, other))
        self.assertEqual((stats.n_this, stats.n_other), (4, 3))
        self.assertEqual((stats.only_this, stats.only_other, stats.n_changed), (2, 1, 1))
        self.assertEqual(stats.max_abs_diff, 1.0)
        self.assertFalse(stats.same)
        diff = pair_difference(ViewPair('x', this, other))
        self.assertEqual(list(diff.index), list(idx))
        self.assertEqual(diff.iloc[:2].tolist(), [0.0, -1.0])
        self.assertTrue(diff.iloc[2:].isna().all())
        self.assertTrue(pair_stats(ViewPair('x', this, this.copy())).same)
        stats = pair_stats(ViewPair('x', None, other))
        self.assertEqual((stats.n_this, stats.only_other, stats.max_abs_diff), (0, 3, None))


class TestSiteSettings(unittest.TestCase):
    """Write settings into the [flux.*] table of a site file."""

    TEXT = ('# My site\r\n[site]\r\nid = "CH-X"\r\nlat = 47.0\r\nlon = 8.0\r\nutc_offset = 1\r\n'
            '\r\n[input]\r\nfiles = ["*.csv"]\r\nfiletype = "PARQUET"\r\n\r\n'
            '[flux.FC]\r\n# u* from the 2024 analysis\r\nustar_thresholds = [0.1]  # old\r\n'
            'ustar_labels = ["CUT_50"]\r\ngapfill_rf = false\r\n\r\n'
            '[flux.LE]\r\nustar_thresholds = [0]\r\n')

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / 'CH-X.toml'
        self.path.write_bytes(self.TEXT.encode('utf-8'))

    def tearDown(self):
        self._tmp.cleanup()

    def test_format_and_parse(self):
        from diive.flux.postprocessingchain.site import format_setting, parse_setting
        for value in (0.1, 3, True, 'mds', [0.1, 0.2], {'apply': True, 'n': 2}):
            self.assertEqual(parse_setting(format_setting(value)), value)
        self.assertEqual(format_setting(None), '')
        self.assertIsNone(parse_setting('  '))
        with self.assertRaises(ValueError):
            parse_setting('mds')  # text needs quotes

    def test_change_add_remove(self):
        from diive.flux.postprocessingchain.site import read_site_file, set_flux_settings
        set_flux_settings(self.path, 'FC', {'ustar_thresholds': [0.2], 'gapfill_main': 'mds',
                                            'gapfill_rf': None})
        raw = self.path.read_bytes()
        self.assertNotIn(b'\n', raw.replace(b'\r\n', b''))  # line ends kept
        text = raw.decode('utf-8')
        self.assertIn('# u* from the 2024 analysis', text)
        self.assertIn('ustar_thresholds = [0.2]\r\n', text)
        self.assertIn('ustar_labels = ["CUT_50"]\r\ngapfill_main = "mds"\r\n\r\n[flux.LE]', text)
        self.assertNotIn('gapfill_rf', text)
        site = read_site_file(self.path)
        self.assertEqual(site.fluxes['FC'].config.ustar_thresholds, [0.2])
        self.assertEqual(site.fluxes['LE'].config.ustar_thresholds, [0])

    def test_errors_keep_the_file(self):
        from diive.flux.postprocessingchain.site import set_flux_settings
        with self.assertRaises(ValueError):
            set_flux_settings(self.path, 'FC', {'no_such_setting': 1})
        with self.assertRaises(ValueError):
            set_flux_settings(self.path, 'NEE', {'gapfill_rf': True})
        self.path.write_bytes((self.TEXT + '\r\n[flux.FC.level2_test_settings]\r\n'
                               'ssitc = {apply = true}\r\n').encode('utf-8'))
        before = self.path.read_bytes()
        with self.assertRaises(ValueError):
            set_flux_settings(self.path, 'FC', {'level2_test_settings': {'ssitc': {}}})
        self.assertEqual(self.path.read_bytes(), before)

    def test_invalid_values_are_not_saved(self):
        from diive.flux.postprocessingchain.site import set_flux_settings
        before = self.path.read_bytes()
        cases = [({'outlier_sigma_nighttime': 'abc'}, 'needs a number'),
                 ({'gapfill_rf': 1}, 'needs true or false'),
                 ({'ustar_labels': ['A', 'B']}, '2 label(s) for 1 threshold(s)'),
                 ({'outlier_sigma_daytime': -1.0}, 'must be a number above 0')]
        for values, message in cases:
            with self.subTest(values=values):
                with self.assertRaises(ValueError) as ctx:
                    set_flux_settings(self.path, 'FC', values)
                self.assertIn(message, str(ctx.exception))
                self.assertEqual(self.path.read_bytes(), before)

    def test_read_site_file_checks_types(self):
        from diive.flux.postprocessingchain.site import read_site_file
        self.path.write_bytes((self.TEXT + 'outlier_sigma_daytime = "3"\r\ngapfill_main = 2\r\n')
                              .encode('utf-8'))
        with self.assertRaises(ValueError) as ctx:
            read_site_file(self.path)
        text = str(ctx.exception)
        self.assertIn('[flux.LE]: wrong type of value', text)
        self.assertIn('outlier_sigma_daytime = "3" (needs a number)', text)
        self.assertIn('gapfill_main = 2 (needs text in quotes)', text)


if __name__ == '__main__':
    unittest.main()
