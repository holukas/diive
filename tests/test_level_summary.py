"""Tests of the short summary per level (postprocessingchain/summary.py) and
of the ``diive fluxchain summary`` command."""
import copy
import json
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


class TestLevelSummary(unittest.TestCase):
    """Summary from the records of two short runs of the CH-AWS example data."""

    @classmethod
    def setUpClass(cls):
        import matplotlib
        matplotlib.use('Agg')
        from diive.configs.exampledata import DIR_PATH
        from diive.flux.postprocessingchain.site import run_site
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        files = Path(DIR_PATH) / 'exampledata_EDDYPRO-FLUXNET-CSV-30MIN_CH-AWS_*.csv'
        pattern = files.as_posix()
        site = cls.tmp / 'CH-AWS.toml'
        site.write_text(SITE.format(pattern=pattern), encoding='utf-8')
        cls.out33 = run_site(site, outdir=cls.tmp / 'L33', until='L3.3', figures=False)
        cls.out41 = run_site(site, outdir=cls.tmp / 'L41', until='L4.1', figures=False)
        cls.rec33 = json.loads((cls.out33 / 'record.json').read_text(encoding='utf-8'))['FC']
        cls.rec41 = json.loads((cls.out41 / 'record.json').read_text(encoding='utf-8'))['FC']

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_one_entry_per_level(self):
        from diive.flux.postprocessingchain.summary import level_summary
        for rec in (self.rec33, self.rec41):
            summary = level_summary(rec)
            self.assertEqual([level for level, _ in summary], rec['levels'])
            self.assertTrue(all(text for _, text in summary))
        self.assertEqual(self.rec33['levels'], ['L2', 'L3.1', 'L3.2', 'L3.3'])
        self.assertEqual(self.rec41['levels'][-1], 'L4.1')

    def test_spike_test_line(self):
        from diive.flux.postprocessingchain.summary import level_summary
        st = self.rec33['outliers']['spike_test']
        self.assertEqual(st['n_spikes'], max(10, round(0.01 * self.rec33['records']['L3.1'])))
        self.assertTrue(0 <= st['n_found'] <= st['n_spikes'])
        line = dict(level_summary(self.rec33))['L3.2']
        self.assertIn(f"Spike test: {st['n_found']} of {st['n_spikes']} synthetic spikes found",
                      line)
        # No test, no line
        rec = copy.deepcopy(self.rec33)
        rec['outliers']['spike_test'] = None
        self.assertNotIn('Spike test', dict(level_summary(rec))['L3.2'])

    def test_numbers_match_record(self):
        from diive.flux.postprocessingchain.summary import level_summary
        rec = self.rec41
        n = rec['records']
        text = dict(level_summary(rec))
        self.assertIn(f"Kept {n['L2']} of {n['total']} records", text['L2'])
        self.assertIn('SSITC', text['L2'])
        self.assertIn(f"Storage term {rec['storage']['storage_col']} added", text['L3.1'])
        self.assertIn(f"Kept {n['L3.1']} records", text['L3.1'])
        removed = n['L3.1'] - n['L3.2']
        self.assertIn(f"Removed {removed} record", text['L3.2'])
        self.assertIn(f"Kept {n['L3.2']} records", text['L3.2'])
        self.assertIn('CUT_50 u* 0.1 m s-1', text['L3.3'])
        self.assertIn(f"kept {n['L3.3']['CUT_50']} records", text['L3.3'])
        self.assertIn('Main method: MDS', text['L4.1'])
        gaps = n['total'] - n['L3.3']['CUT_50']
        self.assertIn(f"CUT_50 {gaps} of {n['total']}", text['L4.1'])
        year, y = next(iter(rec['budget']['NEE']['years'].items()))
        self.assertIn(f"{year}: {y['median']:,.2f}", text['L4.1'])

    def test_rejections_and_no_mds_scores(self):
        """Level 2 rejections from the record. MDS has no test scores."""
        from diive.flux.postprocessingchain.summary import level_summary
        rec = self.rec41
        q = rec['quality_rejections']
        self.assertEqual(q['rejected_day'] + q['rejected_night'], q['rejected'])
        self.assertIn('SSITC', q['tests'])
        text = dict(level_summary(rec))
        self.assertIn(f"QCF rejected {q['rejected']} (day {q['rejected_day']}, "
                      f"night {q['rejected_night']}) of {q['measured']} measured records",
                      text['L2'])
        self.assertEqual(rec['gapfilling_scores'], {})
        self.assertNotIn('test scores', text['L4.1'])

    def test_scores_and_windows_from_record(self):
        """ML scores and fit windows, on a record changed by hand."""
        from diive.flux.postprocessingchain.summary import level_summary
        rec = copy.deepcopy(self.rec41)
        rec['levels'].append('L4.2')
        rec['gapfilling_scores'] = {'rf': {'test_split': 'random', 'scenarios': {'CUT_50': {
            'years': {'2021': {'r2': 0.8123, 'rmse': 2.345, 'mae': 1.5, 'n_test': 120}}}}}}
        rec['partitioning'] = {'dt_of': {'scenarios': ['CUT_50'], 'gapfill_method': None}}
        rec['partitioning_windows'] = {'dt_of': {'CUT_50': {
            '2021': {'windows': 182, 'skipped': 10, 'rejected': 2, 'accepted': 170,
                     'removed_days': [[190, 202]]},
            '2022': {'removed_days': []}}}}
        text = dict(level_summary(rec))
        self.assertIn('random forest test scores (random records): CUT_50 2021 R2 0.812, '
                      'RMSE 2.35, n 120.', text['L4.1'])
        self.assertIn('Light-response windows CUT_50: 2021 170 of 182 accepted, 2 rejected, '
                      '10 skipped (days removed after a broken fit: 190-202).', text['L4.2'])

    def test_fluxit_limits(self):
        """The storage outlier screen and the flux limits of a default run."""
        from diive.flux.postprocessingchain.summary import level_summary
        st, al = self.rec33['storage'], self.rec33['outliers']['absolute_limits']
        self.assertTrue(st['screen_storage_outliers'])
        self.assertEqual(st['storage_outlier_screening']['limits'], [-100.0, 70.0])
        self.assertGreater(st['n_outliers'], 0)
        self.assertLessEqual(st['n_interpolated'], st['n_outliers'])
        text = dict(level_summary(self.rec33))
        self.assertIn(f"{st['n_outliers']} records with storage outliers removed, "
                      f"{st['n_interpolated']} of them interpolated", text['L3.1'])
        self.assertIn(f"FC limits -100 to 70: {al['n_removed']} record", text['L3.2'])

    def test_missing_values_left_out(self):
        from diive.flux.postprocessingchain.summary import level_summary
        rec = copy.deepcopy(self.rec41)
        rec['budget'] = {}
        rec['records']['L3.1'] = None
        text = dict(level_summary(rec))
        self.assertNotIn('Annual', text['L4.1'])
        self.assertNotIn('Removed', text['L3.2'])
        self.assertIn(f"Kept {rec['records']['L3.2']} records", text['L3.2'])

    def test_vut_and_partitioning(self):
        """VUT thresholds per year, Level 4.2 variants and annual GPP and RECO,
        on a record changed by hand (the example data has one month only)."""
        from diive.flux.postprocessingchain.summary import level_summary
        rec = copy.deepcopy(self.rec41)
        rec['levels'].append('L4.2')
        rec['ustar'].update(threshold_type='vut', source='detected',
                            thresholds={'CUT_50': {'2021': 0.12, '2022': 0.15}},
                            detection={'mode': 'oneflux', 'n_iter': 100, 'random_state': 42})
        rec['partitioning'] = {'nt_dv': {'scenarios': ['CUT_50'], 'gapfill_method': 'mds'}}
        year = {'median': 400.0, 'min': 390.0, 'max': 410.0, 'n': 2, 'complete': True,
                'shares': {}}
        rec['budget']['GPP'] = {'units': 'gC m-2', 'levels': {}, 'years': {'2021': year}}
        rec['budget']['RECO'] = {'units': 'gC m-2', 'levels': {}, 'years': {'2021': year}}
        text = dict(level_summary(rec))
        self.assertIn('Type: VUT', text['L3.3'])
        self.assertIn('2021: 0.12, 2022: 0.15', text['L3.3'])
        self.assertIn('mode oneflux, 100 draws', text['L3.3'])
        self.assertIn('nighttime diive', text['L4.2'])
        self.assertIn('Annual GPP (gC m-2): 2021: 400.00 (range 390.00 to 410.00)', text['L4.2'])
        self.assertIn('Annual RECO', text['L4.2'])

    def test_format_summary(self):
        from diive.flux.postprocessingchain.summary import format_summary
        text = format_summary({'FC': self.rec41, 'FC2': self.rec33})
        self.assertIn('Summary per level: FC (NEE)', text)
        self.assertIn('Summary per level: FC2', text)
        self.assertIn('  L4.1  Main method: MDS', text)
        self.assertEqual(text.count('  L2    '), 2)

    def test_report_section(self):
        for name in ('report.md', 'report.html'):
            text = (self.out41 / name).read_text(encoding='utf-8')
            self.assertIn('Summary per level', text)
            self.assertIn('Main method: MDS', text)

    def test_cli_summary(self):
        from diive.cli import main
        self.assertEqual(main(['fluxchain', 'summary', str(self.out41)]), 0)
        self.assertEqual(main(['fluxchain', 'summary', str(self.out41 / 'record.json'), '--flux', 'FC']), 0)
        self.assertEqual(main(['fluxchain', 'summary', str(self.out41), '--flux', 'LE']), 1)
        self.assertEqual(main(['fluxchain', 'summary', str(self.tmp / 'nope')]), 1)
        bad = self.tmp / 'bad.json'
        bad.write_text('{not json', encoding='utf-8')
        self.assertEqual(main(['fluxchain', 'summary', str(bad)]), 1)
        bad.write_text('{"FC": 1}', encoding='utf-8')
        self.assertEqual(main(['fluxchain', 'summary', str(bad)]), 1)


if __name__ == '__main__':
    unittest.main()
