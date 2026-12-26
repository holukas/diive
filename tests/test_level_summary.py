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
        self.assertIn(f"{year}: {y['main']:,.2f}", text['L4.1'])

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

    def test_format_results(self):
        """The text at the end of a run: sums per year, measured records, report, command."""
        from diive.flux.postprocessingchain.summary import format_results
        text = format_results({'FC': self.rec41}, report='report.html', command='diive next')
        n = self.rec41['records']
        y = self.rec41['budget']['NEE']['years']['2021']
        share = f"{n['L3.3']['CUT_50'] / n['total']:.1%}"
        self.assertEqual(text.splitlines(), [
            'Results', '  FC', '    NEE: u* scenario CUT_50', '    Year    NEE (gC m-2)',
            f"    2021 *  {y['main']:,.2f}",
            f"    Records kept after L3.3: {share} of {n['total']} records.",
            '  * Incomplete year or missing records. This is not an annual sum.',
            'Open first: report.html', 'Next: diive next'])

    def test_format_results_scenarios_and_partitioning(self):
        """Main sum and range, GPP and RECO, complete years, on a record changed by hand."""
        from diive.flux.postprocessingchain.summary import format_results
        rec = copy.deepcopy(self.rec41)
        rec['levels'].append('L4.2')
        rec['records'].update({'total': 1000, 'L3.3': {'CUT_16': 600, 'CUT_50': 500, 'CUT_84': 300}})

        def budget(second, median, n=3):
            year = {'main': median + 1, 'median': median, 'min': median - 10, 'max': median + 5,
                    'n': n, 'complete': True}
            return {'units': 'gC m-2', 'years': {'2021': year},
                    'main_member': {'ustar': 'CUT_50', **{k: v[0] for k, v in second.items()}},
                    'levels': {'ustar': ['CUT_16', 'CUT_50', 'CUT_84'], **second}}

        variants = {'partitioning': ['nt_dv', 'dt_dv']}
        rec['budget'] = {'NEE': budget({'gapfilling': ['mds']}, -100.0),
                         'GPP': budget(variants, 1400.0, 6), 'RECO': budget(variants, 1300.0, 6)}
        text = format_results({'FC': rec})
        self.assertIn('NEE: u* scenario CUT_50 (range of 3 u* scenarios)\n', text)
        self.assertIn('GPP, RECO: u* scenario CUT_50, nighttime diive (range of 3 u* scenarios '
                      'and 2 partitioning variants)', text)
        self.assertRegex(text, r'2021 +-99\.00 \(-110\.00 to -95\.00\) +1,401\.00 '
                               r'\(1,390\.00 to 1,405\.00\) +1,301\.00')
        self.assertIn('Records kept after L3.3: 50.0% (30.0% to 60.0%) of 1000 records.', text)
        # A record of an older version has no main sum
        old = copy.deepcopy(rec)
        for b in old['budget'].values():
            del b['main_member'], b['years']['2021']['main']
        shown = format_results({'FC': old})
        self.assertIn('NEE: median (range) of 3 u* scenarios\n', shown)
        self.assertIn('-100.00 (-110.00', shown)
        self.assertNotIn('*  ', text)
        self.assertNotIn('Incomplete', text)
        # A flux without a known unit has no sums
        rec['budget'], rec['levels'] = {}, rec['levels'][:-1]
        self.assertIn('No sum per year. diive does not know the unit of NEE.',
                      format_results({'FC': rec}))

    def test_format_results_before_gapfilling(self):
        from diive.flux.postprocessingchain.summary import format_results
        n = self.rec33['records']
        text = format_results({'FC': self.rec33})
        self.assertIn(f"Kept after L3.3, of {n['total']} records: CUT_50 {n['L3.3']['CUT_50']} (", text)
        self.assertNotIn('Year', text)
        rec = copy.deepcopy(self.rec33)
        rec['levels'] = ['L2']
        self.assertIn(f"Kept after L2, of {n['total']} records: {n['L2']} (", format_results({'FC': rec}))

    def _cli(self, *args):
        from diive.cli import main
        from diive.core.utils import console
        with console.console.capture() as capture:
            code = main(['fluxchain', *map(str, args)])
        return code, capture.get()

    def test_run_ends_with_results(self):
        """The results are the last text of a run. The next command continues or opens the viewer."""
        site, out = self.tmp / 'CH-AWS.toml', self.tmp / 'my run.diive'
        args = ('run', site, '--out', out, '--no-figures')
        code, text = self._cli(*args, '--until', 'L3.3')
        self.assertEqual(code, 0)
        self.assertNotIn('Summary per level', text)
        end = text[text.index('\nResults\n'):]
        self.assertIn('Kept after L3.3', end)
        self.assertIn(f"Open first: {out.resolve() / 'report.html'}\n", end)
        self.assertRegex(end, r'Next: diive fluxchain run \S*CH-AWS\.toml --out "[^"]*my run\.diive"'
                              r'\n')
        code, text = self._cli(*args, '--level', 'L4.1')
        self.assertEqual(code, 0)
        self.assertRegex(text, r'Next: diive fluxchain view "[^"]*my run\.diive"\n')

    def test_step_shows_the_results_once(self):
        from unittest import mock
        args = ('run', self.tmp / 'CH-AWS.toml', '--out', self.tmp / 'step.diive', '--no-figures',
                '--step')
        terminal = mock.patch('diive.cli._has_terminal', return_value=True)
        with mock.patch('builtins.input', side_effect=['c', 'q']), terminal:
            code, text = self._cli(*args)
        self.assertEqual(code, 0)
        self.assertEqual(text.count('\nResults\n'), 1)
        self.assertIn('Kept after L3.1', text[text.index('\nResults\n'):])
        self.assertIn('Continue with:', text)
        self.assertNotIn('Next:', text)  # one command to continue is enough
        with mock.patch('builtins.input', side_effect=['c']), terminal:
            text = self._cli(*args, '--until', 'L2')[1]
        self.assertRegex(text, r'Next: diive fluxchain run \S*CH-AWS\.toml --out \S+\n')

    def test_format_diff(self):
        from diive.flux.postprocessingchain.record import compare_records
        from diive.flux.postprocessingchain.summary import format_diff
        old = {'FC': self.rec41, 'LE': copy.deepcopy(self.rec41)}
        self.assertEqual(format_diff(old, copy.deepcopy(old)), 'No changes.')
        new = copy.deepcopy(old)
        for rec in new.values():
            rec['software']['diive'] = 'x'
        fc = new['FC']
        fc['config']['ustar_thresholds'] = [0.12]
        fc['records']['L3.3']['CUT_50'] -= 1
        y = fc['budget']['NEE']['years']['2021']
        before = y['main'] = 100.0
        old['FC'] = copy.deepcopy(old['FC'])
        old['FC']['budget']['NEE']['years']['2021']['main'] = before
        y['main'] = 90.0
        text = format_diff(old, new)
        lines = text.splitlines()
        self.assertEqual(lines[1], '  FC  config.ustar_thresholds: [0.1] -> [0.12]')
        self.assertIn('  FC, LE  software.diive: ', lines[2])
        self.assertRegex(text, r'FC +NEE +2021 \* +gC m-2 +100\.00 +90\.00 +-10\.00 +-10\.0%\n')
        self.assertIn('This is not an annual sum.', text)
        # config, 2 versions and the main sum are shown
        self.assertIn(f"{len(compare_records(old, new)) - 4} other change", text)

    def test_diff_with_a_record_without_main_sum(self):
        """The main sum is new. Against an older record, the medians are compared."""
        from diive.flux.postprocessingchain.summary import format_diff
        old, new = {'FC': copy.deepcopy(self.rec41)}, {'FC': copy.deepcopy(self.rec41)}
        b = old['FC']['budget']['NEE']
        del b['main_member'], b['years']['2021']['main']
        self.assertEqual(format_diff(old, new), 'No changes.')
        b['years']['2021']['median'] = 5.0
        text = format_diff(old, new)
        self.assertIn('(median of the u* scenarios)', text)
        self.assertRegex(text, r'NEE +2021 \* +gC m-2 +5\.00')

    def test_bad_months_and_scores(self):
        from diive.flux.postprocessingchain.summary import (format_results, level_summary,
                                                             results_blocks)
        rec = copy.deepcopy(self.rec41)
        self.assertEqual(rec['bad_months'], {})
        self.assertNotIn('WARNING', format_results({'FC': rec}))
        rec['bad_months'] = {'2023-10': 0.092}
        want = 'WARNING: FC has many values outside -100 to 70 umol m-2 s-1 in 2023-10 (9%).'
        self.assertIn(want, format_results({'FC': rec}))
        self.assertTrue(any(want in str(text) for _, text in results_blocks(rec)))
        rec['gapfilling_scores'] = {'xgb': {'test_split': 'gaps', 'scenarios': {'CUT_50': {
            'years': {'2021': {'r2': 0.8, 'rmse': 2.0, 'n_test': 120},
                      '2022': {'r2': 0.7, 'rmse': 3.0, 'n_test': 120}},
            'all': {'rmse': 2.5, 'bias': 0.1, 'n_test': 120}}}}}
        self.assertIn('2021 R2 0.8, RMSE 2; 2022 R2 0.7, RMSE 3; all years RMSE 2.5, bias 0.1, '
                      '120 test records', dict(level_summary(rec))['L4.1'])

    def test_format_diff_inputs_decisions_and_fluxes(self):
        from diive.flux.postprocessingchain.summary import format_diff
        old, new = {'FC': copy.deepcopy(self.rec33)}, {'FC': copy.deepcopy(self.rec33)}
        decision = {'variable': 'FC', 'action': 'remove', 'n_records': 5}
        old['FC']['decisions'], new['FC']['decisions'] = [decision], [{**decision, 'n_records': 4}]
        text = format_diff(old, new)
        self.assertIn('versions\n  None\n', text)  # n_records is a result
        self.assertIn('The runs have no sums per year.', text)
        self.assertIn('1 other change. Use --all to show it.', text)
        new['FC']['decisions'] = [decision, decision]
        new['FC']['inputs'][0]['sha256'] = 'changed'
        new['LE'] = self.rec33
        text = format_diff(old, new)
        self.assertIn('FC  decisions changed (1 -> 2)', text)
        self.assertRegex(text, r'FC  input .*\.csv: content changed')
        self.assertIn('LE  only in the new run', text)
        self.assertNotIn('other change', text)

    def test_cli_diff(self):
        code, text = self._cli('diff', self.out41, self.out41)
        self.assertEqual((code, text.strip()), (0, 'No changes.'))
        code, text = self._cli('diff', self.out33, self.out41)
        self.assertEqual(code, 0)
        self.assertRegex(text, r'NEE +2021 \* +gC m-2 +- +-?[\d.]+ +- +-\n')
        self.assertNotIn('gapfill_main: ', text)
        code, text = self._cli('diff', self.out33, self.out41, '--all')
        self.assertEqual(code, 0)
        self.assertIn('FC  gapfill_main: missing -> "mds"', text)
        self.assertEqual(self._cli('diff', self.out33, self.tmp / 'nope', '--all')[0], 1)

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
