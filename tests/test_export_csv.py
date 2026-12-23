"""Tests of the CSV export of a result folder of diive fluxchain run
(postprocessingchain/export.py) and of the ``diive fluxchain export`` command."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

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
ustar_thresholds = [0.1, 0.2]
ustar_labels = ["CUT_16", "CUT_50"]
gapfill_main = "mds"
gapfill_rf = false
mds_swin = "SW_IN_1_1_1"
mds_ta = "TA_1_1_1"
mds_vpd = "VPD_kPa"
"""


def _read_csv(path, na='') -> pd.DataFrame:
    # round_trip: the default parser of pandas can change the last digit of a float
    return pd.read_csv(path, index_col=0, parse_dates=True, float_precision='round_trip',
                       na_values=[na] if na else None)


class TestExportCsv(unittest.TestCase):
    """Export a result folder of a run of the CH-AWS example data to L4.1."""

    @classmethod
    def setUpClass(cls):
        import matplotlib
        matplotlib.use('Agg')
        from diive.configs.exampledata import DIR_PATH
        from diive.core.io.project import load_project
        from diive.flux.postprocessingchain.site import run_site
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        files = Path(DIR_PATH) / 'exampledata_EDDYPRO-FLUXNET-CSV-30MIN_CH-AWS_*.csv'
        site = cls.tmp / 'CH-AWS.toml'
        site.write_text(SITE.format(pattern=files.as_posix()), encoding='utf-8')
        cls.result = run_site(site, outdir=cls.tmp / 'run.diive', until='L4.1', figures=False)
        cls.data = load_project(cls.result).data

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_data_csv_equals_parquet(self):
        from diive.flux.postprocessingchain.export import export_csv
        out = self.tmp / 'plain'
        paths = export_csv(self.result, out=out)
        self.assertEqual(paths, [out / 'data.csv'])
        self.assertGreater(int(self.data.isna().sum().sum()), 0)  # missing values are tested
        csv = _read_csv(paths[0])
        self.assertEqual(csv.index.name, self.data.index.name)
        self.assertEqual(list(csv.columns), list(self.data.columns))
        pd.testing.assert_frame_equal(csv, self.data, check_exact=True, check_freq=False)
        with open(paths[0], encoding='utf-8') as f:
            next(f)
            first = next(f)
        self.assertTrue(first.startswith(f"{self.data.index[0]:%Y-%m-%d %H:%M:%S},"))
        self.assertIn(',,', first)  # a missing value is an empty field

    def test_na_text_and_cli(self):
        from diive import cli
        out = self.tmp / 'na'
        self.assertEqual(cli.main(['fluxchain', 'export', str(self.result), '--out', str(out),
                                   '--na', '-9999']), 0)
        text = (out / 'data.csv').read_text(encoding='utf-8')
        self.assertNotIn(',,', text)
        self.assertIn('-9999', text)
        pd.testing.assert_frame_equal(_read_csv(out / 'data.csv', na='-9999'), self.data,
                                      check_exact=True, check_freq=False)

    def test_no_overwrite_without_force(self):
        from diive import cli
        from diive.flux.postprocessingchain.export import export_csv
        out = self.tmp / 'force'
        out.mkdir()
        (out / 'data.csv').write_text('old', encoding='utf-8')
        with self.assertRaises(FileExistsError):
            export_csv(self.result, out=out, levels=True)
        self.assertEqual((out / 'data.csv').read_text(encoding='utf-8'), 'old')
        self.assertFalse((out / 'chain_FC_L2.csv').exists())  # nothing was written
        self.assertEqual(cli.main(['fluxchain', 'export', str(self.result), '--out', str(out)]), 1)
        export_csv(self.result, out=out, force=True)
        self.assertNotEqual((out / 'data.csv').read_text(encoding='utf-8'), 'old')

    def test_level_files(self):
        from diive.flux.postprocessingchain.export import export_csv
        out = self.tmp / 'levels'
        paths = export_csv(self.result, out=out, levels=True)
        self.assertEqual([p.name for p in paths],
                         ['data.csv', 'chain_FC_L2.csv', 'chain_FC_L3.1.csv',
                          'chain_FC_L3.2.csv', 'chain_FC_L3.3.csv', 'chain_FC_L4.1.csv'])
        l41 = _read_csv(out / 'chain_FC_L4.1.csv')
        self.assertFalse([c for c in l41.columns if c.startswith('__')])
        # The values of the level objects that data.parquet does not hold
        for col in ('level41_mds/CUT_50/_gapfilling_df/.PREDICTIONS_QUALITY',
                    'level41_mds/CUT_50/_full/.QC', 'level41_mds/CUT_16/long_gap_mask_'):
            self.assertIn(col, l41.columns)
            self.assertNotIn(col, self.data.columns)
        added = [c for c in l41.columns if c in self.data.columns]
        self.assertIn('NEE_L3.1_L3.3_CUT_50_QCF_gfMDS', added)
        pd.testing.assert_frame_equal(l41[added], self.data[added], check_exact=True,
                                      check_freq=False)

    def test_select_level_and_flux(self):
        from diive.flux.postprocessingchain.export import export_csv
        out = self.tmp / 'select'
        paths = export_csv(self.result, out=out, level='L3.3')
        self.assertEqual([p.name for p in paths], ['chain_FC_L3.3.csv'])  # no data.csv
        with self.assertRaisesRegex(ValueError, "No flux"):
            export_csv(self.result, out=out, fluxes=['LE'], force=True)
        with self.assertRaisesRegex(ValueError, "saved level L4.2"):
            export_csv(self.result, out=out, level='L4.2', force=True)


if __name__ == '__main__':
    unittest.main()
