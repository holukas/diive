"""Random error of the flux in the annual budget (#464, step 2)."""
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from diive.flux.postprocessingchain import annual_budget

# Noise (1 sigma) of the measured flux per u* scenario
NOISE = {'CUT_16': 1.0, 'CUT_50': 2.0, 'CUT_84': 3.0}


def _synthetic():
    """One year of a constant flux with white noise, 70 % measured, constant drivers.

    Every record is similar to every other, so PAS20 method 1 estimates the noise.
    """
    rng = np.random.default_rng(42)
    ix = pd.date_range('2021-01-01 00:15', '2021-12-31 23:45', freq='30min')
    gap = rng.random(len(ix)) > 0.7
    fpc, cols, measured = {}, {}, {}
    for method, offset in (('mds', 0.0), ('rf', 0.5)):
        cols[method], measured[method] = {}, {}
        for scen, sd in NOISE.items():
            meas = pd.Series(1.0 + rng.normal(0, sd, len(ix)), index=ix).where(~gap)
            mcol, gcol = f"NEE_{scen}_QCF", f"NEE_{scen}_gf{method.upper()}"
            fpc[mcol] = meas
            fpc[gcol] = meas.fillna(1.0 + offset)
            cols[method][scen], measured[method][scen] = gcol, mcol
    full = pd.DataFrame({'TA': 10.0, 'VPD': 0.5, 'SW_IN': 100.0}, index=ix)
    mds = SimpleNamespace(ta='TA', vpd='VPD', swin='SW_IN', vpd_in_kpa=True)
    scenarios = SimpleNamespace(reference_labels=(),
                                percentiles={'CUT_16': 16, 'CUT_50': 50, 'CUT_84': 84})
    levels = SimpleNamespace(ustar_scenarios=scenarios, ustar_reference=None,
                             level41_mds={'CUT_50': mds})
    return SimpleNamespace(meta=SimpleNamespace(outname='NEE', fluxcol='FC'),
                           fpc_df=pd.DataFrame(fpc), full_df=full, levels=levels,
                           gapfilled_cols=lambda: cols, nongapfilled_cols=lambda: measured,
                           partitioned_cols=lambda: {}, main_gapfill_method=lambda: 'mds')


class TestBudgetRandomError(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.data = _synthetic()
        cls.off = annual_budget(cls.data, gain=2.0, units='g', methods='all')
        cls.on = annual_budget(cls.data, gain=2.0, units='g', random_error=True, methods='all')

    def test_off_is_unchanged(self):
        self.assertNotIn('random_sd', self.off.table.columns)
        self.assertIsNone(self.off.random_member)
        d = self.off.to_dict()
        self.assertNotIn('random_error', d)
        self.assertNotIn('random_sd', d['years']['2021'])
        # The option adds the random error and changes nothing else
        pd.testing.assert_frame_equal(self.on.table.drop(columns='random_sd'), self.off.table)
        pd.testing.assert_frame_equal(self.on.members, self.off.members)

    def test_reference_member_and_value(self):
        # The scenario nearest to the 50th percentile, gap-filled by MDS
        self.assertEqual(self.on.random_member,
                         {'ustar': 'CUT_50', 'gapfilling': 'mds', 'column': 'NEE_CUT_50_gfMDS',
                          'measured_column': 'NEE_CUT_50_QCF'})
        # Measured records only, independent errors: gain * noise * sqrt(n measured)
        n = self.data.fpc_df['NEE_CUT_50_QCF'].notna().sum()
        expected = 2.0 * NOISE['CUT_50'] * np.sqrt(n)
        self.assertAlmostEqual(self.on.table.loc[2021, 'random_sd'] / expected, 1, delta=0.05)
        d = self.on.to_dict()
        self.assertEqual(d['random_error']['method'], 'PAS20')
        self.assertEqual(d['random_error']['records'], 'measured')
        self.assertEqual(d['random_error']['member']['ustar'], 'CUT_50')
        self.assertEqual(d['years']['2021']['random_sd'],
                         round(float(self.on.table.loc[2021, 'random_sd']), 2))
        # Not part of the method spread
        self.assertEqual(self.on.table.loc[2021, 'share_ustar'],
                         self.off.table.loc[2021, 'share_ustar'])

    def test_explicit_member_and_drivers(self):
        with self.assertRaisesRegex(ValueError, 'no MDS run'):
            annual_budget(self.data, methods='all', random_error=True, random_member=('CUT_84', 'rf'))
        with self.assertRaisesRegex(ValueError, 'is not a member'):
            annual_budget(self.data, random_error=True, random_member=('CUT_99', 'mds'))
        with self.assertRaisesRegex(ValueError, r"needs the key\(s\) \['swin'\]"):
            annual_budget(self.data, methods='all', random_error=True, random_member=('CUT_84', 'rf'),
                          random_drivers={'ta': 'TA', 'vpd': 'VPD'})
        b = annual_budget(self.data, methods='all', random_error=True, random_member=('CUT_84', 'rf'),
                          random_drivers={'ta': 'TA', 'vpd': 'VPD', 'swin': 'SW_IN'})
        self.assertEqual(b.random_member['column'], 'NEE_CUT_84_gfRF')
        n = self.data.fpc_df['NEE_CUT_84_QCF'].notna().sum()
        self.assertAlmostEqual(b.table.loc[2021, 'random_sd'] / (NOISE['CUT_84'] * np.sqrt(n)),
                               1, delta=0.05)

    def test_not_for_partitioned(self):
        with self.assertRaisesRegex(ValueError, 'not for GPP'):
            annual_budget(self.data, variable='GPP', random_error=True)

    def test_plot(self):
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib.figure import Figure
        ax = Figure().add_subplot()
        self.on.plot(ax=ax)
        self.assertEqual(len(ax.patches), 4)
        labels = [t.get_text() for t in ax.get_yticklabels()]
        self.assertEqual(labels[0], 'random error (1 sigma)')  # the bottom bar
        row = self.on.table.loc[2021]
        bar = ax.patches[-1]
        self.assertAlmostEqual(bar.get_width(), 2 * row['random_sd'])
        self.assertAlmostEqual(bar.get_x(), row['median'] - row['random_sd'])
        self.assertTrue(any('statistical uncertainty' in t.get_text() for t in ax.texts))
        ax = Figure().add_subplot()
        self.off.plot(ax=ax)
        self.assertEqual(len(ax.patches), 3)


def _eddypro_input():
    """EddyPro example data (CH-AWS) as ``_eddypro_input()`` in test_postprocessingchain.py."""
    from diive.configs.exampledata import load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN
    df, _ = load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN()
    df = df.drop(columns=[c for c in ('SW_IN_POT', 'DAYTIME', 'NIGHTTIME') if c in df.columns])
    df['TA_1_1_1'] = df['TA_1_1_1'].bfill()
    df['SW_IN_1_1_1'] = df['SW_IN_1_1_1'].bfill()
    df['VPD_kPa'] = df['VPD_EP'].bfill().multiply(0.1)  # hPa -> kPa for MDS
    return df


class TestBudgetRandomErrorChain(unittest.TestCase):
    """The random error from a real chain run, with the drivers of its MDS run."""

    def test_chain(self):
        from diive.flux.postprocessingchain import (FluxConfig, annual_units, init_flux_data,
                                                    run_chain)
        data = init_flux_data(df=_eddypro_input(), fluxcol='FC',
                              site_lat=46.583056, site_lon=9.790639, utc_offset=1)
        cfg = FluxConfig(
            fluxcol='FC',
            ustar_thresholds=[0.05, 0.1], ustar_labels=['CUT_16', 'CUT_50'],
            outlier_sigma_daytime=5.5, outlier_sigma_nighttime=5.5,
            level2_test_settings={'ssitc': {'apply': True, 'setflag_timeperiod': None}},
            gapfill_main='mds', gapfill_rf=False, gapfill_xgb=False, gapfill_mds=True,
            mds_swin='SW_IN_1_1_1', mds_ta='TA_1_1_1', mds_vpd='VPD_kPa',
        )
        out = run_chain(data, cfg)
        gain, unit = annual_units(out)
        off = annual_budget(out, gain=gain, units=unit)
        on = annual_budget(out, gain=gain, units=unit, random_error=True)
        self.assertEqual(on.to_dict()['years'].keys(), off.to_dict()['years'].keys())
        member = on.random_member
        self.assertEqual(member['gapfilling'], 'mds')
        self.assertIn(member['ustar'], ('CUT_16', 'CUT_50'))
        self.assertEqual(member['column'], out.gapfilled_cols()['mds'][member['ustar']])
        sd = on.table['random_sd']
        self.assertTrue((sd > 0).all() and np.isfinite(sd).all())
        d = on.to_dict()
        for year, row in d['years'].items():
            self.assertEqual({k: v for k, v in row.items() if k != 'random_sd'},
                             off.to_dict()['years'][year])


if __name__ == '__main__':
    unittest.main()
