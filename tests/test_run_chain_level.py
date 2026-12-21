"""Tests for run_chain_level: the flux chain run one level at a time."""
import dataclasses
import json
import unittest

import pandas as pd


def _eddypro_input():
    """EddyPro example data (CH-AWS, one month), as in test_postprocessingchain.py."""
    from diive.configs.exampledata import load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN
    df, _ = load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN()
    df = df.drop(columns=[c for c in ('SW_IN_POT', 'DAYTIME', 'NIGHTTIME') if c in df.columns])
    df['TA_1_1_1'] = df['TA_1_1_1'].bfill()
    df['SW_IN_1_1_1'] = df['SW_IN_1_1_1'].bfill()
    df['VPD_kPa'] = df['VPD_EP'].bfill().multiply(0.1)  # hPa -> kPa for MDS
    return df


_FEATURES = ['TA_1_1_1', 'SW_IN_1_1_1', 'VPD_kPa']


def _config(**kw):
    from diive.flux.postprocessingchain import FluxConfig
    base = dict(fluxcol='FC', ustar_thresholds=[0.1], ustar_labels=['CUT_50'],
                gapfill_main='mds', mds_swin='SW_IN_1_1_1', mds_ta='TA_1_1_1',
                mds_vpd='VPD_kPa', partition_method='nighttime',
                partition_ta='TA_1_1_1', partition_sw_in='SW_IN_1_1_1',
                partition_ta_f='TA_1_1_1')
    base.update(kw)
    return FluxConfig(**base)


def _levels(data, config, levels):
    from diive.flux.postprocessingchain.run_chain import run_chain_level
    for level in levels:
        data = run_chain_level(data, config, level)
    return data


class TestRunChainLevel(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from diive.flux.postprocessingchain import init_flux_data
        cls.start = init_flux_data(df=_eddypro_input(), fluxcol='FC', site_lat=46.583056,
                                   site_lon=9.790639, utc_offset=1)

    def assert_same(self, a, b, config):
        """Exact equality of the data, the levels that ran and the record."""
        from diive.flux.postprocessingchain import run_record
        pd.testing.assert_frame_equal(a.fpc_df, b.fpc_df, check_exact=True)
        pd.testing.assert_frame_equal(a.full_df, b.full_df, check_exact=True)
        self.assertEqual(a.level_ids, b.level_ids)
        self.assertEqual(a.added_columns, b.added_columns)

        def record(d):
            r = run_record(d, config=config)
            r.pop('created')
            return json.dumps(r, sort_keys=True, default=str)

        self.assertEqual(record(a), record(b))

    def test_mds_equals_run_chain(self):
        from diive.flux.postprocessingchain import CHAIN_LEVELS, run_chain
        cfg = _config()
        full = run_chain(self.start, cfg)
        self.assertEqual(full.level_ids, list(CHAIN_LEVELS))
        self.assert_same(_levels(self.start, cfg, CHAIN_LEVELS), full, cfg)

    def test_until_equals_run_chain(self):
        from diive.flux.postprocessingchain import CHAIN_LEVELS, run_chain
        cfg = _config()
        for until in ('L2', 'L3.2', 'L4.1'):
            with self.subTest(until=until):
                levels = CHAIN_LEVELS[:CHAIN_LEVELS.index(until) + 1]
                self.assert_same(_levels(self.start, cfg, levels),
                                 run_chain(self.start, cfg, until=until), cfg)

    def test_xgb_equals_run_chain(self):
        from diive.flux.postprocessingchain import run_chain
        cfg = _config(gapfill_main='xgb', gapfilling_features=_FEATURES,
                      gapfill_reduce_features=False, partition_method=None)
        full = run_chain(self.start, cfg)
        self.assertEqual(full.main_gapfill_method(), 'xgb')
        # Without partitioning, L4.1 is the last level.
        self.assert_same(_levels(self.start, cfg, ('L2', 'L3.1', 'L3.2', 'L3.3', 'L4.1')),
                         full, cfg)

    def test_order_and_skipped_levels(self):
        from diive.flux.postprocessingchain.run_chain import run_chain_level
        cfg = _config()
        with self.assertRaisesRegex(ValueError, 'one of'):
            run_chain_level(self.start, cfg, 'L5')
        with self.assertRaisesRegex(ValueError, 'Run L2 first'):
            run_chain_level(self.start, cfg, 'L3.1')
        data = _levels(self.start, cfg, ('L2', 'L3.1'))
        with self.assertRaisesRegex(ValueError, 'L3.3 needs the result of L3.2'):
            run_chain_level(data, cfg, 'L3.3')
        # Levels the config does not run.
        no_gapfill = _config(gapfill_main=None, partition_method=None)
        with self.assertRaisesRegex(ValueError, 'does not run L4.1'):
            run_chain_level(data, no_gapfill, 'L4.1')
        with self.assertRaisesRegex(ValueError, 'does not run L4.2'):
            run_chain_level(data, no_gapfill, 'L4.2')
        # Without L4.1, the level before L4.2 is L3.3.
        daytime = _config(gapfill_main=None, partition_method='daytime', partition_mode='reddyproc',
                          partition_ta=None, partition_sw_in=None,
                          partition_sw_in_f='SW_IN_1_1_1', partition_vpd_f='VPD_kPa')
        with self.assertRaisesRegex(ValueError, 'L4.2 needs the result of L3.3'):
            run_chain_level(data, daytime, 'L4.2')

    def test_rerun_l32_clears_later_levels(self):
        from diive.flux.postprocessingchain import run_chain
        from diive.flux.postprocessingchain.run_chain import run_chain_level
        cfg = _config(partition_method=None)
        data = run_chain(self.start, cfg)
        self.assertEqual(data.level_ids, ['L2', 'L3.1', 'L3.2', 'L3.3', 'L4.1'])
        new = dataclasses.replace(cfg, outlier_sigma_daytime=3.0)
        rerun = run_chain_level(data, new, 'L3.2')
        self.assertEqual(rerun.level_ids, ['L2', 'L3.1', 'L3.2'])
        self.assertFalse(rerun.levels.has_level41())
        self.assertFalse(rerun.levels.filteredseries_level33_qcf)
        self.assertEqual(set(rerun.added_columns), {'L2', 'L3.1', 'L3.2'})
        self.assert_same(rerun, run_chain(self.start, new, until='L3.2'), new)
        # The new setting changes the result.
        self.assertLess(rerun.levels.filteredseries_level32_qcf.count(),
                        data.levels.filteredseries_level32_qcf.count())
        # The run continues to the end as a fresh run with the new setting.
        self.assert_same(_levels(rerun, new, ('L3.3', 'L4.1')), run_chain(self.start, new), new)

    def test_rerun_l32_without_l33(self):
        # L3.2 ran, L3.3 not: the second run of L3.2 starts from L3.1.
        from diive.flux.postprocessingchain import run_chain
        from diive.flux.postprocessingchain.run_chain import run_chain_level
        cfg = _config()
        data = run_chain(self.start, cfg, until='L3.2')
        new = dataclasses.replace(cfg, outlier_sigma_daytime=3.0)
        self.assert_same(run_chain_level(data, new, 'L3.2'),
                         run_chain(self.start, new, until='L3.2'), new)

    def test_rerun_l32_per_level_functions_without_l33(self):
        # The per-level functions: make_level32_detector clears an earlier L3.2
        # also when L3.3 did not run (it used to build on the old L3.2 series).
        from diive.flux.postprocessingchain import run_chain
        from diive.flux.postprocessingchain.levels import make_level32_detector, run_level32

        def level32(d, sigma):
            d, sod = make_level32_detector(d)
            sod.flag_outliers_hampel_test(n_sigma_daytime=sigma, n_sigma_nighttime=5.5,
                                          showplot=False, verbose=False)
            sod.addflag()
            return run_level32(d, outlier_detector=sod)

        data = level32(run_chain(self.start, _config(), until='L3.1'), 5.5)
        again = level32(data, 3.0)
        fresh = level32(run_chain(self.start, _config(), until='L3.1'), 3.0)
        pd.testing.assert_frame_equal(again.fpc_df, fresh.fpc_df, check_exact=True)
        self.assertEqual(again.level_ids, fresh.level_ids)

    def test_rerun_l41_clears_l41_and_l42(self):
        from diive.flux.postprocessingchain import run_chain
        from diive.flux.postprocessingchain.run_chain import run_chain_level
        cfg = _config()
        data = run_chain(self.start, cfg)
        self.assertIn('L4.2', data.level_ids)
        # Another MDS mode: the old MDS columns must go, not only be overwritten.
        new = dataclasses.replace(cfg, mds_mode='oneflux')
        rerun = run_chain_level(data, new, 'L4.1')
        self.assertEqual(rerun.level_ids, ['L2', 'L3.1', 'L3.2', 'L3.3', 'L4.1'])
        self.assertFalse(rerun.levels.level42_variants())
        self.assertFalse([k for k in rerun.added_columns if k.startswith('L4.2')])
        self.assert_same(rerun, run_chain(self.start, new, until='L4.1'), new)
        self.assert_same(run_chain_level(rerun, new, 'L4.2'), run_chain(self.start, new), new)

    def test_rerun_l41_drops_other_methods(self):
        # An L4.1 method of the earlier run that the new config does not run is removed.
        from diive.flux.postprocessingchain import run_chain
        from diive.flux.postprocessingchain.run_chain import run_chain_level
        cfg = _config(partition_method=None)
        data = run_chain(self.start, cfg)
        new = _config(partition_method=None, gapfill_main='rf', gapfilling_features=_FEATURES,
                      gapfill_reduce_features=False)
        rerun = run_chain_level(data, new, 'L4.1')
        self.assertEqual(list(rerun.gapfilled_cols()), ['rf'])
        self.assertEqual(rerun.main_gapfill_method(), 'rf')
        self.assert_same(rerun, run_chain(self.start, new), new)

    def test_rerun_l42(self):
        from diive.flux.postprocessingchain import run_chain
        from diive.flux.postprocessingchain.run_chain import run_chain_level
        cfg = _config()
        data = run_chain(self.start, cfg)
        self.assert_same(run_chain_level(data, cfg, 'L4.2'), data, cfg)


if __name__ == '__main__':
    unittest.main()
