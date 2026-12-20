"""Tests for the annual budget over a grid of settings (sweep, #464)."""
import dataclasses
import unittest
import warnings

import numpy as np


def _start():
    from test_postprocessingchain import _eddypro_input
    from diive.flux.postprocessingchain import FluxConfig, init_flux_data
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        data = init_flux_data(df=_eddypro_input(), fluxcol='FC', site_lat=46.583056,
                              site_lon=9.790639, utc_offset=1)
    cfg = FluxConfig(fluxcol='FC', ustar_thresholds=[0.08, 0.1, 0.12],
                     ustar_labels=['CUT_16', 'CUT_50', 'CUT_84'], gapfill_main='mds',
                     mds_swin='SW_IN_1_1_1', mds_ta='TA_1_1_1', mds_vpd='VPD_kPa')
    return data, cfg


class TestSweep(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from diive.flux.postprocessingchain import sweep
        cls.data, cls.cfg = _start()
        cls.grid = {'outlier_sigma_daytime': [4.0, 7.0], 'daytime_accept_qcf_below': [1, 2]}
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            cls.budget = sweep(cls.data, cls.cfg, grid=cls.grid)

    def test_members_and_sources(self):
        b = self.budget
        self.assertEqual(b.sources, ('ustar', 'gapfilling', 'outlier_sigma_daytime',
                                     'daytime_accept_qcf_below'))
        self.assertEqual(b.levels['outlier_sigma_daytime'], [4.0, 7.0])
        self.assertEqual(b.levels['ustar'], ['CUT_16', 'CUT_50', 'CUT_84'])
        self.assertEqual(len(b.members), 4 * 3)  # 4 runs, 3 u* scenarios, one year
        self.assertEqual(b.units, 'gC m-2')
        row = b.table.loc[2021]
        self.assertEqual(row['n'], 12)
        self.assertTrue(np.isnan(row['share_gapfilling']))  # one method only
        shares = [row[f'share_{s}'] for s in ('ustar', 'outlier_sigma_daytime',
                                               'daytime_accept_qcf_below', 'interaction')]
        self.assertAlmostEqual(sum(shares), 1.0)
        self.assertGreater(row['share_daytime_accept_qcf_below'], 0)
        self.assertEqual(set(b.to_dict()['years']['2021']['shares']),
                         {'ustar', 'gapfilling', 'outlier_sigma_daytime',
                          'daytime_accept_qcf_below', 'interaction'})

    def test_run_equals_direct_run(self):
        from diive.flux.postprocessingchain import annual_budget, annual_units, run_chain
        meta = dataclasses.replace(self.data.meta, daytime_accept_qcf_below=1)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = run_chain(dataclasses.replace(self.data, meta=meta),
                               dataclasses.replace(self.cfg, outlier_sigma_daytime=7.0))
        gain, units = annual_units(result)
        direct = annual_budget(result, gain=gain, units=units).members
        m = self.budget.members
        swept = m[(m['outlier_sigma_daytime'] == 7.0) & (m['daytime_accept_qcf_below'] == 1)]
        np.testing.assert_array_equal(swept['sum'].to_numpy(), direct['sum'].to_numpy())
        # The input container is not changed
        self.assertEqual(self.data.meta.daytime_accept_qcf_below, 2)
        self.assertEqual(list(self.data.level_ids), [])

    def test_plot(self):
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib.figure import Figure
        ax = Figure().add_subplot()
        self.budget.plot(ax=ax)
        # All members, u* and the two settings: the method has one level, no bar
        self.assertEqual(len(ax.patches), 4)
        labels = [t.get_text() for t in ax.get_yticklabels()]
        self.assertIn('daytime_accept_qcf_below', labels)
        self.assertNotIn('gap-filling method', labels)

    def test_errors(self):
        from diive.flux.postprocessingchain import run_level2, sweep
        with self.assertRaisesRegex(ValueError, r"unknown setting\(s\) \['sigma'\]"):
            sweep(self.data, self.cfg, grid={'sigma': [1, 2]})
        with self.assertRaisesRegex(ValueError, 'at least two values'):
            sweep(self.data, self.cfg, grid={'outlier_sigma_daytime': [4.0]})
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            later = run_level2(self.data)
        with self.assertRaisesRegex(ValueError, 'before any level ran'):
            sweep(later, self.cfg, grid={'outlier_sigma_daytime': [4.0, 7.0]})


if __name__ == '__main__':
    unittest.main()
