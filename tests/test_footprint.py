"""Tests for the flux footprint prediction (FFP) of Kljun et al. (2015).

The expected numbers come from the FFP Python code of the authors (version 1.42), run on
the same inputs. The full comparison (bitwise, 50 cases) is the parity harness in
diive-data/references/footprint_parity/.
"""
import unittest

import numpy as np
import pandas as pd

from diive.flux.lowres.footprint import ffp_climatology, ffp_footprint

RTOL = 1e-12

# Eight records. Record 3 (h = 9 m) and record 4 (ustar = 0.05) are invalid.
SERIES = dict(zm=[20., 22., 18., 20., 25., 15., 20., 21.],
              h=[1500., 900., 1200., 9., 2000., 600., 800., 1100.],
              ol=[-50., 200., -500., -100., 30., -20., 1000., -2000.],
              sigmav=[0.6, 0.4, 0.8, 0.6, 0.3, 1.1, 0.5, 0.7],
              ustar=[0.4, 0.3, 0.5, 0.4, 0.05, 0.25, 0.35, 0.6],
              wind_dir=[210., 225., 190., 200., 45., 260., 300., 15.])
UMEAN = [3., 4., 5., 3., 2., 6., 3., 4.]


class TestFootprintSingle(unittest.TestCase):

    def test_z0_matches_reference(self):
        res = ffp_footprint(zm=20., h=1500., ol=-50., sigmav=0.6, ustar=0.4, z0=0.15,
                            wind_dir=30., verbose=0)
        np.testing.assert_allclose(res.x_ci_max, 72.68758765611294, rtol=RTOL)
        np.testing.assert_allclose(
            res.f_ci[[0, 10, 100, 500, -1]],
            [9.830452903555068e-21, 0.0018571070028968345, 0.001189943748278819,
             7.223264520977381e-05, 1.9113813325184526e-05], rtol=RTOL)
        self.assertEqual(res.f_2d.shape, (1001, 1501))
        np.testing.assert_allclose(res.f_2d.sum(), 0.1533259468996805, rtol=RTOL)
        np.testing.assert_allclose(
            res.f_2d[100, 700:705],
            [1.206876444775538e-07, 1.4455542506445563e-07, 1.7251335241843254e-07,
             2.0512933410891955e-07, 2.4302422189780646e-07], rtol=RTOL)
        np.testing.assert_allclose([res.x_2d[100, 700], res.y_2d[100, 700]],
                                   [239.44493039203954, 165.51368491323737], rtol=RTOL)
        np.testing.assert_allclose(
            res.fr,
            [6.36492706904385e-05, 4.55605064332882e-05, 3.107597791281308e-05,
             2.0275786179173592e-05, 1.2460156025758266e-05, 6.8777003047535125e-06,
             3.2317215095801916e-06, 1.1367507878256856e-06], rtol=RTOL)
        self.assertEqual(len(res.xr[7]), 717)
        np.testing.assert_allclose(res.xr[7][:3], [18.314632647710702, 16.00391750237121,
                                                   13.76195988731779], rtol=RTOL)
        np.testing.assert_allclose(res.yr[7][:3], [16.76884825936056, 17.750914228625014,
                                                   18.852071733747913], rtol=RTOL)

    def test_umean_matches_reference(self):
        res = ffp_footprint(zm=20., h=1500., ol=-50., sigmav=0.6, ustar=0.4, umean=3.2,
                            wind_dir=30., rs=None, verbose=0)
        np.testing.assert_allclose(res.x_ci_max, 56.44263609195215, rtol=RTOL)
        np.testing.assert_allclose(res.f_2d.sum(), 0.254285495974613, rtol=RTOL)
        np.testing.assert_allclose(res.f_ci[100], 0.0015324256005327325, rtol=RTOL)
        self.assertIsNone(res.fr)

    def test_z0_wins_over_umean(self):
        kw = dict(zm=20., h=1500., ol=-50., sigmav=0.6, ustar=0.4, rs=None, verbose=0)
        a = ffp_footprint(**kw, z0=0.15)
        b = ffp_footprint(**kw, z0=0.15, umean=3.2)
        np.testing.assert_array_equal(a.f_2d, b.f_2d)

    def test_footprint_lies_upwind(self):
        # Wind from the north: the footprint peak lies north of the tower
        res = ffp_footprint(zm=20., h=1500., ol=-50., sigmav=0.6, ustar=0.4, z0=0.15,
                            wind_dir=0., rs=None, verbose=0)
        i, j = np.unravel_index(np.argmax(res.f_2d), res.f_2d.shape)
        self.assertGreater(res.y_2d[i, j], 0.)
        self.assertAlmostEqual(res.x_2d[i, j], 0., delta=1.)

    def test_crop_keeps_orientation(self):
        kw = dict(zm=20., h=1500., ol=-50., sigmav=0.6, ustar=0.4, z0=0.15, verbose=0)
        full = ffp_footprint(**kw)
        cropped = ffp_footprint(**kw, crop=True)
        self.assertLess(cropped.f_2d.size, full.f_2d.size)
        # x still runs along axis 0, the cropped grid is a block of the full one
        self.assertTrue(np.all(cropped.y_2d[:, 0] == cropped.y_2d[0, 0]))
        i0 = np.where(full.x_2d[:, 0] == cropped.x_2d[0, 0])[0][0]
        j0 = np.where(full.y_2d[0] == cropped.y_2d[0, 0])[0][0]
        ni, nj = cropped.f_2d.shape
        np.testing.assert_array_equal(cropped.f_2d, full.f_2d[i0:i0 + ni, j0:j0 + nj])
        # The 80 % contour lies inside the cropped grid
        self.assertGreater(cropped.xr[-1].min(), cropped.x_2d.min())
        self.assertLess(cropped.xr[-1].max(), cropped.x_2d.max())

    def test_rs_forms(self):
        kw = dict(zm=20., h=1500., ol=-50., sigmav=0.6, ustar=0.4, z0=0.15, verbose=0)
        self.assertEqual(ffp_footprint(**kw, rs=80).rs, [0.8])
        self.assertEqual(ffp_footprint(**kw, rs=95).rs, [0.9])
        self.assertEqual(ffp_footprint(**kw, rs=[50., 20., 95.]).rs, [0.2, 0.5])

    def test_invalid_input_raises(self):
        kw = dict(zm=20., h=1500., ol=-50., sigmav=0.6, ustar=0.4, z0=0.15)
        for change in (dict(ustar=0.05), dict(h=9.), dict(zm=2000.), dict(sigmav=0.),
                       dict(ol=-1.), dict(wind_dir=361.), dict(z0=None), dict(ustar=np.nan),
                       dict(z0=2.)):
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    ffp_footprint(**{**kw, **change}, verbose=0)
        # In the roughness sublayer only with rslayer=True
        res = ffp_footprint(**{**kw, 'z0': 2.}, rslayer=True, rs=None, verbose=0)
        self.assertTrue(np.isfinite(res.x_ci_max))


class TestFootprintClimatology(unittest.TestCase):

    def test_z0_matches_reference(self):
        res = ffp_climatology(**SERIES, z0=0.2, nx=200, verbose=0)
        self.assertEqual(res.n, 6)
        np.testing.assert_array_equal(res.valid, [1, 1, 1, 0, 0, 1, 1, 1])
        self.assertEqual(res.fclim_2d.shape, (201, 201))
        np.testing.assert_allclose(res.fclim_2d.sum(), 0.008912522700363978, rtol=RTOL)
        np.testing.assert_allclose(
            res.fclim_2d[94, 96:99],
            [2.8550753313385744e-05, 3.0453638291777903e-05, 2.8899531022502e-05], rtol=RTOL)
        np.testing.assert_allclose(
            res.fr,
            [1.6445713974268354e-05, 1.1131434730762096e-05, 7.653954722274407e-06,
             4.916029682841799e-06, 2.844484502191049e-06, 1.5111685668716127e-06,
             6.617051078401439e-07, 2.0978478343427679e-07], rtol=RTOL)
        self.assertEqual(len(res.xr[4]), 129)
        np.testing.assert_allclose(res.xr[4][:3], [-60.00000000000001, -50.64150299202055, -50.0],
                                   rtol=RTOL)
        np.testing.assert_allclose(res.yr[4][:3], [-230.5589574022812, -230.0, -229.96705695542116],
                                   rtol=RTOL)

    def test_umean_unsmoothed_matches_reference(self):
        res = ffp_climatology(**SERIES, umean=UMEAN, nx=200, smooth_data=False, rs=None, verbose=0)
        self.assertEqual(res.n, 6)
        np.testing.assert_allclose(res.fclim_2d.sum(), 0.008894159246219651, rtol=RTOL)
        np.testing.assert_allclose(res.fclim_2d.max(), 3.3391206717052126e-05, rtol=RTOL)

    def test_series_with_missing_values(self):
        # A record with a missing input is skipped, as if it were not there
        df = pd.DataFrame(SERIES)
        df.loc[2, 'ol'] = np.nan
        res = ffp_climatology(**{c: df[c] for c in df}, z0=0.2, nx=200, rs=None, verbose=0)
        dropped = df.drop(index=2)
        ref = ffp_climatology(**{c: dropped[c] for c in dropped}, z0=0.2, nx=200, rs=None, verbose=0)
        self.assertEqual(res.n, 5)
        self.assertFalse(res.valid[2])
        np.testing.assert_array_equal(res.fclim_2d, ref.fclim_2d)

    def test_worker_processes_give_same_result(self):
        rng = np.random.default_rng(5)
        n = 120
        kw = dict(zm=20., h=rng.uniform(300., 2000., n), ol=rng.uniform(-500., -20., n),
                  sigmav=rng.uniform(0.3, 1., n), ustar=rng.uniform(0.2, 0.7, n),
                  wind_dir=rng.uniform(0., 360., n), z0=0.2, nx=150, rs=None, verbose=0)
        one = ffp_climatology(**kw, n_jobs=1)
        two = ffp_climatology(**kw, n_jobs=2)
        np.testing.assert_array_equal(one.fclim_2d, two.fclim_2d)

    def test_domain_from_dx_and_nx(self):
        res = ffp_climatology(**SERIES, z0=0.2, dx=4., nx=100, rs=None, verbose=0)
        self.assertEqual(res.x_2d.shape, (101, 101))
        self.assertEqual((res.x_2d.min(), res.x_2d.max()), (-200., 200.))

    def test_cell_height_from_ny(self):
        # #452: without domain or dx the reference took dy from nx, so with nx != ny
        # the contour levels used the wrong cell area and most lines were missing.
        kw = dict(**SERIES, z0=0.2, nx=200, ny=100, verbose=0)
        res = ffp_climatology(**kw)
        ref = ffp_climatology(**kw, domain=[-1000., 1000., -1000., 1000.])
        np.testing.assert_array_equal(res.fclim_2d, ref.fclim_2d)
        self.assertEqual(res.fr, ref.fr)
        self.assertTrue(all(fr is not None for fr in res.fr))

    def test_rs_list_with_100_percent(self):
        # #452: a list holding 1.0 (fractions) or 100 (percent) was divided by 100.
        from diive.flux.lowres.footprint import _normalize_rs
        self.assertEqual(_normalize_rs([0.1, 0.5, 1.0], 0), [0.1, 0.5])
        self.assertEqual(_normalize_rs([10, 50, 100], 0), [0.1, 0.5])
        self.assertEqual(_normalize_rs([1, 50], 0), [0.01, 0.5])
        self.assertIsNone(_normalize_rs([0.95], 0))
        res = ffp_footprint(zm=20., h=1500., ol=-50., sigmav=0.6, ustar=0.4, z0=0.15,
                            rs=[0.1, 0.5, 1.0], verbose=0)
        self.assertEqual(res.rs, [0.1, 0.5])

    def test_crop(self):
        full = ffp_climatology(**SERIES, z0=0.2, nx=200, verbose=0)
        cropped = ffp_climatology(**SERIES, z0=0.2, nx=200, crop=True, verbose=0)
        self.assertLess(cropped.fclim_2d.size, full.fclim_2d.size)
        self.assertGreater(cropped.xr[-1].min(), cropped.x_2d.min())
        self.assertLess(cropped.yr[-1].max(), cropped.y_2d.max())

    def test_errors(self):
        with self.assertRaises(ValueError):
            ffp_climatology(**{**SERIES, 'ol': SERIES['ol'][:-1]}, z0=0.2, nx=200, verbose=0)
        with self.assertRaises(ValueError):
            ffp_climatology(**{**SERIES, 'ustar': [0.05] * 8}, z0=0.2, nx=200, verbose=0)
        with self.assertRaises(ValueError):
            ffp_climatology(**SERIES, nx=200, verbose=0)


class TestReviewFixes(unittest.TestCase):
    """Footprint review 2026-12 (L469-L488 in devnotes/CODE_REVIEW_FINDINGS.md)."""
    KW = dict(zm=20., h=1500., ol=-50., sigmav=0.6, ustar=0.4, z0=0.15)

    def test_non_finite_inputs(self):
        # L469: an infinite ustar, sigmav, umean, zm or z0 is invalid, not a NaN field
        for change in (dict(ustar=np.inf), dict(sigmav=np.inf), dict(zm=np.inf),
                       dict(z0=np.inf), dict(z0=None, umean=np.inf),
                       dict(z0=None, umean=3., ustar=np.inf)):
            with self.subTest(change=change):
                with self.assertRaisesRegex(ValueError, 'finite'):
                    ffp_footprint(**{**self.KW, **change}, verbose=0)
        # An infinite h or ol is a valid limit
        for change in (dict(h=np.inf), dict(ol=np.inf), dict(ol=-np.inf)):
            self.assertTrue(np.isfinite(ffp_footprint(**{**self.KW, **change}, verbose=0).x_ci_max))
        for name in ('ustar', 'sigmav'):
            with self.subTest(name=name):
                series = {**SERIES, name: [np.inf] + SERIES[name][1:]}
                res = ffp_climatology(**series, umean=UMEAN, nx=200, rs=None, verbose=0)
                ref = ffp_climatology(**{k: v[1:] for k, v in SERIES.items()}, umean=UMEAN[1:],
                                      nx=200, rs=None, verbose=0)
                self.assertEqual(res.n, 5)
                self.assertFalse(res.valid[0])
                np.testing.assert_array_equal(res.fclim_2d, ref.fclim_2d)

    def test_zm_equal_h_and_invalid_rs(self):
        # L474: zm = h gave ZeroDivisionError, and in a climatology a zero footprint
        with self.assertRaises(ValueError):
            ffp_footprint(**{**self.KW, 'h': 20.}, verbose=0)
        series = {**SERIES, 'h': [20.] + SERIES['h'][1:]}
        self.assertEqual(ffp_climatology(**series, z0=0.2, nx=200, rs=None, verbose=0).n, 5)
        for rs in ([], [np.nan, 0.5], [-0.1, 0.5], [0], 0.):
            with self.subTest(rs=rs):
                with self.assertRaises(ValueError):
                    ffp_footprint(**self.KW, rs=rs, verbose=0)

    def test_dx_that_does_not_divide_the_domain(self):
        # L473: 600 m / 7 m gives 85 cells of 7.06 m. The contour levels used 7 m, so
        # each contour held 1.7 % more than r. Now the same as with nx=85.
        kw = dict(**SERIES, z0=0.2, domain=[-300., 300., -300., 300.], verbose=0)
        res = ffp_climatology(**kw, dx=7.)
        ref = ffp_climatology(**kw, nx=85)
        np.testing.assert_array_equal(res.fclim_2d, ref.fclim_2d)
        self.assertEqual(res.fr, ref.fr)

    def test_grid_arguments(self):
        # L482: a whole float nx was ignored (default 1001 x 1001 grid), invalid grids
        # failed deep inside numpy or contourpy
        res = ffp_climatology(**SERIES, z0=0.2, nx=200., rs=None, verbose=0)
        self.assertEqual(res.fclim_2d.shape, (201, 201))
        for grid in (dict(nx=0), dict(nx=-5), dict(nx=20.5), dict(dx=0.), dict(dx=-2.),
                     dict(dx=np.nan), dict(domain=[-100., np.nan, -100., 100.]),
                     dict(domain=[100., -100., -100., 100.]),
                     dict(domain=[-100., 100., -100., 100.], dx=5000.)):
            with self.subTest(**grid):
                with self.assertRaises(ValueError):
                    ffp_climatology(**SERIES, z0=0.2, rs=None, verbose=0, **grid)

    def test_n_jobs(self):
        # L483: n_jobs=-2 ran on one worker, as did 0. Negative counts back from all
        # cores as in joblib, and no more workers than blocks of cells.
        from unittest import mock
        import joblib
        used = []

        def parallel(n_jobs, **_):
            used.append(n_jobs)
            return lambda tasks: (f(*a, **k) for f, a, k in tasks)

        rng = np.random.default_rng(3)
        n = 300
        kw = dict(zm=20., h=np.full(n, 1000.), ol=rng.uniform(-500., -20., n),
                  sigmav=np.full(n, 0.6), ustar=np.full(n, 0.4),
                  wind_dir=rng.uniform(0., 360., n), z0=0.2, nx=200, rs=None, verbose=0)
        with mock.patch('os.cpu_count', return_value=8), \
                mock.patch.object(joblib, 'Parallel', parallel):
            for n_jobs in (-2, -1, 3):
                ffp_climatology(**kw, n_jobs=n_jobs)
        self.assertEqual(used, [5, 5, 3])  # -2: 7 cores, but 201 x 201 cells are 5 blocks
        with self.assertRaises(ValueError):
            ffp_climatology(**kw, n_jobs=0)

    def test_all_records_rejected_names_the_reason(self):
        # L487: only "No valid footprint was calculated." before
        # Record 3 (h = 9 m) fails an earlier check
        with self.assertRaisesRegex(ValueError, r'Most common reason \(7 of 8 records\).*'
                                                r'roughness sublayer'):
            ffp_climatology(**SERIES, z0=5., nx=200, verbose=0)

    def test_zero_climatology_warns(self):
        # L475: a domain without the tower (wind from the south-west) gave a zero field
        # with only the contour warning
        from unittest import mock
        series = {**SERIES, 'wind_dir': [225.] * 8}
        with mock.patch('diive.flux.lowres.footprint.warn') as warn:
            res = ffp_climatology(**series, z0=0.2, domain=[100., 600., 100., 600.], nx=100,
                                  verbose=0)
        self.assertFalse((res.fclim_2d > 0).any())
        self.assertTrue(any('zero in every cell' in c.args[0] for c in warn.call_args_list))

    def test_input_columns_short_names(self):
        # L485: 'h' (a BLH column) was taken for H, 'l' for L and 'ws' for WS
        from diive.flux.lowres.footprint import ffp_input_columns
        cols = ffp_input_columns(['h', 'l', 'ws', 'ustar', 'mo_length'])
        self.assertEqual((cols['heat_flux'], cols['ol'], cols['umean'], cols['ustar']),
                         ('', 'mo_length', '', 'ustar'))
        # A BLH column named h is the boundary-layer height (exact name only)
        self.assertEqual(cols['h'], 'h')
        self.assertEqual(ffp_input_columns(['H'])['h'], '')

    def test_scalar_h(self):
        # One boundary-layer height for all records gives the same result as an array
        n = len(SERIES['ustar'])
        series = {**SERIES, 'h': [1000.] * n}
        ref = ffp_climatology(**series, z0=0.2, nx=100, verbose=0)
        res = ffp_climatology(**{**series, 'h': 1000.}, z0=0.2, nx=100, verbose=0)
        np.testing.assert_array_equal(res.fclim_2d, ref.fclim_2d)
        np.testing.assert_array_equal(res.valid, ref.valid)
        with self.assertRaisesRegex(ValueError, 'h must be a single value'):
            ffp_climatology(**{**series, 'h': [1000.] * (n - 1)}, z0=0.2, nx=100, verbose=0)

    def test_climatology_from_data(self):
        # L488: the workflow of the GUI tab as one library function
        from diive.flux.lowres.boundarylayer import boundary_layer_height
        from diive.flux.lowres.footprint import ffp_climatology_from_data
        idx = pd.date_range('2021-07-01 00:15', periods=96, freq='30min')
        rng = np.random.default_rng(1)
        df = pd.DataFrame(dict(USTAR=rng.uniform(0.2, 0.5, 96), L=rng.uniform(-200., -20., 96),
                               V_SIGMA=0.6, WD=rng.uniform(0., 360., 96), H=100., TA=20.),
                          index=idx)
        site = dict(lat=47., lon=8., utc_offset=1)
        grid = dict(domain=[-300., 300., -300., 300.], nx=100)
        res = ffp_climatology_from_data(df, 10., 'USTAR', 'L', 'V_SIGMA', 'WD', z0=0.1,
                                        blh=dict(heat_flux='H', ta='TA'), end='2021-07-01',
                                        records='unstable', **site, **grid, n_jobs=1,
                                        verbose=0)
        day = df.loc[:'2021-07-01']
        h = boundary_layer_height(day['USTAR'], day['L'], day['H'], day['TA'], verbose=0,
                                  **site)['BLH']
        pd.testing.assert_series_equal(res.blh, h)
        ref = ffp_climatology(zm=10., h=h, ol=day['L'], sigmav=day['V_SIGMA'],
                              ustar=day['USTAR'], wind_dir=day['WD'], z0=0.1, **grid,
                              n_jobs=1, verbose=0)
        np.testing.assert_array_equal(res.climatology.fclim_2d, ref.fclim_2d)
        self.assertEqual(res.n_records, 48)
        with self.assertRaisesRegex(ValueError, 'No records in the date range'):
            ffp_climatology_from_data(df, 10., 'USTAR', 'L', 'V_SIGMA', 'WD', z0=0.1, h=1000.,
                                      start='2022-01-01', verbose=0)
        with self.assertRaisesRegex(ValueError, 'No records of this kind'):
            ffp_climatology_from_data(df, 10., 'USTAR', 'L', 'V_SIGMA', 'WD', z0=0.1, h=1000.,
                                      records='stable', verbose=0)
        with self.assertRaises(ValueError):  # day/night records need the site
            ffp_climatology_from_data(df, 10., 'USTAR', 'L', 'V_SIGMA', 'WD', z0=0.1, h=1000.,
                                      records='daytime', verbose=0)


class TestFootprintCodegen(unittest.TestCase):

    def run_code(self, code: str, **namespace) -> dict:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        ns = dict(namespace)
        exec(compile(code, '<ffp_footprint_to_code>', 'exec'), ns)
        plt.close('all')
        return ns

    def test_code_gives_the_same_footprint(self):
        from diive.flux.lowres.codegen import ffp_footprint_to_code
        kw = dict(zm=20., h=1500., ol=-50., sigmav=0.6, ustar=0.4)
        cases = [
            (dict(z0=0.15, wind_dir=230.), {}),
            (dict(umean=3.), dict(rs=[0.5, 0.9], nx=800, crop=True)),
            (dict(z0=0.15), dict(rs=None)),
        ]
        for extra, opts in cases:
            with self.subTest(**extra, **opts):
                code = ffp_footprint_to_code(**kw, **extra, **opts)
                fp = self.run_code(code)['fp']
                ref = ffp_footprint(**kw, **extra, **opts, verbose=0)
                self.assertEqual(fp.x_ci_max, ref.x_ci_max)
                np.testing.assert_array_equal(fp.f_2d, ref.f_2d)
                self.assertEqual(fp.rs, ref.rs)

    def test_climatology_code_gives_the_same_climatology(self):
        """The snippet of the GUI's climatology mode reproduces the library steps."""
        from diive.configs.exampledata import load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN
        from diive.flux.lowres.boundarylayer import boundary_layer_height
        from diive.flux.lowres.codegen import ffp_climatology_to_code
        from diive.variables.radiation import potrad
        df, _ = load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN()
        df = df[['USTAR', 'MO_LENGTH', 'V_SIGMA', 'WD', 'WS', 'H', 'TA_EP', 'PA_EP']].copy()
        df['v_var'] = df['V_SIGMA'] ** 2
        df['BLH'] = 1200.
        site = dict(lat=46.583, lon=9.79, utc_offset=1)
        grid = dict(domain=[-100., 100., -100., 100.], nx=100)
        cols = dict(ustar='USTAR', ol='MO_LENGTH', wind_dir='WD')

        # h estimated, daytime records of a date range, mean wind speed
        sel = df.loc['2021-07-05':'2021-07-12']
        h = boundary_layer_height(sel['USTAR'], sel['MO_LENGTH'], sel['H'], sel['TA_EP'],
                                  pa=sel['PA_EP'], gamma=0.02, verbose=0, **site)['BLH']
        keep = potrad(sel.index, **site) > 0
        day = sel[keep]
        ref_blh = ffp_climatology(zm=1.03, h=h[keep], ol=day['MO_LENGTH'],
                                  sigmav=day['V_SIGMA'], ustar=day['USTAR'],
                                  wind_dir=day['WD'], umean=day['WS'], **grid, verbose=0)
        # Constant h, stable records, z0, the variance of v, own contours
        stable = df[df['MO_LENGTH'] > 0]
        ref_const = ffp_climatology(zm=1.03, h=[1200.] * len(stable), ol=stable['MO_LENGTH'],
                                    sigmav=np.sqrt(stable['v_var']), ustar=stable['USTAR'],
                                    wind_dir=stable['WD'], z0=0.03, rs=[0.5, 0.7], **grid,
                                    n_jobs=1, verbose=0)
        # h from a column, all records
        ref_col = ffp_climatology(zm=1.03, h=df['BLH'], ol=df['MO_LENGTH'],
                                  sigmav=df['V_SIGMA'], ustar=df['USTAR'], wind_dir=df['WD'],
                                  umean=df['WS'], **grid, verbose=0)
        cases = [
            (dict(sigmav='V_SIGMA', umean='WS', start='2021-07-05', end='2021-07-12',
                  records='daytime', blh=dict(heat_flux='H', ta='TA_EP', pa='PA_EP',
                                              gamma=0.02), **site), ref_blh, len(day)),
            (dict(sigmav='v_var', sigmav_is_variance=True, z0=0.03, h=1200.,
                  records='stable', rs=[0.5, 0.7], n_jobs=1), ref_const, len(stable)),
            (dict(sigmav='V_SIGMA', umean='WS', h='BLH'), ref_col, len(df)),
        ]
        for opts, ref, n_in in cases:
            with self.subTest(records=opts.get('records', 'all')):
                code = ffp_climatology_to_code(1.03, **cols, **opts, **grid)
                ns = self.run_code(code.replace("# df: DataFrame", "df = data  #"),
                                   data=df)
                np.testing.assert_array_equal(ns['clim'].fclim_2d, ref.fclim_2d)
                self.assertEqual(ns['clim'].n, ref.n)
                self.assertEqual(ns['res'].n_records, n_in)
                # L488: the snippet calls the library function of the GUI
                self.assertIn('dv.flux.ffp_climatology_from_data(', code)

    def test_numpy_scalars_and_scalar_rs(self):
        # L476: numpy scalars were written as np.float64(20.0) without importing numpy,
        # ol=inf as ol=inf, and a single rs raised TypeError
        from diive.flux.lowres.codegen import ffp_climatology_to_code, ffp_footprint_to_code
        f = np.float64
        code = ffp_footprint_to_code(f(20.), f(1500.), f(-50.), f(0.6), f(0.4), z0=f(0.15),
                                     wind_dir=f(230.), nx=np.int64(800), rs=f(0.5),
                                     source_area=f(0.5))
        self.assertNotIn('np.', code)
        fp = self.run_code(code)['fp']
        ref = ffp_footprint(zm=20., h=1500., ol=-50., sigmav=0.6, ustar=0.4, z0=0.15,
                            wind_dir=230., nx=800, rs=0.5, verbose=0)
        np.testing.assert_array_equal(fp.f_2d, ref.f_2d)
        self.assertEqual(fp.rs, [0.5])
        code = ffp_footprint_to_code(20., 1500., np.inf, 0.6, 0.4, z0=0.15)
        self.assertIn("ol=float('inf')", code)
        self.assertTrue(np.isfinite(self.run_code(code)['fp'].x_ci_max))
        with self.assertRaises(ValueError):
            ffp_footprint_to_code(20., 1500., -50., np.nan, 0.4, z0=0.15)
        code = ffp_climatology_to_code(f(1.03), 'USTAR', 'L', 'V_SIGMA', 'WD', z0=f(0.03),
                                       h=f(1200.), records='daytime', lat=f(47.42),
                                       lon=f(8.49), utc_offset=np.int64(1), nx=np.int64(100),
                                       domain=np.array([-100., 100., -100., 100.]))
        self.assertNotIn('np.', code)
        self.assertIn('utc_offset=1,', code)
        compile(code, '<clim>', 'exec')

    def test_climatology_code_checks_its_inputs(self):
        from diive.flux.lowres.codegen import ffp_climatology_to_code
        cols = ('USTAR', 'MO_LENGTH', 'V_SIGMA', 'WD')
        with self.assertRaises(ValueError):  # neither z0 nor umean
            ffp_climatology_to_code(1., *cols, h=1000.)
        with self.assertRaises(ValueError):  # no h
            ffp_climatology_to_code(1., *cols, z0=0.1)
        with self.assertRaises(ValueError):  # day/night records need the site
            ffp_climatology_to_code(1., *cols, z0=0.1, h=1000., records='daytime')
        with self.assertRaises(ValueError):
            ffp_climatology_to_code(1., *cols, z0=0.1, h=1000., records='windy')

    def test_input_columns_by_name(self):
        from diive.flux.lowres.footprint import ffp_input_columns
        fluxnet = ffp_input_columns(['WD_SIGMA', 'WD', 'WS_MAX', 'WS', 'USTAR', 'MO_LENGTH',
                                     'V_SIGMA', 'H', 'TA_EP', 'PA_EP'])
        self.assertEqual(fluxnet, dict(ustar='USTAR', ol='MO_LENGTH', sigmav='V_SIGMA',
                                       wind_dir='WD', umean='WS', h='', heat_flux='H',
                                       ta='TA_EP', pa='PA_EP', sigmav_is_variance=False))
        # EddyPro full output: temperature in K and pressure in Pa are not picked
        full = ffp_input_columns(['u*', 'L', 'v_var', 'wind_dir', 'wind_speed', 'H',
                                  'air_temperature', 'air_pressure'])
        self.assertEqual((full['ustar'], full['ol'], full['sigmav'], full['umean']),
                         ('u*', 'L', 'v_var', 'wind_speed'))
        self.assertTrue(full['sigmav_is_variance'])
        self.assertEqual((full['ta'], full['pa']), ('', ''))

    def test_default_contours_are_left_out(self):
        from diive.flux.lowres.codegen import ffp_footprint_to_code
        code = ffp_footprint_to_code(20., 1500., -50., 0.6, 0.4, z0=0.15,
                                     rs=[r / 100 for r in range(10, 90, 10)])
        self.assertNotIn('rs=', code)
        self.assertIn('Kljun', code)


if __name__ == '__main__':
    unittest.main()
