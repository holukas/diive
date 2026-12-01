"""Tests for the boundary-layer height after Appendix B of Kljun et al. (2015)."""
import math
import unittest

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

from diive.flux.lowres.boundarylayer import (A, blh_convective_growth, blh_growth_rate,
                                             blh_neutral, blh_stable, blh_strongly_stable,
                                             boundary_layer_height, coriolis_parameter)
from diive.flux.lowres.footprint import ffp_climatology

LAT = 47.
F = coriolis_parameter(LAT)


def synthetic_days(n_days=2, freq='30min'):
    """Clear days at 47 N in July: heat flux as a sine from 06:00 to 20:00, -20 W m-2 at night."""
    period = pd.Timedelta(freq)
    idx = pd.date_range(pd.Timestamp('2021-07-01') + period / 2, periods=n_days * pd.Timedelta('1D') // period,
                        freq=freq)
    hour = idx.hour + idx.minute / 60
    day = (hour > 6) & (hour < 20)
    heat_flux = pd.Series(np.where(day, np.clip(300 * np.sin((hour - 6) / 14 * np.pi), 5, None), -20.), idx)
    ustar = pd.Series(0.3, idx)
    ta = pd.Series(20., idx)
    # Obukhov length consistent with the heat flux (rho cp = 1200 J m-3 K-1)
    ol = -ustar ** 3 * 293.15 / (0.4 * 9.81 * heat_flux / 1200.)
    return ustar, ol, heat_flux, ta


def run(ustar, ol, heat_flux, ta, **kwargs):
    return boundary_layer_height(ustar, ol, heat_flux, ta, lat=LAT, lon=8., utc_offset=1, verbose=0,
                                 **kwargs)


class TestDiagnosticFormulas(unittest.TestCase):

    def test_coriolis(self):
        self.assertAlmostEqual(float(coriolis_parameter(45.)), 2 * 7.2921e-5 * math.sqrt(0.5), places=15)
        self.assertAlmostEqual(float(coriolis_parameter(-45.)), -float(coriolis_parameter(45.)), places=15)

    def test_b1_hand_values(self):
        # h = L / 3.8 * (-1 + sqrt(1 + 2.28 ustar / (f L))), f = 2 Omega sin(47 deg) = 1.0666e-4 s-1
        np.testing.assert_allclose(blh_stable(0.3, 100., F), 186.0572841638503, rtol=1e-13)
        np.testing.assert_allclose(blh_stable(0.1, 20., F), 49.402684027499724, rtol=1e-13)

    def test_b1_solves_nieuwstadt_eq6(self):
        # Nieuwstadt (1981, Eq. 6) in its implicit form: h/L = 0.3 mu0 / (1 + 1.9 h/L), mu0 = ustar / (f L)
        for ustar, ol in [(0.3, 100.), (0.1, 20.), (0.5, 5.), (0.2, 3000.)]:
            h = float(blh_stable(ustar, ol, F))
            mu0 = ustar / (F * ol)
            np.testing.assert_allclose(h / ol, 0.3 * mu0 / (1 + 1.9 * h / ol), rtol=1e-13)

    def test_b1_southern_hemisphere(self):
        np.testing.assert_allclose(blh_stable(0.3, 100., -F), blh_stable(0.3, 100., F), rtol=0)

    def test_b1_neutral_limit_is_b2(self):
        np.testing.assert_allclose(blh_stable(0.3, 1e9, F), blh_neutral(0.3, F), rtol=1e-5)
        np.testing.assert_allclose(blh_stable(0.3, np.inf, F), blh_neutral(0.3, F), rtol=0)
        np.testing.assert_allclose(blh_neutral(0.3, F), 0.3 * 0.3 / F, rtol=1e-15)

    def test_b1_strongly_stable_limit_is_b4(self):
        # ustar / (|f| L) = 1e6: B1 tends to B4 with c_s = 0.6 / sqrt(2.28) = 0.397
        ol = 0.3 / (F * 1e6)
        np.testing.assert_allclose(blh_stable(0.3, ol, F),
                                   blh_strongly_stable(0.3, ol, F, c_s=0.6 / math.sqrt(2.28)), rtol=1e-3)
        np.testing.assert_allclose(blh_strongly_stable(0.3, 50., F), 0.4 * math.sqrt(0.3 * 50. / F), rtol=1e-15)

    def test_b1_undefined_for_unstable(self):
        self.assertTrue(np.all(np.isnan(blh_stable([0.3, 0.3], [-50., 0.], F))))


class TestConvectiveGrowth(unittest.TestCase):
    CASES = [(50., 0.15, 0.3, -20.), (200., 0.05, 0.5, -300.), (20., 0.2, 0.1, -2.), (500., 0.02, 0.6, -2000.)]

    def test_matches_numerical_integration(self):
        # Closed form against an independent high-order ODE solver of Eq. B5
        for h0, wt, ustar, ol in self.CASES:
            for dt in (900., 1800., 3600.):
                exact = blh_convective_growth(h0, dt, wt, ustar, ol, 20.)
                sol = solve_ivp(lambda _, h: blh_growth_rate(h, wt, ustar, ol, 20.), (0, dt), [h0],
                                method='DOP853', rtol=1e-12, atol=1e-10)
                np.testing.assert_allclose(exact, sol.y[0, -1], rtol=1e-10)

    def test_encroachment_limit(self):
        # Without mechanical production (ustar = 0) and L -> 0-, Eq. B5 reduces to
        # dh/dt = (1 + 2A) wt / (gamma h), so h**2 = h0**2 + 2 (1 + 2A) wt t / gamma
        h = blh_convective_growth(100., 3600., 0.1, 0., -1e-9, 20., gamma=0.01)
        np.testing.assert_allclose(h, math.sqrt(100. ** 2 + 2 * (1 + 2 * A) * 0.1 * 3600. / 0.01), rtol=1e-8)

    def test_independent_of_time_step(self):
        args = (0.12, 0.35, -40., 22.)
        one_step = blh_convective_growth(80., 3600., *args)
        two_steps = blh_convective_growth(blh_convective_growth(80., 1800., *args), 1800., *args)
        np.testing.assert_allclose(one_step, two_steps, rtol=1e-12)

    def test_smaller_gamma_gives_higher_layer(self):
        args = (0.12, 0.35, -40., 22.)
        self.assertGreater(blh_convective_growth(80., 3600., *args, gamma=0.005),
                           blh_convective_growth(80., 3600., *args, gamma=0.01))

    def test_no_growth_without_positive_heat_flux(self):
        self.assertEqual(blh_convective_growth(300., 1800., 0., 0.3, -50., 20.), 300.)
        self.assertEqual(blh_convective_growth(300., 1800., -0.02, 0.3, -50., 20.), 300.)

    def test_needs_unstable_obukhov_length(self):
        with self.assertRaises(ValueError):
            blh_convective_growth(300., 1800., 0.1, 0.3, 50., 20.)


class TestBoundaryLayerHeight(unittest.TestCase):

    def test_synthetic_days(self):
        ustar, ol, heat_flux, ta = synthetic_days()
        res = run(ustar, ol, heat_flux, ta)
        self.assertTrue(res.index.equals(ustar.index))
        self.assertEqual(set(res['BLH_METHOD']), {'stable', 'convective'})
        # Night: Eq. B1. Day: growth from the first positive heat flux
        night = heat_flux < 0
        np.testing.assert_allclose(res.loc[night, 'BLH'], blh_stable(0.3, ol[night], F), rtol=1e-14)
        self.assertTrue((res.loc[~night, 'BLH_METHOD'] == 'convective').all())
        day1 = res.loc['2021-07-01']
        conv = day1.loc[day1['BLH_METHOD'] == 'convective', 'BLH']
        self.assertTrue((conv.diff().dropna() > 0).all())
        self.assertGreater(conv.iloc[-1], 1000.)
        self.assertLess(conv.max(), 3000.)
        self.assertTrue((res['BLH'] > 10.).all())
        # Same forcing every day, same heights: the growth starts again each day
        np.testing.assert_allclose(res.loc['2021-07-02', 'BLH'].to_numpy(), day1['BLH'].to_numpy(), rtol=1e-12)

    def test_growth_starts_from_previous_diagnostic_height(self):
        ustar, ol, heat_flux, ta = synthetic_days(n_days=1)
        res = run(ustar, ol, heat_flux, ta)
        i0 = int(np.flatnonzero(res['BLH_METHOD'] == 'convective')[0])
        rho_cp = 101325. / (287.05 * 293.15) * 1005.
        expected = blh_convective_growth(res['BLH'].iloc[i0 - 1], 900., heat_flux.iloc[i0] / rho_cp, 0.3,
                                         ol.iloc[i0], 20.)
        np.testing.assert_allclose(res['BLH'].iloc[i0], expected, rtol=1e-12)

    def test_hourly_close_to_half_hourly(self):
        res30 = run(*synthetic_days(n_days=1))
        res60 = run(*synthetic_days(n_days=1, freq='1h'))
        self.assertLess(abs(res60['BLH'].max() / res30['BLH'].max() - 1), 0.05)

    def test_gaps(self):
        ustar, ol, heat_flux, ta = synthetic_days(n_days=1)
        full = run(ustar, ol, heat_flux, ta)
        heat_flux = heat_flux.copy()
        heat_flux.loc['2021-07-01 09:15'] = np.nan
        res = run(ustar, ol, heat_flux, ta)
        self.assertEqual(res.loc['2021-07-01 09:15', 'BLH_METHOD'], 'missing')
        self.assertTrue(np.isnan(res.loc['2021-07-01 09:15', 'BLH']))
        # No growth in the gap: later heights are lower, but still convective
        later = res.loc['2021-07-01 09:45':'2021-07-01 19:45']
        self.assertTrue((later['BLH_METHOD'] == 'convective').all())
        self.assertTrue((later['BLH'] < full.loc[later.index, 'BLH']).all())
        # Missing ustar or L outside the growth period
        ustar = ustar.copy()
        ustar.iloc[3] = np.nan
        ol = ol.copy()
        ol.iloc[4] = np.nan
        res = run(ustar, ol, heat_flux, ta)
        self.assertEqual(list(res['BLH_METHOD'].iloc[3:5]), ['missing', 'missing'])

    def test_stable_record_within_growth_keeps_height(self):
        ustar, ol, heat_flux, ta = synthetic_days(n_days=1)
        ol = ol.copy()
        ol.loc['2021-07-01 12:15'] = 30.
        res = run(ustar, ol, heat_flux, ta)
        self.assertEqual(res.loc['2021-07-01 12:15', 'BLH_METHOD'], 'stable')
        np.testing.assert_allclose(res.loc['2021-07-01 12:15', 'BLH'], blh_stable(0.3, 30., F), rtol=1e-14)
        # The next record grows from the height at the end of 11:45
        rho_cp = 101325. / (287.05 * 293.15) * 1005.
        args = (0.3, ol.loc['2021-07-01 11:45'], 20.)
        h_end = blh_convective_growth(res.loc['2021-07-01 11:45', 'BLH'], 900.,
                                      heat_flux.loc['2021-07-01 11:45'] / rho_cp, *args)
        expected = blh_convective_growth(h_end, 900., heat_flux.loc['2021-07-01 12:45'] / rho_cp, 0.3,
                                         ol.loc['2021-07-01 12:45'], 20.)
        np.testing.assert_allclose(res.loc['2021-07-01 12:45', 'BLH'], expected, rtol=1e-12)

    def test_unstable_night_record_is_neutral(self):
        ustar, ol, heat_flux, ta = synthetic_days(n_days=1)
        ol = ol.copy()
        ol.iloc[2] = -100.
        res = run(ustar, ol, heat_flux, ta)
        self.assertEqual(res['BLH_METHOD'].iloc[2], 'neutral')
        np.testing.assert_allclose(res['BLH'].iloc[2], blh_neutral(0.3, F), rtol=1e-14)

    def test_record_grows_over_the_time_step_of_the_data(self):
        # L477: with 2 of 5 timestamps missing the median step was 60 min, and every
        # 30-min record grew for 60 min. Missing timestamps must add no growth.
        ustar, ol, heat_flux, ta = synthetic_days(n_days=1)
        full = run(ustar, ol, heat_flux, ta)
        keep = np.isin(np.arange(len(ustar)) % 5, [0, 1, 3])
        res = run(ustar[keep], ol[keep], heat_flux[keep], ta[keep])
        self.assertEqual(pd.Series(res.index).diff().median(), pd.Timedelta('60min'))
        conv = res['BLH_METHOD'] == 'convective'
        self.assertGreater(conv.sum(), 10)
        self.assertTrue((res.loc[conv, 'BLH'] <= full.loc[res.index[conv], 'BLH'] * (1 + 1e-12)).all())
        # The first convective record grows for half of its own 30 min
        i0 = int(np.flatnonzero(conv)[0])
        rho_cp = 101325. / (287.05 * 293.15) * 1005.
        ts = res.index[i0]
        expected = blh_convective_growth(res['BLH'].iloc[i0 - 1], 900., heat_flux[ts] / rho_cp, 0.3,
                                         ol[ts], 20.)
        np.testing.assert_allclose(res['BLH'].iloc[i0], expected, rtol=1e-12)

    def test_growth_starts_from_last_stable_height(self):
        # L478: unstable records before the start have a positive heat flux, so the
        # growth starts from the last stable (Eq. B1) height, as Kljun et al. (2015)
        # start it before the heat flux turns positive. It started from Eq. B2.
        ustar, ol, heat_flux, ta = synthetic_days(n_days=1)
        i0 = int(np.flatnonzero(run(ustar, ol, heat_flux, ta)['BLH_METHOD'] == 'convective')[0])
        ol = ol.copy()
        ol.iloc[i0 - 2:i0] = -50.
        res = run(ustar, ol, heat_flux, ta)
        self.assertEqual(list(res['BLH_METHOD'].iloc[i0 - 3:i0 + 1]),
                         ['stable', 'neutral', 'neutral', 'convective'])
        rho_cp = 101325. / (287.05 * 293.15) * 1005.
        expected = blh_convective_growth(res['BLH'].iloc[i0 - 3], 900., heat_flux.iloc[i0] / rho_cp,
                                         0.3, ol.iloc[i0], 20.)
        np.testing.assert_allclose(res['BLH'].iloc[i0], expected, rtol=1e-12)

    def test_neutral_record_within_growth_keeps_height(self):
        # L478: L = -inf (neutral) inside the growth kept no height, it got NaN
        ustar, ol, heat_flux, ta = synthetic_days(n_days=1)
        ol = ol.copy()
        ol.loc['2021-07-01 12:15'] = -np.inf
        res = run(ustar, ol, heat_flux, ta)
        self.assertEqual(res.loc['2021-07-01 12:15', 'BLH_METHOD'], 'convective')
        rho_cp = 101325. / (287.05 * 293.15) * 1005.
        h_end = blh_convective_growth(res.loc['2021-07-01 11:45', 'BLH'], 900.,
                                      heat_flux.loc['2021-07-01 11:45'] / rho_cp, 0.3,
                                      ol.loc['2021-07-01 11:45'], 20.)
        np.testing.assert_allclose(res.loc['2021-07-01 12:15', 'BLH'], h_end, rtol=1e-12)

    def test_input_checks(self):
        ustar, ol, heat_flux, ta = synthetic_days(n_days=1)
        with self.assertRaises(ValueError):
            run(ustar, ol.iloc[1:], heat_flux, ta)
        with self.assertRaises(ValueError):
            boundary_layer_height(ustar, ol, heat_flux, ta, lat=0., lon=8., utc_offset=1, verbose=0)
        # Scalar temperature and pressure
        res = run(ustar, ol, heat_flux, 20., pa=101.325)
        np.testing.assert_allclose(res['BLH'], run(ustar, ol, heat_flux, ta)['BLH'], rtol=0)

    def test_output_goes_into_footprint_climatology(self):
        ustar, ol, heat_flux, ta = synthetic_days(n_days=1)
        res = run(ustar, ol, heat_flux, ta)
        n = len(res)
        clim = ffp_climatology(zm=10., h=res['BLH'], ol=ol, sigmav=np.full(n, 0.6), ustar=ustar,
                               wind_dir=np.linspace(0., 350., n), umean=np.full(n, 3.),
                               domain=[-300., 300., -300., 300.], dx=5., n_jobs=1, verbose=0)
        self.assertEqual(clim.n, n)


if __name__ == '__main__':
    unittest.main()
