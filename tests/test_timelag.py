import unittest

import numpy as np
import pandas as pd


class TestTimeLagAnalysis(unittest.TestCase):
    """Time-lag histogram analysis of EddyPro *_TLAG_ACTUAL columns."""

    @staticmethod
    def _tlag_df(lags, n=200):
        """Dataframe with one CO2_TLAG_ACTUAL column drawn from *lags*."""
        ix = pd.date_range('2024-06-01 00:15', periods=n, freq='30min')
        rng = np.random.default_rng(42)
        return pd.DataFrame({'CO2_TLAG_ACTUAL': rng.choice(lags, size=n)}, index=ix)

    def test_few_distinct_lags_survive_default_fringe_trimming(self):
        """Default fringe trimming must not empty the histogram.

        Six distinct lag values give six bins, far fewer than the 15 bins the
        default ignore_fringe_bins=[5, 10] removes.
        """
        from diive.flux.lowres.timelag_analysis import TimeLagAnalysis

        df = self._tlag_df([0.30, 0.35, 0.40, 0.45, 0.50, 0.55])

        analysis = TimeLagAnalysis(df=df)
        res = analysis.analyze_gas('CO2')
        self.assertEqual(len(res['histogram_results']), 6)
        self.assertIn(res['peak'], [0.30, 0.35, 0.40, 0.45, 0.50, 0.55])
        self.assertLessEqual(res['peak_min'], res['peak_max'])

        # The batch helper returns the gas instead of aborting
        batch = TimeLagAnalysis(df=df).analyze_all_gases()
        self.assertEqual(list(batch.keys()), ['CO2'])

    def test_fringe_trimming_keeps_at_least_two_bins(self):
        """Trimming down to one bin would break the peak range.

        Seven distinct lags give seven bins: [2, 3] leaves two and trims, [2, 4]
        would leave one and keeps all bins instead.
        """
        from diive.flux.lowres.timelag_analysis import TimeLagAnalysis

        lags = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
        df = self._tlag_df(lags)

        res = TimeLagAnalysis(df=df, ignore_fringe_bins=[2, 3]).analyze_gas('CO2')
        self.assertEqual(list(res['histogram_results']['BIN_START_INCL']), [0.40, 0.45])

        res = TimeLagAnalysis(df=df, ignore_fringe_bins=[2, 4]).analyze_gas('CO2')
        self.assertEqual(list(res['histogram_results']['BIN_START_INCL']), lags)

    def test_single_distinct_lag_is_reported_not_a_bare_indexerror(self):
        """Fewer than two distinct lags give too few bins for the peak range.

        That must be a ValueError with an explanation, not numpy's gradient
        error, so the batch helpers can warn and continue as their docstrings
        promise.
        """
        from diive.flux.lowres.timelag_analysis import TimeLagAnalysis

        df = self._tlag_df([0.30])
        with self.assertRaises(ValueError) as ctx:
            TimeLagAnalysis(df=df).analyze_gas('CO2')
        self.assertIn('1 distinct lag value(s), at least 2 are needed', str(ctx.exception))
        self.assertEqual(TimeLagAnalysis(df=df).analyze_all_gases(), {})

    def test_bin_range_excluding_every_lag_keeps_all_bins(self):
        """A lag range that no bin falls into must not empty the histogram.

        histogram_start_seconds/histogram_end_seconds are lag seconds, so a range
        above every measured lag used to leave zero bins and crash
        detect_peak_range on the empty array.
        """
        from diive.flux.lowres.timelag_analysis import TimeLagAnalysis

        lags = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55]
        df = self._tlag_df(lags)

        kwargs = dict(histogram_start_seconds=5, histogram_end_seconds=10)
        res = TimeLagAnalysis(df=df, **kwargs).analyze_gas('CO2')
        self.assertEqual(len(res['histogram_results']), 6)
        self.assertIn(res['peak'], lags)

        # The batch helper returns the gas instead of dropping it
        batch = TimeLagAnalysis(df=df, **kwargs).analyze_all_gases()
        self.assertEqual(list(batch.keys()), ['CO2'])

    def test_bin_range_keeping_one_bin_keeps_all_bins(self):
        """A lag range holding a single bin must not reach numpy's gradient error.

        The peak range needs at least two bins, so the range is skipped with a
        warning, as for zero bins and for the fringe trimming. Before, the error
        surfaced from np.gradient and analyze_all_gases dropped the gas.
        """
        from diive.flux.lowres.timelag_analysis import TimeLagAnalysis

        lags = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55]
        df = self._tlag_df(lags)

        kwargs = dict(histogram_start_seconds=0.55, histogram_end_seconds=10)
        res = TimeLagAnalysis(df=df, **kwargs).analyze_gas('CO2')
        self.assertEqual(list(res['histogram_results']['BIN_START_INCL']), lags)
        self.assertIn(res['peak'], lags)

        batch = TimeLagAnalysis(df=df, **kwargs).analyze_all_gases()
        self.assertEqual(list(batch.keys()), ['CO2'])

        # Two bins in range are enough, so the range applies
        res = TimeLagAnalysis(df=df, histogram_start_seconds=0.50,
                              histogram_end_seconds=10).analyze_gas('CO2')
        self.assertEqual(list(res['histogram_results']['BIN_START_INCL']), [0.50, 0.55])

    def test_bin_range_keeping_some_bins_still_trims(self):
        """The range must keep doing its job when bins do fall inside."""
        from diive.flux.lowres.timelag_analysis import TimeLagAnalysis

        df = self._tlag_df([0.30, 0.35, 0.40, 0.45, 0.50, 0.55])

        analysis = TimeLagAnalysis(df=df,
                                   histogram_start_seconds=0.40,
                                   histogram_end_seconds=10)
        res = analysis.analyze_gas('CO2')
        self.assertEqual(list(res['histogram_results']['BIN_START_INCL']), [0.40, 0.45, 0.50, 0.55])

    def test_renamed_histogram_range_params_are_rejected_by_name(self):
        """The old bin-index names must say what replaced them.

        They were renamed because the values are lag seconds, not bin indices;
        an unrelated keyword must still raise the normal error so a typo cannot
        pass silently through **legacy.
        """
        from diive.flux.lowres.timelag_analysis import TimeLagAnalysis

        df = self._tlag_df([0.30, 0.35, 0.40, 0.45, 0.50, 0.55])

        for old, new in (('histogram_startbin', 'histogram_start_seconds'),
                         ('histogram_endbin', 'histogram_end_seconds')):
            with self.subTest(old=old):
                with self.assertRaises(TypeError) as ctx:
                    TimeLagAnalysis(df=df, **{old: 0.40})
                self.assertIn(new, str(ctx.exception))

        with self.assertRaises(TypeError) as ctx:
            TimeLagAnalysis(df=df, histogram_start_secondz=0.40)
        self.assertIn('unexpected keyword argument', str(ctx.exception))

        # The new names work and still trim the histogram
        res = TimeLagAnalysis(df=df,
                              histogram_start_seconds=0.40,
                              histogram_end_seconds=10).analyze_gas('CO2')
        self.assertEqual(list(res['histogram_results']['BIN_START_INCL']), [0.40, 0.45, 0.50, 0.55])

    def test_any_lag_column_via_column_argument(self):
        """Lags from other software need not be named '*_TLAG_ACTUAL'.

        column= takes any label, also a non-string one. A gas name selects only
        '{gas}_TLAG_ACTUAL': without it, EddyPro's 'CO2' concentration column
        must not be analysed as lags.
        """
        from diive.flux.lowres.timelag_analysis import TimeLagAnalysis

        df = self._tlag_df([0.30, 0.35, 0.40, 0.45, 0.50, 0.55])
        df['my_lag'] = df['CO2_TLAG_ACTUAL'] + 1.0
        df[5] = df['CO2_TLAG_ACTUAL'] + 2.0
        df['CO2'] = 400.0

        res = TimeLagAnalysis(df=df).analyze_gas(column='my_lag')
        self.assertIn(res['peak'], [1.30, 1.35, 1.40, 1.45, 1.50, 1.55])
        self.assertEqual(res['gas'], 'my_lag')
        res = TimeLagAnalysis(df=df).analyze_gas(column=5)
        self.assertIn(res['peak'], [2.30, 2.35, 2.40, 2.45, 2.50, 2.55])

        res = TimeLagAnalysis(df=df).analyze_gas('CO2')
        self.assertIn(res['peak'], [0.30, 0.35, 0.40, 0.45, 0.50, 0.55])

        no_lag = df.drop(columns='CO2_TLAG_ACTUAL')
        with self.assertRaises(ValueError) as ctx:
            TimeLagAnalysis(df=no_lag).analyze_gas('CO2')
        self.assertIn('Column CO2_TLAG_ACTUAL not found', str(ctx.exception))
        self.assertEqual(TimeLagAnalysis(df=no_lag).analyze_all_gases(gases=['CO2']), {})

        with self.assertRaises(ValueError):
            TimeLagAnalysis(df=df).analyze_gas('CO2', column='my_lag')
        with self.assertRaises(ValueError):
            TimeLagAnalysis(df=df).analyze_gas()

    def test_overview_time_series_follows_histogram_range(self):
        """The lag-over-time panel must show lags outside 0-10 s.

        It was fixed to 0-10 s, which hid negative lags and lags in ms.
        """
        from matplotlib.figure import Figure
        from diive.flux.lowres.timelag_analysis import TimeLagAnalysis

        df = self._tlag_df([0.30, 0.35, 0.40, 0.45, 0.50, 0.55])
        df['neg'] = -df['CO2_TLAG_ACTUAL']

        fig = TimeLagAnalysis(df=df, histogram_start_seconds=-2, histogram_end_seconds=3) \
            .plot_gas(column='neg', fig=Figure(), show=False)
        self.assertEqual(fig.axes[1].get_ylim(), (-2, 3))

        # Range outside the lags: all bins are kept, so the panel spans them
        fig = TimeLagAnalysis(df=df).plot_gas(column='neg', fig=Figure(), show=False)
        lo, hi = fig.axes[1].get_ylim()
        self.assertAlmostEqual(lo, -0.55)
        self.assertAlmostEqual(hi, -0.25)

    def test_time_series_panels_use_short_date_labels(self):
        import matplotlib.dates as mdates
        from matplotlib.figure import Figure
        from diive.flux.lowres.timelag_analysis import TimeLagAnalysis
        idx = pd.date_range('2005-10-12', '2005-11-04', freq='30min')
        lags = np.random.default_rng(1).normal(1.2, 0.2, len(idx))
        df = pd.DataFrame({'CO2_TLAG_ACTUAL': lags}, index=idx)
        fig = TimeLagAnalysis(df).plot_gas('CO2', show=False, fig=Figure(figsize=(18, 9)))
        series_axes = [ax for ax in fig.axes if ax.get_xlabel() == 'Date']
        self.assertEqual(len(series_axes), 2)
        for ax in series_axes:
            self.assertIsInstance(ax.xaxis.get_major_formatter(), mdates.ConciseDateFormatter)
            self.assertLessEqual(len(ax.get_xticks()), 12)


class TestPeakRange(unittest.TestCase):
    """The peak range covers the body of the peak, not only its flat top."""

    @staticmethod
    def _lags(peak=6.0, sd=0.2, n_peak=500, shoulder=False, seed=1):
        """EddyPro-like lags at 0.05 s steps: a peak, a flat background over the
        search window 2.75-20 s and pile-ups at both window edges."""
        rng = np.random.default_rng(seed)
        parts = [rng.normal(peak, sd, n_peak),
                 rng.uniform(2.75, 20.0, 350),
                 np.full(50, 2.75), np.full(70, 20.0)]
        if shoulder:  # extra lags near the lower edge, apart from the peak
            parts.append(rng.uniform(2.8, 4.0, 150))
        lags = np.round(np.concatenate(parts) / 0.05) * 0.05
        ix = pd.date_range('2008-05-23 00:15', periods=len(lags), freq='30min')
        return pd.DataFrame({'CO2_TLAG_ACTUAL': rng.permutation(lags)}, index=ix)

    def _analyze(self, df, **kwargs):
        from diive.flux.lowres.timelag_analysis import TimeLagAnalysis
        return TimeLagAnalysis(df, ignore_fringe_bins=[1, 1], histogram_start_seconds=2,
                               histogram_end_seconds=21, **kwargs).analyze_gas('CO2')

    def test_range_covers_the_body_of_the_peak(self):
        res = self._analyze(self._lags())
        self.assertAlmostEqual(res['peak'], 6.0, delta=0.15)
        # About +-1.5 sd at the default share of 0.1; the old method gave +-0.05 s
        self.assertLessEqual(res['peak_min'], 5.7)
        self.assertGreaterEqual(res['peak_max'], 6.3)
        self.assertGreaterEqual(res['peak_min'], 5.3)
        self.assertLessEqual(res['peak_max'], 6.7)
        self.assertAlmostEqual(res['eddypro_min'], res['peak_min'] - 0.05)
        # A higher share gives a narrower range
        narrow = self._analyze(self._lags(), peak_fraction=0.5)
        self.assertGreater(narrow['peak_min'], res['peak_min'])
        self.assertLess(narrow['peak_max'], res['peak_max'])

    def test_range_stops_in_the_valley_before_a_shoulder(self):
        res = self._analyze(self._lags(shoulder=True))
        self.assertGreaterEqual(res['peak_min'], 4.5)
        self.assertGreaterEqual(res['peak_max'], 6.3)

    def test_flat_histogram_gives_the_peak_bin(self):
        from diive.flux.lowres.timelag_analysis import TimeLagAnalysis
        hist = pd.DataFrame({'BIN_START_INCL': [1.0, 1.05, 1.1, 1.15], 'COUNTS': [3, 3, 3, 3]})
        self.assertEqual(TimeLagAnalysis.detect_peak_range(hist, [1.05]), (1.05, 1.05))

    def test_gradient_threshold_was_replaced(self):
        from diive.flux.lowres.timelag_analysis import TimeLagAnalysis
        df = self._lags()
        with self.assertRaisesRegex(TypeError, "'gradient_threshold' was removed.*peak_fraction"):
            TimeLagAnalysis(df, gradient_threshold=0.15)
        hist = pd.DataFrame({'BIN_START_INCL': [1.0, 1.05], 'COUNTS': [3, 5]})
        with self.assertRaisesRegex(TypeError, 'smooth_seconds'):
            TimeLagAnalysis.detect_peak_range(hist, [1.05], gradient_threshold=0.15)


class TestStyleContext(unittest.TestCase):
    """The style of one plot method is put back, other rcParams changes stay."""

    def test_puts_back_only_its_own_keys(self):
        import matplotlib as mpl
        from diive.core.plotting.plotfuncs import style_context
        interactive, grid = mpl.is_interactive(), mpl.rcParams['axes.grid']
        try:
            with style_context({'axes.grid': not grid}):
                self.assertEqual(mpl.rcParams['axes.grid'], not grid)
                # As the Jupyter inline backend does when the first figure loads it
                mpl.interactive(not interactive)
            self.assertEqual(mpl.rcParams['axes.grid'], grid)
            self.assertEqual(mpl.is_interactive(), not interactive)
        finally:
            mpl.interactive(interactive)
            mpl.rcParams['axes.grid'] = grid


if __name__ == '__main__':
    unittest.main()
