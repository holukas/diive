"""HampelDecision: the decision of the Hampel filter, record by record, and its plot."""
import unittest

import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.figure import Figure

from diive.preprocessing.outlier_detection.hampel import Hampel
from diive.preprocessing.outlier_detection.hampeldecision import HampelDecision

SPIKES_DAY = [312, 696, 1080]      # 12:15 on days 6, 14 and 22
SPIKES_NIGHT = [480, 860]          # 00:15 on day 10, 22:15 on day 17


def _flux(days=30, seed=3):
    """Half-hourly flux with a daily cycle, noise and five spikes, and its night flag."""
    idx = pd.date_range('2024-06-01 00:15', periods=48 * days, freq='30min',
                        name='TIMESTAMP_MIDDLE')
    hour = idx.hour + idx.minute / 60
    night = pd.Series(((hour < 6) | (hour >= 20)).astype(int), index=idx, name='NIGHTTIME')
    rng = np.random.default_rng(seed)
    values = -10 * np.clip(np.sin(np.pi * (hour - 6) / 14), 0, None) + 3 + rng.normal(0, 1, len(idx))
    s = pd.Series(values, index=idx, name='NEE')
    for i in SPIKES_DAY:
        s.iloc[i] += 40
    for i in SPIKES_NIGHT:
        s.iloc[i] -= 30
    s.iloc[1300:1310] = np.nan
    return s, night


class TestDecision(unittest.TestCase):

    def setUp(self):
        self.s, self.night = _flux()
        self.dec = HampelDecision(self.s, night=self.night, window_length='7D',
                                  n_sigma_daytime=5.5, n_sigma_nighttime=4)

    def test_same_flag_as_hampel(self):
        ham = Hampel(series=self.s, night=self.night, window_length='7D',
                     n_sigma_daytime=5.5, n_sigma_nighttime=4)
        ham.calc(repeat=True)
        rec = self.dec.records
        self.assertTrue(rec['rejected'].equals(ham.overall_flag.reindex(rec.index) == 2))
        self.assertTrue(self.dec.flag.equals(ham.overall_flag))

    def test_spikes_rejected_with_period(self):
        rec = self.dec.records
        for i in SPIKES_DAY:
            self.assertTrue(rec['rejected'].iloc[i])
            self.assertEqual(rec['period'].iloc[i], 'daytime')
        for i in SPIKES_NIGHT:
            self.assertTrue(rec['rejected'].iloc[i])
            self.assertEqual(rec['period'].iloc[i], 'nighttime')

    def test_scores_match_the_decision(self):
        # A record is rejected if its tested value leaves the band of the
        # iteration that rejected it, which is |score| > n_sigma.
        rec = self.dec.records
        n_sigma = rec['period'].map({'daytime': 5.5, 'nighttime': 4.0})
        bad = rec[rec['rejected']]
        self.assertTrue(((bad['tested'] > bad['upper']) | (bad['tested'] < bad['lower'])).all())
        self.assertTrue((bad['score'].abs() > n_sigma[bad.index]).all())
        kept = rec[~rec['rejected'] & rec['score'].notna()]
        self.assertTrue((kept['score'].abs() <= n_sigma[kept.index] + 1e-9).all())
        self.assertGreater(len(kept), 1000)

    def test_iterations(self):
        rec = self.dec.records
        self.assertEqual(self.dec.n_iterations, rec['iteration'].max() + 1)
        self.assertTrue((rec.loc[rec['rejected'], 'iteration'] >= 1).all())
        self.assertTrue((rec.loc[~rec['rejected'], 'iteration'] == 0).all())
        once = HampelDecision(self.s, night=self.night, window_length='7D', repeat=False)
        self.assertEqual(once.n_iterations, 1)
        self.assertTrue((once.records.loc[once.records['rejected'], 'iteration'] == 1).all())

    def test_bands_per_period(self):
        self.assertEqual(sorted(self.dec.bands), ['daytime', 'nighttime'])
        for band in self.dec.bands.values():
            self.assertEqual(list(band.columns), ['center', 'lower', 'upper'])
            ok = band.dropna()
            self.assertTrue((ok['lower'] < ok['center']).all() and (ok['center'] < ok['upper']).all())
        one = HampelDecision(self.s, separate_day_night=False, window_length='7D')
        self.assertEqual(list(one.bands), ['all'])
        self.assertEqual(set(one.records['period']), {'all'})

    def test_removed_before_is_not_tested(self):
        before = pd.Series(False, index=self.s.index)
        before.iloc[SPIKES_DAY[0]] = True
        dec = HampelDecision(self.s, night=self.night, window_length='7D',
                             removed_before=before)
        row = dec.records.iloc[SPIKES_DAY[0]]
        self.assertTrue(row['removed_before'])
        self.assertFalse(row['rejected'])
        self.assertTrue(np.isnan(row['tested']))

    def test_from_detector(self):
        from diive.preprocessing.outlier_detection import StepwiseOutlierDetection
        df = pd.DataFrame({'NEE': self.s, 'NIGHTTIME': self.night})
        sod = StepwiseOutlierDetection(dfin=df, col='NEE', site_lat=47.3, site_lon=8.4,
                                       utc_offset=1, night='NIGHTTIME')
        sod.flag_manualremoval_test(remove_dates=[str(self.s.index[SPIKES_DAY[1]])])
        sod.addflag()
        sod.flag_outliers_hampel_test(window_length='7D', n_sigma_nighttime=4)
        sod.addflag()
        dec = HampelDecision.from_detector(sod, window_length='7D', n_sigma_nighttime=4)
        self.assertTrue(dec.agrees_with_saved)
        self.assertEqual(int(dec.records['removed_before'].sum()), 1)
        other = HampelDecision.from_detector(sod, window_length='7D', n_sigma_nighttime=1.5)
        self.assertFalse(other.agrees_with_saved)

    def test_from_detector_without_hampel(self):
        from diive.preprocessing.outlier_detection import StepwiseOutlierDetection
        sod = StepwiseOutlierDetection(dfin=self.s.to_frame(), col='NEE', site_lat=47.3,
                                       site_lon=8.4, utc_offset=1)
        sod.flag_outliers_abslim_test(minval=-50, maxval=50)
        sod.addflag()
        with self.assertRaises(ValueError):
            HampelDecision.from_detector(sod)


class TestPlot(unittest.TestCase):

    def setUp(self):
        self.s, self.night = _flux()
        self.dec = HampelDecision(self.s, night=self.night, window_length='7D',
                                  n_sigma_daytime=5.5, n_sigma_nighttime=4)

    @staticmethod
    def _n_points(ax, red_only=True):
        n = 0
        for c in ax.collections:
            if isinstance(c, PathCollection):
                colors = c.get_edgecolor()
                if not red_only or (len(colors) and np.allclose(colors[0][:3], (0.898, 0.224, 0.208), atol=0.01)):
                    n += len(c.get_offsets())
        return n

    def test_panels_markers_and_stems(self):
        fig = Figure()
        out = self.dec.plot(fig=fig)
        self.assertIs(out, fig)
        # Series, day and night panels, the card and two histograms.
        self.assertEqual(len(fig.axes), 6)
        series_ax, day_ax, night_ax = fig.axes[0], fig.axes[1], fig.axes[2]
        rec = self.dec.records
        self.assertEqual(self._n_points(series_ax), int(rec['rejected'].sum()))
        for ax, period in ((day_ax, 'daytime'), (night_ax, 'nighttime')):
            bad = rec[rec['rejected'] & (rec['period'] == period)]
            self.assertEqual(self._n_points(ax), len(bad))
            stems = [c for c in ax.collections if isinstance(c, LineCollection)]
            self.assertEqual(sum(len(c.get_segments()) for c in stems), len(bad))
            # The band lines: the limits of the last iteration.
            upper = ax.lines[0].get_ydata()
            np.testing.assert_allclose(upper, self.dec.bands[period]['upper'].to_numpy())
            labels = [t.get_text() for t in ax.get_legend().get_texts()]
            self.assertIn(self.dec.band_label(period), labels)
        self.assertIn('n_sigma_nighttime', self.dec.band_label('nighttime'))
        self.assertIn('7 days', self.dec.band_label('daytime'))

    def test_date_range(self):
        import matplotlib.dates as mdates
        fig = Figure()
        self.dec.plot(fig=fig, start='2024-06-05', end='2024-06-09')
        lo, hi = fig.axes[0].get_xlim()
        self.assertEqual(mdates.num2date(lo).date().isoformat(), '2024-06-05')
        self.assertEqual(mdates.num2date(hi).date().isoformat(), '2024-06-09')
        rec = self.dec.records.loc['2024-06-05':'2024-06-09']
        self.assertEqual(self._n_points(fig.axes[0]), int(rec['rejected'].sum()))

    def test_plot_again_into_the_same_figure(self):
        fig = Figure()
        self.dec.plot(fig=fig)
        self.dec.plot(fig=fig)
        self.assertEqual(len(fig.axes), 6)


if __name__ == '__main__':
    unittest.main()
