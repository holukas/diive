"""
HAMPELDECISION: HOW THE HAMPEL FILTER DECIDED
=============================================

Runs the Hampel filter again and keeps, for each record, what the decision
was based on: the tested value (the double difference, or the value), the
band of its period (median +/- n_sigma * k * MAD) and the iteration in which
the record was rejected. The plot shows the flux with the rejected records,
and one panel per period with the tested values and the band. Use it to see
why records were rejected and to adjust ``window_length`` and ``n_sigma``.

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pandas import Series

from diive.preprocessing.outlier_detection.hampel import Hampel

#: Colours (Material Design) of the plot.
_INK = '#455A64'
_MUTED = '#78909C'
_KEPT = '#90A4AE'
_RED = '#E53935'
_GRID = '#ECEFF1'
_CARD = '#F5F7F8'
_PERIOD_STYLE = {
    'daytime': {'line': '#FFA000', 'fill': '#FFE082', 'title': 'Daytime'},
    'nighttime': {'line': '#3F51B5', 'fill': '#C5CAE9', 'title': 'Nighttime'},
    'all': {'line': '#00897B', 'fill': '#B2DFDB', 'title': 'All records'},
}


class HampelDecision:
    """What the Hampel filter based its decision on, record by record.

    The class runs :class:`~diive.preprocessing.outlier_detection.hampel.Hampel`
    with the given settings and collects, for each iteration, the tested
    values and the band of each period. A rejected record keeps the values of
    the iteration that rejected it, a kept record those of the last iteration.

    With ``use_differencing=True`` (default) the filter tests the double
    differences of the series, not the values. Its limits are limits on the
    double differences, so the plot shows them in their own panels, one per
    period.

    Example::

        dec = HampelDecision(series, night=night, n_sigma_daytime=5.5, n_sigma_nighttime=4)
        dec.records[dec.records['rejected']]
        dec.plot(showplot=True)

        # From the Level 3.2 detector of the flux post-processing chain:
        dec = HampelDecision.from_detector(data.levels.level32, n_sigma_nighttime=4)

    Attributes:
        records: One row per record of ``series``: ``value`` (the series),
            ``period`` (``'daytime'``, ``'nighttime'`` or ``'all'``),
            ``removed_before`` (removed by an earlier test, not tested),
            ``tested`` (the tested value), ``center``, ``lower`` and
            ``upper`` (the band), ``score`` (distance from the center in units
            of ``k * MAD``, so a record is rejected if its absolute score is
            above ``n_sigma``), ``iteration`` (iteration that rejected the
            record, 0 if kept) and ``rejected``. ``tested`` to ``score`` are
            NaN where the record was not tested.
        bands: ``{period: DataFrame}`` with ``center``, ``lower`` and
            ``upper`` of the last iteration on every tested record.
        flag: Flag of the filter: 0 kept, 2 rejected, NaN missing.
        n_iterations: Number of iterations the filter ran.
        settings: The settings of the filter.
        agrees_with_saved: Only after :meth:`from_detector`: True if the
            rejected records are the records the detector rejected. None
            otherwise.
    """

    def __init__(self,
                 series: Series,
                 night: Series | None = None,
                 lat: float = None,
                 lon: float = None,
                 utc_offset: int = None,
                 nighttime_threshold: float = 20,
                 removed_before: Series | None = None,
                 window_length: int | str = 48 * 13,
                 n_sigma: float = 5.5,
                 n_sigma_daytime: float = None,
                 n_sigma_nighttime: float = None,
                 k: float = 1.4826,
                 use_differencing: bool = True,
                 separate_day_night: bool = True,
                 repeat: bool = True,
                 by_time_of_day: bool = False,
                 time_of_day_slots: int = 1,
                 min_records: int = 10):
        """Run the Hampel filter and collect its decision.

        Args:
            series: The series before the Hampel test.
            night: Day/night flag (1 night, 0 day), as for ``Hampel``.
            lat: Latitude, if ``night`` is not given.
            lon: Longitude, if ``night`` is not given.
            utc_offset: UTC offset in hours, if ``night`` is not given.
            nighttime_threshold: Potential radiation (W m-2) below which a
                record is nighttime, if ``night`` is not given.
            removed_before: True for the records that an earlier test
                removed. The filter does not see them. They are marked in
                the plot.
            window_length: As for ``Hampel``.
            n_sigma: As for ``Hampel``.
            n_sigma_daytime: As for ``Hampel``.
            n_sigma_nighttime: As for ``Hampel``.
            k: As for ``Hampel``.
            use_differencing: As for ``Hampel``.
            separate_day_night: As for ``Hampel``.
            repeat: Repeat until no more outliers are found, as for
                ``Hampel.calc``.
            by_time_of_day: As for ``Hampel``.
            time_of_day_slots: As for ``Hampel``.
            min_records: As for ``Hampel``.
        """
        if removed_before is None:
            removed_before = pd.Series(False, index=series.index)
        removed_before = removed_before.reindex(series.index, fill_value=False).astype(bool)
        self.series = series
        self.settings = dict(window_length=window_length, n_sigma=n_sigma,
                             n_sigma_daytime=n_sigma if n_sigma_daytime is None else n_sigma_daytime,
                             n_sigma_nighttime=n_sigma if n_sigma_nighttime is None else n_sigma_nighttime,
                             k=k, use_differencing=use_differencing,
                             separate_day_night=separate_day_night, repeat=repeat,
                             by_time_of_day=by_time_of_day)
        self.agrees_with_saved = None

        ham = Hampel(series=series.mask(removed_before), lat=lat, lon=lon, utc_offset=utc_offset,
                     nighttime_threshold=nighttime_threshold, night=night,
                     window_length=window_length, n_sigma=n_sigma,
                     n_sigma_daytime=n_sigma_daytime, n_sigma_nighttime=n_sigma_nighttime, k=k,
                     use_differencing=use_differencing, separate_day_night=separate_day_night,
                     by_time_of_day=by_time_of_day, time_of_day_slots=time_of_day_slots,
                     min_records=min_records)
        self.window_span = ham._window_span
        self.window_records = ham.window_length
        steps = []

        def keep(iteration, n_outliers, filtered):
            steps.append((iteration, ham.last_test_values, ham.last_test_bands, filtered.isna()))

        ham.calc(repeat=repeat, progress_callback=keep)
        self.flag = ham.overall_flag
        self.n_iterations = len(steps)
        self.records = self._collect(series, removed_before, ham, steps)
        self.bands = steps[-1][2] if steps else {}

    @classmethod
    def from_detector(cls, detector, **settings) -> 'HampelDecision':
        """Decision of the Hampel test of a ``StepwiseOutlierDetection``.

        The detector keeps the input series, the night flag and the flag of
        each test, but not the settings of a test: pass the settings that the
        Hampel test used. The records that the tests before the Hampel test
        removed are not tested. ``agrees_with_saved`` tells whether the
        result is the flag the detector holds.

        Args:
            detector: ``StepwiseOutlierDetection`` with a Hampel test in its
                flags, e.g. ``data.levels.level32`` of the flux
                post-processing chain.
            **settings: Settings of the Hampel test (``window_length``,
                ``n_sigma_daytime``, ...), as for this class.

        Raises:
            ValueError: If the detector has no Hampel test.
        """
        flags = detector.flags
        cols = [str(c) for c in flags.columns]
        hampel = [i for i, c in enumerate(cols) if '_OUTLIER_HAMPEL' in c]
        if not hampel:
            raise ValueError(f"The detector has no Hampel test. Its tests: {cols}.")
        pos = hampel[-1]
        before = (flags.iloc[:, :pos] == 2).any(axis=1)
        series = detector.series_hires_orig
        if settings.get('separate_day_night', True) and detector.night is None:
            settings.setdefault('lat', detector.site_lat)
            settings.setdefault('lon', detector.site_lon)
            settings.setdefault('utc_offset', detector.utc_offset)
            settings.setdefault('nighttime_threshold', detector.nighttime_threshold)
        out = cls(series=series, night=detector.night, removed_before=before, **settings)
        saved = flags.iloc[:, pos].reindex(series.index) == 2
        out.agrees_with_saved = bool(saved.equals(out.records['rejected']))
        return out

    @staticmethod
    def _collect(series, removed_before, ham, steps) -> pd.DataFrame:
        index = series.index
        if ham.separate_day_night:
            day = ham.is_daytime.reindex(index, fill_value=False).astype(bool)
            period = pd.Series(np.where(day, 'daytime', 'nighttime'), index=index)
        else:
            period = pd.Series('all', index=index)
        n_sigma = {'daytime': ham.n_sigma_daytime, 'nighttime': ham.n_sigma_nighttime,
                   'all': ham.n_sigma}
        out = pd.DataFrame({'value': series, 'period': period, 'removed_before': removed_before})
        for col in ('tested', 'center', 'lower', 'upper'):
            out[col] = np.nan
        out['iteration'] = 0
        gone_before = removed_before.copy()
        for number, values, bands, gone in steps:
            gone = gone.reindex(index, fill_value=True)
            rejected_now = gone & ~gone_before & series.notna()
            gone_before = gone
            last = number == steps[-1][0]
            # Rejected records take this iteration's values. Kept records take
            # those of the last iteration, which rejected no record.
            take = rejected_now | (~gone & last)
            if not take.any():
                continue
            out.loc[rejected_now, 'iteration'] = number
            tested = values.reindex(index)
            out.loc[take, 'tested'] = tested[take]
            for name, band in bands.items():
                rows = take & (period == name)
                band = band.reindex(index)
                for col in ('center', 'lower', 'upper'):
                    out.loc[rows, col] = band.loc[rows, col]
        out['rejected'] = out['iteration'] > 0
        half = (out['upper'] - out['center']) / out['period'].map(n_sigma)
        with np.errstate(divide='ignore', invalid='ignore'):
            out['score'] = (out['tested'] - out['center']) / half
        return out

    # ------------------------------------------------------------- plot

    def _window_text(self) -> str:
        span = self.window_span
        if span is not None and span % pd.Timedelta('1D') == pd.Timedelta(0):
            days = int(span / pd.Timedelta('1D'))
            return f"{days} day{'s' if days != 1 else ''}"
        if span is not None:
            return f"{span}"
        return f"{self.window_records} records"

    def _tested_text(self) -> str:
        return "double differences" if self.settings['use_differencing'] else "values"

    def _n_sigma(self, period: str) -> tuple[str, float]:
        key = {'daytime': 'n_sigma_daytime', 'nighttime': 'n_sigma_nighttime'}.get(period, 'n_sigma')
        return key, self.settings[key]

    def band_label(self, period: str) -> str:
        """Legend text of the band of ``period``: the settings behind the limits."""
        key, n_sigma = self._n_sigma(period)
        return (f"limits: median \u00b1 {n_sigma:g} \u00d7 {self.settings['k']:g} MAD "
                f"({key}), window {self._window_text()}")

    def plot(self,
             fig=None,
             format_style=None,
             start=None,
             end=None,
             figsize: tuple = (15, 9),
             figdpi: int = 100,
             showplot: bool = False):
        """Draw the decision (Phase 2).

        Panels, all with the same time axis: the series with the rejected
        records, then one panel per period with the tested values, the band
        and, for each rejected record, a stem from the limit it crossed (in
        the iteration that rejected it) to its tested value. On the right: the
        settings and counts, and per period the distribution of the distance
        from the median with the ``n_sigma`` limit. The tested-value axes are
        linear inside the band and logarithmic outside it, so large spikes and
        the band fit in one panel.

        Args:
            fig: Figure to draw into. It is cleared and its layout engine is
                switched off. If None, a new figure.
            format_style: :class:`~diive.core.plotting.styles.format.FormatStyle`
                for the title and the font sizes.
            start: First timestamp shown, None for the start of the series.
            end: Last timestamp shown, None for the end of the series.
            figsize: Figure size in inches when ``fig`` is None.
            figdpi: Figure DPI when ``fig`` is None.
            showplot: Show the figure (only when ``fig`` is None).

        Returns:
            The figure.
        """
        import matplotlib.dates as mdates
        import matplotlib.pyplot as plt

        from diive.core.plotting.styles.format import FormatStyle
        style = format_style if format_style is not None else FormatStyle()
        fs = {'title': style.title_fontsize or 13, 'label': style.axlabel_fontsize or 9,
              'ticks': style.ticks_fontsize or 8, 'legend': style.legend_fontsize or 8}

        created = fig is None
        if created:
            fig = plt.figure(figsize=figsize, dpi=figdpi)
        fig.clear()
        # The plot places its panels and texts itself.
        fig.set_layout_engine('none')
        periods = [p for p in ('daytime', 'nighttime', 'all') if p in self.bands]
        gs = fig.add_gridspec(1 + len(periods), 2, width_ratios=[5.2, 1.45],
                              height_ratios=[1.2] + [1] * len(periods),
                              left=0.055, right=0.985, top=0.845, bottom=0.08,
                              hspace=0.55, wspace=0.13)
        ax_flux = fig.add_subplot(gs[0, 0])
        axes = [ax_flux] + [fig.add_subplot(gs[i + 1, 0], sharex=ax_flux)
                            for i in range(len(periods))]
        card = fig.add_subplot(gs[0, 1])
        hists = [fig.add_subplot(gs[i + 1, 1]) for i in range(len(periods))]

        rec = self.records
        lo = pd.Timestamp(start) if start is not None else rec.index[0]
        hi = pd.Timestamp(end) if end is not None else rec.index[-1]
        shown = rec.loc[lo:hi]
        # Larger dots when fewer records are shown.
        dot = float(np.clip(9000 / max(len(shown), 1), 1.5, 9))

        title = style.title if style.title is not None else (
            f"How the Hampel filter decided: {self.series.name}")
        if title:
            fig.text(0.055, 0.965, title, fontsize=fs['title'], fontweight='bold', color=_INK,
                     va='center')
        what = self._tested_text()
        fig.text(0.055, 0.93,
                 f"The filter tests the {what} of the series, not its values. A record is "
                 f"rejected when its {what[:-1]} leaves the band of its period.",
                 fontsize=fs['label'], color=_MUTED, va='center')

        self._plot_series(ax_flux, shown, dot, fs)
        for ax, period in zip(axes[1:], periods):
            self._plot_period(ax, shown, period, dot, fs)
        for ax, period in zip(hists, periods):
            self._plot_scores(ax, rec, period, fs)
        self._plot_card(card, rec, fs)

        for ax in axes:
            ax.grid(True, color=_GRID, lw=0.6)
            ax.set_axisbelow(True)
            ax.tick_params(labelsize=fs['ticks'], colors=_INK, length=3)
            _clean_spines(ax)
        for ax in axes[:-1]:
            ax.tick_params(labelbottom=False)
        locator = mdates.AutoDateLocator()
        axes[-1].xaxis.set_major_locator(locator)
        axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        axes[-1].xaxis.get_offset_text().set_fontsize(fs['ticks'])
        ax_flux.set_xlim(lo, hi)
        if created and showplot:
            plt.show()
        return fig

    def _plot_series(self, ax, rec, dot, fs) -> None:
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        tested = rec['value'].mask(rec['removed_before'])
        bad = rec[rec['rejected']]
        before = rec[rec['removed_before'] & rec['value'].notna()]
        handles = [Line2D([], [], color=_KEPT, lw=1.2, label='kept')]
        for period, marker, text in (('daytime', 'o', 'rejected, day'),
                                     ('nighttime', 'D', 'rejected, night'),
                                     ('all', 'o', 'rejected')):
            if (bad['period'] == period).any():
                handles.append(Line2D([], [], marker=marker, color=_RED, lw=0,
                                      ms=5 if marker == 'o' else 4, label=text))
        if (bad['iteration'] > 1).any():
            handles.append(Line2D([], [], marker='o', color=_RED, markerfacecolor='white', lw=0,
                                  ms=5, label='open: rejected in a later iteration'))

        if (rec['period'] == 'nighttime').any() and rec.index[-1] - rec.index[0] <= pd.Timedelta('45D'):
            # Night as a light tint, so the records of the panels below can be found.
            # Not for long periods: there the many narrow bands look like a pattern.
            night = (rec['period'] == 'nighttime').to_numpy()
            ax.fill_between(rec.index, 0, 1, where=night, step='mid', color='#3F51B5',
                            alpha=0.05, lw=0, transform=ax.get_xaxis_transform(), zorder=0)
            handles.append(Patch(facecolor='#3F51B5', alpha=0.12, label='night'))
        ax.plot(rec.index, tested.mask(rec['rejected']).to_numpy(), color=_KEPT, lw=0.6,
                zorder=1)
        if len(before):
            ax.scatter(before.index, before['value'], marker='x', s=4 * dot + 8, lw=0.9,
                       color=_MUTED, zorder=2)
            handles.append(Line2D([], [], marker='x', color=_MUTED, lw=0, ms=5,
                                  label='removed by an earlier test'))
        self._rejected_markers(ax, rec, 'value', dot)
        _limits(ax, pd.concat([tested, before['value']]))
        _title(ax, f"Series: {self.series.name}", fs)
        _legend_below_title(ax, fs, handles)

    def _rejected_markers(self, ax, rec, col, dot) -> None:
        """Rejected records: a circle by day, a diamond at night, hollow after iteration 1."""
        size = 3 * dot + 12
        marks = {'daytime': 'o', 'nighttime': 'D', 'all': 'o'}
        for period, marker in marks.items():
            sel = rec[rec['rejected'] & (rec['period'] == period)]
            if sel.empty:
                continue
            first = sel['iteration'] == 1
            ax.scatter(sel.index[first], sel.loc[first, col], marker=marker,
                       s=size if marker == 'o' else size * 0.8, facecolor=_RED, edgecolor=_RED,
                       lw=0.9, zorder=4)
            if (~first).any():
                ax.scatter(sel.index[~first], sel.loc[~first, col], marker=marker,
                           s=size if marker == 'o' else size * 0.8, facecolor='white',
                           edgecolor=_RED, lw=0.9, zorder=4)

    def _plot_period(self, ax, rec, period, dot, fs) -> None:
        from matplotlib.collections import LineCollection
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        st = _PERIOD_STYLE[period]
        band = self.bands.get(period)
        band = band.loc[rec.index[0]:rec.index[-1]] if band is not None else None
        mine = rec[rec['period'] == period]
        if band is not None and len(band):
            x = band.index
            ax.fill_between(x, band['lower'].to_numpy(), band['upper'].to_numpy(),
                            color=st['fill'], alpha=0.5, lw=0, zorder=1)
            for col in ('upper', 'lower'):
                ax.plot(x, band[col].to_numpy(), color=st['line'], lw=0.9, zorder=2)
            ax.plot(x, band['center'].to_numpy(), color=st['line'], lw=0.6, ls=(0, (4, 3)),
                    zorder=2)
        kept = mine[~mine['rejected'] & mine['tested'].notna()]
        ax.scatter(kept.index, kept['tested'], s=dot, color=_INK, alpha=0.35, lw=0, zorder=3)
        bad = mine[mine['rejected'] & mine['tested'].notna()]
        if len(bad):
            # Stem from the limit that the record crossed, in the iteration that rejected it.
            limit = np.where(bad['tested'] > bad['upper'], bad['upper'], bad['lower'])
            xnum = _date_num(bad.index)
            segs = np.stack([np.column_stack([xnum, limit]),
                             np.column_stack([xnum, bad['tested'].to_numpy()])], axis=1)
            ok = np.isfinite(segs).all(axis=(1, 2))
            ax.add_collection(LineCollection(segs[ok], colors=_RED, linewidths=0.9, alpha=0.45,
                                             zorder=3))
            self._rejected_markers(ax, mine, 'tested', dot)
        if band is not None and band[['lower', 'upper']].notna().any().any():
            _symlog(ax, band, mine['tested'])
        _title(ax, f"{st['title']} {self._tested_text()}", fs)
        ax.set_ylabel(self._tested_text(), fontsize=fs['label'], color=_MUTED)
        handles = [Patch(facecolor=st['fill'], edgecolor=st['line'], lw=0.9,
                         label=self.band_label(period)),
                   Line2D([], [], color=st['line'], lw=0.6, ls=(0, (4, 3)), label='median'),
                   Line2D([], [], color=_RED, lw=0.9, alpha=0.6, label='beyond the limit')]
        _legend_below_title(ax, fs, handles)

    def _plot_scores(self, ax, rec, period, fs) -> None:
        st = _PERIOD_STYLE[period]
        key, n_sigma = self._n_sigma(period)
        score = rec.loc[rec['period'] == period, 'score'].abs().dropna()
        top = max(3 * n_sigma, 1.0)
        bins = np.linspace(0, top, 46)
        counts, edges = np.histogram(score.clip(upper=top), bins=bins)
        centers = (edges[:-1] + edges[1:]) / 2
        beyond = centers > n_sigma
        width = edges[1] - edges[0]
        ax.bar(centers[~beyond], counts[~beyond], width=width, color=st['fill'],
               edgecolor=st['line'], lw=0.4)
        ax.bar(centers[beyond], counts[beyond], width=width, color='#FFCDD2', edgecolor=_RED,
               lw=0.4)
        ax.axvline(n_sigma, color=_RED, lw=1.1)
        ax.text(n_sigma, 0.97, f" {key} = {n_sigma:g}", transform=ax.get_xaxis_transform(),
                fontsize=fs['ticks'], color=_RED, va='top', ha='left')
        ax.set_yscale('log')
        ax.set_ylim(bottom=0.7)
        n_out = int((score > n_sigma).sum())
        n_near = int(((score > 0.8 * n_sigma) & (score <= n_sigma)).sum())
        ax.text(0.98, 0.8, f"beyond the limit: {n_out:,}\ninside, near the limit: {n_near:,}",
                transform=ax.transAxes, ha='right', va='top', fontsize=fs['ticks'], color=_INK,
                linespacing=1.4)
        _title(ax, st['title'], fs)
        ax.set_xlabel(f"distance from the median, in {self.settings['k']:g} MAD",
                      fontsize=fs['ticks'], color=_MUTED)
        ax.set_ylabel('records', fontsize=fs['ticks'], color=_MUTED)
        ax.tick_params(labelsize=fs['ticks'], colors=_INK, length=2)
        _clean_spines(ax)

    def _plot_card(self, ax, rec, fs) -> None:
        from matplotlib.patches import FancyBboxPatch
        ax.set_axis_off()
        ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle='round,pad=0,rounding_size=0.03',
                                    transform=ax.transAxes, facecolor=_CARD,
                                    edgecolor='#E0E6E9', lw=0.8, clip_on=False))
        s = self.settings
        n_tested = int((rec['value'].notna() & ~rec['removed_before']).sum())
        n_rej = int(rec['rejected'].sum())
        share = f"{n_rej / n_tested:.1%}" if n_tested else "-"
        by_iter = rec.loc[rec['rejected'], 'iteration'].value_counts().sort_index()
        rows = [("tests", self._tested_text()),
                ("window", self._window_text())]
        if s['separate_day_night']:
            rows.append(("n_sigma", f"day {s['n_sigma_daytime']:g} \u00b7 "
                                    f"night {s['n_sigma_nighttime']:g}"))
        else:
            rows.append(("n_sigma", f"{s['n_sigma']:g}"))
        rows += [("iterations", f"{self.n_iterations}" + ("" if s['repeat'] else " (no repeat)")),
                 None,
                 ("tested", f"{n_tested:,}"),
                 ("rejected", f"{n_rej:,} ({share})")]
        if s['separate_day_night']:
            day = int((rec['rejected'] & (rec['period'] == 'daytime')).sum())
            rows.append(("day \u00b7 night", f"{day:,} \u00b7 {n_rej - day:,}"))
        if len(by_iter):
            rows.append(("per iteration", " \u00b7 ".join(f"{n:,}" for n in by_iter.to_numpy())))
        n_before = int((rec['removed_before'] & rec['value'].notna()).sum())
        if n_before:
            rows.append(("removed before", f"{n_before:,}"))
        if self.agrees_with_saved is False:
            rows.append(("note", "not the saved flag"))
        ax.text(0.06, 0.9, "Hampel filter", transform=ax.transAxes, fontsize=fs['label'] + 2,
                fontweight='bold', color=_INK, va='center')
        y, step = 0.76, 0.68 / max(len(rows) - 1, 1)
        for row in rows:
            if row is not None:
                key, value = row
                ax.text(0.06, y, key, transform=ax.transAxes, fontsize=fs['label'] - 0.5,
                        color=_MUTED, va='center')
                ax.text(0.42, y, value, transform=ax.transAxes, fontsize=fs['label'] - 0.5,
                        color=_RED if key == 'note' else _INK, va='center',
                        fontweight='bold' if key == 'rejected' else 'normal')
            y -= step


def _date_num(index) -> np.ndarray:
    """Matplotlib date numbers of a DatetimeIndex."""
    import matplotlib.dates as mdates
    return mdates.date2num(index.to_pydatetime())


def _clean_spines(ax) -> None:
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color('#B0BEC5')


def _title(ax, text: str, fs) -> None:
    """Panel title, with room for a legend line below it."""
    ax.set_title(text, loc='left', fontsize=fs['label'] + 1, color=_INK, fontweight='bold',
                 pad=17)


def _legend_below_title(ax, fs, handles) -> None:
    """One row of legend entries between the panel title and the axes."""
    ax.legend(handles=handles, loc='lower left', bbox_to_anchor=(0.0, 1.0),
              fontsize=fs['legend'], frameon=False, ncol=len(handles), handlelength=1.6,
              columnspacing=1.6, borderaxespad=0.15, borderpad=0, labelcolor=_INK)


def _limits(ax, values: Series) -> None:
    """Y limits from the values shown, with a margin."""
    v = values.dropna()
    if v.empty:
        return
    low, high = float(v.min()), float(v.max())
    pad = 0.06 * (high - low) if high > low else 1.0
    ax.set_ylim(low - pad, high + pad)


def _symlog(ax, band: pd.DataFrame, tested: Series) -> None:
    """Linear axis inside the band, logarithmic beyond it, with plain tick labels."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    reach = float(np.nanpercentile(np.abs(band[['lower', 'upper']].to_numpy()), 95))
    if not np.isfinite(reach) or reach <= 0:
        return
    ax.set_yscale('symlog', linthresh=reach, linscale=1.6)
    top = max(float(np.nanmax(np.abs(tested.to_numpy()))) if tested.notna().any() else reach,
              reach) * 1.3
    ax.set_ylim(-top, top)
    step = 10 ** np.floor(np.log10(reach))
    inner = np.floor(reach / step) * step
    ticks = [-inner, 0.0, inner]
    # Beyond the band: 1-2-5 values, each at least four times the one before.
    last = inner
    for v in sorted(m * 10.0 ** e for e in range(-6, 12) for m in (1, 2, 5)):
        if v >= 4 * last and v < top:
            ticks += [-v, v]
            last = v
    ax.yaxis.set_major_locator(FixedLocator(sorted(ticks)))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
