"""
OUTLIER DETECTION: STEP-WISE OUTLIER DETECTION
==============================================

Chain multiple detection methods sequentially for progressive outlier filtering.
Includes Hampel, z-score (global, rolling and increments), LOF, absolute limits,
local SD, trim low, missing values and manual removal.

Part of the diive library: https://github.com/holukas/diive
"""
import numpy as np
import pandas as pd
from pandas import Series, DataFrame

from diive.core.funcs.funcs import validate_id_string
from diive.core.plotting.timeseries import TimeSeries
from diive.core.utils.console import info, warn
from diive.core.times.times import TimestampSanitizer
from diive.preprocessing.outlier_detection.absolutelimits import AbsoluteLimits
from diive.preprocessing.outlier_detection.hampel import Hampel
from diive.preprocessing.outlier_detection.incremental import zScoreIncrements
from diive.preprocessing.outlier_detection.localsd import LocalSD
from diive.preprocessing.outlier_detection.lof import LocalOutlierFactor
from diive.preprocessing.outlier_detection.manualremoval import ManualRemoval
from diive.preprocessing.outlier_detection.negativenight import NegativeNighttime
from diive.preprocessing.outlier_detection.negativenights import NegativeNights
from diive.preprocessing.outlier_detection.trim import TrimLow
from diive.preprocessing.outlier_detection.zscore import zScore, zScoreRolling


class StepwiseOutlierDetection:
    """
    Step-wise outlier detection in time series data

    Quality flags that can be directly created via this class:
    - `.flag_missingvals_test()`: Generate flag that indicates missing records in data
    - `.flag_outliers_abslim_test()`: Generate flag that indicates if values in data are outside the specified range (global or separate day/night)
    - `.flag_outliers_increments_zcore_test()`: Identify outliers based on the z-score of increments
    - `.flag_outliers_localsd_test()`: Identify outliers based on the local standard deviation from a running median (global or separate day/night)
    - `.flag_manualremoval_test()`: Remove data points for range, time or point-by-point
    - `.flag_outliers_zscore_test()`:  Identify outliers based on the z-score (global or separate day/night)
    - `.flag_outliers_zscore_rolling_test()`: Identify outliers based on the rolling z-score
    - `.flag_outliers_lof_test()`: Identify outliers based on local outlier factor (global or separate day/night)
    - `.flag_outliers_hampel_test()`: Identify outliers based on the Hampel filter (global or separate day/night)
    - `.flag_outliers_trim_low_test()`: Remove values below threshold and remove an equal amount of records from high end of data

    The class is optimized to work in Jupyter notebooks. Various outlier detection
    methods can be called on-demand. Outlier results are displayed and the user can
    accept the results and proceed, or repeat the step with adjusted method parameters.
    An unlimited amount of tests can be chained together.

    At the end of the screening, an overall flag (`QCF`) can be calculated from ALL
    single flags using the `FlagQCF` class in `diive`. The overall flag can then be
    used to filter the time series.

    **Screening**
    The stepwise outlier detection runs **step-by-step** outlier tests on time
    series data. A preview plot after running a test is shown and the user can
    decide if results are satisfactory or if the same test with different parameters
    should be re-run. Once results are satisfactory, the respective test flag is added
    to the data with `.addflag()`.

    **Modular structure**
    Due to its modular (step-wise) approach, the stepwise screening can be easily adjusted
    to work with any type of time series data.

    """

    def __init__(
            self,
            dfin: DataFrame,
            col: str,
            site_lat: float,
            site_lon: float,
            utc_offset: int,
            idstr: str = None,
            output_middle_timestamp: bool = True,
            nighttime_threshold: float = 20,
            night: Series | str | None = None,
    ):
        """Set up stepwise outlier detection. See the class docstring.

        ``nighttime_threshold`` is the potential radiation (W m-2) below which a record is
        nighttime, for every test that treats day and night separately.

        ``night`` is a day/night flag (1 night, 0 day), a Series or a column of ``dfin``. When
        given, every test that treats day and night separately uses it instead of potential
        radiation, so all tests share one night. The flux post-processing chain passes its
        ``NIGHTTIME`` column here.
        """
        self.dfin = dfin.copy()
        self.col = col
        self.site_lat = site_lat
        self.site_lon = site_lon
        self.utc_offset = utc_offset
        self.nighttime_threshold = nighttime_threshold
        self.idstr = validate_id_string(idstr=idstr)
        # When False, the sanitized index keeps the input timestamp convention
        # (e.g. TIMESTAMP_END) instead of being shifted to the middle of the
        # averaging period. Callers that must align the resulting flags back to
        # an existing dataframe (e.g. the GUI) set this False to avoid an index
        # mismatch on merge.
        self.output_middle_timestamp = output_middle_timestamp

        # Setup
        self._flags, \
            self._series_hires_cleaned, \
            self._series_hires_orig = self._setup()

        # On the timestamps of the sanitized series, as the tests read it.
        self.night = self._like_series(night, 'night') if night is not None else None

        # Returned variables
        self._last_flag = pd.DataFrame()  # Flag of most recent QC test
        # Guards against adding the same flag twice. _last_flag itself is kept
        # after addflag(), because run_level32 reads it to detect a test whose
        # flag was never added.
        self._last_flag_added = False
        # Data-unit detection band of the most recent test, as (lower, upper)
        # Series (or (None, None) for tests with no single envelope). Lets a
        # caller (e.g. the GUI) overlay the band that produced a step's removals.
        self._last_bounds: tuple = (None, None)

    @property
    def last_flag(self) -> Series:
        """Return flag of most recent QC test."""
        if not isinstance(self._last_flag, Series) or self._last_flag.empty:
            raise Exception(f"No recent results available. Run an outlier test before accessing the last flag.")
        return self._last_flag

    @property
    def flag_pending(self) -> bool:
        """True when the most recent test ran but its flag was not added with `.addflag()`."""
        return (isinstance(self._last_flag, Series) and not self._last_flag.empty
                and not self._last_flag_added)

    @property
    def last_bounds(self) -> tuple:
        """``(lower, upper)`` data-unit Series for the most recent test's final
        detection band, or ``(None, None)`` for tests without a single envelope
        (z-score increments, LOF, trim low, manual removal, missing values)."""
        return self._last_bounds

    def _record_last(self, flagtest) -> None:
        """Capture the most recent test's flag and (when it exposes one) its
        final data-unit detection band, for caller-side limit-line overlays."""
        self._last_flag = flagtest.get_flag()
        self._last_flag_added = False
        self._last_bounds = (getattr(flagtest, "last_lower_bound", None),
                             getattr(flagtest, "last_upper_bound", None))

    def _like_series(self, data: Series | str, name: str) -> Series:
        """*data* (a Series or a column of ``dfin``) on the timestamps of the series.

        The series was sanitized in ``_setup``, which can move its index (END to MIDDLE). A
        second variable needs the same handling, or it matches no timestamp (L415).
        """
        if isinstance(data, str):
            if data not in self.dfin.columns:
                raise ValueError(f"{name}={data!r} is not a column of dfin.")
            data = self.dfin[data]
        if data.index.equals(self._series_hires_cleaned.index):
            return data
        if data.index.name in ('TIMESTAMP_START', 'TIMESTAMP_MIDDLE', 'TIMESTAMP_END'):
            return TimestampSanitizer(data=data, output_middle_timestamp=self.output_middle_timestamp).get()
        return data

    def _run_test(self, cls, calc_kwargs: dict, **kwargs) -> None:
        """Run test *cls* on a copy of the cleaned series and record its flag.

        *kwargs* go to the constructor, *calc_kwargs* to ``calc()``.
        """
        if kwargs.get('lat') is not None:
            kwargs.setdefault('nighttime_threshold', self.nighttime_threshold)
            if self.night is not None:
                kwargs.setdefault('night', self.night)
        flagtest = cls(series=self._series_hires_cleaned.copy(), **kwargs)
        flagtest.calc(**calc_kwargs)
        self._record_last(flagtest)

    @property
    def series_hires_cleaned(self) -> Series:
        """Return the cleaned time series as a Series."""
        if not isinstance(self._series_hires_cleaned, Series):
            raise Exception(f"No hires quality-controlled data available.")
        return self._series_hires_cleaned

    @property
    def series_hires_orig(self) -> Series:
        """Return the original time series as a Series."""
        if not isinstance(self._series_hires_orig, Series):
            raise Exception(f"No hires original data available.")
        return self._series_hires_orig

    @property
    def flags(self) -> DataFrame:
        """Return flag(s) as dataframe"""
        if not isinstance(self._flags, DataFrame):
            raise Exception(f"No hires flags available.")
        return self._flags

    @staticmethod
    def _showplot(series: Series, interactive: bool):
        p = TimeSeries(series=series)
        p.plot() if not interactive else p.plot_interactive()

    def showplot_orig(self, interactive: bool = False):
        """Show original high-resolution data used as input"""
        self._showplot(self._series_hires_orig, interactive)

    def showplot_cleaned(self, interactive: bool = False):
        """Show *current* cleaned high-resolution data"""
        self._showplot(self._series_hires_cleaned, interactive)

    def showplot_overview(self, title: str = None, showplot: bool = True):
        """Overview of every record the accepted tests removed, coloured by the test.

        Call it after the last ``addflag()``. Four panels: the input series with the
        kept records in grey and each test's removals in its own colour, the
        distribution of kept and removed records beside it on the same y-axis, the
        share of records removed in each month, and the share removed at each hour
        of the day. A record counts for the first accepted test that removed it,
        since every test runs on what the earlier ones kept.

        Args:
            title: Figure title. Defaults to ``"Outlier removal: <variable>"``.
            showplot: Call ``fig.show()`` after drawing.

        Returns:
            The matplotlib figure.
        """
        import matplotlib.pyplot as plt

        import diive.core.plotting.styles.chainplots as cp
        from diive.core.base.flagbase import _marginal_histogram, _percent, _test_name
        from diive.core.plotting.plotfuncs import nice_date_ticks

        series = self._series_hires_orig
        flags = self.flags
        tests = [c for c in flags.columns if (flags[c] == 2).any()]
        removed_by = pd.Series(None, index=series.index, dtype=object)
        for c in tests:
            removed_by[removed_by.isna() & (flags[c] == 2)] = c
        valid = series.notna()
        kept = series[valid & removed_by.isna()]
        n_valid, n_removed = int(valid.sum()), int((valid & removed_by.notna()).sum())

        # A test run twice (two Hampel filters) gets numbered labels, in run order.
        names = [_test_name(c) for c in tests]
        labels = {c: (f"{n} {names[:i + 1].count(n)}" if names.count(n) > 1 else n)
                  for i, (c, n) in enumerate(zip(tests, names))}
        colors = {c: cp.TEST_COLORS[i % len(cp.TEST_COLORS)] for i, c in enumerate(tests)}

        fig = plt.figure(facecolor='white', figsize=(15, 9.5), layout='constrained')
        gs = fig.add_gridspec(2, 2, width_ratios=[4.2, 1.3], height_ratios=[3, 1.7])
        ax_ts = fig.add_subplot(gs[0, 0])
        ax_hist = fig.add_subplot(gs[0, 1], sharey=ax_ts)
        ax_month = fig.add_subplot(gs[1, 0], sharex=ax_ts)
        ax_hour = fig.add_subplot(gs[1, 1])

        # Time series: kept records quiet, removals in their test's colour on top.
        s = kept.dropna()
        ax_ts.plot(s.index, s.to_numpy(), color=cp.KEPT, alpha=.7,
                   label=f"kept ({len(s):,}, {_percent(len(s), n_valid)})", **cp.POINTS)
        layers = [(kept, cp.KEPT, 'kept')]
        for c in tests:
            r = series[valid & (removed_by == c)].dropna()
            ax_ts.plot(r.index, r.to_numpy(), color=colors[c], zorder=3,
                       label=f"{labels[c]} ({len(r):,}, {_percent(len(r), n_valid)})",
                       **{**cp.POINTS, 'markersize': 4.5})
            layers.append((r, colors[c], labels[c]))
        _marginal_histogram(ax_hist, layers)
        cp.zscore_axis(ax_hist, series)
        cp.style_axes(ax_ts)
        ax_ts.set_ylabel(series.name)
        cp.panel_label(ax_ts, "All records")
        # Below the figure: above the panel a second legend row would cover the panel label.
        fig.legend(*ax_ts.get_legend_handles_labels(), loc='outside lower center', frameon=False,
                   markerscale=3, fontsize=9, ncol=min(len(tests) + 1, 6))
        ax_ts.tick_params(axis='x', labelbottom=False)

        # Share removed per month, stacked by test.
        months = series.index.to_period('M')
        n_month = valid.groupby(months).sum()
        bottom = np.zeros(len(n_month))
        x = n_month.index.to_timestamp() + pd.Timedelta(days=14)
        for c in tests:
            share = ((valid & (removed_by == c)).groupby(months).sum() / n_month * 100).fillna(0)
            ax_month.bar(x, share.to_numpy(), bottom=bottom, width=24, color=colors[c],
                         edgecolor='white', linewidth=0.4)
            bottom += share.to_numpy()
        ax_month.set_ylabel('% removed')
        cp.style_axes(ax_month)
        cp.panel_label(ax_month, "Share of records removed, per month")
        nice_date_ticks(ax=ax_month)

        # Share removed per hour of the day, stacked by test.
        hours = series.index.hour
        n_hour = valid.groupby(hours).sum()
        bottom = np.zeros(len(n_hour))
        for c in tests:
            share = ((valid & (removed_by == c)).groupby(hours).sum() / n_hour * 100).fillna(0)
            ax_hour.bar(n_hour.index, share.to_numpy(), bottom=bottom, width=0.85,
                        color=colors[c], edgecolor='white', linewidth=0.4)
            bottom += share.to_numpy()
        ax_hour.set_xticks([0, 6, 12, 18, 23])
        ax_hour.set_xlabel('hour of day')
        ax_hour.set_ylabel('% removed')
        cp.style_axes(ax_hour)
        cp.panel_label(ax_hour, "per hour of day")

        cp.figure_title(
            fig, title or f"Outlier removal: {series.name}",
            f"{n_removed:,} of {n_valid:,} records removed ({_percent(n_removed, n_valid)}) by "
            f"{len(tests)} test{'s' if len(tests) != 1 else ''}. Each test's removals have their "
            f"own colour; a record counts for the first test that removed it.")
        if showplot:
            fig.show()
        return fig

    def flag_missingvals_test(self, verbose: bool = False):
        """Flag missing records in the data (flag 2 where the value is missing)."""
        # Lazy import: a top-level import would create a circular import via the
        # qaqc package __init__ (qaqc -> meteoscreening -> outlier_detection -> here).
        from diive.preprocessing.qaqc.flags import MissingValues
        self._run_test(MissingValues, dict(repeat=False), idstr=self.idstr, verbose=verbose)

    def flag_manualremoval_test(self, remove_dates: list, showplot: bool = False, verbose: bool = False):
        """Flag specified records for removal"""
        self._run_test(ManualRemoval, {}, idstr=self.idstr, remove_dates=remove_dates,
                       showplot=showplot, verbose=verbose)

    def flag_outliers_localsd_test(self, n_sd: float = 7, winsize: int | str = None, showplot: bool = False,
                                   constant_sd: bool = False, separate_day_night: bool = False,
                                   verbose: bool = False, repeat: bool = True,
                                   n_sd_daytime: float = None, n_sd_nighttime: float = None,
                                   winsize_daytime: int | str = None, winsize_nighttime: int | str = None):
        """Identify outliers based on standard deviation in a rolling window.

        The window sizes are record counts or time spans such as ``'7D'``.
        With ``separate_day_night=True``, ``n_sd_daytime``/``n_sd_nighttime`` and
        ``winsize_daytime``/``winsize_nighttime`` override ``n_sd`` and ``winsize``
        for one period; ``None`` uses the global value. See ``LocalSD``.
        """
        self._run_test(LocalSD, dict(repeat=repeat), idstr=self.idstr, n_sd=n_sd, winsize=winsize,
                       n_sd_daytime=n_sd_daytime, n_sd_nighttime=n_sd_nighttime,
                       winsize_daytime=winsize_daytime, winsize_nighttime=winsize_nighttime,
                       separate_day_night=separate_day_night, lat=self.site_lat, lon=self.site_lon,
                       utc_offset=self.utc_offset, constant_sd=constant_sd, showplot=showplot, verbose=verbose)

    def flag_outliers_increments_zcore_test(self, thres_zscore: int = 30, showplot: bool = False,
                                            verbose: bool = False, repeat: bool = True):
        """Identify outliers based on the z-score of record increments"""
        self._run_test(zScoreIncrements, dict(repeat=repeat), idstr=self.idstr, thres_zscore=thres_zscore,
                       showplot=showplot, verbose=verbose)

    def flag_outliers_trim_low_test(self, trim_daytime: bool = False, trim_nighttime: bool = False,
                                    lower_limit: float = None, showplot: bool = False, verbose: bool = False):
        """Flag values below a given absolute limit as outliers, then flag an
        equal number of datapoints at the high end as outliers."""
        self._run_test(TrimLow, {}, idstr=self.idstr,
                       trim_daytime=trim_daytime, trim_nighttime=trim_nighttime,
                       lat=self.site_lat, lon=self.site_lon, utc_offset=self.utc_offset,
                       lower_limit=lower_limit, showplot=showplot, verbose=verbose)

    def flag_outliers_negative_night_test(self, uncertainty: Series | str, z: float = 2.0,
                                          level_window: int | str = '13D',
                                          showplot: bool = False, verbose: bool = False):
        """Flag nighttime values below -z times their random uncertainty. See ``NegativeNighttime``.

        ``uncertainty`` is the random uncertainty of each record, in the units of the series:
        a column name of ``dfin`` or a Series. A column, and a Series with an index named
        ``TIMESTAMP_START``, ``TIMESTAMP_MIDDLE`` or ``TIMESTAMP_END``, get the same timestamp
        handling as the series, so an END index is moved to the middle of the averaging period
        like the series. A Series with another index must be on the index of
        ``series_hires_cleaned``. Daytime records are never flagged.
        """
        uncertainty = self._like_series(uncertainty, name='uncertainty')
        self._run_test(NegativeNighttime, {}, idstr=self.idstr, uncertainty=uncertainty,
                       lat=self.site_lat, lon=self.site_lon, utc_offset=self.utc_offset, z=z,
                       level_window=level_window, showplot=showplot, verbose=verbose)

    def flag_outliers_negative_nights_test(self, uncertainty: Series | str, z: float = 2.0,
                                           min_records: int = 6, showplot: bool = False,
                                           verbose: bool = False, systematic: float = 0.0):
        """Flag all records of nights whose median lies below -z standard errors. See
        ``NegativeNights``.

        Catches nights shifted below zero as a whole, which the per-record
        ``flag_outliers_negative_night_test`` lets through because each record lies within a few
        uncertainties of zero. ``uncertainty`` is handled as in that test. ``systematic`` is an
        uncertainty shared by all records of a night (e.g. of a bias correction), added in
        quadrature to the standard error of the night median; 0 by default. Daytime records are
        never flagged.
        """
        uncertainty = self._like_series(uncertainty, name='uncertainty')
        self._run_test(NegativeNights, {}, idstr=self.idstr, uncertainty=uncertainty,
                       lat=self.site_lat, lon=self.site_lon, utc_offset=self.utc_offset, z=z,
                       min_records=min_records, systematic=systematic, showplot=showplot,
                       verbose=verbose)

    def flag_outliers_hampel_test(self, window_length: int | str = 48 * 13, n_sigma: float = 5.5,
                                  n_sigma_daytime: float = None, n_sigma_nighttime: float = None,
                                  k: float = 1.4826, use_differencing: bool = True,
                                  separate_day_night: bool = True, showplot: bool = False,
                                  verbose: bool = False, repeat: bool = True,
                                  by_time_of_day: bool = False, time_of_day_slots: int = 1,
                                  min_records: int = 10):
        """Identify outliers in a sliding window based on the Hampel filter (global or separate day/night).

        Parameters
        ----------
        window_length : int or str, default 48*13 (=624)
            Size of the sliding window for median/MAD calculation, as a record
            count or a time span such as ``'13D'`` (converted to records at the
            data frequency, of which it must be a whole multiple). The default
            ``48 * 13 = 624`` corresponds to 13 days of half-hourly data —
            matching Papale et al. 2006. For other sampling rates pass
            ``'13D'`` or scale the count (e.g. ``24 * 13`` for hourly).
        n_sigma : float, default 5.5
            Threshold multiplier (number of scaled MADs from the median). Used
            for both periods unless overridden.
        n_sigma_daytime : float, optional
            Override ``n_sigma`` for daytime data (when separate_day_night=True).
            If None, uses ``n_sigma``.
        n_sigma_nighttime : float, optional
            Override ``n_sigma`` for nighttime data (when separate_day_night=True).
            If None, uses ``n_sigma``.
        k : float, default 1.4826
            Scaling factor for MAD (median absolute deviation)
        use_differencing : bool, default True
            If True, apply the filter to the double-differenced series
            (Papale et al. 2006), which removes trends. If False, to the values.
        separate_day_night : bool, default True
            If False, one median, MAD and threshold for all records.
            If True, daytime and nighttime records each get the median and MAD
            of the records of their own period in the window, and their own
            threshold. See ``Hampel``.
        by_time_of_day : bool, default False
            With ``use_differencing=False``: median and MAD from the records at the
            same time of day (``time_of_day_slots`` steps on either side) in the
            window, so the daily cycle does not widen the band. See ``Hampel``.
        time_of_day_slots : int, default 1
            Steps before and after a record's time of day that count as the same.
        min_records : int, default 10
            With ``by_time_of_day``, records with fewer values in their window are
            not tested.
        showplot : bool, default False
            If True, display visualization of flagged outliers
        verbose : bool, default False
            If True, print flagging statistics
        repeat : bool, default True
            If True, iteratively repeat detection until convergence
        """
        self._run_test(
            Hampel, dict(repeat=repeat), idstr=self.idstr,
            lat=self.site_lat if separate_day_night else None,
            lon=self.site_lon if separate_day_night else None,
            utc_offset=self.utc_offset if separate_day_night else None,
            use_differencing=use_differencing, separate_day_night=separate_day_night,
            window_length=window_length, n_sigma=n_sigma, n_sigma_daytime=n_sigma_daytime,
            n_sigma_nighttime=n_sigma_nighttime, by_time_of_day=by_time_of_day,
            time_of_day_slots=time_of_day_slots, min_records=min_records,
            k=k, showplot=showplot, verbose=verbose)

    def flag_outliers_zscore_test(self,
                                  thres_zscore: float = 4,
                                  separate_day_night: bool = False,
                                  thres_zscore_daytime: float = None,
                                  thres_zscore_nighttime: float = None,
                                  lat: float = None,
                                  lon: float = None,
                                  utc_offset: int = None,
                                  showplot: bool = False,
                                  plottitle: str = None,
                                  verbose: bool = False,
                                  repeat: bool = True,
                                  idstr: str = None):
        """
        Flag outliers based on z-score threshold (global or separate day/night).

        Applies z-score detection to identify values deviating from the mean by more than
        a specified number of standard deviations. Can operate globally across all records
        or separately for daytime and nighttime periods.

        Parameters
        ----------
        thres_zscore : float, default 4
            Z-score threshold for flagging. Typical range: 2.5-5.
        separate_day_night : bool, default False
            If False, apply single threshold across all records (global mode).
            If True, apply separate thresholds to daytime and nighttime records.
            Day/night follows from lat, lon and utc_offset.
        thres_zscore_daytime : float, default None
            Override ``thres_zscore`` for daytime records (separate_day_night=True).
            If None, uses ``thres_zscore``.
        thres_zscore_nighttime : float, default None
            Override ``thres_zscore`` for nighttime records (separate_day_night=True).
            If None, uses ``thres_zscore``.
        lat : float, default None
            Site latitude in decimal degrees. If None, uses the instance's ``site_lat``.
        lon : float, default None
            Site longitude in decimal degrees. If None, uses the instance's ``site_lon``.
        utc_offset : int, default None
            UTC offset in hours. If None, uses the instance's ``utc_offset``.
        showplot : bool, default False
            If True, display outlier visualization.
        plottitle : str, default None
            Title for plot. If None, auto-generated.
        verbose : bool, default False
            If True, print detection statistics.
        repeat : bool, default True
            If True, iteratively repeat detection until convergence.
        idstr : str, default None
            Optional ID string added to the name of the flag. If None, uses the
            ``idstr`` given when the class was initialized.
        """
        # Use provided parameters or class defaults
        lat = lat if lat is not None else self.site_lat
        lon = lon if lon is not None else self.site_lon
        utc_offset = utc_offset if utc_offset is not None else self.utc_offset
        idstr = idstr if idstr is not None else self.idstr

        self._run_test(
            zScore, dict(repeat=repeat),
            thres_zscore=thres_zscore,
            thres_zscore_daytime=thres_zscore_daytime,
            thres_zscore_nighttime=thres_zscore_nighttime,
            separate_day_night=separate_day_night,
            lat=lat,
            lon=lon,
            utc_offset=utc_offset,
            idstr=idstr,
            showplot=showplot,
            plottitle=plottitle,
            verbose=verbose
        )

    def flag_outliers_zscore_rolling_test(self, thres_zscore: float = 4, showplot: bool = False, verbose: bool = False,
                                          plottitle: str = None, repeat: bool = True, winsize: int | str = None):
        """Identify outliers based on the rolling z-score of records.

        ``winsize`` is a record count or a time span such as ``'1D'``. See ``zScoreRolling``.
        """
        self._run_test(zScoreRolling, dict(repeat=repeat), idstr=self.idstr, thres_zscore=thres_zscore,
                       showplot=showplot, verbose=verbose, plottitle=plottitle,
                       winsize=winsize)

    def flag_outliers_lof_test(self, n_neighbors: int = None, contamination: float = None,
                               separate_day_night: bool = False,
                               showplot: bool = False, verbose: bool = False, repeat: bool = False, n_jobs: int = 1):
        """Local outlier factor detection (global or separate day/night).

        Identifies density-based outliers using k-nearest neighbors. Can operate globally
        across all records or separately for daytime and nighttime periods.

        Parameters
        ----------
        n_neighbors : int, optional
            Number of neighbors for LOF calculation; auto-calculated if None (1/200 of non-NaN records,
            at least 1).
        contamination : float or 'auto', default None
            Expected fraction of outliers (float 0-1) or 'auto' for automatic detection.
        separate_day_night : bool, default False
            If False, apply single LOF globally across all records.
            If True, apply separate LOF detection for daytime and nighttime data.
        showplot : bool, default False
            If True, display visualization of detected outliers.
        verbose : bool, default False
            If True, print detection statistics.
        repeat : bool, default False
            If True, repeat detection until no new outliers are found.
            Each pass flags the ``contamination`` fraction of the remaining records
            again, so repeating keeps removing valid data.
        n_jobs : int, default 1
            Number of parallel jobs (-1 uses all cores).
        """
        # Number of neighbors is automatically calculated if not provided
        # (at least 1: LOF rejects 0, which the ratio gives below 200 records)
        n_neighbors = max(1, int(self._series_hires_cleaned.count() / 200)) if not n_neighbors else n_neighbors
        # Contamination is set automatically unless float is given
        contamination = contamination if isinstance(contamination, float) else 'auto'

        lat = self.site_lat if separate_day_night else None
        lon = self.site_lon if separate_day_night else None
        utc_offset = self.utc_offset if separate_day_night else None

        self._run_test(LocalOutlierFactor, dict(repeat=repeat), lat=lat, lon=lon, utc_offset=utc_offset,
                       idstr=self.idstr,
                       n_neighbors=n_neighbors, contamination=contamination,
                       separate_day_night=separate_day_night,
                       showplot=showplot, verbose=verbose, n_jobs=n_jobs)

    def flag_outliers_abslim_test(self, minval: float = None, maxval: float = None,
                                  separate_day_night: bool = False,
                                  minval_daytime: float = None,
                                  maxval_daytime: float = None,
                                  minval_nighttime: float = None,
                                  maxval_nighttime: float = None,
                                  showplot: bool = False, verbose: bool = False):
        """Identify outliers based on absolute limits.

        Parameters
        ----------
        minval : float, optional
            Minimum acceptable value. Applies to both periods unless overridden.
        maxval : float, optional
            Maximum acceptable value. Applies to both periods unless overridden.
        separate_day_night : bool, default False
            If True, use separate day/night thresholds; if False, use global thresholds.
        minval_daytime, maxval_daytime : float, optional
            Override minval/maxval for daytime records. Setting either turns
            separate_day_night on.
        minval_nighttime, maxval_nighttime : float, optional
            Override minval/maxval for nighttime records. Setting either turns
            separate_day_night on.
        showplot : bool, default False
            If True, display visualization of flagged outliers
        verbose : bool, default False
            If True, print flagging statistics
        """
        # Any per-period override turns the split on inside AbsoluteLimits, so the
        # coords below must follow the same rule or they would be withheld.
        separate_day_night = separate_day_night or any(
            v is not None for v in (minval_daytime, maxval_daytime,
                                    minval_nighttime, maxval_nighttime))
        # For setting absolute limits no iteration is necessary, therefore always repeat=False
        self._run_test(
            AbsoluteLimits, dict(repeat=False),
            minval=minval,
            maxval=maxval,
            separate_day_night=separate_day_night,
            minval_daytime=minval_daytime,
            maxval_daytime=maxval_daytime,
            minval_nighttime=minval_nighttime,
            maxval_nighttime=maxval_nighttime,
            lat=self.site_lat if separate_day_night else None,
            lon=self.site_lon if separate_day_night else None,
            utc_offset=self.utc_offset if separate_day_night else None,
            idstr=self.idstr,
            showplot=showplot,
            verbose=verbose
        )

    def set_pending_flag(self, flag: Series) -> None:
        """Make a flag computed outside this instance the most recent test.

        `.addflag()` then adds it like the flag of any ``flag_*`` test. For a test
        that has to run on another arrangement of the same records, e.g. per time
        resolution in the meteo screening. `last_bounds` becomes ``(None, None)``.

        Args:
            flag: Test flag (0 ok, 2 rejected, NaN untested) on the index of
                `series_hires_cleaned`, named like a test flag (``FLAG_..._TEST``).

        Example:
            >>> import numpy as np, pandas as pd
            >>> from diive.preprocessing.outlier_detection import StepwiseOutlierDetection
            >>> idx = pd.date_range('2024-07-01 00:15', periods=48, freq='30min', name='TIMESTAMP_MIDDLE')
            >>> sod = StepwiseOutlierDetection(dfin=pd.DataFrame({'TA': np.arange(48.0)}, index=idx),
            ...                                col='TA', site_lat=47.29, site_lon=7.73, utc_offset=1)
            >>> flag = pd.Series(0.0, index=sod.series_hires_cleaned.index, name='FLAG_TA_OWN_TEST')
            >>> flag.iloc[5] = 2
            >>> sod.set_pending_flag(flag)
            >>> sod.addflag()
            >>> int(sod.series_hires_cleaned.isna().sum())
            1
        """
        if not flag.index.equals(self._series_hires_cleaned.index):
            raise ValueError("set_pending_flag: flag must have the same timestamp index "
                             "as the series under outlier detection.")
        self._last_flag = flag
        self._last_flag_added = False
        self._last_bounds = (None, None)

    def addflag(self):
        """Add flag of most recent test to data and update filtered series
        that will be used to continue with the next test.

        Calling it again without running a new test does nothing (with a warning)."""
        flag = self.last_flag.copy()
        if self._last_flag_added:
            warn(f"Flag {flag.name} was already added; run a new test before calling addflag() again.")
            return
        self._last_flag_added = True

        # Filter original time series with quality flag from last test
        rejected = flag == 2
        self._series_hires_cleaned.loc[rejected] = np.nan

        # Add flag column to results data
        if flag.name not in self.flags.columns:
            self._flags[flag.name] = flag
            info(f"++Added flag column {flag.name} to flag data")
        else:
            # It is possible to re-run an outlier method, which produces a flag
            # with the same name as for the first (original) run. In this case
            # an integer is added to the flag name. For example, if the z-score
            # test is run the first time, it produces the flag with the name
            # FLAG_TA_T1_2_1_OUTLIER_ZSCORE_TEST. When the test is run again
            # (e.g. with different settings) then the name of the flag of this second
            # run is FLAG_TA_T1_2_1_OUTLIER_ZSCORE_2_TEST, etc ...
            new_flagname = flag.name
            rerun = 1
            while new_flagname in self.flags.columns:
                rerun += 1
                new_flagname = flag.name.replace('_TEST', f'_{rerun}_TEST')
            self._flags[new_flagname] = flag
            info(f"++Added flag column {new_flagname} to flag data")

    def rebase_series(self, series: Series):
        """Replace the series the next tests run on, e.g. with a corrected version.

        Records rejected by flags already added with `.addflag()` stay removed.
        `series_hires_orig` is not changed.

        Args:
            series: New values on the same timestamp index as the current series.
        """
        if not series.index.equals(self._series_hires_cleaned.index):
            raise ValueError("rebase_series: series must have the same timestamp index "
                             "as the series under outlier detection.")
        # Keep the original name: flag column names are built from it.
        rebased = series.rename(self._series_hires_cleaned.name)
        rejected = (self._flags == 2).any(axis=1)
        self._series_hires_cleaned = rebased.mask(rejected)

    def _setup(self) -> tuple[DataFrame, Series, Series]:
        """Setup data for outlier detection"""
        _series = self.dfin[self.col].copy()  # Data for this field

        # Sanitize timestamp
        _series = TimestampSanitizer(data=_series, output_middle_timestamp=self.output_middle_timestamp).get()

        # Initialize hires quality flags
        hires_flags = pd.DataFrame(index=_series.index)

        # Store original timeseries, will be cleaned
        series_hires_cleaned = _series.copy()  # Timeseries

        # Store original timeseries for this field dict, stays the same for later comparisons
        series_hires_orig = _series.copy()

        return hires_flags, series_hires_cleaned, series_hires_orig
