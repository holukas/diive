"""
ZSCORE: Z-SCORE OUTLIER DETECTION
=================================

Three z-score-based outlier detection approaches:

- **Global:** Single z-score threshold for entire time series
- **Daytime/Nighttime:** Separate z-score thresholds for different times of day
- **Rolling:** Adaptive z-score using rolling mean and standard deviation

Quality flags:
  - flag=0: Value within acceptable range (valid)
  - flag=2: Value detected as outlier (removed)
  - NaN: Record missing in the input, so no test could be performed

See examples/preprocessing/outlier_detection/outlier_zscore.py for working examples.

Part of the diive library: https://github.com/holukas/diive
"""
import numpy as np
import pandas as pd
from pandas import Series, DatetimeIndex

import diive.core.funcs.funcs as funcs
from diive.core.base.flagbase import FlagBase
from diive.core.utils.console import VERBOSE_PROGRESS, detail
from diive.preprocessing.outlier_detection.common import (create_daytime_nighttime_flags, reject_legacy_params,
                                                          window_to_records)


class zScore(FlagBase):
    r"""Detect outliers using z-score with flexible threshold modes.

    Supports two modes:

    1. **Global Mode (separate_day_night=False):**
       Single z-score threshold applied to entire time series. Fast and simple.

    2. **Daytime/Nighttime Mode (separate_day_night=True):**
       Separate z-score thresholds for daytime and nighttime. Useful when
       data characteristics vary significantly between day and night.

    **Algorithm:**

    - In global mode: Calculates z-score for entire series, flags values > threshold
    - In day/night mode: Calculates z-scores separately for daytime and nighttime periods,
      applies appropriate threshold to each period
    - Marks records with \|z-score\| > threshold as outliers (flag=2)

    **Quality Flags:**

    - 0: Value within acceptable range (valid)
    - 2: Value detected as outlier (removed)
    - NaN: Record missing in the input, so no test could be performed

    Example:
        >>> import diive as dv
        >>> s = dv.load_exampledata_parquet()['NEE_CUT_REF_orig'].loc['2022-07']
        >>> zs = dv.outliers.zScore(series=s, thres_zscore=4).run()
        >>> cleaned = zs.filteredseries

        Separate daytime and nighttime, stricter at night (needs the site location):

        >>> zs = dv.outliers.zScore(series=s, separate_day_night=True,
        ...                         thres_zscore_daytime=4, thres_zscore_nighttime=3,
        ...                         lat=46.815, lon=9.856, utc_offset=1).run()

        See `examples/preprocessing/outlier_detection/outlier_zscore.py` for complete examples.
    """

    flagid = 'OUTLIER_ZSCORE'

    def __init__(self,
                 series: Series,
                 separate_day_night: bool = False,
                 lat: float = None,
                 lon: float = None,
                 utc_offset: int = None,
                 nighttime_threshold: float = 20,
                 night: Series | None = None,
                 idstr: str = None,
                 thres_zscore: float = 4,
                 thres_zscore_daytime: float = None,
                 thres_zscore_nighttime: float = None,
                 showplot: bool = False,
                 plottitle: str = None,
                 verbose: bool = False,
                 **legacy):
        """Initialize z-score outlier detector.

        Args:
            series: Time series in which outliers are identified.
            separate_day_night: If True, use separate thresholds for day/night;
                if False, use single global threshold. Default False.
            lat: Latitude of location as float (required if separate_day_night=True).
                Example: 46.583056. Used to detect daytime/nighttime.
            lon: Longitude of location as float (required if separate_day_night=True).
                Example: 9.790639. Used to detect daytime/nighttime.
            utc_offset: UTC offset of timestamp_index (required if separate_day_night=True).
                Example: 1 for UTC+01:00. Used to detect daytime/nighttime.
            nighttime_threshold: Potential radiation (W m-2) below which a record is nighttime.
            night: Day/night flag (1 night, 0 day) used instead of potential radiation,
                e.g. the ``NIGHTTIME`` column of the flux post-processing chain. ``lat``,
                ``lon``, ``utc_offset`` and ``nighttime_threshold`` are then not used.
            idstr: Identifier, added as suffix to output variable names.
            thres_zscore: Z-score threshold for outlier detection (default 4).
                Values with an absolute z-score above the threshold are flagged as outliers. Used for:
                * **Global mode (separate_day_night=False):** Applied to all records.
                * **Day/Night mode:** Default for both daytime and nighttime (can be overridden).
            thres_zscore_daytime: Override ``thres_zscore`` for daytime records only.
                Only used if ``separate_day_night=True``. If None, uses ``thres_zscore``.
            thres_zscore_nighttime: Override ``thres_zscore`` for nighttime records only.
                Only used if ``separate_day_night=True``. If None, uses ``thres_zscore``.
            showplot: Show plot with removed data points.
            plottitle: Optional title for the plot.
            verbose: More text output to console if True.
        """
        reject_legacy_params(legacy, 'zScore')
        super().__init__(series=series, flagid=self.flagid, idstr=idstr)

        # Validate inputs
        if thres_zscore <= 0:
            raise ValueError('thres_zscore must be positive.')

        self.separate_day_night = separate_day_night
        self.showplot = showplot
        self.plottitle = plottitle
        self.verbose = verbose
        self.thres_zscore = thres_zscore
        # Per-period overrides default to None and fall back to the global threshold,
        # so changing thres_zscore alone still affects both periods (CLAUDE.md
        # day/night convention). Separation only changes results vs. global when the
        # two thresholds differ OR the per-subset mean/std differ.
        self.thres_zscore_daytime = (thres_zscore_daytime
                                     if thres_zscore_daytime is not None else thres_zscore)
        self.thres_zscore_nighttime = (thres_zscore_nighttime
                                       if thres_zscore_nighttime is not None else thres_zscore)
        if self.thres_zscore_daytime <= 0 or self.thres_zscore_nighttime <= 0:
            raise ValueError('thres_zscore (daytime/nighttime) must be positive.')

        # Per-iteration detection band in data units (set by _flagtests); exposed
        # for visualisation. Series over the current cleaned series' index.
        self.last_upper_bound = None
        self.last_lower_bound = None

        if separate_day_night:
            # Day/night mode
            if night is None and (lat is None or lon is None or utc_offset is None):
                raise ValueError(
                    'lat, lon, and utc_offset are required when separate_day_night=True'
                )

            # Detect daytime and nighttime
            self.flag_daytime, _, self.is_daytime, self.is_nighttime = (
                create_daytime_nighttime_flags(timestamp_index=self.series.index, lat=lat, lon=lon, utc_offset=utc_offset,
                                               nighttime_threshold=nighttime_threshold, night=night))

    def calc(self, repeat: bool = True, progress_callback=None):
        """Calculate overall flag based on z-score thresholds.

        Args:
            repeat: If True, outlier detection is repeated until convergence.
            progress_callback: Optional ``callable(iteration, n_outliers,
                filteredseries)`` invoked after each iteration (e.g. to drive a
                progress bar / live-update the cleaned series).
        """
        self._overall_flag, n_iterations = self.repeat(
            self.run_flagtests, repeat=repeat, progress_callback=progress_callback)
        if self.showplot:
            self.defaultplot(n_iterations=n_iterations)
            if self.separate_day_night:
                title = (f"z-score filter daytime/nighttime: {self.series.name}, "
                         f"n_iterations = {n_iterations}, "
                         f"n_outliers = {self.series[self.overall_flag == 2].count()}")
                self.plot_outlier_daytime_nighttime(series=self.series, flag_daytime=self.flag_daytime,
                                                    flag_quality=self.overall_flag, title=title)

    def _flagtests(self, iteration) -> tuple[DatetimeIndex, DatetimeIndex, int]:
        """Perform tests required for this flag"""
        if self.separate_day_night:
            return self._flagtests_daytime_nighttime(iteration)
        else:
            return self._flagtests_global(iteration)

    def _flagtests_global(self, iteration) -> tuple[DatetimeIndex, DatetimeIndex, int]:
        """Global z-score test"""
        # Working data
        s = self.filteredseries.copy().dropna()

        # Run with threshold
        zscores = np.abs(funcs.zscore(series=s))
        ok = zscores <= self.thres_zscore
        ok = ok[ok].index
        rejected = zscores > self.thres_zscore
        rejected = rejected[rejected].index

        # Expose the detection band in DATA units (for visualisation): the z-score
        # is (x - mean) / std, so |z| <= t maps to mean ± t * std. Mirror the exact
        # mean/std used by funcs.zscore (numpy defaults: ddof=0).
        mean, std = np.mean(s), np.std(s)
        limit = self.thres_zscore * std
        self.last_upper_bound = pd.Series(data=mean + limit, index=s.index)
        self.last_lower_bound = pd.Series(data=mean - limit, index=s.index)

        n_outliers = len(rejected)

        if self.verbose:
            detail(f"ITERATION#{iteration}: Total found outliers: {len(rejected)} values", verbose=self.verbose, min_level=VERBOSE_PROGRESS)

        return ok, rejected, n_outliers

    def _flagtests_daytime_nighttime(self, iteration) -> tuple[DatetimeIndex, DatetimeIndex, int]:
        """Separate daytime/nighttime z-score test"""
        # Working data
        s = self.filteredseries.copy().dropna()
        flag = pd.Series(index=s.index, data=np.nan)

        # Run for daytime (dt)
        _s_dt = s[self.is_daytime].copy()
        _zscore_dt = np.abs(funcs.zscore(series=_s_dt))
        _ok_dt = _zscore_dt <= self.thres_zscore_daytime
        _ok_dt = _ok_dt[_ok_dt].index
        _rejected_dt = _zscore_dt > self.thres_zscore_daytime
        _rejected_dt = _rejected_dt[_rejected_dt].index

        # Run for nighttime (nt)
        _s_nt = s[self.is_nighttime].copy()
        _zscore_nt = np.abs(funcs.zscore(series=_s_nt))
        _ok_nt = _zscore_nt <= self.thres_zscore_nighttime
        _ok_nt = _ok_nt[_ok_nt].index
        _rejected_nt = _zscore_nt > self.thres_zscore_nighttime
        _rejected_nt = _rejected_nt[_rejected_nt].index

        # Collect daytime and nighttime flags in one overall flag
        flag.loc[_ok_dt] = 0
        flag.loc[_rejected_dt] = 2
        flag.loc[_ok_nt] = 0
        flag.loc[_rejected_nt] = 2

        # Per-subset detection band in DATA units (mean ± t * std), combined over
        # the union of day + night indices for visualisation.
        _mean_dt, _std_dt = np.mean(_s_dt), np.std(_s_dt)
        _mean_nt, _std_nt = np.mean(_s_nt), np.std(_s_nt)
        _upper_dt = pd.Series(data=_mean_dt + self.thres_zscore_daytime * _std_dt, index=_s_dt.index)
        _lower_dt = pd.Series(data=_mean_dt - self.thres_zscore_daytime * _std_dt, index=_s_dt.index)
        _upper_nt = pd.Series(data=_mean_nt + self.thres_zscore_nighttime * _std_nt, index=_s_nt.index)
        _lower_nt = pd.Series(data=_mean_nt - self.thres_zscore_nighttime * _std_nt, index=_s_nt.index)
        self.last_upper_bound = pd.concat([_upper_dt, _upper_nt]).sort_index()
        self.last_lower_bound = pd.concat([_lower_dt, _lower_nt]).sort_index()

        n_outliers = (flag == 2).sum()

        ok = (flag == 0)
        ok = ok[ok].index
        rejected = (flag == 2)
        rejected = rejected[rejected].index

        if self.verbose:
            detail(f"ITERATION#{iteration}: Total found outliers: "
                   f"{n_outliers} (daytime+nighttime), "
                   f"{len(_rejected_dt)} (daytime), "
                   f"{len(_rejected_nt)} (nighttime)", verbose=self.verbose, min_level=VERBOSE_PROGRESS)

        return ok, rejected, n_outliers


class zScoreRolling(FlagBase):
    """Flag outliers by the z-score within a rolling window. See :meth:`__init__`.

    Example:
        ``winsize`` is a record count (48 is one day of 30-minute data) or a time span:

        >>> import diive as dv
        >>> s = dv.load_exampledata_parquet()['NEE_CUT_REF_orig'].loc['2022-07']
        >>> zr = dv.outliers.zScoreRolling(series=s, thres_zscore=4, winsize=48).run()
        >>> cleaned = zr.filteredseries
        >>> zr = dv.outliers.zScoreRolling(series=s, thres_zscore=4, winsize='1D').run()
    """

    flagid = 'OUTLIER_ZSCOREROLLING'
    uses_neighbours = True

    def __init__(self,
                 series: Series,
                 idstr: str = None,
                 thres_zscore: float = 4,
                 winsize: int | str = None,
                 showplot: bool = False,
                 plottitle: str = None,
                 verbose: bool = False):
        """Detect outliers using rolling z-score (adaptive threshold).

        Calculates z-score from rolling mean and rolling std dev, centered
        on each value. Adapts threshold to local data characteristics,
        useful for non-stationary time series.

        Example:
            See `examples/preprocessing/outlier_detection/outlier_zscore.py` for complete examples.

        Args:
            series: Time series in which outliers are identified.
            idstr: Identifier suffix for output variable names.
            thres_zscore: Z-score threshold for outlier detection (default 4).
                Values with an absolute z-score above the threshold are flagged as outliers.
            winsize: Window size for rolling statistics, as a record count or
                as a time span such as ``'1D'``. A time span is converted to
                records at the series' frequency (``'1D'`` is 48 records of
                30-min data, 144 of 10-min data) and must be a whole multiple
                of it. The window must be at least 3 records either way.
                The window rolls over the records present, so missing records
                (gaps, and outliers removed by earlier iterations) do not count
                and the window stretches across them: with 20 % of the records
                missing, ``'7D'`` covers about 9 calendar days.
                If None, 5 % of the records with a value, counted in the
                first iteration.
            showplot: If True, display results plot.
            plottitle: Optional title string for the plot.
            verbose: If True, print iteration statistics.
        """
        super().__init__(series=series, flagid=self.flagid, idstr=idstr)

        # Validate inputs
        if thres_zscore <= 0:
            raise ValueError('thres_zscore must be positive.')
        winsize = window_to_records(winsize, self.series, name='winsize', verbose=verbose)
        if winsize is not None and winsize < 3:
            raise ValueError('winsize must be at least 3 records.')

        self.showplot = showplot
        self.plottitle = plottitle
        self.verbose = verbose
        self.thres_zscore = thres_zscore
        self.winsize = winsize

        # Per-iteration detection band in data units (set by _flagtests); exposed
        # for visualisation. Series over the current cleaned series' index.
        self.last_upper_bound = None
        self.last_lower_bound = None

    def calc(self, repeat: bool = True, progress_callback=None):
        """Calculate overall flag, based on individual flags from multiple iterations.

        Args:
            repeat: If *True*, the outlier detection is repeated until all
                outliers are removed.
            progress_callback: Optional ``callable(iteration, n_outliers,
                filteredseries)`` invoked after each iteration (e.g. to drive a
                progress bar / live-update the cleaned series).

        """
        self._overall_flag, n_iterations = self.repeat(
            self.run_flagtests, repeat=repeat, progress_callback=progress_callback)
        if self.showplot:
            self.defaultplot(n_iterations=n_iterations)

    def _flagtests(self, iteration) -> tuple[DatetimeIndex, DatetimeIndex, int]:
        """Perform tests required for this flag"""

        # Working data
        s = self.filteredseries.copy().dropna()

        if not self.winsize:
            self.winsize = int(len(s) / 20)

        # Rolling mean and SD, centered on value
        rmean = s.rolling(window=self.winsize, center=True, min_periods=3).mean()
        rsd = s.rolling(window=self.winsize, center=True, min_periods=3).std()

        # Rolling z-score
        rzscore = np.abs((s - rmean) / rsd)

        # Run with threshold
        ok = rzscore <= self.thres_zscore
        ok = ok[ok].index
        rejected = rzscore > self.thres_zscore
        rejected = rejected[rejected].index

        # Detection band in DATA units: |(x - rmean) / rsd| <= t maps to
        # rmean ± t * rsd (the rolling mean/SD adapt the band per point).
        limit = self.thres_zscore * rsd
        self.last_upper_bound = rmean + limit
        self.last_lower_bound = rmean - limit

        n_outliers = len(rejected)

        if self.verbose:
            detail(f"ITERATION#{iteration}: Total found outliers: {len(rejected)} values", verbose=self.verbose, min_level=VERBOSE_PROGRESS)

        return ok, rejected, n_outliers
