"""
HAMPEL: ROLLING MEDIAN ABSOLUTE DEVIATION FILTER
================================================

Robust, window-based outlier detection with the Hampel filter, which relies on
the Median Absolute Deviation (MAD). Two modes are available:

- **Global Mode:** Single threshold applied to entire time series
  Fast, simple outlier detection for any data.

- **Daytime/Nighttime Mode:** daytime records are judged against the median and
  MAD of the daytime records in the window, nighttime records against those of
  the nighttime records, each with its own threshold (as ONEFlux qc_auto,
  Papale et al. 2006). Useful when the variability differs between day and
  night, e.g. radiation or fluxes.

Both modes support:
  - Double-differencing (Papale et al. 2006 method) to remove trends
  - Raw value detection (if trends are not a concern)
  - Raw value detection per time of day, which removes the daily cycle
  - Iterative filtering until all outliers removed or single-pass detection

Quality flags:
  - flag=0: Value within acceptable range (valid)
  - flag=2: Value detected as outlier (removed)
  - NaN: Record missing in the input, so no test could be performed

See examples/preprocessing/outlier_detection/outlier_hampel.py for working examples.

Part of the diive library: https://github.com/holukas/diive
"""
import numpy as np
import pandas as pd
from pandas import DatetimeIndex, Series

from diive.core.base.flagbase import FlagBase
from diive.core.utils.console import VERBOSE_PROGRESS, detail, warn
from diive.preprocessing.outlier_detection.common import (create_daytime_nighttime_flags, reject_legacy_params,
                                                          window_to_records)


class Hampel(FlagBase):
    """Robust outlier detection using the Hampel filter (Median Absolute Deviation).

    The Hampel filter identifies outliers as values that deviate significantly from
    the local median, making it robust to spikes and extreme values while preserving
    underlying patterns. Works in two modes:

    - **Global Mode:** Single threshold for entire time series (simple, fast)
    - **Daytime/Nighttime Mode:** separate median, MAD and threshold for daytime
      and nighttime records, as in ONEFlux (useful when the variability differs
      between day and night)

    Optional double-differencing (Papale et al. 2006) removes trends before detection.
    On the values, ``by_time_of_day=True`` judges each record against the records of
    the same time of day, so the daily cycle does not widen the band.
    In both modes a record at the start or end of a run without gaps is
    compared with the line through its next two records. That comparison has
    the curvature sign of the central double difference, so a smooth curve
    gives the same sign at the edge as inside the run.

    With double-differencing the filter finds single spikes and pairs of
    adjacent spikes, also at the series ends and next to gaps. A large spike
    usually costs its two neighbours too, because their double differences
    contain the spike. With ``repeat=True`` a block of three or four
    bad values is also removed, in the middle of the data, at either series end
    and on either side of a gap. In a block of five or more only the outer bad
    values and their good neighbours are removed (at a series end or a gap only
    the inner ones), because the inner values are consistent with each other.
    Runs of several bad values (logger glitch, stuck sensor) belong to absolute
    limits or manual removal. A level shift costs the two records at the step.
    When a series end or a gap follows within four records of the step, the one
    to three records in between go too, because they look like a bad block. A
    gap is a missing record in the input. In a stepwise screening this includes
    records removed by earlier tests.

    Example:
        Daytime and nighttime are separate by default and need the site location.
        ``window_length`` is a record count (48 * 7 is one week of 30-minute data)
        or a time span:

        >>> import diive as dv
        >>> s = dv.load_exampledata_parquet()['NEE_CUT_REF_orig'].loc['2022-07']
        >>> ham = dv.outliers.Hampel(series=s, window_length=48 * 7,
        ...                          n_sigma_daytime=5.5, n_sigma_nighttime=4,
        ...                          lat=46.815, lon=9.856, utc_offset=1).run()
        >>> cleaned = ham.filteredseries

        One threshold for all records:

        >>> ham = dv.outliers.Hampel(series=s, window_length=48 * 7, n_sigma=5.5,
        ...                          separate_day_night=False).run()
        >>> ham = dv.outliers.Hampel(series=s, window_length='7D', separate_day_night=False).run()

        Values per time of day (13 days, the half-hour before and after):

        >>> ham = dv.outliers.Hampel(series=s, window_length='13D', use_differencing=False,
        ...                          by_time_of_day=True, lat=46.815, lon=9.856, utc_offset=1).run()

        See `examples/preprocessing/outlier_detection/outlier_hampel.py` for complete examples.
    """

    flagid = 'OUTLIER_HAMPEL'
    uses_neighbours = True

    def __init__(self,
                 series: Series,
                 lat: float = None,
                 lon: float = None,
                 utc_offset: int = None,
                 nighttime_threshold: float = 20,
                 night: Series | None = None,
                 window_length: int | str = 48 * 13,
                 n_sigma: float = 5.5,
                 n_sigma_daytime: float = None,
                 n_sigma_nighttime: float = None,
                 k: float = 1.4826,
                 use_differencing: bool = True,
                 separate_day_night: bool = True,
                 by_time_of_day: bool = False,
                 time_of_day_slots: int = 1,
                 min_records: int = 10,
                 idstr: str = None,
                 showplot: bool = False,
                 verbose: bool = False,
                 **legacy):
        """
        Initialize Hampel filter for outlier detection.

        The filter detects outliers using Median Absolute Deviation (MAD) with optional
        day/night separation. Two analysis modes:

        1. **Double-Differencing:** If ``use_differencing=True``, applies filter to
           double-differenced data ($d = (x_t - x_{t-1}) - (x_{t+1} - x_t)$).
           Removes trends and isolates short-term deviations/spikes.
        2. **Day/Night Separation:** If ``separate_day_night=True``, daytime and
           nighttime records each get their own median, MAD and threshold.

        The general formula for the detection interval is:
        $$Limit = \\text{Median} \\pm (n\\_sigma \\times k \\times MAD)$$

        Args:
            series (pd.Series): The time series to analyze.
            lat (float): Latitude of the site (Required if ``separate_day_night=True``).
            lon (float): Longitude of the site (Required if ``separate_day_night=True``).
            utc_offset (int): UTC offset in hours (Required if ``separate_day_night=True``).
            nighttime_threshold: Potential radiation (W m-2) below which a record is nighttime.
            night: Day/night flag (1 night, 0 day) used instead of potential radiation,
                e.g. the ``NIGHTTIME`` column of the flux post-processing chain. ``lat``,
                ``lon``, ``utc_offset`` and ``nighttime_threshold`` are then not used.
            window_length (int or str): The size of the sliding window centered on
                the point, as a record count or as a time span such as ``'13D'``.
                A time span is converted to records at the series' frequency
                (``'13D'`` is 624 records of 30-min data, 1872 of 10-min data) and
                must be a whole multiple of it. Default is ``48 * 13 = 624``
                records, which equals **13 days at the half-hourly (30-min)
                sampling rate** typical of eddy-covariance data — matching the
                Papale et al. 2006 spike-detection window. For other sampling
                rates pass ``'13D'`` or scale the count (e.g. ``24 * 13`` for hourly).
                On a time index with a regular step the window spans a fixed time,
                ``window_length`` records long: missing records (gaps, and
                outliers removed by earlier iterations) do not widen it, so next to
                a long gap the window holds fewer records instead of reaching
                across the gap into data weeks away. On an index without a regular
                step the window is a count of the records present. With
                ``separate_day_night=True`` the median and MAD of a daytime
                record come from the daytime records in its window, those of a
                nighttime record from the nighttime records.
            n_sigma (float): The number of standard deviations for the threshold.
                Default is 5.5. Used for:
                * **Global mode (separate_day_night=False):** Applied to all records.
                * **Day/Night mode:** Default for both daytime and nighttime (can be overridden).
            n_sigma_daytime (float, optional): Override ``n_sigma`` for daytime records only.
                Only used if ``separate_day_night=True``. If not provided, uses ``n_sigma``.
            n_sigma_nighttime (float, optional): Override ``n_sigma`` for nighttime records only.
                Only used if ``separate_day_night=True``. If not provided, uses ``n_sigma``.
            k (float): Consistency constant to make MAD comparable to Standard Deviation.
                For a Gaussian distribution, $k \approx 1.4826$.
            use_differencing (bool): If ``True``, applies the filter to the double-differenced
                time series (Papale et al. 2006 method). If ``False``, applies to raw values.
            separate_day_night (bool): If ``True``, daytime and nighttime (from potential
                radiation at the site) get their own rolling median and MAD, from the
                records of the same period in the window, and their own threshold, as in
                ONEFlux. Unlike ONEFlux, the records next to the change between day and
                night belong to one period only: against the near-zero night MAD of
                radiation every record on the light ramp would look like a spike. The
                night includes records with up to 20 W m-2 potential radiation, so in
                radiation a few records at sunrise and sunset can still be rejected.
                With ``use_differencing=True`` a double difference uses records of one
                period only, also as in ONEFlux:

                * In a run of three or more records of one period without a gap, the
                  first and last record are compared with the line through the next
                  two records of the run, the others with both neighbours.
                * A single record with a change between day and night on one side
                  and one missing record on the other is compared with the line
                  through the nearest two records of its own period beyond the
                  missing one, if those belong to a run of three or more.
                * A run of one or two records with a change on both sides (short polar
                  days and nights) is compared with both neighbours, across the change.
                * Other runs of one or two records stay untested, e.g. a run of two
                  between a change and a gap, or a run between a change and a longer
                  gap or a series end. On clean clear-sky 30-min SW_IN every test
                  tried for them rejected good first and last daytime records.

                With ``repeat=True`` a record removed by an earlier iteration also ends
                a run, and the short runs next to it get the line tests described in
                ``_double_differences`` first. If ``False``, one median, MAD and
                threshold for all records, and double differences ignore the change
                between day and night.
            by_time_of_day (bool): If ``True`` (values only, ``use_differencing=False``),
                the median and MAD of a record come from the records at the same time
                of day: those within ``time_of_day_slots`` steps of its time of day, on
                the days within half of ``window_length`` before and after its day
                (``'13D'``: 13 days). Neighbouring slots across midnight come from the
                day before or after. The daily cycle then no longer widens the band:
                an early-morning record is judged against other early mornings, not
                against the noon values. ``window_length`` must span whole days on an
                index with a regular step. With ``separate_day_night=True`` daytime
                and nighttime records keep their own ``n_sigma``.
            time_of_day_slots (int): Number of steps before and after the record's time
                of day that count as the same time of day. Default 1: with 30-min data
                three half-hours, up to 39 records in a 13-day window.
            min_records (int): With ``by_time_of_day=True``, a record whose window holds
                fewer values is not tested. It keeps flag 0, and with ``verbose=True`` a
                warning gives the number of such records. Raises ValueError if no window can
                hold this many values. Default 10.
            idstr (str, optional): Identifier suffix added to output variable names.
            showplot (bool): If ``True``, displays a summary plot after calculation.
            verbose (bool): If ``True``, prints iteration statistics to the console.

        References:
            * Papale, D. et al. (2006). "Towards a standardized processing of Net Ecosystem Exchange
              measured with eddy covariance technique: algorithms and uncertainty estimation".
              Biogeosciences, 3(4), 571-583.
            * Hampel F. R. (1974). "The influence curve and its role in robust estimation".
              Journal of the American Statistical Association, 69, 382-393.

        Kudos:
            * https://www.sktime.net/en/latest/api_reference/auto_generated/sktime.transformations.series.outlier_detection.HampelFilter.html
            * https://towardsdatascience.com/outlier-detection-with-hampel-filter-85ddf523c73d
            * https://medium.com/@miguel.otero.pedrido.1993/hampel-filter-with-python-17db1d265375

        """

        reject_legacy_params(legacy, 'Hampel')
        super().__init__(series=series, flagid=self.flagid, idstr=idstr)
        self.showplot = showplot
        self.verbose = verbose
        self.window_length = window_to_records(window_length, self.series, name='window_length',
                                               verbose=self.verbose)
        # The time the window spans, so that gaps do not widen it (None: no regular step).
        step = self._step(self.series.index)
        self._window_span = step * self.window_length if step is not None else None
        self.by_time_of_day = by_time_of_day
        self.time_of_day_slots = int(time_of_day_slots)
        self.min_records = int(min_records)
        self._window_days = None
        if by_time_of_day:
            one_day = pd.Timedelta('1D')
            if use_differencing:
                raise ValueError("by_time_of_day=True judges values: set use_differencing=False.")
            if (self._window_span is None or self._window_span < one_day
                    or self._window_span % one_day != pd.Timedelta(0) or one_day % step != pd.Timedelta(0)):
                raise ValueError("by_time_of_day=True needs a regular time index whose step divides a day "
                                 f"and a window_length of whole days, got {window_length!r}.")
            if self.time_of_day_slots < 0 or self.min_records < 1:
                raise ValueError("time_of_day_slots must be >= 0 and min_records >= 1.")
            self._window_days = int(self._window_span / one_day)
            # A window that can never hold min_records values would test nothing (L423).
            capacity = (2 * (self._window_days // 2) + 1) * (2 * self.time_of_day_slots + 1)
            if capacity < self.min_records:
                raise ValueError(
                    f"by_time_of_day=True: a window of {window_length!r} with time_of_day_slots="
                    f"{self.time_of_day_slots} holds at most {capacity} values, fewer than "
                    f"min_records={self.min_records}, so no record would be tested. Use a longer "
                    f"window_length, more time_of_day_slots or a smaller min_records.")
        self.n_sigma = n_sigma
        # Per-period overrides default to None and fall back to the global value,
        # so changing n_sigma alone still affects both periods.
        self.n_sigma_daytime = n_sigma_daytime if n_sigma_daytime is not None else n_sigma
        self.n_sigma_nighttime = n_sigma_nighttime if n_sigma_nighttime is not None else n_sigma
        self.k = k
        self.use_differencing = use_differencing
        self.separate_day_night = separate_day_night
        # Per-iteration detection band in data units (set by _flagtests); exposed
        # for visualisation. Series over the current cleaned series' index.
        self.last_upper_bound = None
        self.last_lower_bound = None
        # The same iteration in the space of the test (double differences or values):
        # the tested values, and per period ('daytime'/'nighttime', or 'all') a frame
        # with 'center', 'lower' and 'upper' on every tested record. A period's band
        # also covers the records of the other period, as the limit a record of this
        # period would get there. Read by HampelDecision.
        self.last_test_values = None
        self.last_test_bands = None

        # Records left undecided because the local MAD was exactly zero, summed
        # over iterations. Reported after calc() so a degenerate window is visible
        # rather than silent.
        self._n_degenerate_scale = 0
        # Time of day: records that no iteration could judge because their window held fewer
        # than min_records values. They keep flag 0, so the count is reported after calc().
        self._untested_too_few = None

        # Detect daytime and nighttime
        if self.separate_day_night:
            if night is None and (lat is None or lon is None or utc_offset is None):
                raise ValueError("If 'separate_day_night' is True, you must provide lat, lon, and utc_offset.")

            self.flag_daytime, _, self.is_daytime, self.is_nighttime = (
                create_daytime_nighttime_flags(timestamp_index=self.series.index,
                                               lat=lat, lon=lon, utc_offset=utc_offset,
                                               nighttime_threshold=nighttime_threshold, night=night))
        else:
            # Initialize empty/None to avoid attribute errors if accessed later
            self.is_daytime = None
            self.is_nighttime = None
            self.flag_daytime = None

        # Runs of records without a gap in the INPUT data. A gap in the input is
        # never bridged. The differences themselves use the runs of the current
        # series (see _double_differences), so a record removed by an earlier
        # iteration also ends a run.
        self._segment = self._runs(self.series)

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
            func=self.run_flagtests, repeat=repeat, progress_callback=progress_callback)

        if self._n_degenerate_scale:
            warn(f"Hampel: {self._n_degenerate_scale} record(s) could not be judged because the "
                 f"local MAD was exactly zero (more than half the window identical) and were left "
                 f"unflagged. Typical causes: coarser data upsampled onto a finer grid, quantized "
                 f"readings, or a stuck sensor. Consider a longer window_length, "
                 f"use_differencing=False, or screening the affected period separately.",
                 verbose=self.verbose)
        n_too_few = int(self._untested_too_few.sum()) if self._untested_too_few is not None else 0
        if n_too_few:
            warn(f"Hampel: {n_too_few} record(s) were not tested because their time-of-day window "
                 f"held fewer than min_records={self.min_records} values. They keep flag 0. "
                 f"Consider a longer window_length or more time_of_day_slots.",
                 verbose=self.verbose)

        if self.showplot:
            # One figure per test. The daytime/nighttime figure already holds the
            # default plot's panels (all records, cleaned, with histograms) in its
            # first row, so drawing both repeated them, as Local SD and Trim avoid.
            # The title names the mode, so two Hampel tests on one series can be told apart.
            tested = "double differences" if self.use_differencing else "values"
            if self.by_time_of_day:
                tested += " per time of day"
            if self.separate_day_night:
                self.plot_outlier_daytime_nighttime(
                    series=self.series, flag_daytime=self.flag_daytime, flag_quality=self.overall_flag,
                    title=f"Hampel filter on {tested}, day and night separately: {self.series.name}",
                    n_iterations=n_iterations)
            else:
                self.defaultplot(n_iterations=n_iterations,
                                 title=f"Hampel filter on {tested}: {self.series.name}")

    @staticmethod
    def _step(index) -> pd.Timedelta | None:
        """Regular time step of *index*, or None when it has none."""
        if not isinstance(index, DatetimeIndex) or len(index) < 3:
            return None
        # A non-fixed offset (month/year start, business day, week) has no constant
        # duration and raises on `.nanos`; even `hasattr` propagates that error, so
        # the attempt itself is the test. The timestamps then supply the typical step.
        step = None
        if index.freq is not None:
            try:
                step = pd.Timedelta(index.freq.nanos, unit='ns')
            except ValueError:
                step = None
        if step is None:
            step = pd.Series(index).diff().median()
        if pd.isna(step) or step <= pd.Timedelta(0):
            return None
        return step

    @staticmethod
    def _input_segments(series: Series) -> Series:
        """Number of the gap-free run each input record belongs to.

        A run ends where the next record is missing, either as an absent
        timestamp or as a missing value. Dropping missing records before
        differencing would otherwise pair a record with a partner hours or days
        away and make every gap edge look like a spike.

        Returns an integer Series over the input index (one run when the index
        is not a usable time axis).
        """
        index = series.index
        step = Hampel._step(index)
        if step is None:
            return pd.Series(0, index=index)

        # A neighbour is missing either because the timestamp itself is absent
        # (irregular index) or because it carries no value (gap on a regular grid).
        steps = pd.Series(index).diff()
        far_before = (steps > step * 1.5).to_numpy()
        empty = series.isna().to_numpy()
        empty_before = np.append(True, empty[:-1])
        return pd.Series(np.cumsum(far_before | empty_before), index=index)

    def _runs(self, series: Series) -> Series:
        """Gap-free runs of *series*, split at each change between day and night.

        The split applies only with ``separate_day_night=True``. As in ONEFlux,
        a double difference then uses records of one period only. Across the
        change, the step from the flat night to the light ramp looks like a
        spike against the daytime statistics: clear-sky 30-min SW_IN lost the
        first and last daytime record of nearly every day (L255). The record
        next to the change is tested against the extrapolation from records of
        its own period instead, so a spike there is still found. Runs of one or
        two records next to the change get the tests listed in
        ``_double_differences`` (L274).
        """
        seg = self._input_segments(series)
        if not self.separate_day_night:
            return seg
        day = self.is_daytime.reindex(seg.index, fill_value=False).astype(bool)
        return ((seg != seg.shift()) | (day != day.shift())).cumsum()

    def _double_differences(self, s: Series) -> tuple[Series, Series, Series]:
        """Second differences of *s* that stay inside each run.

        A run ends at a gap in the input, at a record removed by an earlier
        iteration and, with ``separate_day_night=True``, at a change between day
        and night (see ``_runs``). Inside a run: ``d = 2 x_t - x_{t-1} - x_{t+1}``,
        the Papale et al. (2006) double difference. A record at the start or end
        of its run has a neighbour on one side only and is tested against the
        linear extrapolation from the next two records,
        ``d = -(x_t - 2 x_{t+1} + x_{t+2})`` (or mirrored), which has the same
        noise and also cancels a trend. Without that test a spike at a run edge
        was never judged, and with ``repeat=True`` each iteration removed the
        next record paired with it, until the run was gone.

        Every test has the curvature sign of the central difference. For a
        smooth curve with second derivative ``f''`` and step ``h`` the central
        ``d`` is about ``-f'' h^2``, and ``x_t`` minus a line extended beyond
        its two records is about ``+f'' h^2``, so all extrapolations carry a
        negative factor. ``x_t`` minus a line between records on both sides has
        the central sign. With statistics per period the median of ``d`` is not
        zero (daytime curvature), and with the opposite sign each run edge was
        judged against a band shifted the wrong way: ``repeat=True`` removed
        both ends of each clear day, record by record (L255). The rule applies
        in both modes. With ``separate_day_night=False`` the median is near
        zero, so the sign changes fewer flags, but it still changes some.

        Removed records end runs because differencing across them assumes equal
        spacing. On a diurnal ramp or across a level shift that mismatch looks
        like a spike, so each iteration removed the next record and
        ``repeat=True`` ate into good data (L226). The price: in a block of five
        or more bad values the inner records are consistent with each other and
        stay. Short runs left next to such a hole get a line test instead:

        - A run of one or two records with kept records of the same input run
          on both sides is compared with the straight line between the nearest
          kept record on either side.
        - A run of one or two records, or of three at a series end or input
          gap, with kept records of the same input run on one side only is
          compared with the line through the nearest two records on that side,
          extended across the hole. Those two records must belong to a run of
          three or more.

        Here an input run is also split at each change between day and night
        (``self._segment``), so these lines never cross a change or an input
        gap.

        With ``separate_day_night=True`` a run of one or two records next to a
        change between day and night has no test inside its period (one missing
        record next to the change, short polar days and nights, L274):

        - A single record with a change on one side and one missing record
          (input gap or removed record) on the other is compared with the line
          through the nearest two records of its own period beyond the missing
          one. Those two records must belong to a run of three or more. A run
          of two between a change and a gap stays untested: on clean clear-sky
          30-min SW_IN (noise 0.5 W m-2) the same line rejected 1-7 % of the
          good inner records, and 15-24 % of the outer ones.
        - With a change on both sides, each record is compared with both
          neighbours, across the change (the central difference, as before
          L255).

        No difference across the change next to a gap or a series end: on
        clear-sky 30-min SW_IN the step from the flat night to the light ramp
        rejected 78-95 % of the good first and last daytime records there.
        Other records in runs of fewer than three are NaN.

        Returns ``d`` plus, for mapping the detection band to data units, the
        value ``x_t`` is compared with and the factor on ``x_t`` in ``d``.
        """
        seg = self._runs(self.filteredseries).reindex(s.index)
        same = {k: (seg.shift(k) == seg) for k in (1, 2, -1, -2)}
        p1, p2, n1, n2 = s.shift(1), s.shift(2), s.shift(-1), s.shift(-2)
        central = same[1] & same[-1]
        forward = ~central & same[-2]
        backward = ~central & ~forward & same[2]
        reference = ((p1 + n1) / 2).where(central, (2 * n1 - n2).where(forward, (2 * p1 - p2).where(backward)))
        # Negative for the extrapolations, see the sign rule in the docstring.
        factor = pd.Series(np.where(central, 2.0, -1.0), index=s.index)

        # Short runs next to a hole made by an earlier iteration get the line
        # tests described in the docstring, so a block of three or four bad
        # values is removed completely wherever it sits. The factor gives both
        # tests the noise of the central difference. Longer runs are not
        # bridged: across wide holes the line misses the curvature of a diurnal
        # cycle.
        segv = seg.to_numpy()
        n = len(segv)
        first = np.searchsorted(segv, segv, side='left')
        last = np.searchsorted(segv, segv, side='right') - 1
        length = last - first + 1
        if (length <= 3).any():
            inseg = self._segment.reindex(s.index).to_numpy()

            def kept(i):
                # Record i exists and belongs to the same input run.
                return (i >= 0) & (i < n) & (inseg[np.clip(i, 0, n - 1)] == inseg)

            left, right = first - 1, last + 1
            # At an end or input gap only one side of a block is removed in the
            # first pass, so a block of four leaves three records there.
            short = (length <= 2) | ((length == 3) & ~(kept(left) & kept(right)))
            island = short & kept(left) & kept(right)
            # The line through two records comes only from a neighbouring run
            # of three or more. A shorter one may be the rest of a bad block.
            ahead = short & ~island & kept(right) & (length[np.clip(right, 0, n - 1)] >= 3)
            behind = short & ~island & ~ahead & kept(left) & (length[np.clip(left, 0, n - 1)] >= 3)
            # The line runs through records a and b. w is the position of the
            # tested record on it: 0 at a, 1 at b, negative beyond a.
            a = np.where(island | behind, left, right)
            b = np.where(island, right, np.where(behind, left - 1, right + 1))
            line = island | ahead | behind
            a, b = np.clip(a, 0, n - 1), np.clip(b, 0, n - 1)
            pos = self.series.index.get_indexer(s.index)
            x = s.to_numpy(dtype=float)
            # Island lines interpolate (0 < w < 1), the others extrapolate.
            sign = np.where(island, 1.0, -1.0)
            # Without a line test a and b can coincide, so w is not finite there.
            with np.errstate(divide='ignore', invalid='ignore'):
                w = (pos - pos[a]) / (pos[b] - pos[a])
                reference = reference.mask(line, (1 - w) * x[a] + w * x[b])
                factor = factor.mask(line, sign * np.sqrt(6 / (1 + (1 - w) ** 2 + w ** 2)))

            if self.separate_day_night:
                # A run of one or two records next to a change between day and
                # night has no test inside its period (L274). Such runs come
                # from a missing record next to the change and from short polar
                # days and nights. gap_l and gap_r count the missing records
                # before and after the run, -1 at a series end.
                day = self.is_daytime.reindex(s.index, fill_value=False).to_numpy(dtype=bool)
                full_day = self.is_daytime.reindex(self.series.index, fill_value=False).to_numpy(dtype=bool)
                period = np.cumsum(np.r_[True, full_day[1:] != full_day[:-1]])
                lc, rc = np.clip(left, 0, n - 1), np.clip(right, 0, n - 1)
                gap_l = np.where(left >= 0, pos[first] - pos[lc] - 1, -1)
                gap_r = np.where(right < n, pos[rc] - pos[last] - 1, -1)
                change_l = (gap_l == 0) & (day[lc] != day)
                change_r = (gap_r == 0) & (day[rc] != day)
                untested = (length <= 2) & ~line & (change_l | change_r)
                # A single record with a change on one side and one missing
                # record on the other: the line through the nearest two records
                # of its own period beyond the gap (see docstring).
                own_r = (untested & (length == 1) & (gap_r == 1) & (period[pos[rc]] == period[pos[last]])
                         & (length[rc] >= 3))
                own_l = (untested & ~own_r & (length == 1) & (gap_l == 1)
                         & (period[pos[lc]] == period[pos[first]]) & (length[lc] >= 3))
                own = own_r | own_l
                a = np.where(own_r, rc, lc)
                b = np.clip(np.where(own_r, rc + 1, lc - 1), 0, n - 1)
                with np.errstate(divide='ignore', invalid='ignore'):
                    w = (pos - pos[a]) / (pos[b] - pos[a])
                    reference = reference.mask(own, (1 - w) * x[a] + w * x[b])
                    factor = factor.mask(own, -np.sqrt(6 / (1 + (1 - w) ** 2 + w ** 2)))
                # Change on both sides (short polar day or night): the central
                # difference across the change, as before L255. Not used next to
                # a gap: there the step from the flat night to the light ramp
                # rejected most good first and last daytime records of
                # clear-sky 30-min SW_IN, centrally or one-sided.
                across = untested & change_l & change_r
                i = np.arange(n)
                ip, inx = np.clip(i - 1, 0, n - 1), np.clip(i + 1, 0, n - 1)
                reference = reference.mask(across, (x[ip] + x[inx]) / 2)
                factor = factor.mask(across, 2.0)
        return factor * (s - reference), reference, factor

    def _rolling_median_mad(self, x: Series) -> tuple[Series, Series]:
        """Centred rolling median and MAD of *x*. NaN values do not count.

        The window spans ``self._window_span`` when the series has a regular time
        step, so a gap shortens it rather than widening it (see ``window_length``).

        A window in which more than half the values are identical has a MAD of
        exactly zero, and then the detection band has zero width: every value that
        differs from the local median at all becomes an outlier, however small the
        difference. That is not a strict filter, it is an undefined one - the data
        carry no scale to judge against - and substituting a tiny epsilon turns it
        into a silent mass rejection of the signal itself. Quantized readings, a
        stuck sensor or coarse data upsampled before they reach this class hit this
        routinely. Such records get a NaN MAD, so they are left unflagged (NaN
        limits compare False), and the count is reported rather than hidden.
        """
        window = self._window_span if self._window_span is not None else self.window_length
        median = x.rolling(window=window, center=True, min_periods=1).median()
        mad = (x - median).abs().rolling(window=window, center=True, min_periods=1).median()
        degenerate = (mad == 0) & x.notna()
        if degenerate.any():
            self._n_degenerate_scale += int(degenerate.sum())
        return median, mad.where(mad != 0)

    def _time_of_day_median_mad(self, x: Series) -> tuple[Series, Series]:
        """Median and MAD of each record of *x* from the records at the same time of day.

        The values go into a day x time-of-day matrix. For each time of day the window
        holds that column and ``time_of_day_slots`` columns on either side (across
        midnight from the day before or after), on the ``self._window_days // 2`` days
        before and after. Windows with fewer than ``min_records`` values give NaN, so the
        record is not tested. A MAD of exactly zero is handled as in
        ``_rolling_median_mad``.
        """
        from numpy.lib.stride_tricks import sliding_window_view
        if not x.notna().any():
            # Nothing to judge, e.g. an all-NaN series (L420). As in the default mode.
            nan = pd.Series(np.nan, index=x.index, dtype=float)
            return nan, nan.copy()
        step = self._step(self.series.index)
        per_day = int(pd.Timedelta('1D') / step)
        day = x.index.normalize()
        slot = np.asarray((x.index - day) // step, dtype=int)
        days = pd.date_range(day.min(), day.max(), freq='D')
        rows = days.get_indexer(day)
        a = np.full((len(days), per_day), np.nan)
        a[rows, slot] = x.to_numpy(dtype=float)

        s, half = self.time_of_day_slots, self._window_days // 2
        if s:
            blank = np.full((1, per_day), np.nan)
            before = np.vstack([blank, a[:-1]])[:, per_day - s:]  # last slots of the day before
            after = np.vstack([a[1:], blank])[:, :s]               # first slots of the day after
            a = np.hstack([before, a, after])
        pad = np.full((half, a.shape[1]), np.nan)
        a = np.vstack([pad, a, pad])

        med = np.full((len(days), per_day), np.nan)
        mad = np.full((len(days), per_day), np.nan)
        for j in range(per_day):
            win = sliding_window_view(a[:, j:j + 2 * s + 1], (2 * half + 1, 2 * s + 1))
            win = win.reshape(len(days), -1)
            enough = np.sum(~np.isnan(win), axis=1) >= self.min_records
            if not enough.any():
                continue
            m = np.nanmedian(win[enough], axis=1)
            med[enough, j] = m
            mad[enough, j] = np.nanmedian(np.abs(win[enough] - m[:, None]), axis=1)

        median = pd.Series(med[rows, slot], index=x.index)
        mad = pd.Series(mad[rows, slot], index=x.index)
        # A record judged in any iteration counts as tested. A record removed by an earlier
        # iteration is not in x, so it stays False here.
        too_few = (x.notna() & median.isna()).reindex(self.series.index, fill_value=False)
        self._untested_too_few = too_few if self._untested_too_few is None else self._untested_too_few & too_few
        degenerate = (mad == 0) & x.notna()
        if degenerate.any():
            self._n_degenerate_scale += int(degenerate.sum())
        return median, mad.where(mad != 0)

    def _band(self, median: Series, mad: Series, n_sigma: float) -> pd.DataFrame:
        """Band of one period in the space of the test, for ``last_test_bands``."""
        half = self.k * mad * n_sigma
        return pd.DataFrame({'center': median, 'lower': median - half, 'upper': median + half})

    def _flagtests(self, iteration) -> tuple[DatetimeIndex, DatetimeIndex, int]:
        """Perform tests required for this flag using optimized Pandas operations."""

        # Prepare data
        s = self.filteredseries.copy().dropna()

        # 2. Transform data
        if self.use_differencing:
            # Missing records were dropped above, so consecutive entries can be hours
            # or days apart. The differences stay inside each gap-free run.
            s_to_test, reference, factor = self._double_differences(s)
        else:
            s_to_test = s

        if self.by_time_of_day:
            # Median and MAD from the same time of day; per period only the threshold.
            median, mad = self._time_of_day_median_mad(s_to_test)
            bands = ({'daytime': self.n_sigma_daytime, 'nighttime': self.n_sigma_nighttime}
                     if self.separate_day_night else {'all': self.n_sigma})
            self.last_test_bands = {p: self._band(median, mad, n) for p, n in bands.items()}
            n_sigma = self.n_sigma
            if self.separate_day_night:
                in_day = self.is_daytime.reindex(s_to_test.index, fill_value=False).to_numpy(dtype=bool)
                n_sigma = pd.Series(np.where(in_day, self.n_sigma_daytime, self.n_sigma_nighttime),
                                    index=s_to_test.index)
            upper_bound = median + self.k * mad * n_sigma
            lower_bound = median - self.k * mad * n_sigma
            is_outlier = ((s_to_test > upper_bound) | (s_to_test < lower_bound)).fillna(False)
        elif self.separate_day_night:
            # Median and MAD per period, as in ONEFlux qc_auto (Papale et al. 2006).
            # With shared statistics the quiet night (e.g. radiation near zero) set
            # the MAD and normal daytime variability looked like spikes (L239). The
            # window keeps its span, the records of the other period are blanked.
            # ONEFlux also counts the records next to the change between day and
            # night in both periods. Not here: for radiation, the night statistics
            # rejected nearly every record on the light ramp.
            in_day = self.is_daytime.reindex(s_to_test.index, fill_value=False).astype(bool)
            in_night = self.is_nighttime.reindex(s_to_test.index, fill_value=False).astype(bool)
            is_outlier = pd.Series(False, index=s_to_test.index)
            upper_bound = pd.Series(np.nan, index=s_to_test.index)
            lower_bound = pd.Series(np.nan, index=s_to_test.index)
            self.last_test_bands = {}
            for name, in_period, n_sigma in (('daytime', in_day, self.n_sigma_daytime),
                                             ('nighttime', in_night, self.n_sigma_nighttime)):
                median, mad = self._rolling_median_mad(s_to_test.where(in_period))
                self.last_test_bands[name] = self._band(median, mad, n_sigma)
                upper = median + self.k * mad * n_sigma
                lower = median - self.k * mad * n_sigma
                is_outlier |= (in_period & ((s_to_test > upper) | (s_to_test < lower))).fillna(False)
                upper_bound = upper_bound.mask(in_period, upper)
                lower_bound = lower_bound.mask(in_period, lower)
        else:
            median, mad = self._rolling_median_mad(s_to_test)
            self.last_test_bands = {'all': self._band(median, mad, self.n_sigma)}
            upper_bound = median + self.k * mad * self.n_sigma
            lower_bound = median - self.k * mad * self.n_sigma
            # NaN limits (degenerate scale) and NaN test values (differences spanning a
            # gap) both compare False here, i.e. no decision is made for those records.
            is_outlier = ((s_to_test > upper_bound) | (s_to_test < lower_bound)).fillna(False)

        self.last_test_values = s_to_test.copy()

        # Expose the per-iteration detection band in DATA units (for visualisation).
        # Raw mode: the bounds already are in data units. Double-differencing mode:
        # the test runs on d = factor * (x_t - reference), so x_t is flagged iff it
        # leaves reference + bound / factor. This is the exact data-space band the
        # flag decision uses for the current iteration. A negative factor
        # (extrapolations) swaps upper and lower.
        if self.use_differencing:
            hi = reference + upper_bound / factor
            lo = reference + lower_bound / factor
            flipped = factor < 0
            self.last_upper_bound = hi.mask(flipped, lo)
            self.last_lower_bound = lo.mask(flipped, hi)
        else:
            self.last_upper_bound = upper_bound.copy()
            self.last_lower_bound = lower_bound.copy()

        # Formatting for return
        # Get indices of True/False
        ok = is_outlier[~is_outlier].index
        rejected = is_outlier[is_outlier].index
        n_outliers = len(rejected)

        # Note: FlagBase handles the actual '2' assignment
        # based on the returned 'rejected' index list, so we just return indices

        # Reporting
        if self.verbose:
            # Calculate total valid points in this iteration to get percentages
            n_total_valid = len(s_to_test)
            pct_total = (n_outliers / n_total_valid * 100) if n_total_valid > 0 else 0.0

            # Formatting helpers: ensures numbers align perfectly in the console
            iter_str = f"ITER #{iteration:02d}"  # e.g., "ITER #01"
            out_str = f"{n_outliers:>5}"  # Right-aligned count, e.g., "  123"
            pct_str = f"{pct_total:>6.2f}%"  # Fixed width percentage, e.g., " 12.34%"

            if self.separate_day_night:
                # 1. Align mask
                is_daytime_aligned = self.is_daytime.reindex(is_outlier.index, fill_value=False)

                # 2. Counts
                n_dt = (is_outlier & is_daytime_aligned).sum()
                n_nt = n_outliers - n_dt

                # 3. Print beautiful aligned output
                # Example: [Dt/Nt] ITER #01 | Outliers:   123 ( 0.45%) | Day:    50 | Night:    73
                detail(f"[Dt/Nt] {iter_str} | "
                       f"Outliers: {out_str} ({pct_str}) | "
                       f"Day: {n_dt:>5} | "
                       f"Night: {n_nt:>5}", verbose=self.verbose, min_level=VERBOSE_PROGRESS)
            else:
                # Global reporting
                # Example: [Global] ITER #01 | Outliers:   123 ( 0.45%)
                detail(f"[Global] {iter_str} | "
                       f"Outliers: {out_str} ({pct_str})", verbose=self.verbose, min_level=VERBOSE_PROGRESS)

        return ok, rejected, n_outliers


# Backward compatibility alias
HampelDaytimeNighttime = Hampel
