"""
LOCAL OUTLIER FACTOR: DENSITY-BASED ANOMALY DETECTION
======================================================

Identify anomalies by measuring local density deviation relative to neighbors.

Local outlier factor:
    "The anomaly score of each sample is called the Local Outlier Factor. It measures
    the local deviation of the density of a given sample with respect to its neighbors.
    It is local in that the anomaly score depends on how isolated the object is with
    respect to the surrounding neighborhood. More precisely, locality is given by
    k-nearest neighbors, whose distance is used to estimate the local density. By
    comparing the local density of a sample to the local densities of its neighbors,
    one can identify samples that have a substantially lower density than their neighbors.
    These are considered outliers." - scikit-learn documentation, 6 Jan 2024

Kudos:
    - https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.LocalOutlierFactor.html
    - https://scikit-learn.org/stable/modules/outlier_detection.html
    - https://scikit-learn.org/stable/auto_examples/neighbors/plot_lof_outlier_detection.html#sphx-glr-auto-examples-neighbors-plot-lof-outlier-detection-py
    - https://www.datatechnotes.com/2020/04/anomaly-detection-with-local-outlier-factor-in-python.html

References:
    [1] https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.LocalOutlierFactor.html

See examples/preprocessing/outlier_detection/outlier_lof.py for working examples.

Part of the diive library: https://github.com/holukas/diive
"""
import numpy as np
import pandas as pd
from pandas import Series, DatetimeIndex, DataFrame
from sklearn.neighbors import LocalOutlierFactor as SKLocalOutlierFactor

from diive.core.base.flagbase import FlagBase
from diive.core.utils.console import VERBOSE_PROGRESS, detail, warn
from diive.preprocessing.outlier_detection.common import create_daytime_nighttime_flags, reject_legacy_params


def lof(series: Series,
        n_neighbors: int = 20,
        contamination: float = 0.01,
        suffix: str = None,
        n_jobs: int = 1) -> DataFrame:
    """Unsupervised Outlier Detection using the Local Outlier Factor (LOF)."""

    if suffix is None:
        suffix = ""
    series = series.copy().dropna()
    ix = series.index
    vals = series.to_numpy().reshape(-1, 1)

    # Run analysis
    lof_detector = SKLocalOutlierFactor(
        n_neighbors=n_neighbors,
        algorithm="auto",
        leaf_size=30,
        metric="minkowski",
        p=2,
        metric_params=None,
        contamination=contamination,
        novelty=False,
        n_jobs=n_jobs
    )
    y_pred = lof_detector.fit_predict(vals)

    # Identify outliers
    outlier_mask = y_pred == -1
    outlier_ix = ix[outlier_mask]
    outlier_vals = series[outlier_mask]

    # Collect in dataframe
    series_clean = pd.Series(index=ix, data=series.to_numpy())
    series_outliers = pd.Series(index=outlier_ix, data=outlier_vals.to_numpy())
    frame = {f"SERIES_{suffix}": series_clean,
             f"OUTLIER_{suffix}": series_outliers}
    df = pd.DataFrame(frame)
    df[f"NOT_OUTLIER_{suffix}"] = df[f"SERIES_{suffix}"].copy()
    df.loc[outlier_ix, f"NOT_OUTLIER_{suffix}"] = np.nan

    return df


def suggest_lof_params(series: Series) -> dict:
    """Recommend a starting set of LocalOutlierFactor parameters for ``series``.

    LOF runs on the values themselves (a 1-D density estimate), so the only
    parameter with a defensible data link is ``n_neighbors``, which must stay below
    the sample count for a valid k-neighbors query. We keep scikit-learn's
    well-tested rule-of-thumb of 20 neighbors and only clamp it to the available
    data (relevant for short series). ``contamination`` is deliberately left at
    ``'auto'``: estimating the outlier fraction from the same data used to detect
    them is circular, which is exactly the case ``'auto'`` is built for.

    Args:
        series: Time series the parameters will be applied to.

    Returns:
        ``{'n_neighbors': int, 'contamination': 'auto'}`` — pass straight to the
        constructor (``LocalOutlierFactor(series=series, **suggest_lof_params(series))``).
    """
    n_valid = int(series.dropna().shape[0])
    n_neighbors = 20
    if n_valid > 1:
        n_neighbors = min(n_neighbors, n_valid - 1)
    return dict(n_neighbors=max(1, n_neighbors), contamination="auto")


class LocalOutlierFactor(FlagBase):
    """Flag outliers using the scikit-learn Local Outlier Factor. See :meth:`__init__`.

    Example:
        ``run()`` makes one pass. With a float ``contamination`` every repeated
        pass flags that fraction again, so keep ``repeat=False``:

        >>> import diive as dv
        >>> s = dv.load_exampledata_parquet()['NEE_CUT_REF_orig'].loc['2022-07']
        >>> lof = dv.outliers.LocalOutlierFactor(series=s, n_neighbors=20,
        ...                                      contamination=0.01).run()
        >>> cleaned = lof.filteredseries

        Separate daytime and nighttime (needs the site location):

        >>> lof = dv.outliers.LocalOutlierFactor(series=s, n_neighbors=20, contamination=0.01,
        ...                                      separate_day_night=True,
        ...                                      lat=46.815, lon=9.856, utc_offset=1).run()
    """

    flagid = "OUTLIER_LOF"

    def __init__(self,
                 series: Series,
                 idstr: str = None,
                 n_neighbors: int = 20,
                 contamination: float = 0.01,
                 separate_day_night: bool = False,
                 lat: float = None,
                 lon: float = None,
                 utc_offset: int = None,
                 nighttime_threshold: float = 20,
                 night: Series | None = None,
                 showplot: bool = False,
                 verbose: bool = False,
                 n_jobs: int = 1,
                 **legacy):
        """Identify outliers based on the local outlier factor.

        Args:
            series: Time series in which outliers are identified.
            idstr: Identifier, added as suffix to output variable names.
            n_neighbors: Number of neighbors to use by default for kneighbors queries
                (description taken from scikit, ref [1]). LOF needs more values than
                n_neighbors. If the series has n_neighbors values or fewer, its records
                are not tested and no outliers are flagged. With separate_day_night=True
                this applies to the daytime and nighttime records separately.
                verbose=True shows a warning when it happens.
            contamination: The amount of contamination of the data set, i.e. the proportion
                of outliers in the data set. When fitting this is used to define the threshold
                on the scores of the samples.
                - if 'auto', the threshold is determined as in the original paper,
                - if a float, the contamination should be in the range (0, 0.5].
                (description taken from scikit, ref [1])
            separate_day_night: If True, run outlier detection separately for daytime
                and nighttime periods. Requires lat, lon, and utc_offset parameters.
            lat: Latitude of location as float (e.g., 46.583056). Required if separate_day_night=True.
            lon: Longitude of location as float (e.g., 9.790639). Required if separate_day_night=True.
            utc_offset: UTC offset in hours for sun position calculations. Required if separate_day_night=True.
            nighttime_threshold: Potential radiation (W m-2) below which a record is nighttime.
            night: Day/night flag (1 night, 0 day) used instead of potential radiation,
                e.g. the ``NIGHTTIME`` column of the flux post-processing chain. ``lat``,
                ``lon``, ``utc_offset`` and ``nighttime_threshold`` are then not used.
            showplot: Show plot with results from the outlier detection.
            verbose: Print more text output.
            n_jobs: The number of parallel jobs to run for neighbors search. None means 1
                unless in a joblib.parallel_backend context. -1 means using all processors.
                (description taken from scikit, ref [1])

        """
        reject_legacy_params(legacy, 'LocalOutlierFactor')
        super().__init__(series=series, flagid=self.flagid, idstr=idstr)

        if n_neighbors < 1:
            raise ValueError(f"n_neighbors must be >= 1, got {n_neighbors}")
        if contamination != 'auto' and not (0 < contamination <= 0.5):
            raise ValueError(f"contamination must be 'auto' or in (0, 0.5], got {contamination}")

        self.n_neighbors = n_neighbors
        self.contamination = contamination
        self.showplot = showplot
        self.verbose = verbose
        self.n_jobs = n_jobs
        self.separate_day_night = separate_day_night

        # Density-based detection has no single data-unit threshold band, so there
        # is nothing to overlay as upper/lower limit lines.
        self.last_upper_bound = None
        self.last_lower_bound = None
        self.is_daytime = None

        if self.separate_day_night:
            if night is None and (lat is None or lon is None or utc_offset is None):
                raise ValueError("lat, lon, and utc_offset are required when separate_day_night=True")
            self.flag_daytime, flag_nighttime, self.is_daytime, self.is_nighttime = (
                create_daytime_nighttime_flags(timestamp_index=self.series.index, lat=lat, lon=lon,
                                               utc_offset=utc_offset,
                                               nighttime_threshold=nighttime_threshold, night=night))

    def calc(self, repeat: bool = False, progress_callback=None):
        """Calculate overall flag, based on individual flags from multiple iterations.

        Args:
            repeat: If *True*, repeat the detection on the cleaned series until a
                pass finds no more outliers. Default *False* (one pass). With a
                numeric *contamination*, each pass flags that fraction of the
                remaining records again, so repeating removes most of the data.
            progress_callback: Optional ``callable(iteration, n_outliers,
                filteredseries)`` invoked after each iteration (e.g. to drive a
                progress bar / live-update the cleaned series).

        """

        # Records with too few values to test, per part of the series:
        # {label: number of values}. Filled during the passes, warned once.
        self._untested = {}
        self._overall_flag, n_iterations = self.repeat(
            self.run_flagtests, repeat=repeat, progress_callback=progress_callback)
        for label, n_values in self._untested.items():
            warn(f"LocalOutlierFactor did not test {label} of {self.series.name}: "
                 f"{n_values} value(s), but LOF needs more values than n_neighbors "
                 f"({self.n_neighbors}). No outliers were flagged there.",
                 verbose=self.verbose)
        if self.showplot:
            self.defaultplot(n_iterations=n_iterations)
            if self.separate_day_night:
                title = (f"Local outlier factor filter daytime/nighttime: {self.series.name}, "
                         f"n_iterations = {n_iterations}, "
                         f"n_outliers = {self.series[self.overall_flag == 2].count()}")
                self.plot_outlier_daytime_nighttime(series=self.series, flag_daytime=self.flag_daytime,
                                                    flag_quality=self.overall_flag, title=title)

    def _apply_lof_to_subset(self, series: Series, suffix: str = "",
                             label: str = "all records") -> tuple[DatetimeIndex, DatetimeIndex, int]:
        """Apply LOF to a series subset and extract outlier indices.

        Args:
            series: Time series subset to analyze
            suffix: Column name suffix for LOF results
            label: Name of the subset in the warning about too few values

        Returns:
            (ok_indices, rejected_indices, n_outliers)
        """
        # scikit-learn raises on 0 or 1 values and silently lowers n_neighbors
        # below the requested value otherwise. Values that cannot be tested with
        # the requested n_neighbors pass, as in the other detectors.
        values = series.dropna()
        if len(values) <= self.n_neighbors:
            if len(series) > 0:
                self._untested.setdefault(label, len(values))
            return values.index, values.index[:0], 0

        lof_df = lof(series=series, n_neighbors=self.n_neighbors,
                     contamination=self.contamination, suffix=suffix, n_jobs=self.n_jobs)

        ok_col = f'NOT_OUTLIER_{suffix}' if suffix else 'NOT_OUTLIER_'
        outlier_col = f'OUTLIER_{suffix}' if suffix else 'OUTLIER_'

        ok_idx = lof_df[ok_col].dropna().index
        rejected_idx = lof_df[outlier_col].dropna().index
        n_outliers = len(rejected_idx)

        return ok_idx, rejected_idx, n_outliers

    def _finalize_flags(self, flag: pd.Series) -> tuple[pd.DataFrame, DatetimeIndex, DatetimeIndex]:
        """Create output dataframe and extract ok/rejected indices.

        Args:
            flag: Flag series with values 0 (ok) or 2 (outlier)

        Returns:
            (output_dataframe, ok_indices, rejected_indices)
        """
        df = pd.DataFrame(self.filteredseries)
        df['FLAG'] = flag
        df['CLEANED'] = df[self.filteredseries.name].copy()
        df.loc[df['FLAG'] > 0, 'CLEANED'] = np.nan

        ok_idx = flag[flag == 0].index
        rejected_idx = flag[flag == 2].index

        return df, ok_idx, rejected_idx

    def _flagtests(self, iteration: int) -> tuple[DatetimeIndex, DatetimeIndex, int]:
        """Perform tests required for this flag.

        Args:
            iteration: Current iteration number

        Returns:
            (ok_indices, rejected_indices, n_outliers) where:
                - ok_indices: DatetimeIndex of valid (non-outlier) records
                - rejected_indices: DatetimeIndex of outlier records
                - n_outliers: Total number of outliers found
        """
        flag = pd.Series(index=self.filteredseries.index, data=np.nan)

        if self.separate_day_night:
            s_daytime = self.filteredseries[self.is_daytime]
            ok_dt, rejected_dt, n_out_dt = self._apply_lof_to_subset(
                s_daytime, suffix="DAYTIME", label="the daytime records")

            s_nighttime = self.filteredseries[self.is_nighttime]
            ok_nt, rejected_nt, n_out_nt = self._apply_lof_to_subset(
                s_nighttime, suffix="NIGHTTIME", label="the nighttime records")

            flag.loc[ok_dt] = 0
            flag.loc[rejected_dt] = 2
            flag.loc[ok_nt] = 0
            flag.loc[rejected_nt] = 2

            if self.verbose:
                n_total = len(rejected_dt) + len(rejected_nt)
                detail(f"ITERATION#{iteration}", verbose=self.verbose, min_level=VERBOSE_PROGRESS)
                detail(f"Total found outliers: {len(rejected_dt)} values (daytime)", verbose=self.verbose, min_level=VERBOSE_PROGRESS)
                detail(f"Total found outliers: {len(rejected_nt)} values (nighttime)", verbose=self.verbose, min_level=VERBOSE_PROGRESS)
                detail(f"Total found outliers: {n_total} values (daytime+nighttime)", verbose=self.verbose, min_level=VERBOSE_PROGRESS)

        else:
            ok, rejected, n_out = self._apply_lof_to_subset(self.filteredseries, suffix="")
            flag.loc[ok] = 0
            flag.loc[rejected] = 2

            if self.verbose:
                detail(f"ITERATION#{iteration}: Total found outliers: {n_out} values (global)", verbose=self.verbose, min_level=VERBOSE_PROGRESS)

        _, ok, rejected = self._finalize_flags(flag)
        n_outliers = (flag == 2).sum()

        return ok, rejected, n_outliers


# LocalOutlierFactor runs on the whole series by default, which is what this
# name says, so a plain alias is accurate here.
LocalOutlierFactorAllData = LocalOutlierFactor


def LocalOutlierFactorDaytimeNighttime(*args, separate_day_night: bool = True, **kwargs):
    """``LocalOutlierFactor`` with daytime/nighttime separation on by default.

    This used to be a plain alias for ``LocalOutlierFactor``, whose
    ``separate_day_night`` defaults to False. Picking this name for
    what it says therefore gave whole-series detection, with no error or
    warning -- and made this name identical to ``LocalOutlierFactorAllData``,
    which means the opposite.

    Separating requires ``lat`` / ``lon`` / ``utc_offset``.
    """
    return LocalOutlierFactor(*args, separate_day_night=separate_day_night, **kwargs)
