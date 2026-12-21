"""
TIME LAG ANALYSIS: FLUX-CONCENTRATION PAIRING DETECTION
========================================================

Analyze and visualize time lags between gas concentrations and flux measurements.

Part of the diive library: https://github.com/holukas/diive

The module performs:
- Histogram-based lag distribution analysis
- Gradient-based peak range detection
- EddyPro-compatible lag range adjustment
- Multi-panel visualization with overview and zoomed views

Key Features:
    * Automated fringe bin exclusion to remove non-physical lag accumulations
    * Configurable gradient thresholds for sensitive edge detection
    * Reference lag window visualization for quality assessment
    * Batch processing of multiple gas species
    * Result caching for efficient reanalysis

Example:
    Load flux data and analyze CO2 time lags::

        from diive.core.io.files import load_parquet
        from diive.flux.lowres.timelag_analysis import TimeLagAnalysis

        df = load_parquet('FLUXES_L0_ALL.parquet')
        analysis = TimeLagAnalysis(df, ignore_fringe_bins=[5, 10])
        analysis.plot_gas('CO2', outdir='output/')

References:
    Time lag detection is essential for accurate flux measurement in eddy covariance systems.
    EddyPro uses discrete 0.05s steps for lag scanning. This module provides tools to
    detect optimal lags from measured distributions and format them for EddyPro input.
"""

import functools

import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from diive.core.plotting.plotfuncs import default_format, style_context
from diive.core.utils.console import info, warn
from diive.analysis.histogram import Histogram


#: Figure styling for this module's plots. Applied per figure via
#: :func:`~diive.core.plotting.plotfuncs.style_context`, NOT with a module-level
#: ``plt.rcParams.update``: that ran on import and restyled every plot in the process —
#: grid lines on everywhere, a grey figure background — for anyone who merely touched
#: ``dv.flux``, which exports this class. `selfheating.py` uses the same
#: pattern.
_PLOT_STYLE = {
    'figure.facecolor': '#f8f9fa',
    'axes.facecolor': '#ffffff',
    'axes.edgecolor': '#dee2e6',
    'axes.grid': True,
    'axes.labelsize': 10,
    'axes.titlesize': 11,
    'axes.titleweight': 'bold',
    'axes.titlepad': 6,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.framealpha': 0.97,
    'legend.edgecolor': '#dee2e6',
    'legend.fontsize': 9,
    'grid.alpha': 0.25,
    'grid.color': '#dee2e6',
    'grid.linestyle': '-',
}


def _date_axis(ax, maxticks: int) -> None:
    """Short date labels on the x-axis of a time series panel, at most ``maxticks``."""
    locator = mdates.AutoDateLocator(minticks=3, maxticks=maxticks)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def _styled(fn):
    """Draw the wrapped method's figure under :data:`_PLOT_STYLE`."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with style_context(_PLOT_STYLE):
            return fn(*args, **kwargs)

    return wrapper


#: Parameter names that changed when the histogram range was renamed to state its
#: unit. Old name -> new name. The old names read as bin *indices* although the
#: values were always lag values in seconds.
_RENAMED_PARAMS = {
    'histogram_startbin': 'histogram_start_seconds',
    'histogram_endbin': 'histogram_end_seconds',
}

#: Parameters that a new method replaced. Old name -> what to use instead.
_REPLACED_PARAMS = {
    'gradient_threshold': (
        "The peak range no longer uses the slope of the histogram, which stopped at the "
        "flat top of the peak. Use 'peak_fraction' (share of the peak height above the "
        "background, default 0.1) and 'smooth_seconds' (default 0.25) instead."),
}


def _reject_legacy_params(unexpected: dict) -> None:
    """Raise for any leftover keyword argument, naming its replacement if it has one.

    ``TimeLagAnalysis`` accepts ``**legacy`` purely so a call using the old
    ``histogram_startbin`` / ``histogram_endbin`` names can be answered with a
    message that says what to change, instead of Python's bare "unexpected
    keyword argument". Names outside the rename table are still rejected, so a
    typo cannot pass silently through ``**legacy``.
    """
    if not unexpected:
        return
    name = next(iter(unexpected))
    if name in _REPLACED_PARAMS:
        raise TypeError(f"TimeLagAnalysis: '{name}' was removed. {_REPLACED_PARAMS[name]}")
    if name in _RENAMED_PARAMS:
        raise TypeError(
            f"TimeLagAnalysis: '{name}' was renamed to '{_RENAMED_PARAMS[name]}' because "
            f"the value is a lag value in seconds, not a bin index. "
            f"Pass '{_RENAMED_PARAMS[name]}' instead."
        )
    raise TypeError(f"TimeLagAnalysis.__init__() got an unexpected keyword argument '{name}'")


class TimeLagAnalysis:
    """
    Analyze and visualize time lags in eddy covariance flux measurements.

    Detects optimal time lags for gas concentrations (CO2, H2O) relative to wind
    measurements from the histogram of the lags, and the lag range around the peak.
    Generates 4-panel visualizations showing overview and zoomed histogram/time series.

    Key Features:
        - Automated fringe bin exclusion for non-physical lag accumulations
        - Peak range: where the smoothed histogram stands above its background
        - EddyPro-compatible lag range adjustment (0.05s discrete steps)
        - Dynamic tick spacing to prevent label overlap
        - Result caching for efficient reanalysis

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with a datetime index and one or more time lag columns in
        seconds, e.g. 'CO2_TLAG_ACTUAL' from the EddyPro FLUXNET output
    ignore_fringe_bins : list, optional
        [i, j]: number of leading and trailing histogram bins to exclude.
        Default: None, which means [5, 10]
    lag_window_min, lag_window_max : float
        Reference acceptable lag range for visualization (seconds)
    histogram_start_seconds, histogram_end_seconds : float
        Lag range in seconds kept for display and analysis. Default: 0 to 10
    peak_fraction : float
        Share of the peak height above the background where the peak range ends.
        Default: 0.1
    smooth_seconds : float
        Width of the moving mean over the histogram, in seconds. Default: 0.25
    zoom_margin : list, optional
        [before_peak, after_peak] offsets for zoomed view (seconds).
        Default: None, which means [0.5, 1.5]

    Example
    -------
    See `examples/flux/lowres/flux_timelag_analysis.py` for complete examples.
    """

    def __init__(self,
                 df,
                 ignore_fringe_bins=None,
                 lag_window_min=0.10,
                 lag_window_max=1.00,
                 histogram_start_seconds=0,
                 histogram_end_seconds=10,
                 peak_fraction=0.1,
                 smooth_seconds=0.25,
                 zoom_margin=None,
                 **legacy):
        r"""
        Initialize TimeLagAnalysis with data and parameters.

        Parameters
        ----------
        df : pd.DataFrame
            Input dataframe with a datetime index and one or more time lag columns
            in seconds, one value per averaging period. Columns named
            '\*_TLAG_ACTUAL' (EddyPro FLUXNET output, e.g. 'CO2_TLAG_ACTUAL') are
            found by gas name, any other column by its own name.
        ignore_fringe_bins : list, optional
            How many bins to drop from each end of the histogram, as
            [leading, trailing] counts — not bin indices. The outermost bins tend to
            accumulate non-physical lag values. Default: None, which means [5, 10].
            Trimming is skipped, with a warning, if it would remove every bin.
        lag_window_min : float
            Lower bound of physically acceptable lag range in seconds. Used for
            reference line visualization (typically ~0.10s). Default: 0.10
        lag_window_max : float
            Upper bound of physically acceptable lag range in seconds. Used for
            reference line visualization (typically ~1.00s). Default: 1.00
        histogram_start_seconds : float
            Lowest lag value in seconds kept for display and analysis. Bins are
            compared against their inclusive start, not their index. Default: 0
        histogram_end_seconds : float
            Highest lag value in seconds kept for display and analysis. If fewer
            than two bins fall into the range, the whole lag range is kept and a
            warning is issued. Default: 10
        peak_fraction : float
            Where the peak range ends, as a share of the peak height above the
            background of the histogram (0-1). Lower values give a wider range.
            See :meth:`detect_peak_range`. Default: 0.1
        smooth_seconds : float
            Width in seconds of the moving mean over the histogram before the
            peak range is found. Default: 0.25 (5 bins of 0.05 s)
        zoom_margin : list, optional
            Zoom range offsets [before_peak, after_peak] in seconds for zoomed
            subplots. Defines how far left/right of peak to display in zoom views.
            Default: [0.5, 1.5]
        **legacy
            Only accepted to reject renamed or removed parameters with a message
            naming their replacement, see :data:`_RENAMED_PARAMS` and
            :data:`_REPLACED_PARAMS`.
        """
        _reject_legacy_params(legacy)
        self.df = df
        self.ignore_fringe_bins = ignore_fringe_bins or [5, 10]
        self.lag_window_min = lag_window_min
        self.lag_window_max = lag_window_max
        self.histogram_start_seconds = histogram_start_seconds
        self.histogram_end_seconds = histogram_end_seconds
        self.peak_fraction = peak_fraction
        self.smooth_seconds = smooth_seconds
        self.zoom_margin = zoom_margin or [0.5, 1.5]

        # Extract and prepare time lag data
        # str(): other lag columns (passed as column=) may have non-string labels
        tlag_cols = [c for c in df.columns if "TLAG" in str(c)]
        self.tlag_actual_cols = [c for c in tlag_cols if str(c).endswith("_ACTUAL")]
        self.tlag_actual = df[self.tlag_actual_cols].copy()

        # Cache analysis results to avoid recomputation
        self._analysis_cache = {}

    def _lag_column(self, gas, column):
        """Label of the lag column: '{gas}_TLAG_ACTUAL', or *column* as given.

        A gas name never falls back to a column named like the gas: EddyPro data
        hold the concentration as 'CO2', which would be analysed as lags.
        """
        if (gas is None) == (column is None):
            raise ValueError("Pass either a gas name (gas=) or a lag column (column=)")
        col = f'{gas}_TLAG_ACTUAL' if column is None else column
        if col not in self.df.columns:
            raise ValueError(f"Column {col} not found in data")
        return col

    def _extract_gas_from_column(self, col):
        """Extract gas name from column name (e.g., 'CO2_TLAG_ACTUAL' -> 'CO2')."""
        return col.split('_')[0]

    @staticmethod
    def _check_tick_overlap(nbins, axis_range, label_type='numeric', axis_width_inches=4.5):
        """
        Dynamically adjust nbins to maximize ticks while preventing overlap.

        Estimates label width in pixels and calculates how many labels fit in the
        available axis space, returning the maximum non-overlapping tick count.

        Parameters
        ----------
        nbins : int
            Initial estimated number of ticks
        axis_range : float
            Data range on the axis
        label_type : str
            Type of labels: 'numeric' (lag values), 'count' (integers), or 'date' (dates)
        axis_width_inches : float
            Estimated axis width in inches (default 4.5 for typical plots)

        Returns
        -------
        int
            Adjusted nbins that maximizes ticks while preventing overlap
        """
        if axis_range <= 0:
            return max(5, nbins)

        # Standard assumptions for label width in pixels (at 100 DPI, 9pt font)
        dpi = 100
        label_width_pixels = {
            'numeric': 25,      # "0.50", "-0.10" - ~25px wide
            'count': 30,        # "1000", "1500" - ~30px wide
            'date': 70,         # "2024-01-15" - ~70px wide
        }

        # Get estimated label width
        label_px = label_width_pixels.get(label_type, 30)

        # Add padding: 1.5x label width to account for spacing between labels
        total_space_per_label = label_px * 1.5

        # Calculate available axis space in pixels
        available_space_px = axis_width_inches * dpi

        # Calculate maximum number of labels that fit
        max_nbins_from_space = max(5, int(available_space_px / total_space_per_label))

        # Return the minimum to ensure no overlap, but maximize density
        return min(nbins, max_nbins_from_space)

    @staticmethod
    def adjust_range_for_eddypro(min_lag, max_lag, step=0.05):
        """
        Widen a detected lag range by one EddyPro lag step on each side.

        Returns ``(min_lag - step, max_lag + step)``. EddyPro searches lags at
        fixed steps (default 0.05 s), so the widened range keeps both detected
        boundaries one step inside the range given to EddyPro.

        **Example:**
        To make sure EddyPro searches the range [0.10, 1.00] seconds::

            min_detected = 0.10
            max_detected = 1.00
            min_input, max_input = adjust_range_for_eddypro(min_detected, max_detected)
            # Result: min_input=0.05, max_input=1.05

        Parameters
        ----------
        min_lag : float
            Detected minimum lag value (seconds)
        max_lag : float
            Detected maximum lag value (seconds)
        step : float
            EddyPro's lag step size in seconds. Standard for EddyPro is 0.05s.
            Default: 0.05

        Returns
        -------
        eddypro_min : float
            Adjusted minimum for EddyPro input
        eddypro_max : float
            Adjusted maximum for EddyPro input

        Notes
        -----
        This is a utility function independent of class state and does not require
        an instance. Can be called as TimeLagAnalysis.adjust_range_for_eddypro().
        """
        eddypro_min = min_lag - step
        eddypro_max = max_lag + step
        return eddypro_min, eddypro_max

    @staticmethod
    def detect_peak_range(histogram_results, peakbins, peak_fraction=0.1, smooth_seconds=0.25,
                          **legacy):
        r"""
        Find the lag range of the histogram peak: where the peak stands above the background.

        Lags of periods with a weak correlation spread over the whole search
        window of EddyPro and form a flat background. The lags of the other
        periods form the peak. The range is the part of the peak above this
        background.

        **Method:**

        1. Put the counts on a regular grid of lag steps (the most common step
           between the bins, for example 0.05 s); a step without lags counts 0.
        2. Smooth the counts with a centred moving mean of ``smooth_seconds``.
        3. Background: the median of the smoothed counts.
        4. Walk out from the peak bin (``peakbins[0]``) to both sides while the
           smoothed counts are above ``background + peak_fraction * (height -
           background)``, where ``height`` is the smoothed count at the peak.
        5. Below half of the height, the walk also stops where the smoothed
           counts rise again (a valley between the peak and another
           accumulation, for example at the edge of the search window).

        The earlier method stopped at the first bin with a small slope. At the
        flat top of a peak that is one bin from the peak, so the range was much
        too narrow.

        Parameters
        ----------
        histogram_results : pd.DataFrame
            Histogram bin data with required columns:

            - 'BIN_START_INCL' : bin boundaries (inclusive), in seconds
            - 'COUNTS' : bin counts
        peakbins : array-like
            Peak bin values where peakbins[0] is the primary peak lag (seconds)
        peak_fraction : float
            Share of the peak height above the background where the range ends
            (0-1). Lower values give a wider range. Default: 0.1
        smooth_seconds : float
            Width of the moving mean in seconds. It is rounded to an odd number
            of lag steps, at least 1. Default: 0.25
        **legacy
            Only accepted to reject ``gradient_threshold`` with a message.

        Returns
        -------
        min_lag : float
            Lower end of the peak range (seconds)
        max_lag : float
            Upper end of the peak range (seconds)

        Notes
        -----
        Can be called as TimeLagAnalysis.detect_peak_range(...), without an
        instance. If the peak does not stand above the background, the range is
        the peak bin.
        """
        _reject_legacy_params(legacy)
        if not 0 <= peak_fraction < 1:
            raise ValueError(f"peak_fraction must be from 0 to below 1, got {peak_fraction}")
        bins = np.asarray(histogram_results['BIN_START_INCL'].values, dtype=float)
        counts = np.asarray(histogram_results['COUNTS'].values, dtype=float)
        order = np.argsort(bins)
        bins, counts = bins[order], counts[order]

        # Regular grid: the most common step between bins (gaps are multiples of it)
        diffs = np.round(np.diff(bins), 6)
        diffs = diffs[diffs > 0]
        step = float(pd.Series(diffs).mode().min()) if len(diffs) else 1.0
        pos = np.round((bins - bins[0]) / step).astype(int)
        grid_counts = np.zeros(pos.max() + 1)
        np.add.at(grid_counts, pos, counts)

        n = max(1, int(round(smooth_seconds / step)))
        n += (n % 2 == 0)  # centred window
        smoothed = (pd.Series(grid_counts).rolling(n, center=True, min_periods=1).mean()
                    .to_numpy())

        peak_pos = pos[np.argmin(np.abs(bins - peakbins[0]))]
        background = float(np.median(smoothed))
        height = smoothed[peak_pos]
        if height <= background:
            return bins[0] + peak_pos * step, bins[0] + peak_pos * step
        level = background + peak_fraction * (height - background)
        half = background + 0.5 * (height - background)

        def walk(direction):
            i = peak_pos
            while 0 <= i + direction < len(smoothed):
                nxt = smoothed[i + direction]
                if nxt <= level or (smoothed[i] < half and nxt > smoothed[i]):
                    break
                i += direction
            return i

        def lag(i):
            return round(float(bins[0] + i * step), 6)

        return lag(walk(-1)), lag(walk(1))

    def analyze_gas(self, gas=None, column=None):
        r"""
        Analyze time lags for a specific gas species.

        Performs complete lag analysis workflow:

        1. Extracts the time lag series (the gas's \*_TLAG_ACTUAL column, or *column*)
        2. Creates histogram using unique value binning
        3. Excludes specified fringe bins (non-physical accumulations)
        4. Filters histogram to display range (histogram_start_seconds to
           histogram_end_seconds),
           skipping the filter with a warning if it would keep fewer than two bins
        5. Detects peak lag using histogram maximum
        6. Finds the peak range: where the smoothed histogram stands above its
           background (:meth:`detect_peak_range`)
        7. Adjusts range for EddyPro's discrete 0.05s steps

        Results are cached internally to avoid recomputation on repeated calls.

        Parameters
        ----------
        gas : str, optional
            Gas name, analysed from the column '{gas}_TLAG_ACTUAL' of the EddyPro
            FLUXNET output (e.g. 'CO2', 'H2O'). Case-sensitive.
        column : optional
            Label of any column holding time lags in seconds, one value per
            averaging period, e.g. 'co2_time_lag' from the EddyPro full output.
            Pass either *gas* or *column*.

        Returns
        -------
        dict
            Complete analysis results with keys:
            - 'gas' : str – Gas name, or the column label if *column* was given
            - 'series' : pd.Series – Full time lag series for gas
            - 'histogram_results' : pd.DataFrame – Histogram bins, counts
            - 'peakbins' : array – Peak bin values from Histogram class
            - 'peak' : float – Primary peak lag value (seconds)
            - 'peak_min', 'peak_max' : float – Detected peak range boundaries
            - 'eddypro_min', 'eddypro_max' : float – EddyPro-adjusted boundaries
            - 'first_date', 'last_date' : date – Data time span

        Raises
        ------
        ValueError
            If not exactly one of *gas* and *column* is given, if the lag column
            is not found in the input dataframe, or if
            the lag values hold fewer than two distinct values. The peak range
            needs at least two histogram bins, one per distinct value.

        Notes
        -----
        Results are cached in self._analysis_cache. Subsequent calls with same gas
        return cached result without recomputation.
        """
        key = (gas, column)
        if key in self._analysis_cache:
            return self._analysis_cache[key]

        gascol = self._lag_column(gas, column)
        series = self.df[gascol].copy()

        # The peak range is found from the gradient across bins, which needs at
        # least two bins. method='uniques' yields one bin per distinct lag.
        n_uniques = int(series.dropna().nunique())
        if n_uniques < 2:
            raise ValueError(f"Cannot analyze {gascol}: found {n_uniques} distinct lag "
                             f"value(s), at least 2 are needed")

        # Fringe trimming removes a fixed number of bins from each end, so for a
        # lag column with few distinct values the default [5, 10] would leave
        # fewer than the two bins the peak range needs. Keep all bins in that
        # case, and say so: the peak may then sit on a fringe accumulation.
        n_bins = n_uniques
        ignore_fringe_bins = self.ignore_fringe_bins
        if ignore_fringe_bins and n_bins - sum(ignore_fringe_bins[:2]) < 2:
            warn(f"{gascol}: ignore_fringe_bins={ignore_fringe_bins} would leave fewer than "
                 f"2 of the {n_bins} histogram bins ({n_uniques} distinct lag values); keeping "
                 f"all bins, fringe accumulations are therefore included.")
            ignore_fringe_bins = None

        # Create histogram using Histogram class
        hist = Histogram(
            series=series,
            method='uniques',
            ignore_fringe_bins=ignore_fringe_bins
        )
        results = hist.results
        peakbins = hist.peakbins

        # Filter histogram bins to display range. The range is given in lag
        # seconds, so it can keep fewer than the two bins the peak range needs
        # (none if no measured lag falls into it). Keep all bins in that case,
        # and say so, as for the fringe trimming above.
        locs = ((results['BIN_START_INCL'] >= self.histogram_start_seconds) &
                (results['BIN_START_INCL'] <= self.histogram_end_seconds))
        n_in_range = int(locs.sum())
        if n_in_range >= 2:
            results = results[locs].copy()
        else:
            warn(f"{gascol}: histogram_start_seconds={self.histogram_start_seconds} to "
                 f"histogram_end_seconds={self.histogram_end_seconds} (both in seconds) "
                 f"would keep {n_in_range} of the {len(results)} histogram bins, but at "
                 f"least 2 are needed. Keeping all bins, so the analysis covers the full "
                 f"lag range.")
            results = results.copy()

        # Detect peak and ranges
        peak = peakbins[0]
        peak_min, peak_max = self.detect_peak_range(
            results, peakbins, peak_fraction=self.peak_fraction,
            smooth_seconds=self.smooth_seconds)
        eddypro_min, eddypro_max = self.adjust_range_for_eddypro(
            peak_min, peak_max, step=0.05
        )

        analysis = {
            'gas': gas if column is None else column,
            'series': series,
            'histogram_results': results,
            'peakbins': peakbins,
            'peak': peak,
            'peak_min': peak_min,
            'peak_max': peak_max,
            'eddypro_min': eddypro_min,
            'eddypro_max': eddypro_max,
            'first_date': self.df.index[0].date(),
            'last_date': self.df.index[-1].date(),
        }

        self._analysis_cache[key] = analysis
        return analysis

    @_styled
    def plot_gas(self, gas=None, outdir=None, figsize=(18, 9), show=True, fig=None,
                 column=None):
        """
        Create comprehensive visualization of time lag analysis for a gas species.

        Generates a 4-panel figure showing overview and zoomed perspectives:

        **Layout (2x2 grid):**
        - Top-left: Overview histogram with all lag bins and detection ranges
        - Top-right: Zoomed histogram centered on detected peak
        - Bottom-left: Time series of all lag observations over study period
        - Bottom-right: Zoomed time series around detected peak range

        **Overlays (all panels):**
        - Black line: Detected peak lag value
        - Teal shaded region + boundaries: Detected peak range (gradient-based)
        - Orange dashed lines + shaded region: EddyPro-adjusted input range
        - Purple dashed lines: Reference acceptable lag window

        **Legend** (overview histogram only):
        Shows peak value, detected range, EddyPro input range, and reference window.

        Automatically calls self.analyze_gas() if needed, using cached results if available.

        Parameters
        ----------
        gas : str, optional
            Gas name (e.g., 'CO2', 'H2O'), as in :meth:`analyze_gas`.
        outdir : str, optional
            Output directory for saving figure. If provided, saves as
            '{outdir}/02_{column}_{first_date}_{last_date}.png' at 150 dpi,
            where column is the analysed lag column.
            If None, figure not saved. Default: None
        figsize : tuple
            Figure size as (width, height) in inches. Default: (18, 9)
        show : bool
            If True, calls fig.show() to display the figure. If False, figure
            is created but not displayed (useful for batch processing).
            Default: True
        fig : matplotlib.figure.Figure, optional
            Existing figure to draw into (cleared first). When provided, the
            4-panel layout is built on it instead of a new pyplot figure — this
            is how the desktop GUI embeds the plot in its own canvas. The
            `figsize` argument is then ignored. Default: None (new figure).
        column : optional
            Label of any lag column in seconds, as in :meth:`analyze_gas`.
            Pass either *gas* or *column*.

        Returns
        -------
        fig : matplotlib.figure.Figure
            The created (or supplied) figure object. Can be further modified or saved.

        Raises
        ------
        ValueError
            If gas analysis fails (e.g., column not found). Raised from
            ``analyze_gas()``. Only ``plot_all_gases()`` catches it.

        Notes
        -----
        Figure styling is applied for the duration of this call only, via
        :data:`_PLOT_STYLE`. Colors and fonts are consistent across this module's
        plots and leave the caller's matplotlib settings untouched.

        Examples
        --------
        Create and save visualization for CO2::

            analysis = TimeLagAnalysis(df)
            fig = analysis.plot_gas('CO2', outdir='output/', show=False)

        Create multiple gas plots in batch::

            for gas in ['CO2', 'H2O']:
                analysis.plot_gas(gas, outdir='output/', show=False)
        """
        analysis = self.analyze_gas(gas, column=column)

        series = analysis['series']
        results = analysis['histogram_results']
        peak = analysis['peak']
        peak_min = analysis['peak_min']
        peak_max = analysis['peak_max']
        eddypro_min = analysis['eddypro_min']
        eddypro_max = analysis['eddypro_max']
        first_date = analysis['first_date']
        last_date = analysis['last_date']
        gascol = self._lag_column(gas, column)

        hist_bins = results['BIN_START_INCL'].copy()
        hist_counts = results['COUNTS'].copy()
        bin_width = 0.05
        # Overview time series spans the histogram range. analyze_gas keeps all
        # bins when that range holds fewer than two, so then span the bins.
        if (hist_bins.min() >= self.histogram_start_seconds
                and hist_bins.max() <= self.histogram_end_seconds):
            lag_lo, lag_hi = self.histogram_start_seconds, self.histogram_end_seconds
        else:
            lag_lo, lag_hi = hist_bins.min(), hist_bins.max() + bin_width
        bar_args = dict(width=bin_width, align='edge')
        zoom_min = peak - self.zoom_margin[0]
        zoom_max = peak + self.zoom_margin[1]

        # Auto-detect optimal number of ticks based on display ranges
        # Histogram x-axis (lag bins)
        overview_range = self.histogram_end_seconds - self.histogram_start_seconds + bin_width
        overview_nbins_x = max(10, int(overview_range / bin_width))
        overview_nbins_x = self._check_tick_overlap(overview_nbins_x, overview_range, 'numeric')

        zoom_range = zoom_max - zoom_min
        zoom_nbins_x = max(10, int(zoom_range / bin_width))
        zoom_nbins_x = self._check_tick_overlap(zoom_nbins_x, zoom_range, 'numeric')

        # Histogram y-axis (counts)
        max_count = hist_counts.max()
        overview_nbins_y = max(5, int(max_count / max(1, max_count // 5)))
        overview_nbins_y = self._check_tick_overlap(overview_nbins_y, max_count, 'count')

        # Time series y-axis (lag range)
        overview_lag_range = lag_hi - lag_lo
        overview_nbins_y_ts = max(5, int(overview_lag_range / 0.5))
        overview_nbins_y_ts = self._check_tick_overlap(overview_nbins_y_ts, overview_lag_range, 'numeric')

        zoom_lag_range = zoom_max - zoom_min
        zoom_nbins_y_ts = max(5, int(zoom_lag_range / 0.25))
        zoom_nbins_y_ts = self._check_tick_overlap(zoom_nbins_y_ts, zoom_lag_range, 'numeric')

        time_range_days = (series.index[-1] - series.index[0]).days

        # Create figure and layout. A caller (e.g. the GUI) can pass its own
        # figure to embed the plot; otherwise build a standalone pyplot figure.
        if fig is None:
            fig = plt.figure(facecolor='#f8f9fa', figsize=figsize)
        else:
            fig.clear()
            fig.set_facecolor('#f8f9fa')

        # Time series x-axis: short date labels (ConciseDateFormatter), as many as
        # fit in one of the two panel columns of the figure
        panel_inches = fig.get_size_inches()[0] * 0.4
        nbins_x_ts = self._check_tick_overlap(12, time_range_days, 'count',
                                              axis_width_inches=panel_inches)

        # Header band
        fig.text(0.5, 0.97, f"Time Lag Analysis  ·  {gascol}",
                 ha='center', va='top', fontsize=18, fontweight='bold', color='#212529')
        fig.text(0.5, 0.935, f"{first_date}  –  {last_date}",
                 ha='center', va='top', fontsize=11, color='#6c757d')

        gs = gridspec.GridSpec(
            2, 2, figure=fig,
            left=0.06, right=0.97, top=0.89, bottom=0.07,
            hspace=0.32, wspace=0.22
        )
        ax = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[1, 0])
        ax_z = fig.add_subplot(gs[0, 1])
        ax2_z = fig.add_subplot(gs[1, 1])

        # Helper function to add range markers
        # Note: Lines mark inclusive range:
        # - peak_min at left edge (bin start)
        # - peak_max at right edge (bin start + bin width)
        def _add_range_markers(a, orient='v'):
            vline = a.axvline if orient == 'v' else a.axhline
            vspan = a.axvspan if orient == 'v' else a.axhspan
            vline(peak_min, color='#17a2b8', linewidth=2.0, alpha=0.85, zorder=4)
            vline(peak_max + bin_width, color='#17a2b8', linewidth=2.0, alpha=0.85, zorder=4)
            vspan(peak_min, peak_max + bin_width, alpha=0.12, color='#17a2b8', zorder=2)
            vline(eddypro_min, color='#fd7e14', linestyle=':', linewidth=2.0, alpha=0.8, zorder=3)
            vline(eddypro_max + bin_width, color='#fd7e14', linestyle=':', linewidth=2.0, alpha=0.8, zorder=3)
            vspan(eddypro_min, eddypro_max + bin_width, alpha=0.07, color='#fd7e14', zorder=1)
            vline(self.lag_window_min, color='#6f42c1', linestyle='--', linewidth=1.4, alpha=0.6, zorder=3)
            vline(self.lag_window_max + bin_width, color='#6f42c1', linestyle='--', linewidth=1.4, alpha=0.6, zorder=3)

        # Overview histogram (top-left)
        # Draw histogram bars, highlighting peak bin
        peak_bin_idx = np.where(hist_bins == peak)[0][0] if peak in hist_bins.to_numpy() else 0
        colors = ['#212529' if idx == peak_bin_idx else '#6c757d' for idx in range(len(hist_bins))]
        ax.bar(x=hist_bins, height=hist_counts, color=colors, zorder=90, **bar_args)
        _add_range_markers(ax, orient='v')

        legend_handles = [
            Patch(facecolor='#212529', label=f'Peak: {peak:.2f}s'),
            Patch(facecolor='#17a2b8', alpha=0.4, label=f'Detected: {peak_min:.2f}–{peak_max:.2f}s'),
            Patch(facecolor='#fd7e14', alpha=0.35, label=f'EddyPro: {eddypro_min:.2f}–{eddypro_max:.2f}s'),
            Line2D([0], [0], color='#6f42c1', linewidth=1.4, linestyle='--',
                   label=f'Window: {self.lag_window_min:.2f}–{self.lag_window_max:.2f}s'),
        ]
        legend = ax.legend(handles=legend_handles, loc='upper right', frameon=True, fancybox=False)
        legend.get_frame().set_linewidth(0.8)

        default_format(ax=ax, ax_xlabel_txt="Lag (s)", ax_ylabel_txt="Counts")
        ax.set_title("Overview — Histogram")
        ax.locator_params(axis='x', nbins=overview_nbins_x)
        ax.locator_params(axis='y', nbins=overview_nbins_y)
        ax.tick_params(axis='both', direction='out', top=False, right=False)
        ax.minorticks_off()

        # Overview time series (bottom-left)
        ax2.plot(series.index, series, alpha=0.55, c='#0d6efd', marker='.', ms=3.5, ls='none')
        _add_range_markers(ax2, orient='h')

        default_format(ax=ax2, ax_xlabel_txt="Date", ax_ylabel_txt="Lag (s)")
        ax2.set_title("Overview — Time Series")
        ax2.set_ylim([lag_lo, lag_hi])
        _date_axis(ax2, nbins_x_ts)
        ax2.locator_params(axis='y', nbins=overview_nbins_y_ts)
        ax2.tick_params(axis='both', direction='out', top=False, right=False)
        ax2.minorticks_off()

        # Zoomed histogram (top-right)
        colors = ['#212529' if idx == peak_bin_idx else '#6c757d' for idx in range(len(hist_bins))]
        ax_z.bar(x=hist_bins, height=hist_counts, color=colors, zorder=90, **bar_args)
        _add_range_markers(ax_z, orient='v')

        default_format(ax=ax_z, ax_xlabel_txt="Lag (s)", ax_ylabel_txt="Counts")
        ax_z.set_title(f"Zoom [{self.zoom_margin[0]}s, +{self.zoom_margin[1]}s] — Histogram")
        ax_z.set_xlim(zoom_min, zoom_max)
        ax_z.locator_params(axis='x', nbins=zoom_nbins_x)
        ax_z.locator_params(axis='y', nbins=overview_nbins_y)
        ax_z.tick_params(axis='both', direction='out', top=False, right=False)
        ax_z.minorticks_off()

        # Zoomed time series (bottom-right)
        ax2_z.plot(series.index, series, alpha=0.55, c='#0d6efd', marker='.', ms=3.5, ls='none')
        _add_range_markers(ax2_z, orient='h')

        default_format(ax=ax2_z, ax_xlabel_txt="Date", ax_ylabel_txt="Lag (s)")
        ax2_z.set_title(f"Zoom [{self.zoom_margin[0]}s, +{self.zoom_margin[1]}s] — Time Series")
        ax2_z.set_ylim(zoom_min, zoom_max)
        _date_axis(ax2_z, nbins_x_ts)
        ax2_z.locator_params(axis='y', nbins=zoom_nbins_y_ts)
        ax2_z.tick_params(axis='both', direction='out', top=False, right=False)
        ax2_z.minorticks_off()

        if outdir:
            outfile = f"{outdir}/02_{gascol}_{first_date}_{last_date}.png"
            fig.savefig(outfile, dpi=150, bbox_inches='tight')
            info(f"Saved: {outfile}")

        if show:
            fig.show()

        return fig

    def analyze_all_gases(self, gases=None):
        r"""
        Analyze multiple gas species in batch mode.

        Automatically detects all available gases (based on \*_TLAG_ACTUAL column names)
        if not explicitly specified. Calls analyze_gas() for each gas and returns
        consolidated results. Errors in individual gas analyses are caught and reported
        without interrupting the batch process.

        Parameters
        ----------
        gases : list, optional
            Explicit list of gas names to analyze (e.g., ['CO2', 'H2O']).
            Names must match column prefixes in data (case-sensitive).
            If None, automatically detects all gases from available TLAG_ACTUAL columns.
            Default: None (auto-detect)

        Returns
        -------
        dict
            Analysis results keyed by gas name. Each key maps to the dict returned
            by analyze_gas(). If a gas fails to analyze, it is excluded from results
            and a warning message is printed.

        Examples
        --------
        Auto-detect all available gases::

            all_results = analysis.analyze_all_gases()

        Analyze specific gases only::

            results = analysis.analyze_all_gases(gases=['CO2', 'H2O'])

        Notes
        -----
        Failed analyses (e.g., missing columns) print warnings but do not raise
        exceptions. This allows batch processing to continue even if some gases
        cannot be analyzed.
        """
        if gases is None:
            gases = sorted(set(
                self._extract_gas_from_column(c) for c in self.tlag_actual_cols
            ))

        results = {}
        for gas in gases:
            try:
                results[gas] = self.analyze_gas(gas)
            except ValueError as e:
                warn(f"Could not analyze {gas}: {e}")

        return results

    def plot_all_gases(self, gases=None, outdir=None, figsize=(18, 9), show=True):
        """
        Create and optionally save visualizations for multiple gas species.

        Calls plot_gas() for each specified or auto-detected gas. Results in one
        4-panel figure per gas. All parameters are passed through to plot_gas().
        Errors in individual plots are caught and reported without interrupting
        the batch process.

        Parameters
        ----------
        gases : list, optional
            Explicit list of gas names to plot (e.g., ['CO2', 'H2O']).
            Names must match column prefixes in data (case-sensitive).
            If None, automatically detects all gases from available TLAG_ACTUAL columns.
            Default: None (auto-detect)
        outdir : str, optional
            Output directory for saving figures. Each figure saved as
            '{outdir}/02_{gas}_TLAG_ACTUAL_{first_date}_{last_date}.png' at 150 dpi.
            If None, figures not saved (only displayed if show=True).
            Default: None
        figsize : tuple
            Figure size as (width, height) in inches. Applied to all plots.
            Default: (18, 9)
        show : bool
            If True, each figure is displayed via fig.show(). Useful for interactive
            analysis. If False, figures created but not displayed (for batch processing).
            Default: True

        Returns
        -------
        dict
            Matplotlib figure objects keyed by gas name. Each value is the Figure
            returned by plot_gas(). If a gas fails to plot, it is excluded from
            results and a warning message is printed.

        Examples
        --------
        Plot all detected gases and save to output directory::

            figs = analysis.plot_all_gases(outdir='output/')

        Plot specific gases without displaying::

            figs = analysis.plot_all_gases(
                gases=['CO2', 'H2O'],
                outdir='output/',
                show=False
            )

        Notes
        -----
        If outdir is provided, creates figures even if show=False. This is useful
        for batch processing without blocking on figure display.

        Failed plots (e.g., missing columns) print warnings but do not raise
        exceptions, allowing batch processing to continue.
        """
        if gases is None:
            gases = sorted(set(
                self._extract_gas_from_column(c) for c in self.tlag_actual_cols
            ))

        figs = {}
        for gas in gases:
            try:
                figs[gas] = self.plot_gas(gas, outdir=outdir, figsize=figsize, show=show)
            except ValueError as e:
                warn(f"Could not plot {gas}: {e}")

        return figs
