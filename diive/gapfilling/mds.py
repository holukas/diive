"""
GAP-FILLING: MARGINAL DISTRIBUTION SAMPLING
============================================

Statistical gap-filling using meteorological similarity. No training required.

Port of the ONEFlux marginal-distribution-sampling gap-filler: the 6-stage
expanding-window cascade, the >=2-sample acceptance rule, the 1/2/3 quality
collapse and the arithmetic all follow ONEFlux's C ``gf_mds``
(``oneflux_steps/common/common.c``). Three modes: ``'diive'`` (default) adds
the Vekuri et al. (2023) symmetric mean to ONEFlux's rules, ``'oneflux'``
reproduces ONEFlux and ``'reddyproc'`` REddyProc's ``sMDSGapFill``. The cascade itself lives in
:mod:`diive.gapfilling.similarity` (shared with the NEE uncertainty of the
daytime ONEFlux partitioning); this module wraps it as a gap-filler.

The public gap-fill **flag** (``FLAG_..._gfMDS_ISFILLED``) is *granular*: it
encodes ``method * 1000 + time_window`` (0 = measured), so both the driver
method (1 = SWIN+TA+VPD, 2 = SWIN only, 3 = diurnal cycle) and the window are
recoverable. The faithful ONEFlux 1/2/3 quality is kept alongside in
``.PREDICTIONS_QUALITY``.

References:
    Reichstein et al. (2005). On the separation of net ecosystem exchange into
        assimilation and ecosystem respiration. Global Change Biology, 11(9),
        1424-1439. https://doi.org/10.1111/j.1365-2486.2005.001002.x
    Vekuri et al. (2023). A widely-used eddy covariance gap-filling method
        creates systematic bias in carbon balance estimates. Scientific Reports,
        13(1), 1720. https://doi.org/10.1038/s41598-023-28827-2

Part of the diive library: https://github.com/holukas/diive
"""

# Third-party code: this module contains code ported from
# - ONEFlux 1.3.7 (Copyright (c) 2014-2018, The Regents of the University of
#   California, through Lawrence Berkeley National Laboratory, BSD-3-Clause-LBNL).
# The license texts are in NOTICE.md in the diive repository.

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas import DataFrame

import diive.core.plotting.styles.LightTheme as theme
from diive.core.ml.results import GapFillingResult
from diive.core.plotting.plotfuncs import default_format, default_legend
from diive.core.plotting.plotfuncs import nice_date_ticks
from diive.core.plotting.styles.LightTheme import colorwheel_36_blackfirst, generate_plot_marker_list
from diive.core.utils.console import console as _console, info, rule
from diive.gapfilling.longgaps import oneflux_long_gap_mask
from diive.gapfilling.scores import prediction_scores
from diive.gapfilling.similarity import (
    METHOD_ALL, METHOD_SWIN, METHOD_MDC,
    mds_gapfill_cascade, mds_quality_from,
)

#: Human names for the ONEFlux MDS driver methods.
_METHOD_NAMES = {
    METHOD_ALL: 'SWIN, TA, VPD',
    METHOD_SWIN: 'SWIN only',
    METHOD_MDC: 'diurnal cycle',
}


def mds_quality_description(flag: int) -> str:
    """Human description of a granular MDS gap-fill flag value.

    ``0`` = measured. A filled value encodes ``method * 1000 + time_window``
    (see :func:`diive.gapfilling.similarity.mds_granular_flag`): the method
    (1 = SWIN+TA+VPD, 2 = SWIN only, 3 = diurnal cycle) and the ONEFlux
    ``time_window`` in days, plus the collapsed 1/2/3 quality.
    """
    f = int(flag)
    if f == 0:
        return 'measured'
    method, tw = f // 1000, f % 1000
    name = _METHOD_NAMES.get(method, f'method {method}')
    # 999 is the flag's cap for windows of 999 days or more.
    days = '999+' if tw == 999 else str(tw)
    return f'{name}: {days} d window (quality {mds_quality_from(method, tw)})'


def _infer_nperday(index: pd.DatetimeIndex) -> int:
    """Records per day from a regular datetime index (48 for half-hourly)."""
    deltas = index.to_series().diff().dropna()
    if deltas.empty:
        raise ValueError("MDS needs at least two timestamps to infer the time resolution.")
    secs = deltas.median().total_seconds()
    if secs <= 0:
        raise ValueError("MDS needs a strictly increasing, regular datetime index.")
    return int(round(86400.0 / secs))


def _regular_grid(df: DataFrame, verbose: int = 1) -> DataFrame:
    """Return *df* on a regular time grid, or *df* itself if its index has a freq.

    The MDS windows count records by position, so a missing timestamp would
    stretch a window over more days than intended. Missing timestamps are
    added as empty (NaN) records. Records that are not on the grid are removed
    with a warning that gives their number. *df* itself is not changed.
    """
    if getattr(df.index, 'freq', None) is not None:
        return df
    from diive.core.times.times import DetectFrequency, continuous_timestamp_freq
    try:
        freq = DetectFrequency(df.index).get()
    except Exception as e:
        raise ValueError(
            "FluxMDS cannot detect the time resolution of the input data, and MDS "
            "needs a regular timestamp index. Check the timestamp index (sorted, no "
            "duplicates, mostly one time step), or set the time step yourself, for "
            "example df = df.asfreq('30min')."
        ) from e
    regular = continuous_timestamp_freq(data=df, freq=freq)
    n_added = int((~regular.index.isin(df.index)).sum())
    if n_added:
        info(f"Added {n_added} missing timestamps as empty records "
             f"(regular {freq} time grid)", verbose=verbose)
    return regular


MDS_MODES = ('diive', 'oneflux', 'reddyproc')

# Vekuri et al. (2023) apply the symmetric mean to daytime data only and count
# SWR >= 20 W m-2 as daytime. REddyProc's Vekuri23 uses 10 W m-2 instead.
_SYM_MEAN_NIGHT_SWIN = 20.0


class _MdsGapFillingBase:
    """Shared implementation behind :class:`FluxMDS`.

    Delegates the algorithm to the single shared cascade in
    :mod:`diive.gapfilling.similarity`.
    """

    gfsuffix = '_gfMDS'

    def __init__(self,
                 df: DataFrame,
                 flux: str,
                 swin: str,
                 ta: str,
                 vpd: str,
                 swin_tol: list = None,  # default [20, 50]
                 ta_tol: float = 2.5,
                 vpd_tol: float = 0.5,
                 avg_min_n_vals: int = 2,
                 mode: str = 'diive',
                 fill_marginal_gaps: bool = True,
                 fill_long_gaps: bool | None = None,
                 vpd_in_kpa: bool = True,
                 swin_qc: str = None,
                 ta_qc: str = None,
                 vpd_qc: str = None,
                 verbose: int = 1,
                 **legacy):
        """Gap-fill an ecosystem flux by marginal distribution sampling (MDS).

        Missing values are replaced by the average measured *flux* during
        meteorologically similar conditions, using ONEFlux's 6-stage
        expanding-window cascade.

        Args:
            df: DataFrame with *flux*, *swin*, *ta* and *vpd*, with a datetime
                index. MDS needs a regular index without missing timestamps,
                because its time windows count records. If ``df.index`` has no
                frequency set, the data are put on a regular grid at the
                detected time resolution: missing timestamps are added as
                empty (NaN) records and filled like other gaps. Records that
                are not on the grid are removed, with a warning that gives
                their number. The results are on this regular grid. *df*
                itself is not changed.
            flux: flux variable to gap-fill.
            swin: short-wave incoming radiation (W m-2).
            ta: air temperature (deg C).
            vpd: vapor pressure deficit. Unit set by *vpd_in_kpa*.
            swin_tol: SWIN tolerance clamp ``[min, max]`` in W m-2 (default
                ``[20, 50]``). Following ONEFlux, a record's SWIN tolerance is its
                own SWIN clamped into this range (grows with radiation).
            ta_tol: TA similarity tolerance (deg C, default 2.5).
            vpd_tol: VPD similarity tolerance (kPa, default 0.5 = ONEFlux 5 hPa).
            avg_min_n_vals: minimum similar samples to accept a fill. ONEFlux
                gap-filling uses 2 (default); larger values are stricter.
            mode: ``'diive'`` (default), ``'oneflux'`` or ``'reddyproc'``.
                All three use the same tolerances and order of methods.
                ``'oneflux'`` fills with the plain mean of the similar records
                and reproduces ONEFlux's ``gf_mds`` bit for bit. Use it when
                results must match ICOS or FLUXNET products, which are
                gap-filled with ONEFlux.
                ``'reddyproc'`` reproduces REddyProc 1.3.4 ``sMDSGapFill``
                (default method, plain mean): its look-up windows include
                both ends and stop at +/-70 days, its last diurnal-cycle
                windows are +/-7, 14, ..., 210 days, and every gap longer than
                60 days stays unfilled, whatever ``fill_marginal_gaps`` says.
                ``'diive'`` uses ONEFlux's windows. ``'diive'`` uses the
                symmetric mean of Vekuri et al. (2023) in the methods that
                match on SWIN (1 and 2): the similar records are split into
                those with less and those with more SWIN than the record being
                filled (records with equal SWIN count in both, as in ONEFlux's
                ``gf_mds``), and the fill is the mean of the two group means.
                This removes the bias from an uneven spread of SWIN within the
                tolerance. As in the paper, it applies to daytime records only
                (SWIN >= 20 W m-2); below that the plain mean is kept
                (REddyProc's ``Vekuri23`` uses 10 W m-2). At gaps, the SD, the
                sample count and the quality flags are the same in ``'diive'``
                and ``'oneflux'``.
                At measured records, ``'diive'`` leaves the record out of its
                own sample, so the scores are out-of-sample. ONEFlux keeps it,
                which with the symmetric mean would let the record echo
                itself.
            fill_marginal_gaps: if True (default), fill everything (ONEFlux
                ``gf_mds`` gap-filling behaviour). If False, leave leading/
                trailing gaps longer than 60 days unfilled (the ONEFlux
                ``uncert_via_gapFill`` ``longestMarginalgap`` guard).
            fill_long_gaps: if True, every gap MDS can fill stays filled. If
                False, long gaps filled with the poorest quality are set
                missing again, as ONEFlux does in its FLUXNET product since
                2025: the gap-filled value and its flag are NaN in the
                records of ``long_gap_mask_`` (see
                :func:`diive.gapfilling.longgaps.oneflux_long_gap_mask`). The
                default None means False for ``mode='oneflux'`` and True for
                ``'diive'`` and ``'reddyproc'``. ``get_gapfilled_target(full=True)``
                gives the series with the long gaps filled.
            vpd_in_kpa: if True (default), *vpd* is in kPa and *vpd_tol* applies
                directly. If False, *vpd* is in hPa and the kPa *vpd_tol* is
                converted to hPa (0.5 kPa -> 5 hPa, as in ONEFlux).
            swin_qc, ta_qc, vpd_qc: optional column in *df* with the QC flag of
                that driver, 0 = measured, above 0 = gap-filled: a diive
                ``FLAG_..._ISFILLED`` column or a FLUXNET ``*_F_QC`` column.
                Given together with a gap-filled driver column, MDS works as
                ONEFlux does for NEE (``nee_proc``): the record being filled
                compares against its own driver value, gap-filled or not, but
                only records whose flag is 0 serve as similar samples. A
                missing flag (NaN) does not exclude a record. Methods 1 (all
                drivers) and 2 (SWIN) are affected, the diurnal cycle is not.
                Each driver is handled on its own. Default: no QC, every
                record with a driver value is a candidate (ONEFlux
                ``energy_proc``, H and LE).
            verbose: verbosity level.

        Raises:
            KeyError: If a column named in the arguments is not in *df*.
            ValueError: If *mode* is not valid, or if ``df.index`` has no
                frequency set and its time resolution cannot be detected.
        """
        if 'sym_mean' in legacy:
            raise TypeError(
                "FluxMDS: 'sym_mean' was replaced by 'mode'. mode='diive' (default) "
                "uses the Vekuri (2023) symmetric mean, mode='oneflux' the plain mean.")
        if legacy:
            raise TypeError(f"FluxMDS.__init__() got an unexpected keyword argument "
                            f"'{next(iter(legacy))}'")
        if mode not in MDS_MODES:
            raise ValueError(f"mode must be one of {MDS_MODES}, got {mode!r}.")

        _required = {
            flux: 'flux (no unit restriction)',
            swin: 'SWIN - short-wave incoming radiation (W m-2)',
            ta: 'TA - air temperature (deg C)',
            vpd: 'VPD - vapor pressure deficit (kPa)',
        }
        _missing = [col for col in _required if col not in df.columns]
        if _missing:
            _msgs = [f"  '{col}': {_required[col]}" for col in _missing]
            raise KeyError(
                "Column(s) not found in df - MDS requires flux, SWIN (W m-2), TA (deg C), VPD (kPa):\n"
                + "\n".join(_msgs)
            )

        df = _regular_grid(df, verbose=verbose)

        _qc = {'swin': swin_qc, 'ta': ta_qc, 'vpd': vpd_qc}
        _qc = {k: c for k, c in _qc.items() if c is not None}
        _missing_qc = [c for c in _qc.values() if c not in df.columns]
        if _missing_qc:
            raise KeyError(f"Driver QC column(s) not found in df: {_missing_qc}")
        self._driver_qc = {k: df[c].to_numpy(dtype=float) for k, c in _qc.items()}
        self.swin_qc, self.ta_qc, self.vpd_qc = swin_qc, ta_qc, vpd_qc

        self._gapfilling_df = df[[flux, swin, ta, vpd]].copy()
        self.flux = flux
        self.swin = swin
        self.ta = ta
        self.vpd = vpd
        if not swin_tol:
            self.swin_tol = [20, 50]
        elif isinstance(swin_tol, list):
            self.swin_tol = swin_tol
        else:
            raise TypeError('swin_tol must be a list with two elements. (default: [20, 50])')
        self.ta_tol = ta_tol
        self.vpd_tol = vpd_tol
        self.avg_min_n_vals = avg_min_n_vals if avg_min_n_vals else 2
        self.mode = mode
        self.fill_marginal_gaps = fill_marginal_gaps
        self.fill_long_gaps = (mode != 'oneflux') if fill_long_gaps is None else bool(fill_long_gaps)
        #: Records in long gaps by the ONEFlux rule (True), after run(). Set
        #: missing in the results when fill_long_gaps is False.
        self.long_gap_mask_ = None
        self._full = None
        self.vpd_in_kpa = vpd_in_kpa
        self.verbose = verbose

        self._scores = dict()
        self.target_gapfilled = f"{self.flux}{self.gfsuffix}"
        self.target_gapfilled_flag = f"FLAG_{self.flux}{self.gfsuffix}_ISFILLED"

    # --- results access ------------------------------------------------------
    def get_gapfilled_target(self, full: bool = False):
        """Gap-filled target time series.

        Args:
            full: if True, the series before the long gaps are removed
                (``fill_long_gaps=False``). The same series when long gaps
                are filled.
        """
        if full and self._full is not None:
            return self._full[self.target_gapfilled].copy()
        return self.gapfilling_df_[self.target_gapfilled].copy()

    def get_flag(self, full: bool = False):
        """Gap-filling flag: 0 = observed, else granular (method*1000+window).

        Args:
            full: if True, the flag before the long gaps are removed, as in
                :meth:`get_gapfilled_target`.
        """
        if full and self._full is not None:
            return self._full[self.target_gapfilled_flag].copy()
        return self.gapfilling_df_[self.target_gapfilled_flag]

    def get_qc(self, full: bool = False) -> pd.Series:
        """QC of the gap-filled series as ONEFlux writes it (``NEE_..._QC``).

        0 = measured, 1 to 3 = MDS quality class of the fill (1 best), NaN =
        not filled. This is the QC ONEFlux uses to find long gaps
        (``long_gap_mask_``) and to select the REF u* scenario.

        Args:
            full: if True, the QC before the long gaps are removed, as in
                :meth:`get_gapfilled_target`. Else it is NaN where the
                gap-filled value was removed.
        """
        if self._full is None:
            raise Exception("Not available: call .run() first.")
        qc = self._full['.QC'].copy()
        if not full and not self.fill_long_gaps:
            qc[self.long_gap_mask_.to_numpy()] = np.nan
        qc.name = None
        return qc

    @property
    def result(self) -> DataFrame:
        """Primary result: full gap-filling DataFrame (target + flag columns)."""
        return self.gapfilling_df_

    @property
    def results(self) -> GapFillingResult:
        """Structured result after :meth:`run`."""
        if not self._scores:
            raise Exception("Results not available: call .run() first.")
        return GapFillingResult(
            gapfilled=self.get_gapfilled_target(),
            flag=self.get_flag(),
            scores=self._scores,
            gapfilling_df=self._gapfilling_df,
        )

    @property
    def gapfilled_(self) -> pd.Series:
        series = self.get_gapfilled_target()
        if not isinstance(series, pd.Series):
            raise Exception('No gap-filled data available.')
        return series

    @property
    def target_col(self) -> str:
        if not isinstance(self.flux, str):
            raise Exception('No name for gap-filled variable available.')
        return self.flux

    @property
    def gapfilling_df_(self) -> DataFrame:
        if not isinstance(self._gapfilling_df, DataFrame):
            raise Exception('No dataframe containing all data available.')
        return self._gapfilling_df

    @property
    def scores_(self) -> dict:
        if not self._scores:
            raise Exception('Not available: model scores for gap-filling.')
        return self._scores

    # --- run -----------------------------------------------------------------
    def run(self, progress_callback=None):
        """Execute the ONEFlux MDS cascade in the selected mode.

        Args:
            progress_callback: optional ``callable(filled, total, quality,
                n_filled, remaining)`` for a GUI progress bar (gap counts).
        """
        rule(f"MDS Gap-Filling: {self.flux}", verbose=self.verbose)

        df = self.gapfilling_df_
        index = df.index
        nperday = _infer_nperday(index)
        hr = (index.hour + index.minute / 60.0).to_numpy(dtype=float)

        def arr(col):
            a = df[col].to_numpy(dtype=float).copy()
            a[~np.isfinite(a)] = np.nan
            return a

        flux_arr = arr(self.flux)
        # vpd_tol is in kPa. For an hPa VPD column, scale the tolerance, not the
        # data: ONEFlux compares hPa differences with 5 hPa, and scaled data
        # can land on the other side of that boundary (5.154 and 0.154 hPa are
        # 5.0 apart, but 0.49999999999999994 kPa).
        vpd_arr = arr(self.vpd)
        vpd_tol = self.vpd_tol if self.vpd_in_kpa else self.vpd_tol * 10.0

        # Predict at every record (fill_all): gap predictions fill the gaps, and
        # predictions at measured records give the score (in-sample for
        # 'oneflux' and 'reddyproc', out-of-sample for 'diive', which leaves the
        # record out). Marginal gaps are filled unless disabled.
        _cb = None
        if progress_callback is not None:
            def _cb(gaps_filled, gaps_total, quality):  # -> GUI 5-arg signature
                progress_callback(gaps_filled, gaps_total or 1, quality, 0,
                                  (gaps_total or 0) - gaps_filled)

        res = mds_gapfill_cascade(
            flux_arr, arr(self.swin), arr(self.ta), vpd_arr, hr, nperday,
            min_samples=self.avg_min_n_vals,
            swin_tol=(self.swin_tol[0], self.swin_tol[1]),
            ta_tol=self.ta_tol, vpd_tol=vpd_tol,
            # nee_proc passes qc_gf_threshold 0: QC above 0 is not a sample,
            # a missing QC (-9999 there, NaN here) does not exclude
            sample_ok={k: ~(qc > 0) for k, qc in self._driver_qc.items()} or None,
            ddof=1, rules='reddyproc' if self.mode == 'reddyproc' else 'oneflux',
            sym_mean=self.mode == 'diive',
            sym_mean_night_swin=_SYM_MEAN_NIGHT_SWIN if self.mode == 'diive' else None,
            leave_one_out=self.mode == 'diive',
            fill_all=True,
            longest_marginal_gap=10 ** 9 if self.fill_marginal_gaps else 60,
            progress_callback=_cb,
        )

        predictions = res['filled']
        measured = np.isfinite(flux_arr)
        gap = ~measured

        df['.PREDICTIONS'] = predictions
        df['.PREDICTIONS_SD'] = res['sd']
        df['.PREDICTIONS_COUNTS'] = np.where(res['count'] > 0, res['count'], np.nan)
        df['.PREDICTIONS_METHOD'] = np.where(res['method'] > 0, res['method'], np.nan)
        df['.PREDICTIONS_TIMEWINDOW'] = np.where(res['method'] > 0, res['time_window'], np.nan)
        df['.PREDICTIONS_QUALITY'] = np.where(res['method'] > 0, res['quality'], np.nan)

        # Gap-filled series: measured kept, gaps filled where a prediction exists.
        df[self.target_gapfilled] = np.where(measured, flux_arr, predictions)

        # Flag: 0 = measured; granular at filled gaps; NaN at unfilled gaps.
        flag = np.where(measured, 0.0, np.nan)
        filled_gap = gap & np.isfinite(predictions)
        flag = np.where(filled_gap, res['flag'].astype(float), flag)
        df[self.target_gapfilled_flag] = flag

        # ONEFlux QC (0 measured, else the 1-3 quality, as nee_proc writes
        # it) and the long gaps ONEFlux removes from its FLUXNET product.
        qc = np.where(measured, 0.0, np.where(filled_gap, res['quality'], np.nan))
        self.long_gap_mask_ = oneflux_long_gap_mask(
            pd.Series(qc, index=index), records_per_day=nperday).rename('LONG_GAP')
        self._full = pd.DataFrame({self.target_gapfilled: df[self.target_gapfilled].to_numpy(),
                                   self.target_gapfilled_flag: flag, '.QC': qc}, index=index)
        if not self.fill_long_gaps:
            removed = self.long_gap_mask_.to_numpy()
            df.loc[removed, [self.target_gapfilled, self.target_gapfilled_flag]] = np.nan
            if removed.any():
                info(f"Removed {int(removed.sum())} gap-filled records in long gaps "
                     f"(ONEFlux FLUXNET product rule, fill_long_gaps=False)",
                     verbose=self.verbose)

        # Scores: predictions vs measured where both exist.
        score_mask = measured & np.isfinite(predictions)
        self._scores = prediction_scores(
            predictions=pd.Series(predictions[score_mask]),
            targets=pd.Series(flux_arr[score_mask]))
        # Mean faithful (1/2/3) quality across the gap predictions.
        q_gap = res['quality'][filled_gap]
        self._scores['mean_quality_flag_gap_predictions'] = (
            float(np.mean(q_gap)) if q_gap.size else float('nan'))

        info(f"MDS gap-filling done: {self.flux}", verbose=self.verbose)

    # --- diagnostics ---------------------------------------------------------
    def quality_breakdown(self) -> DataFrame:
        """Per-flag-level breakdown of the gap-filling flag.

        One row per flag value present (sorted): level 0 = measured, else the
        granular ``method*1000+window`` flag. Columns: ``level``, ``count``,
        ``pct`` (% of all records), ``description``.
        """
        flag = self.gapfilling_df_[self.target_gapfilled_flag]
        total = len(flag)
        counts = flag.dropna().astype(int).value_counts().sort_index()
        rows = [
            {'level': int(level), 'count': int(count),
             'pct': 100.0 * count / total if total else 0.0,
             'description': mds_quality_description(int(level))}
            for level, count in counts.items()
        ]
        return DataFrame(rows, columns=['level', 'count', 'pct', 'description'])

    def _flag_style(self, ix: int):
        """(colour, marker) for the ix-th sorted flag level (wraps the palette)."""
        colors = colorwheel_36_blackfirst()
        markers = generate_plot_marker_list()
        color = colors[35] if ix > (len(colors) - 1) else colors[ix]
        marker = markers[9] if ix > (len(markers) - 1) else markers[ix]
        return color, marker

    def plot_quality_timeseries(self, ax=None, legend: bool = True,
                                ax_labels_fontsize: int = None,
                                legend_textsize: int = None,
                                legend_ncol: int = None):
        """Gap-filled series over time, each point coloured + markered by its MDS
        flag level (0 = measured, else granular). Two-phase: ``ax=None`` builds a
        standalone figure; pass an ``ax`` to embed it. Returns the axes."""
        if ax_labels_fontsize is None:
            ax_labels_fontsize = theme.AX_LABELS_FONTSIZE_12
        if legend_textsize is None:
            legend_textsize = theme.FONTSIZE_TXT_LEGEND_SMALL_9
        if ax is None:
            fig = plt.figure(facecolor='white', figsize=(16, 5), dpi=100, layout='constrained')
            ax = fig.add_subplot(1, 1, 1)
        flag = self.gapfilling_df_[self.target_gapfilled_flag]
        levels = sorted(flag.dropna().unique())
        for ix, uf in enumerate(levels):
            data = self.gapfilling_df_.loc[flag == uf, :]
            n_vals = data[self.target_gapfilled].count()
            label = (f"measured ({self.flux})" if uf == 0
                     else f"{mds_quality_description(int(uf))}, mean +/- SD")
            color, marker = self._flag_style(ix)
            # Layer by quality tier so the best data is on top: measured (0) at the
            # very top, then quality 1 -> 2 -> 3; whiskers sit just under their
            # markers. (Draw order alone would bury measured under the looser fills.)
            tier = 0 if uf == 0 else mds_quality_from(int(uf) // 1000, int(uf) % 1000)
            zmark = 10 - tier
            # Smaller markers for measured so the dense observed series reads as
            # fine points on top rather than a heavy black layer.
            ms = 1.5 if uf == 0 else 5
            ax.plot(data.index, data[self.target_gapfilled],
                    label=f"{label} ({n_vals} values)", color=color, linestyle='none',
                    markeredgewidth=1, marker=marker, alpha=1, markersize=ms,
                    markeredgecolor=color, fillstyle='full', zorder=zmark)
            if uf > 0:
                ax.errorbar(data.index, data[self.target_gapfilled], data['.PREDICTIONS_SD'],
                            elinewidth=5, ecolor=color, alpha=.2, fmt='none', zorder=zmark - 0.5)
        default_format(ax=ax, ax_xlabel_txt='', ax_ylabel_txt=f"{self.flux}",
                       ax_labels_fontsize=ax_labels_fontsize)
        if legend:
            ncol = legend_ncol or max(2, min(10, -(-len(levels) // 6)))
            default_legend(ax=ax, textsize=legend_textsize, ncol=ncol,
                           loc='upper center', bbox_to_anchor=(0.5, -0.12))
        nice_date_ticks(ax=ax)
        return ax

    def showplot(self):
        """Display MDS gap-filling results with plots."""
        fig = plt.figure(facecolor='white', figsize=(16, 9), dpi=100, layout='constrained')
        gs = gridspec.GridSpec(3, 1, figure=fig)
        ax = fig.add_subplot(gs[0, 0])
        ax_flag = fig.add_subplot(gs[1, 0], sharex=ax)
        ax_counts = fig.add_subplot(gs[2, 0], sharex=ax)
        self.plot_quality_timeseries(ax=ax, legend=False)
        flag = self.gapfilling_df_[self.target_gapfilled_flag]
        for ix, uf in enumerate(sorted(flag.dropna().unique())):
            data = self.gapfilling_df_.loc[flag == uf, :]
            label = (f"measured ({self.flux})" if uf == 0
                     else f"{mds_quality_description(int(uf))}, mean +/- SD")
            n_vals = data[self.target_gapfilled].count()
            color, marker = self._flag_style(ix)
            if uf > 0:
                ax_counts.plot(data.index, data['.PREDICTIONS_COUNTS'],
                               label=f"{label} ({n_vals} values)", color=color, linestyle='none',
                               markeredgewidth=1, marker=marker, alpha=1, markersize=5,
                               markeredgecolor=color, fillstyle='full')
            ax_flag.plot(data.index, data[self.target_gapfilled_flag],
                         label=f"{label} ({n_vals} values)", color=color, linestyle='none',
                         markeredgewidth=1, marker=marker, alpha=1, markersize=5,
                         markeredgecolor=color, fillstyle='full')
        fig.suptitle(f"Variable {self.flux} gap-filled using MDS: {self.target_gapfilled}",
                     fontsize=theme.FIGHEADER_FONTSIZE)
        ax.tick_params(labelbottom=False)
        ax_flag.tick_params(labelbottom=False)
        default_format(ax=ax_flag, ax_ylabel_txt="flag value", ax_labels_fontsize=theme.AX_LABELS_FONTSIZE_12)
        default_format(ax=ax_counts, ax_ylabel_txt="number of values for mean",
                       ax_labels_fontsize=theme.AX_LABELS_FONTSIZE_12)
        default_legend(ax=ax_flag, textsize=theme.FONTSIZE_TXT_LEGEND_SMALL_9, ncol=2)
        nice_date_ticks(ax=ax_flag)
        nice_date_ticks(ax=ax_counts)
        fig.show()

    # --- reports -------------------------------------------------------------
    def report(self):
        """Print a comprehensive MDS gap-filling report."""
        potential_vals = len(self.gapfilling_df_.index)
        n_vals_before = self.gapfilling_df_[self.flux].count()
        n_vals_missing_before = self.gapfilling_df_[self.flux].isnull().sum()
        pct_missing_before = 100.0 * n_vals_missing_before / potential_vals

        n_vals_after = self.gapfilling_df_[self.target_gapfilled].count()
        n_vals_missing_after = self.gapfilling_df_[self.target_gapfilled].isnull().sum()
        pct_missing_after = 100.0 * n_vals_missing_after / potential_vals

        n_vals_filled = n_vals_missing_before - n_vals_missing_after
        pct_recovery = 100.0 * n_vals_filled / max(n_vals_missing_before, 1)

        mean_quality = self.gapfilling_df_['.PREDICTIONS_QUALITY'].mean()

        from rich.table import Table

        rule(f"MDS Gap-Filling Report: {self.flux}")
        _console.print(
            "  Reference: ONEFlux marginal distribution sampling "
            "(Reichstein 2005 / Vekuri 2023)\n"
            "\n"
            "  [bold]Algorithm:[/bold] 6-stage expanding-window similarity cascade\n"
            "    method 1 (SWIN+TA+VPD), 2 (SWIN only), 3 (diurnal cycle)\n"
            "    flag = method*1000 + window (days); quality 1-3 collapses the window"
        )

        rule("Parameters", min_level=2)
        _console.print(
            f"  Flux variable          {self.flux}\n"
            f"  SWIN tolerance         [{self.swin_tol[0]}, {self.swin_tol[1]}] W m-2\n"
            f"  TA tolerance           {self.ta_tol} deg C\n"
            f"  VPD tolerance          {self.vpd_tol} kPa\n"
            f"  Min samples for mean   {self.avg_min_n_vals}\n"
            f"  Mode                   {self.mode}\n"
            f"  Fill long gaps         {self.fill_long_gaps}"
        )

        rule("Data & Performance", min_level=2)
        _console.print(
            f"  Total records          {potential_vals:>12,d}\n"
            f"  Available before       {n_vals_before:>12,d}  ({100.0 * n_vals_before / potential_vals:.1f}%)\n"
            f"  Missing before         {n_vals_missing_before:>12,d}  ({pct_missing_before:.1f}%)\n"
            f"  Filled                 {n_vals_filled:>12,d}  ({pct_recovery:.1f}% of gaps)\n"
            f"  Remaining missing      {n_vals_missing_after:>12,d}  ({pct_missing_after:.1f}% of total)\n"
            f"  Final coverage         {n_vals_after:>12,d}  ({100.0 * n_vals_after / potential_vals:.1f}%)\n"
            f"  Mean quality (1-3)     {mean_quality:>12.3f}  (1 = tightest match)"
        )

        breakdown = self.quality_breakdown()
        filled = breakdown[breakdown['level'] > 0]
        if not filled.empty:
            rule("Quality Distribution", min_level=2)
            table = Table(show_header=True, header_style="bold cyan", box=None, padding=(0, 2))
            table.add_column("Flag", style="dim", no_wrap=True)
            table.add_column("Count", justify="right")
            table.add_column("  %", justify="right")
            table.add_column("Description")
            measured_row = breakdown[breakdown['level'] == 0]
            if not measured_row.empty:
                m = measured_row.iloc[0]
                table.add_row("0", f"{int(m['count']):,d}", f"{m['pct']:.1f}%", "measured")
            for _, row in filled.iterrows():
                table.add_row(str(int(row['level'])), f"{int(row['count']):,d}",
                              f"{row['pct']:.1f}%", row['description'])
            _console.print(table)

        self.report_scores()

    def report_scores(self):
        """Print model performance scores with interpretation."""
        rule("Model Performance Scores", min_level=2)
        if self._scores:
            for score, val in self._scores.items():
                score_display = score.replace('_', ' ').title()
                _console.print(f"  {score_display:<35} {val:.4f}")
        else:
            _console.print("  No scores available")
        _console.print(
            "\n  [dim]Flag = method*1000 + window; quality 1-3 collapses the window "
            "(1 = tightest match).[/dim]"
        )


class FluxMDS(_MdsGapFillingBase):
    """Gap-filling for ecosystem fluxes using Marginal Distribution Sampling (MDS).

    Fills missing flux data by matching meteorologically similar conditions
    (SWIN, TA, VPD) following ONEFlux's 6-stage expanding-window cascade
    (Reichstein 2005). The cascade is shared with the daytime-partitioning NEE
    uncertainty (:mod:`diive.gapfilling.similarity`).

    ``mode='diive'`` (default) fills with the symmetric mean of Vekuri et al.
    (2023) in the methods that match on SWIN, which removes a bias in the
    filled fluxes and the carbon balance. Validated against ``'oneflux'`` with
    synthetic truth and each site-year's real gaps at 8 forest sites from 68 N
    to 30 S (8-11 years each): the annual balance error fell at 6 sites, most
    in the north and the tropics (FI-Var +11.0 -> +2.5, FI-Hyy +8.1 -> +1.4,
    GF-Guy +68.2 -> +60.0 g C m-2 y-1), barely at two drylands (IL-Yat,
    AU-GWW), and rose slightly at the deciduous DE-Hai (-9.7 -> -12.8), where
    the daytime error is already negative. The RMSE changed by -0.4 to +0.5 %.
    Harness: ``diive-data/references/mds_vekuri_validation``.
    ``mode='oneflux'`` fills with the
    plain mean, as ONEFlux does (use it to compare with ICOS or FLUXNET
    products), and ``mode='reddyproc'`` follows REddyProc's
    ``sMDSGapFill``. See ``mode`` in ``__init__``.

    ``mode='oneflux'`` also removes long gaps by default, as the FLUXNET
    product of ONEFlux does since 2025: in runs of poorest-quality fills
    longer than 15 days, the fill is set missing again, except for 15 days
    next to the measured data (``fill_long_gaps``, ``long_gap_mask_``,
    :func:`diive.gapfilling.longgaps.oneflux_long_gap_mask`). ONEFlux's
    ``gf_mds`` and ``nee_proc`` fill these gaps: pass ``fill_long_gaps=True``
    to get their output.

    The time windows count records, so the data must be on a regular time
    grid. Data with missing timestamps (an index without a frequency) are put
    on the grid first, and the results are on that grid. See ``df`` in
    ``__init__``.

    Measured agreement (``mode='oneflux'``, ``fill_long_gaps=True``): compared
    with ONEFlux's ``gf_mds`` tool, compiled from
    the ONEFlux 1.3.7 C source and run on the same input with the settings of
    ONEFlux's pipeline (VPD in hPa, ``vpd_in_kpa=False``). Filled values, SDs,
    sample counts, methods and windows are bitwise identical in every gap and
    every measured record, and so are the annual sums: NEE and LE for CH-DAV
    2016 and 2019, NEE, H and LE for CH-LAE 2017-2019, each with the data's own
    gaps, extra gaps of 2-30 days, missing drivers, 60+ day gaps at both ends
    of the year, and hourly data (65 runs). Harness:
    ``diive-data/references/mds_parity_oneflux``. ONEFlux's own NEE
    gap-filling (``nee_proc``) passes gap-filled drivers with their QC flags:
    with the same drivers and ``swin_qc``/``ta_qc``/``vpd_qc``, FluxMDS matches
    it bitwise too (CH-DAV 2016/2019, CH-LAE 2017-2019). Without the QC
    columns, CH-LAE annual NEE differed by 3-10 gC m-2 (1-5 % of the gaps).

    Measured agreement (``mode='reddyproc'``): compared with REddyProc 1.3.4
    ``sMDSGapFill`` (default method) on the same input, every gap value agrees
    to 2e-13 (R sums the mean in long double) and the annual sums are equal:
    NEE and LE for CH-DAV 2016 and 2019, NEE, H and LE for CH-LAE 2017-2019,
    with the data's own gaps, extra gaps, missing drivers and gaps longer than
    60 days (46 runs). Harness: ``diive-data/references/mds_parity_reddyproc``.

    Examples:
        See examples/gapfilling/gapfill_mds.py for basic usage.
    """


# See examples/gapfilling/gapfill_mds.py for usage examples.
