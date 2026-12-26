"""
LEVEL 3.3: USTAR FILTERING
============================

Composable callables that flag low-turbulence periods using USTAR thresholds
and compute per-scenario QCFs.

Entry points:

* ``run_level33_constant_ustar`` — apply pre-determined constant threshold(s).
* ``run_level33_variable_ustar`` — apply time-varying (e.g. per-year, VUT)
  threshold Series, one per scenario.
* ``run_level33_ustar_detection`` — thresholds at percentiles, detected from
  the data (``detection_mode=``: ONEFlux, REddyProc, ...) or given
  (``thresholds=``), applied as CUT (constant) or VUT (per-year), selected
  with ``mode=``. ``reference=True`` adds the scenarios for the ONEFlux REF
  threshold.

Part of the diive library: https://github.com/holukas/diive
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from diive.core.utils.console import console as _console, info, rule
from diive.flux.postprocessingchain.container import FluxLevelData
from diive.flux.postprocessingchain.levels._qcf import finalize_level
from diive.flux.postprocessingchain.levels._rerun import (
    cascade_reset,
    record_added_columns,
)
from diive.flux.lowres.common import is_co2_flux, is_energy_flux
from diive.flux.lowres.ustarthreshold import (
    FlagMultipleConstantUstarThresholds,
    FlagMultipleVariableUstarThresholds,
)

if TYPE_CHECKING:
    from diive.flux.lowres.ustar_detection import UstarThresholdDetection


class UstarDetectionError(RuntimeError):
    """The u* threshold detection found no threshold for a percentile,
    usually because the data have too few valid nighttime records."""



def _swin_for_nighttime_only(data: FluxLevelData, nighttime_only: bool,
                             swin_col: str | None):
    """SW_IN series for nighttime-only u* filtering, or None when day and night are filtered."""
    if not nighttime_only:
        return None
    if not swin_col:
        raise ValueError("nighttime_only=True needs swin_col (incoming shortwave radiation).")
    if swin_col not in data.full_df.columns:
        raise ValueError(f"swin_col {swin_col!r} not found in data.full_df.")
    return data.full_df[swin_col].reindex(data.fpc_df.index)


def run_level33_constant_ustar(
        data: FluxLevelData,
        *,
        thresholds: list[float],
        threshold_labels: list[str] | None = None,
        nighttime_only: bool = False,
        swin_col: str | None = None,
        showplot: bool = True,
        verbose: bool = True,
) -> FluxLevelData:
    """
    Level-3.3: Flag low-turbulence periods using one or more constant USTAR thresholds.

    Requires Level-3.1 (``data.levels.flux_corrected_col``) and Level-3.2
    (``data.levels.filteredseries_level32_qcf``) to have been run.

    .. important::

        **Constant thresholds only.** This function accepts one or more fixed
        USTAR values.  The community standard since Papale et al. (2006) is to
        derive the threshold via a bootstrap analysis that accounts for
        inter-annual and seasonal variability.  Pass the percentiles of such
        an analysis (e.g. 16th, 50th, 84th, from REddyProc or a previous run)
        as ``thresholds`` here, or use :func:`run_level33_ustar_detection` to
        run the bootstrap in the chain.

        **USTAR filtering applies only to CO2, CH4, and N2O fluxes.**
        Do *not* apply it to energy fluxes (H, LE) — those are not subject
        to the USTAR-based turbulence screening described in FLUXNET/Swiss
        FluxNet protocols.

    Args:
        data: FluxLevelData after ``run_level32()``.
        thresholds: List of USTAR threshold values (m s-1), one per scenario.
            Typical values are the 16th, 50th, and 84th percentiles from a
            bootstrap USTAR threshold analysis (e.g. 0.10, 0.18, 0.25).
        threshold_labels: Short label for each threshold scenario.  These
            labels become dict keys in ``levels.level33_qcf`` and
            ``levels.filteredseries_level33_qcf``, and are embedded in all
            downstream column names.  Conventional names follow the pattern
            ``'CUT_16'``, ``'CUT_50'``, ``'CUT_84'`` (percentile of the
            bootstrap distribution), but any unique strings work.

            Optional — if omitted, labels default to ``['CUT_0', 'CUT_1', ...]``
            (positional index, **not** percentile). For percentile-based
            thresholds always pass explicit labels so the provenance is
            preserved in column names and result keys.
        nighttime_only: If True, only nighttime records (``swin_col`` below
            10 W m-2, or missing) are filtered, as REddyProc does by default.
            Defaults to False: day and night are filtered, as in ONEFlux.
        swin_col: Incoming shortwave radiation column (W m-2) in
            ``data.full_df``. Needed for ``nighttime_only``.
        showplot: Show diagnostic plots. Defaults to True.
        verbose: Print progress. Defaults to True.

    Returns:
        Updated FluxLevelData with ``levels.level33``, ``levels.level33_qcf``
        (dict keyed by scenario), and ``levels.filteredseries_level33_qcf``
        (dict keyed by scenario) populated.

        ``data.filteredseries`` is set to ``None`` after this call because
        there is no single unambiguous filtered series when multiple USTAR
        scenarios exist.  Always access per-scenario series explicitly::

            data.levels.filteredseries_level33_qcf['CUT_50']

    Note:
        **Level-3.2 is required** before calling this function — running
        USTAR filtering on outlier-contaminated data biases the threshold's
        effect: a spike at low USTAR can artificially suppress nighttime
        fluxes and inflate the apparent threshold. ``run_level33_*`` raises
        a ``RuntimeError`` if ``data.levels.level32_qcf`` is ``None``. If
        you have a deliberate reason to skip L3.2 (e.g. manual screening
        upstream), you would need to bypass the guard by constructing the
        downstream state yourself, which is intentionally awkward.

        **H and LE (energy fluxes):** USTAR filtering must not be applied
        to these variables.  To keep all records, pass
        ``thresholds=[0], threshold_labels=['CUT_NONE']``. A threshold of 0
        flags nothing, not even records without a USTAR value, and satisfies
        Level-4.1's ordering requirement.
    """
    if data.levels.flux_corrected_col is None:
        raise RuntimeError("run_level31() must be called before run_level33_constant_ustar().")
    if data.levels.level32_qcf is None:
        raise RuntimeError(
            "run_level32() must be called before run_level33_constant_ustar(). "
            "USTAR filtering must operate on outlier-screened data — otherwise "
            "an outlier at low USTAR can bias the threshold's effect and "
            "spuriously suppress nighttime flux. If you have screened "
            "outliers upstream and genuinely want to skip L3.2, call the "
            "composable per-level API and bypass this guard explicitly."
        )

    # Auto-generate positional labels when none supplied. We intentionally use
    # index labels (CUT_0, CUT_1, ...) rather than something that looks like a
    # percentile, so callers don't mistake an auto-label for a CUT_50-style
    # percentile annotation.
    if threshold_labels is None:
        threshold_labels = [f'CUT_{i}' for i in range(len(thresholds))]

    # USTAR filtering is defined only for scalar fluxes (CO2, CH4, N2O).
    # Applying a non-zero threshold to energy fluxes (H, LE, ET, FH2O) would
    # silently drop nighttime records based on a quantity that has no physical
    # interpretation for those fluxes. The documented escape hatch for keeping
    # the chain's level ordering is to pass thresholds=[0], which flags nothing
    # (not even missing USTAR). We therefore only reject *positive* thresholds.
    if is_energy_flux(data.meta.fluxbasevar) and any(t > 0 for t in thresholds):
        raise ValueError(
            f"USTAR filtering with a non-zero threshold is not valid for energy "
            f"fluxes (got fluxcol={data.meta.fluxcol!r}, basevar="
            f"{data.meta.fluxbasevar!r}). USTAR filtering applies only to CO2, "
            f"CH4 and N2O fluxes. To satisfy the chain's L3.3 ordering "
            f"requirement for H/LE, call with thresholds=[0], "
            f"threshold_labels=['CUT_NONE']."
        )

    if len(thresholds) != len(threshold_labels):
        raise ValueError(
            f"thresholds and threshold_labels must have the same length; "
            f"got {len(thresholds)} thresholds and {len(threshold_labels)} labels."
        )
    _validate_ustar_labels(threshold_labels)
    swin = _swin_for_nighttime_only(data, nighttime_only, swin_col)

    idstr = 'L3.3'
    meta = data.meta
    flux_corrected_col = data.levels.flux_corrected_col

    # Re-run cleanup: drop columns from any previous L3.3 invocation (which
    # may have used different USTAR labels), and clear L4.1/L4.2 downstream state.
    if idstr in data.level_ids:
        data = cascade_reset(data, idstr)
    pre_columns = list(data.fpc_df.columns)

    rule("Level 3.3: USTAR Filtering")

    level33 = FlagMultipleConstantUstarThresholds(
        series=data.fpc_df[flux_corrected_col],
        ustar=data.fpc_df[meta.ustarcol],
        thresholds=thresholds,
        threshold_labels=threshold_labels,
        idstr=idstr,
        showplot=showplot,
        swin=swin,
        nighttime_only=nighttime_only,
    )
    level33.calc()

    return _finalize_ustar_level(data, level33, threshold_labels,
                                 flux_corrected_col=flux_corrected_col, meta=meta,
                                 idstr=idstr, pre_columns=pre_columns, verbose=verbose)


def _validate_ustar_labels(labels: list[str]) -> None:
    """Reject duplicate or token-overlapping scenario labels (flag-lookup safety)."""
    if len(set(labels)) != len(labels):
        raise ValueError(f"USTAR scenario labels must be unique; got {labels}.")
    # Column names carry the label between underscores ('..._L3.3_CUT_50_QCF'),
    # and the flag lookup matches it only there ('_CUT_50_'). A label is a
    # problem only when it reappears inside another one at those boundaries,
    # e.g. 'CUT_50' in 'CUT_50_X'. 'CUT_16' next to 'CUT_1625' is fine.
    for a in labels:
        for b in labels:
            if a != b and f"_{a}_" in f"_{b}_":
                raise ValueError(
                    f"USTAR scenario labels overlap: {a!r} appears inside {b!r} "
                    f"between underscores, so the flag-column lookup could match "
                    f"the wrong scenario. Use distinct labels.")


def _finalize_ustar_level(data, level33, scenario_labels, *, flux_corrected_col, meta,
                          idstr, pre_columns, verbose):
    """Per-scenario QCF + container update, shared by the constant and variable paths."""
    level33_qcf: dict = {}
    filteredseries_level33_qcf: dict = {}
    filteredseries_level33_hq: dict = {}
    current = data

    for ustar_scen in scenario_labels:
        # Match the label only at underscore-delimited boundaries so labels that
        # share a prefix (or appear as substrings of other columns) cannot be
        # confused. We also require the column to be a flag column
        # (`FLAG_..._TEST`) so a user-supplied non-flag column that happens to
        # include the scenario label as a substring (e.g. ``'CUT_50_aux'``)
        # never enters the candidate set.
        token = f"_{ustar_scen}_"
        flagcols = [c for c in level33.results
                    if (str(c).startswith('FLAG_') and str(c).endswith('_TEST'))
                    and (token in c
                         or c.endswith(f"_{ustar_scen}_TEST")
                         or c.startswith(f"FLAG_{ustar_scen}_"))]
        if len(flagcols) != 1:
            raise RuntimeError(
                f"Could not uniquely identify the USTAR flag column for scenario "
                f"{ustar_scen!r}: found {len(flagcols)} matching columns "
                f"({flagcols}). Scenario labels must be unique and must not "
                f"appear as substrings of each other or of unrelated column names."
            )
        flagcol = flagcols[0]
        udf = level33.results[[flux_corrected_col, meta.ustarcol, flagcol]].copy()

        # No outname override here (unlike L3.1): run_qcf_on_col is the
        # L3.1-corrected flux (e.g. 'NEE_L3.1'), and the storage-correction tag
        # is meaningful provenance that must be preserved. Appending idstr
        # 'L3.3_<scen>' yields 'NEE_L3.1_L3.3_CUT_50_QCF' — storage-corrected
        # (L3.1) then USTAR-filtered (L3.3) — matching L3.2's 'NEE_L3.1_L3.2_QCF'.
        current, qcf = finalize_level(
            current,
            run_qcf_on_col=flux_corrected_col,
            idstr=f'L3.3_{ustar_scen}',
            level_df=udf,
            ustar_scenarios=scenario_labels,
        )
        level33_qcf[ustar_scen] = qcf
        filteredseries_level33_qcf[ustar_scen] = current.filteredseries.copy()
        filteredseries_level33_hq[ustar_scen] = qcf.filteredseries_hq.copy()
        info(f"QCF computed for USTAR scenario {ustar_scen}", verbose=verbose)

    new_levels = replace(
        current.levels,
        level33=level33,
        level33_qcf=level33_qcf,
        filteredseries_level33_qcf=filteredseries_level33_qcf,
        filteredseries_level33_hq=filteredseries_level33_hq,
    )
    level_ids = list(current.level_ids)
    if idstr not in level_ids:
        level_ids.append(idstr)

    # Set filteredseries to None: with multiple USTAR scenarios there is no single
    # unambiguous "the" filtered series. Force users to access the scenario dict
    # explicitly via data.levels.filteredseries_level33_qcf['CUT_50'].
    final = replace(current, levels=new_levels, level_ids=level_ids, filteredseries=None)
    return replace(final, added_columns=record_added_columns(final, idstr, pre_columns))


def run_level33_variable_ustar(
        data: FluxLevelData,
        *,
        threshold_series: dict,
        nighttime_only: bool = False,
        swin_col: str | None = None,
        showplot: bool = True,
        verbose: bool = True,
) -> FluxLevelData:
    """
    Level-3.3: Flag low-turbulence periods using time-varying USTAR thresholds (e.g. VUT).

    Variable-threshold counterpart of :func:`run_level33_constant_ustar`: each scenario
    carries a full per-record threshold Series instead of one scalar, so a different
    threshold can apply to different periods. This is what the FLUXNET/ONEFlux **VUT**
    (Variable U\\* Threshold) approach needs — each year filtered by its own threshold.

    Requires Level-3.1 and Level-3.2 (same as :func:`run_level33_constant_ustar`).

    Args:
        data: FluxLevelData after ``run_level32()``.
        threshold_series: mapping ``{scenario_label: per_record_threshold_Series}``. Each
            Series must align to the flux index and contain no NaN. Labels must be unique
            and not substrings of one another (e.g. ``VUT_16`` / ``VUT_50`` / ``VUT_84``).
        nighttime_only, swin_col: as in :func:`run_level33_constant_ustar`.
        showplot: show diagnostic plots. Defaults to True.
        verbose: print progress. Defaults to True.

    Returns:
        Updated FluxLevelData with ``levels.level33`` / ``level33_qcf`` /
        ``filteredseries_level33_qcf`` / ``filteredseries_level33_hq`` populated, one
        entry per scenario label.
    """
    if data.levels.flux_corrected_col is None:
        raise RuntimeError("run_level31() must be called before run_level33_variable_ustar().")
    if data.levels.level32_qcf is None:
        raise RuntimeError(
            "run_level32() must be called before run_level33_variable_ustar(). "
            "USTAR filtering must operate on outlier-screened data."
        )
    if not threshold_series:
        raise ValueError("threshold_series is empty — provide at least one scenario.")

    scenario_labels = list(threshold_series)
    _validate_ustar_labels(scenario_labels)
    swin = _swin_for_nighttime_only(data, nighttime_only, swin_col)

    # Energy fluxes (H/LE/...) have no physical USTAR threshold; reject positive ones.
    if is_energy_flux(data.meta.fluxbasevar):
        if any((s.fillna(0) > 0).any() for s in threshold_series.values()):
            raise ValueError(
                f"Variable USTAR filtering with positive thresholds is not valid for "
                f"energy fluxes (fluxcol={data.meta.fluxcol!r}, basevar="
                f"{data.meta.fluxbasevar!r}). Use run_level33_constant_ustar with "
                f"thresholds=[0] for the chain's L3.3 ordering requirement."
            )

    idstr = 'L3.3'
    meta = data.meta
    flux_corrected_col = data.levels.flux_corrected_col

    if idstr in data.level_ids:
        data = cascade_reset(data, idstr)
    pre_columns = list(data.fpc_df.columns)

    rule("Level 3.3: USTAR Filtering (variable thresholds)")

    level33 = FlagMultipleVariableUstarThresholds(
        series=data.fpc_df[flux_corrected_col],
        ustar=data.fpc_df[meta.ustarcol],
        threshold_series=threshold_series,
        idstr=idstr,
        showplot=showplot,
        verbose=verbose,
        swin=swin,
        nighttime_only=nighttime_only,
    )
    level33.calc()

    return _finalize_ustar_level(data, level33, scenario_labels,
                                 flux_corrected_col=flux_corrected_col, meta=meta,
                                 idstr=idstr, pre_columns=pre_columns, verbose=verbose)


def ustar_scenario_labels(prefix: str, percentiles) -> list[str]:
    """Scenario labels for u* percentiles, e.g. ``CUT_16``, ``CUT_50``, ``CUT_84``.

    Integer percentiles keep two digits (``CUT_05``, ``CUT_16``, ``CUT_50``,
    ``CUT_100``), also next to percentiles with decimals, so the main scenarios
    always end in the same suffix. A percentile with decimals is written in
    hundredths with four digits and no decimal point: 1.25 -> ``CUT_0125``,
    2.5 -> ``CUT_0250``, 16.25 -> ``CUT_1625``. Two or three digits therefore
    mean whole percentiles, four digits hundredths. Percentiles finer than
    hundredths raise ValueError.

    Args:
        prefix: ``'CUT'`` or ``'VUT'``.
        percentiles: Percentiles, in scenario order.

    Returns:
        One label per percentile.
    """
    labels = []
    for p in (float(p) for p in percentiles):
        if p.is_integer():
            labels.append(f'{prefix}_{int(p):02d}')
            continue
        hundredths = round(p * 100)
        if abs(hundredths - p * 100) > 1e-6:
            raise ValueError(f"Percentile {p:g} is finer than hundredths, "
                             f"which the scenario labels cannot show.")
        labels.append(f'{prefix}_{hundredths:04d}')
    return labels


def _scenario_percentiles(requested, reference: bool) -> tuple[list[float], list[float]]:
    """Requested percentiles (order kept, duplicates removed), plus the 40
    ONEFlux REF percentiles when ``reference`` is on. Returns ``(all, ref)``."""
    from diive.flux.lowres.ustar_reference import ONEFLUX_REF_PERCENTILES
    out = list(dict.fromkeys(float(p) for p in requested))
    ref = [float(p) for p in ONEFLUX_REF_PERCENTILES] if reference else []
    out += [p for p in ref if p not in out]
    return out, ref


def _given_thresholds(thresholds, percentiles, mode: str):
    """Parse ``thresholds=``: returns ``(percentiles, values)`` with ``values``
    ``{percentile: threshold}`` (CUT) or ``{year: {percentile: threshold}}`` (VUT)."""
    from collections.abc import Mapping

    def _num(v, what):
        v = float(v)
        if not np.isfinite(v):
            raise ValueError(f"thresholds: {what} is {v}; every threshold must be a number.")
        return v

    if isinstance(thresholds, Mapping):
        if not thresholds:
            raise ValueError("thresholds is empty.")
        nested = [isinstance(v, Mapping) for v in thresholds.values()]
        if any(nested) and not all(nested):
            raise ValueError("thresholds mixes the per-percentile form {16: 0.18, ...} "
                             "with the per-year form {2021: {16: 0.18, ...}, ...}.")
        if all(nested):
            if mode != 'vut':
                raise ValueError("Per-year thresholds {year: {percentile: value}} are VUT "
                                 "thresholds: pass mode='vut'.")
            per_year = {int(y): {float(p): _num(v, f'year {y}, percentile {p}')
                                 for p, v in d.items()}
                        for y, d in thresholds.items()}
            first = list(next(iter(per_year.values())))
            for y, d in per_year.items():
                if set(d) != set(first):
                    raise ValueError(f"thresholds: year {y} has percentiles {sorted(d)}, "
                                     f"the first year {sorted(first)}. Give the same "
                                     f"percentiles for every year.")
            return first, per_year
        if mode == 'vut':
            raise ValueError("mode='vut' needs one threshold per year and percentile: "
                             "thresholds={2021: {16: 0.17, 50: 0.21, 84: 0.26}, ...}. "
                             "A single threshold per percentile is a CUT: use mode='cut'.")
        values = {float(p): _num(v, f'percentile {p}') for p, v in thresholds.items()}
        return list(values), values
    if mode == 'vut':
        raise ValueError("mode='vut' needs thresholds as {year: {percentile: value}}.")
    values = list(thresholds)
    if len(values) != len(percentiles):
        raise ValueError(f"thresholds has {len(values)} values but percentiles has "
                         f"{len(percentiles)}. A list of thresholds is aligned with "
                         f"percentiles, or pass a dict {{percentile: threshold}}.")
    out = {float(p): _num(v, f'percentile {p}') for p, v in zip(percentiles, values, strict=True)}
    return list(out), out


def run_level33_ustar_detection(
        data: FluxLevelData,
        *,
        ta_col: str | None = None,
        swin_col: str | None = None,
        detection_mode: str = 'oneflux',
        detection_kwargs: dict | None = None,
        n_iter: int | None = None,
        n_jobs: int = 1,
        percentiles: tuple[float, ...] = (16, 50, 84),
        mode: str = 'cut',
        thresholds=None,
        reference: bool = False,
        nighttime_only: bool = False,
        detector_class=None,
        detector_kwargs: dict | None = None,
        showplot: bool = True,
        verbose: bool = True,
) -> FluxLevelData:
    """
    Level-3.3: u* filtering with thresholds at percentiles, detected or given.

    The one entry point for percentile-based u* scenarios. By default it runs
    :class:`~diive.flux.lowres.ustar_detection.UstarThresholdDetection` and
    applies the thresholds at the 16th, 50th and 84th percentile as constant
    thresholds: scenarios ``CUT_16``, ``CUT_50`` and ``CUT_84``. Options:

    * ``thresholds=`` — give the thresholds instead of detecting them, e.g.
      ``{16: 0.18, 50: 0.22, 84: 0.27}`` (percentile -> m s-1). No detection
      runs, and the scenarios get the same labels as detected ones.
    * ``mode='vut'`` — **VUT** (Variable U\\* Threshold): one threshold per year
      and percentile, scenarios ``VUT_<p>``. Detected, or given per year as
      ``{2021: {16: 0.17, 50: 0.21, 84: 0.26}, 2022: {...}}``. A detected year
      without a threshold uses the CUT value.
    * ``reference=True`` — prepare the ONEFlux **REF** threshold: adds the 40
      percentiles of :data:`~diive.flux.lowres.ustar_reference.ONEFLUX_REF_PERCENTILES`
      (1.25 to 98.75) as extra scenarios. After gap-filling them with
      ``run_level41_mds``, ``run_level41_ustar_reference`` selects the REF.
      Whole percentiles keep their labels, percentiles with decimals get four
      digits in hundredths (``CUT_16``, ``CUT_50``, ``CUT_0125``, ...), see
      :func:`ustar_scenario_labels`.

    ``detection_mode`` selects the detection method:

    * ``'oneflux'`` (default) — ONEFlux (FLUXNET2015, ICOS): moving point and
      change point thresholds per year, pooled.
    * ``'oneflux_mp'`` / ``'oneflux_cp'`` — ONEFlux with one of the two methods only.
    * ``'reddyproc'`` — REddyProc 1.3.4.

    CUT and VUT are alternative filtering strategies. The percentiles are the
    uncertainty scenarios within the chosen strategy. The lower-level
    functions :func:`run_level33_constant_ustar` and
    :func:`run_level33_variable_ustar` apply thresholds with free labels.

    Requires Level-3.1 (``data.levels.flux_corrected_col``) and Level-3.2 to have
    been run: outliers at low turbulence would bias the bootstrap threshold. The
    detection uses the records that Level 2 to Level 3.2 kept
    (``data.levels.filteredseries_level32_qcf``).

    Args:
        data: FluxLevelData after ``run_level32()``.
        ta_col: Air temperature column name (deg C) in ``data.full_df``.
            Needed for the detection.
        swin_col: Incoming shortwave radiation column (W m-2) in ``data.full_df``.
            Defines the night for the detection and for ``nighttime_only``.
        detection_mode: ``'oneflux'`` (default), ``'oneflux_mp'``, ``'oneflux_cp'``
            or ``'reddyproc'``, see above.
        detection_kwargs: Extra keyword arguments for ``UstarThresholdDetection``
            (e.g. ``random_state``, ``mp_kwargs``). The column names, ``mode``,
            ``n_iter``, ``n_jobs`` and ``percentiles`` are set from the arguments
            of this function and must not be included here.
        n_iter: Bootstrap draws per year (and method). Defaults to the reference
            value of the mode (100 for ONEFlux, 200 for REddyProc).
        n_jobs: Parallel workers (1 = sequential, -1 = all CPUs). Defaults to 1.
        percentiles: Bootstrap percentiles used as separate USTAR scenarios. Each
            value ``p`` produces one scenario labelled ``CUT_<p>`` (``VUT_<p>``
            with ``mode='vut'``), zero-padded to a uniform width so labels can
            never be substrings of each other (e.g. ``(5, 50, 95)`` ->
            ``CUT_05`` / ``CUT_50`` / ``CUT_95``). Defaults to ``(16, 50, 84)``.
            With a dict in ``thresholds`` its keys are the percentiles and this
            argument is ignored.
        mode: ``'cut'`` (default) or ``'vut'``, see above.
        thresholds: Thresholds (m s-1) to apply instead of detecting them:
            ``{percentile: value}``, a list aligned with ``percentiles``, or for
            ``mode='vut'`` ``{year: {percentile: value}}`` covering every year
            of the data. Defaults to None (detect).
        reference: Add the 40 ONEFlux REF percentiles as scenarios, see above.
            With given thresholds, they must include these 40 percentiles.
        nighttime_only: If True, only nighttime records are filtered (as
            REddyProc). Defaults to False (day and night, as ONEFlux).
        detector_class: Deprecated. ``UstarMovingPointDetection`` maps to
            ``detection_mode='oneflux_mp'``.
        detector_kwargs: Deprecated. With ``detector_class``, the arguments of the
            moving point detection (passed on as ``mp_kwargs``).
        showplot: Show diagnostic plots from USTAR filtering. Defaults to True.
        verbose: Print progress and detection summary. Defaults to True.

    Returns:
        Updated FluxLevelData with ``levels.level33``, ``levels.level33_qcf``,
        ``levels.filteredseries_level33_qcf``, ``levels.filteredseries_level33_hq``,
        ``levels.ustar_scenarios`` (percentile and threshold of each label,
        and whether they were detected or given) and ``levels.ustar_detection``
        populated. ``ustar_detection`` holds the fitted
        ``UstarThresholdDetection`` (None for given thresholds), so you can
        inspect the per-year thresholds and the bootstrap values afterwards::

            print(data.levels.ustar_detection.summary())
            vut = data.levels.ustar_detection.get_vut_thresholds()

    Raises:
        RuntimeError: If ``run_level31()`` or ``run_level32()`` has not been
            called, or if threshold detection produces NaN for any requested
            percentile (e.g. too little nighttime data).
        ValueError: If ``mode`` is not ``'cut'`` or ``'vut'``, the thresholds
            do not fit ``mode``, ``ta_col`` / ``swin_col`` are missing for the
            detection, ``detection_kwargs`` holds a key set by this function,
            or the detection is for another flux than CO2. CH4 and N2O fluxes
            use the thresholds of the CO2 flux.
    """
    import warnings

    from diive.flux.postprocessingchain.container import UstarScenarios

    if data.levels.flux_corrected_col is None:
        raise RuntimeError("run_level31() must be called before run_level33_ustar_detection().")
    if data.levels.level32_qcf is None:
        raise RuntimeError(
            "run_level32() must be called before run_level33_ustar_detection(). "
            "Outliers at low USTAR bias the bootstrap threshold estimate — "
            "screen them out at L3.2 first."
        )
    mode = str(mode).lower()
    if mode not in ('cut', 'vut'):
        raise ValueError(f"mode must be 'cut' or 'vut', got {mode!r}.")
    prefix = mode.upper()
    flux_corrected_col = data.levels.flux_corrected_col
    index = data.fpc_df[flux_corrected_col].index

    if thresholds is not None:
        given_ps, given = _given_thresholds(thresholds, percentiles, mode)
        main_ps = [p for p in given_ps if not reference or p not in _ref_set()]
        all_ps, ref_ps = _scenario_percentiles(main_ps, reference)
        missing = [p for p in all_ps if p not in given_ps]
        if missing:
            raise ValueError(
                f"reference=True needs thresholds at the 40 ONEFlux percentiles "
                f"(ONEFLUX_REF_PERCENTILES); missing: {[f'{p:g}' for p in missing]}.")
        labels = ustar_scenario_labels(prefix, all_ps)
        det = None
        if mode == 'cut':
            values = {lab: given[p] for lab, p in zip(labels, all_ps, strict=True)}
        else:
            years = sorted(set(int(y) for y in index.year))
            no_year = [y for y in years if y not in given]
            if no_year:
                raise ValueError(f"thresholds has no values for year(s) {no_year} of the data.")
            values = {lab: {y: given[y][p] for y in years}
                      for lab, p in zip(labels, all_ps, strict=True)}
        source = 'given'
        rule("Level 3.3: USTAR filtering with given thresholds", verbose=verbose)
    else:
        if not is_co2_flux(data.meta.fluxcol):
            raise ValueError(f"The u* detection is only for a CO2 flux, not for "
                             f"{data.meta.fluxcol!r}. For CH4 and N2O fluxes, pass the thresholds "
                             f"of the CO2 flux as thresholds=.")
        if not ta_col or not swin_col:
            raise ValueError("The u* detection needs ta_col and swin_col. To apply known "
                             "thresholds without detection, pass thresholds=.")
        main_ps = list(dict.fromkeys(float(p) for p in percentiles))
        all_ps, ref_ps = _scenario_percentiles(percentiles, reference)
        labels = ustar_scenario_labels(prefix, all_ps)
        det = _detect(data, ta_col=ta_col, swin_col=swin_col,
                      detection_mode=detection_mode, detection_kwargs=detection_kwargs,
                      n_iter=n_iter, n_jobs=n_jobs, percentiles=tuple(all_ps),
                      detector_class=detector_class, detector_kwargs=detector_kwargs,
                      verbose=verbose, warnings=warnings)
        values = _detected_values(det, all_ps, labels, mode, index)
        source = 'detected'

    if mode == 'cut':
        updated = run_level33_constant_ustar(
            data, thresholds=[values[lab] for lab in labels], threshold_labels=labels,
            nighttime_only=nighttime_only, swin_col=swin_col,
            showplot=showplot, verbose=verbose)
    else:
        year_of = index.year
        threshold_series = {
            lab: pd.Series(np.array([values[lab][int(y)] for y in year_of], dtype=float),
                           index=index)
            for lab in labels}
        updated = run_level33_variable_ustar(
            data, threshold_series=threshold_series,
            nighttime_only=nighttime_only, swin_col=swin_col,
            showplot=showplot, verbose=verbose)

    record = UstarScenarios(
        source=source,
        threshold_type=mode,
        percentiles=dict(zip(labels, all_ps, strict=True)),
        thresholds=values,
        reference_labels=tuple(lab for lab, p in zip(labels, all_ps, strict=True)
                               if p in set(ref_ps)),
        main_labels=tuple(lab for lab, p in zip(labels, all_ps, strict=True)
                          if p in set(main_ps)),
    )
    new_levels = replace(updated.levels, ustar_detection=det, ustar_scenarios=record)
    return replace(updated, levels=new_levels)


def _ref_set() -> set[float]:
    from diive.flux.lowres.ustar_reference import ONEFLUX_REF_PERCENTILES
    return {float(p) for p in ONEFLUX_REF_PERCENTILES}


def _detect(data, *, ta_col, swin_col, detection_mode, detection_kwargs, n_iter, n_jobs,
            percentiles, detector_class, detector_kwargs, verbose, warnings):
    """Run ``UstarThresholdDetection`` on the L3.2 flux and return it."""
    from diive.flux.lowres.ustar_detection import UstarThresholdDetection

    det_kwargs = dict(detection_kwargs or {})
    _reserved = ('df', 'nee_col', 'ta_col', 'ustar_col', 'swin_col', 'mode', 'n_iter',
                 'n_jobs', 'percentiles')
    conflicts = sorted(set(_reserved).intersection(det_kwargs))
    if conflicts:
        raise ValueError(
            f"detection_kwargs contains key(s) {conflicts} that are set from the "
            f"arguments of run_level33_ustar_detection. Remove them from detection_kwargs."
        )
    if detector_class is not None or detector_kwargs is not None:
        from diive.flux.lowres.ustar_mp_detection import UstarMovingPointDetection
        if detector_class not in (None, UstarMovingPointDetection):
            raise ValueError(
                f"detector_class={getattr(detector_class, '__name__', detector_class)} is no "
                f"longer supported. Use detection_mode='oneflux', 'oneflux_mp', "
                f"'oneflux_cp' or 'reddyproc'.")
        warnings.warn(
            "detector_class and detector_kwargs are deprecated and will be removed. Use "
            "detection_mode='oneflux_mp' and detection_kwargs={'mp_kwargs': {...}}.",
            FutureWarning, stacklevel=3)
        mp_kw = {k: v for k, v in (detector_kwargs or {}).items()
                 if k not in ('nee_col', 'ta_col', 'ustar_col', 'swin_col', 'verbose')}
        if len(mp_kw) != len({k: v for k, v in (detector_kwargs or {}).items() if k != 'verbose'}):
            raise ValueError(
                "detector_kwargs contains reserved column-name key(s). These are set "
                "automatically from ta_col, swin_col, data.meta.ustarcol and the "
                "storage-corrected flux column.")
        detection_mode = 'oneflux_mp'
        det_kwargs.setdefault('mp_kwargs', mp_kw)

    meta = data.meta
    flux_corrected_col = data.levels.flux_corrected_col

    # Detection input: the drivers and the storage-corrected flux without the records
    # that L2 to L3.2 rejected. The column of the flux in fpc_df still has them.
    det_df = data.full_df[[ta_col, swin_col, meta.ustarcol]].copy()
    det_df[flux_corrected_col] = data.levels.filteredseries_level32_qcf

    rule("Level 3.3: USTAR Threshold Detection", verbose=verbose)
    info(f"UstarThresholdDetection mode={detection_mode!r}  n_jobs={n_jobs}",
         verbose=verbose)

    det: UstarThresholdDetection = UstarThresholdDetection(
        df=det_df,
        nee_col=flux_corrected_col,
        ta_col=ta_col,
        ustar_col=meta.ustarcol,
        swin_col=swin_col,
        mode=detection_mode,
        n_iter=n_iter,
        n_jobs=n_jobs,
        percentiles=percentiles,
        verbose=verbose,
        **det_kwargs,
    )
    det.run()
    if verbose:
        _console.print(det.summary())
    return det


def _detected_values(det, percentiles, labels, mode, index) -> dict:
    """Thresholds per label from a fitted detection: CUT ``{label: value}``,
    VUT ``{label: {year: value}}`` (a year without a threshold uses the CUT)."""
    from diive.flux.lowres.ustar_detection import _pfmt

    cut = det.get_cut_threshold()
    cut_values = []
    for p in percentiles:
        thr = cut.get(f'p{_pfmt(p)}', np.nan)
        if np.isnan(thr):
            reasons = '; '.join(
                f"{year}: " + ', '.join(f"{method.upper()} {text}" for method, text in fails.items())
                for year, fails in (getattr(det, 'failures_', None) or {}).items() if fails)
            raise UstarDetectionError(
                f"The u* threshold detection found no threshold for percentile {p:g}"
                + (f" ({reasons})" if reasons else "") + ". "
                "It needs enough valid nighttime records, for example a full year. "
                "Give the thresholds instead (ustar_thresholds and ustar_labels). "
                "data.levels.ustar_detection.failures_ has the reasons per year."
            )
        cut_values.append(float(thr))
    if mode == 'cut':
        return dict(zip(labels, cut_values, strict=True))
    vut = det.get_vut_thresholds()
    years = sorted(set(int(y) for y in index.year))
    out = {}
    for lab, p, cut_val in zip(labels, percentiles, cut_values, strict=True):
        col = f'p{_pfmt(p)}'
        out[lab] = {y: (float(vut.loc[y, col]) if (y in vut.index
                    and np.isfinite(vut.loc[y, col])) else cut_val)
                    for y in years}
    return out
