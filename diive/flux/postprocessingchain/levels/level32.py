"""
LEVEL 3.2: STEPWISE OUTLIER DETECTION
======================================

Composable callable that wraps a pre-configured ``StepwiseOutlierDetection``
instance and computes the overall QCF.

Part of the diive library: https://github.com/holukas/diive
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from diive.core.utils.console import info, rule
from diive.flux.postprocessingchain.container import FluxLevelData
from diive.flux.postprocessingchain.levels._qcf import finalize_level
from diive.flux.postprocessingchain.levels._rerun import (
    cascade_reset,
    record_added_columns,
)
from diive.preprocessing.outlier_detection import StepwiseOutlierDetection


def nighttime_uncertainty(
        data: FluxLevelData,
        outlier_detector: StepwiseOutlierDetection,
        randunc_col: str,
        ta: str,
        vpd: str,
        swin: str,
        vpd_in_kpa: bool = True,
        z_values: tuple = (2, 3),
        pooled_days: int = 15,
        verbose: int | bool | None = None,
) -> pd.DataFrame:
    """Random uncertainty of each record, for the negative-nighttime test of Level 3.2.

    Four uncertainties per measured record, as columns of the returned frame:

    - ``FS``: the uncertainty EddyPro reports for each half-hour (``randunc_col``, e.g.
      ``FC_RANDUNC_HF``). It covers the sampling error of that half-hour's covariance only
      (Finkelstein and Sims 2001), so it is small.
    - ``PAS20``: the random uncertainty of FLUXNET2015 and ONEFlux (Pastorello et al. 2020,
      :class:`~diive.flux.lowres.uncertainty.RandomUncertaintyPAS20`): the spread of measured
      fluxes under similar conditions (air temperature, VPD, radiation) within days of each
      record. Besides the random error, that spread holds real flux differences between the
      records, so PAS20 is a generous estimate of the random error.
    - ``MAX``: the larger of the two for each record, or the one available where the other is
      missing. A value is then called clearly below zero only when neither uncertainty explains it.
    - ``POOLED``: the robust spread (1.4826 times the median absolute deviation) of all nighttime
      values within ``pooled_days`` days on either side, at nighttime records only, from at least
      20 values. It holds the
      real night-to-night variation of respiration besides the random error, so it is larger than
      the noise. Unlike FS and PAS20 it does not grow with a few bad records: PAS20 is the spread
      of similar fluxes, so in a short noisy stretch, e.g. while an analyser fails, the bad values
      widen their own uncertainty and pass the test; in a month of nights they hardly move the
      median.

    Nighttime is the chain's ``NIGHTTIME`` flag, which the detector passes to the negative-nighttime
    test, so POOLED and the table judge the records the test judges.

    PAS20 and POOLED are computed from the series the detector holds now, so call this after the
    other outlier tests have been accepted: outliers would otherwise widen them. Records without a value
    get no uncertainty, and a nighttime record without either uncertainty is not tested; the
    table reports how many there are. It compares, for each uncertainty and each ``z``, how many
    nighttime records lie below ``-z`` times it.

    Args:
        data: Chain container, for the drivers and the EddyPro uncertainty in ``full_df``.
        outlier_detector: The Level-3.2 detector, after the tests to run before this one.
        randunc_col: Column of ``data.full_df`` with EddyPro's random uncertainty of the flux.
        ta: Air temperature column of ``data.full_df`` (degC), complete.
        vpd: VPD column of ``data.full_df``, complete; kPa unless ``vpd_in_kpa`` is False.
        swin: Incoming shortwave radiation column of ``data.full_df`` (W m-2), complete.
        vpd_in_kpa: Whether ``vpd`` is in kPa.
        z_values: The ``z`` of the comparison table.
        pooled_days: Days on either side of each record for ``POOLED``.
        verbose: Verbosity for the console helpers.

    Returns:
        DataFrame with the columns ``FS``, ``PAS20``, ``MAX`` and ``POOLED`` on the series' index.

    Example::

        data, sod = make_level32_detector(data)
        sod.flag_outliers_hampel_test(...); sod.addflag()
        sigma = nighttime_uncertainty(data, sod, randunc_col='FC_RANDUNC_HF',
                                      ta='TA_F', vpd='VPD_F', swin='SW_IN_F')
        sod.flag_outliers_negative_night_test(uncertainty=sigma['MAX'], z=2, showplot=True)
        sod.addflag()
    """
    from diive.flux.lowres.uncertainty import RandomUncertaintyPAS20
    from diive.flux.postprocessingchain.reports import _print_report, _table

    series = outlier_detector.series_hires_cleaned
    full = data.full_df
    for col in (randunc_col, ta, vpd, swin):
        if col not in full.columns:
            raise ValueError(f"{col!r} is not in data.full_df.")
    frame = pd.DataFrame({'flux': series,
                          # PAS20 takes a measured and a gap-filled flux; the test judges measured
                          # records only, so both are the measured series, under two names.
                          'flux_gf': series,
                          'ta': full[ta].reindex(series.index),
                          'vpd': full[vpd].reindex(series.index),
                          'swin': full[swin].reindex(series.index)})
    pas = RandomUncertaintyPAS20(df=frame, fluxcol='flux', fluxgapfilledcol='flux_gf', tacol='ta',
                                 vpdcol='vpd', swincol='swin', vpd_in_kpa=vpd_in_kpa)
    # PAS20 reports the time of each of its four methods; that is debug detail here.
    from diive.core.utils.console import VERBOSE_DEBUG, VERBOSE_ERROR, _vlevel, get_verbosity, set_verbosity
    previous = get_verbosity()
    if _vlevel(verbose) < VERBOSE_DEBUG:
        set_verbosity(VERBOSE_ERROR)
    try:
        pas.run()
    finally:
        set_verbosity(previous)
    has = series.notna()
    out = pd.DataFrame({'FS': full[randunc_col].reindex(series.index).where(has),
                        'PAS20': pas.randunc_series.reindex(series.index).where(has)})
    out['MAX'] = out[['FS', 'PAS20']].max(axis=1)

    # The night of the negative-nighttime test: the chain's NIGHTTIME flag, held by the detector.
    if outlier_detector.night is None:
        raise ValueError("outlier_detector has no night flag. Build it with "
                         "make_level32_detector(data).")
    night = outlier_detector.night.reindex(series.index) == 1
    value = series[night.to_numpy() & has.to_numpy()]
    out['POOLED'] = _pooled_spread(value, pooled_days).reindex(series.index)
    table = _table()
    table.add_column("uncertainty")
    table.add_column("median at night", justify="right")
    for z in z_values:
        table.add_column(f"below -{z:g} sigma", justify="right")
    for col in out.columns:
        sigma = out.loc[value.index, col]
        cells = [col, f"{sigma.median():.2f}"]
        for z in z_values:
            n = int((value < -z * sigma).sum())
            cells.append(f"{n:,} ({100 * n / len(value):.1f} %)" if len(value) else "-")
        table.add_row(*cells)
    notes = ["FS: EddyPro, sampling error of each half-hour. PAS20: spread of similar "
             "measurements (ONEFlux), a generous estimate. MAX: the larger of the two. "
             f"POOLED: spread of all nighttime values within {pooled_days} days on either side."]
    for col in out.columns:
        n_missing = int(out.loc[value.index, col].isna().sum())
        if n_missing:
            notes.append(f"{col} is missing for {n_missing:,} nighttime records"
                         f"{'; these are not tested' if col == 'MAX' else ''}.")
    _print_report(f"Random uncertainty of the {len(value):,} nighttime records", table,
                  notes, verbose=verbose)
    return out


def _pooled_spread(value: pd.Series, days: int, min_values: int = 20) -> pd.Series:
    """1.4826 times the median absolute deviation of the values within ``days`` days on either
    side of each value (ends included), NaN with fewer than ``min_values``.

    A time window, so missing records do not stretch it. Every deviation is taken from the
    median of the same window.
    """
    t = value.index.to_numpy()
    v = value.to_numpy(dtype=float)
    half = np.timedelta64(days, 'D')
    lo = np.searchsorted(t, t - half, side='left')
    hi = np.searchsorted(t, t + half, side='right')
    out = np.full(len(v), np.nan)
    for i, (a, b) in enumerate(zip(lo, hi)):
        if b - a >= min_values:
            window = v[a:b]
            out[i] = 1.4826 * np.median(np.abs(window - np.median(window)))
    return pd.Series(out, index=value.index)


#: FluxConfig fields of the Level 3.2 Hampel test of run_chain, and the Hampel parameter of each.
_HAMPEL_CONFIG = {'outlier_window_length': 'window_length',
                  'outlier_sigma_daytime': 'n_sigma_daytime',
                  'outlier_sigma_nighttime': 'n_sigma_nighttime'}


def level32_decision(data: FluxLevelData, config=None):
    """How the Hampel test of Level 3.2 decided, record by record.

    Runs the Hampel test of ``run_chain`` again on the series it tested, with
    the same settings, and returns a
    :class:`~diive.preprocessing.outlier_detection.hampeldecision.HampelDecision`:
    the tested double differences, the band of each period, the iteration of
    each rejection, and a plot of all of these. Records that the manual removal
    test of the decision log removed are marked, not tested. Its
    ``agrees_with_saved`` is False if the result is not the saved flag, for
    example after a custom Level 3.2 detector with other settings.

    Args:
        data: Chain result after Level 3.2, for example from ``load_levels``.
        config: The settings of the run: a ``FluxConfig``, or a dict with the
            fields ``outlier_window_length``, ``outlier_sigma_daytime`` and
            ``outlier_sigma_nighttime`` (other keys are ignored). A missing
            field or None means the Hampel default, as in ``run_chain``.

    Raises:
        ValueError: If Level 3.2 did not run or has no Hampel test.
    """
    from diive.preprocessing.outlier_detection.hampeldecision import HampelDecision
    if data.levels.level32 is None:
        raise ValueError("Level 3.2 did not run.")
    if config is None:
        config = {}
    elif not isinstance(config, dict):
        config = {f: getattr(config, f) for f in _HAMPEL_CONFIG}
    settings = {param: config[field] for field, param in _HAMPEL_CONFIG.items()
                if config.get(field) is not None}
    return HampelDecision.from_detector(data.levels.level32, **settings)


def make_level32_detector(
        data: FluxLevelData,
) -> tuple[FluxLevelData, StepwiseOutlierDetection]:
    """
    Factory for a Level-3.2 ``StepwiseOutlierDetection`` wired to ``data``.

    Uses the correct ``dfin``, ``col``, site coordinates, ``idstr='L3.2'`` and
    the chain's ``NIGHTTIME`` flag, so the user doesn't have to reproduce that
    wiring by hand. If ``init_flux_data`` got a decision log with removals of
    the flux, the detector starts with them as a manual removal test
    (already added with ``addflag()``). Every test that treats day and night separately, and the
    negative-nighttime tests, use ``NIGHTTIME``: the same night as the QCF.

    **Returns a tuple ``(data, sod)``.** The returned ``data`` is normally the
    same container the caller passed in, *except* in the re-run case below.

    **Re-run support:** if L3.2 (or L3.3) has already run on the input
    container, the detector must start from the L3.1 result, not from the
    old L3.2 result. After L3.3, ``data.filteredseries`` is ``None`` (L3.3
    clears it because there is no single filtered series across USTAR
    scenarios). To allow a re-run of L3.2, this factory performs the L3.2
    cascade reset on the input and returns the cascaded container as the
    first element of the tuple. The caller **must** rebind ``data`` to the returned value to
    keep the rest of their script consistent — the detector's input column
    only exists in the cascaded snapshot.

    Usage::

        data, sod = make_level32_detector(data)

        # Each detector method + addflag() is one sequential step.
        # addflag() locks in the current flags so the *next* detector
        # operates only on the data that survived *this* step.
        # Omitting addflag() means the next detector sees unfiltered data.
        sod.flag_outliers_hampel_test(window_length=48 * 13, ...)
        sod.addflag()   # <- required after every detector call

        sod.flag_outliers_zscore_rolling_test(...)
        sod.addflag()   # <- required again

        data = run_level32(data, outlier_detector=sod)
    """
    # Re-run support: when L3.2 or L3.3 already ran, the detector must be
    # built on the L3.1 result. We apply the cascade now and return the
    # cascaded ``data`` to the caller explicitly (tuple return) so they can
    # update their reference. Without the L3.2 case, a re-run before L3.3 built
    # the detector on the old L3.2 series and stopped in run_level32.
    if 'L3.2' in data.level_ids or 'L3.3' in data.level_ids:
        from diive.flux.postprocessingchain.levels._rerun import cascade_reset
        data = cascade_reset(data, 'L3.2')

    if data.filteredseries is None:
        raise RuntimeError(
            "run_level31() (or run_level2()) must be called first; "
            "no filteredseries available to wire into the detector."
        )
    sod = StepwiseOutlierDetection(
        dfin=data.fpc_df,
        col=str(data.filteredseries.name),
        site_lat=data.meta.site_lat,
        site_lon=data.meta.site_lon,
        utc_offset=data.meta.utc_offset,
        idstr='L3.2',
        nighttime_threshold=data.meta.nighttime_threshold,
        night=data.meta.night_col,
    )
    # Removals of the flux from the decision log of init_flux_data come first,
    # as the known bad periods, so the other tests work on the rest.
    removals = [a.decision for a in getattr(data.meta, 'decisions', ())
                if a.decision.variable == data.meta.fluxcol and a.decision.action == 'remove']
    if removals:
        from diive.preprocessing.decisions import DecisionLog
        sod.flag_manualremoval_test(
            remove_dates=DecisionLog(tuple(removals)).remove_dates(data.meta.fluxcol))
        sod.addflag()
        info(f"Level 3.2: {len(removals)} period(s) removed from the decision log "
             f"(manual removal test)")
    return data, sod


def run_level32(
        data: FluxLevelData,
        *,
        outlier_detector: StepwiseOutlierDetection,
) -> FluxLevelData:
    """
    Level-3.2: Apply a pre-configured StepwiseOutlierDetection and compute QCF.

    The caller is responsible for constructing and configuring
    ``outlier_detector``.  Use ``make_level32_detector(data)`` for the correct
    wiring, then chain detector calls and ``addflag()`` calls alternately before
    passing it in.  Each ``sod.addflag()`` call locks in the current flags so
    the *next* detector method sees only the surviving records — omitting it
    breaks the sequential filtering guarantee.

    Args:
        data: FluxLevelData after ``run_level31()``.
        outlier_detector: Fully configured ``StepwiseOutlierDetection`` instance.

    Returns:
        Updated FluxLevelData with ``levels.level32``, ``levels.level32_qcf``,
        and ``levels.filteredseries_level32_qcf`` populated.
    """
    if data.levels.flux_corrected_col is None:
        raise RuntimeError(
            "run_level31() must be called before run_level32(). For energy "
            "fluxes (H, LE) without a storage profile, do not skip Level-3.1 "
            "— call run_level31(data, set_storage_to_zero=True) to satisfy "
            "the chain's ordering requirement; L3.1 will still run, it just "
            "adds zero instead of a measured storage term."
        )

    idstr = 'L3.2'

    # Re-run cleanup: cascade-clear L3.2 and downstream state from any prior
    # invocation before running fresh. The detector staleness guards below
    # then operate against the post-cascade snapshot, so passing in a
    # pre-cascade detector correctly fails with a "rebuild" message.
    if idstr in data.level_ids:
        data = cascade_reset(data, idstr)
    pre_columns = list(data.fpc_df.columns)

    # Guard: the detector holds a *copy* of fpc_df made at construction time.
    # If the user rebuilt `data` (e.g. re-ran run_level31 with different
    # settings) without rebuilding the detector, the outlier flags would be
    # computed against stale data and then applied to the new fpc_df. Compare
    # the input series identity (label + values, NaN-aware) to catch this.
    expected_name = str(data.filteredseries.name) if data.filteredseries is not None else None
    if expected_name is None or outlier_detector.col != expected_name:
        raise RuntimeError(
            f"outlier_detector was wired to column {outlier_detector.col!r}, but "
            f"data.filteredseries is {expected_name!r}. Rebuild the detector via "
            f"make_level32_detector(data) after the most recent run_level31()."
        )
    # Check column existence on both sides BEFORE indexing — a mutated
    # detector (.col reassigned out-of-sync with .dfin) or a fpc_df missing
    # the expected column would otherwise raise a confusing KeyError instead
    # of the intended "rebuild the detector" message.
    if expected_name not in outlier_detector.dfin.columns:
        raise RuntimeError(
            f"outlier_detector.col={outlier_detector.col!r} but that column "
            f"is not present in outlier_detector.dfin (columns: "
            f"{list(outlier_detector.dfin.columns)}). The detector appears "
            f"to have been mutated after construction; rebuild via "
            f"make_level32_detector(data)."
        )
    if expected_name not in data.fpc_df.columns:
        raise RuntimeError(
            f"data.fpc_df does not contain the expected flux column "
            f"{expected_name!r}; the chain state is inconsistent. Rebuild "
            f"the chain from init_flux_data()."
        )
    if not outlier_detector.dfin[expected_name].equals(data.fpc_df[expected_name]):
        raise RuntimeError(
            "outlier_detector was constructed from a different FluxLevelData "
            "snapshot than the one passed to run_level32() (the input flux "
            "series differs). Rebuild the detector via "
            "make_level32_detector(data) after the most recent run_level31()."
        )

    # Guard: if no FLAG_ columns exist the user forgot to call flag_outliers_* + addflag().
    # Without this check every record silently passes (QCF=0) because FlagQCF finds
    # nothing to combine — the data looks clean when no test actually ran.
    flag_cols = [c for c in outlier_detector.flags.columns if str(c).startswith("FLAG_")]
    if not flag_cols:
        raise RuntimeError(
            "outlier_detector has no FLAG_ columns — did you forget to call "
            "sod.flag_outliers_*() followed by sod.addflag() before run_level32()? "
            "Without at least one completed test every record would pass silently."
        )

    # Guard: the most recent flag_outliers_*() call may not have been followed by
    # addflag(). In that case the last test's flag lives only in `_last_flag` and
    # is silently dropped when finalize_level reads `outlier_detector.flags`.
    # addflag() does not clear _last_flag, but it does copy it (possibly under a
    # renamed key for re-runs) into `.flags`. So if `_last_flag.name` matches no
    # column in `.flags` — neither directly nor under the `_N_TEST` re-run rename
    # — the user forgot to commit it.
    # ``StepwiseOutlierDetection`` initialises ``_last_flag`` as an empty
    # ``pd.DataFrame()`` (in its ``__init__``). Each
    # ``flag_outliers_*()`` method then assigns a ``pd.Series`` to
    # ``_last_flag`` whose ``.name`` is the test's flag-column name. The
    # check below only makes sense for the Series case — narrow with
    # ``isinstance`` so the DataFrame initial-state path doesn't blow up
    # on ``str(last.name)`` (DataFrame has no ``.name``).
    last = outlier_detector.last_flag
    if isinstance(last, pd.Series) and not last.empty:
        last_name = str(last.name)
        committed_cols = set(map(str, outlier_detector.flags.columns))
        if last_name not in committed_cols:
            rerun_prefix = last_name.replace('_TEST', '_')
            rerun_match = any(c.startswith(rerun_prefix) and c.endswith('_TEST')
                              for c in committed_cols)
            if not rerun_match:
                raise RuntimeError(
                    f"outlier_detector has an uncommitted last flag {last_name!r} — "
                    f"the most recent sod.flag_outliers_*() call was not followed "
                    f"by sod.addflag(), so that test would be silently dropped from "
                    f"the QCF. Call sod.addflag() before run_level32()."
                )

    rule("Level 3.2: Stepwise Outlier Detection")

    updated, qcf = finalize_level(
        data,
        run_qcf_on_col=data.levels.flux_corrected_col,
        idstr=idstr,
        level_df=outlier_detector.flags,
    )

    new_levels = replace(
        updated.levels,
        level32=outlier_detector,
        level32_qcf=qcf,
        filteredseries_level32_qcf=updated.filteredseries.copy(),
    )
    level_ids = list(updated.level_ids)
    if idstr not in level_ids:
        level_ids.append(idstr)

    final = replace(updated, levels=new_levels, level_ids=level_ids)
    return replace(final, added_columns=record_added_columns(final, idstr, pre_columns))


#: Absolute limits of the flux without its storage term, as FluxIT and RFlux cleanFlux apply
#: them before their outlier removal (out-of-range test): FC in umol m-2 s-1, LE and H in
#: W m-2, TAU in kg m-1 s-2. The same for day and night. Other fluxes have none.
FLUXIT_FLUX_LIMITS = {'FC': (-100.0, 70.0), 'LE': (-300.0, 1000.0), 'H': (-300.0, 1000.0),
                      'TAU': (-7.0, 0.1)}


#: Share of the measured values of a month outside the absolute limits that is a sign of a
#: problem of the instrument. CH-LAE 2016-2026: 4 of 381 months of FC, LE and H have more.
BAD_MONTH_SHARE = 0.05


def months_outside_limits(data: FluxLevelData) -> dict:
    """Months with more than 5 % of the measured flux values outside :data:`FLUXIT_FLUX_LIMITS`.

    The outlier tests of Level 3.2 compare a record with its neighbours. If an instrument has a
    problem for weeks, the neighbours are bad too, and many bad values stay. This function only
    finds such months, it removes nothing. Records that a manual decision removes do not count,
    and a month needs one day of measured values.

    Args:
        data: Chain container from ``init_flux_data`` or a later level.

    Returns:
        ``{'2023-10': 0.092, ...}``, the share per month. Empty for a flux without limits.
    """
    from diive.preprocessing.decisions import period_bounds
    limits = FLUXIT_FLUX_LIMITS.get(data.meta.fluxcol)
    if limits is None:
        return {}
    flux = data.full_df[data.meta.fluxcol].astype(float).dropna()
    for applied in getattr(data.meta, 'decisions', ()):
        d = applied.decision
        if d.variable == data.meta.fluxcol and d.action == 'remove':
            start, end = period_bounds(d.start, d.end)
            flux = flux[(flux.index < start) | (flux.index > end)]
    if len(flux) < 2:
        return {}
    step = data.full_df.index.to_series().diff().median()
    outside = ((flux < limits[0]) | (flux > limits[1])).groupby(flux.index.to_period('M'))
    share = outside.mean()[outside.count() * step >= pd.Timedelta(days=1)]
    return {str(m): round(float(v), 3) for m, v in share[share > BAD_MONTH_SHARE].items()}


def bad_months_text(fluxcol: str, months: dict) -> str:
    """Text about the months of :func:`months_outside_limits`, ``''`` without months."""
    if not months:
        return ''
    lo, hi = FLUXIT_FLUX_LIMITS[fluxcol]
    unit = {'FC': 'umol m-2 s-1', 'TAU': 'kg m-1 s-2'}.get(fluxcol, 'W m-2')
    shown = ', '.join(f"{m} ({v:.0%})" for m, v in list(months.items())[:6])
    more = f" and {len(months) - 6} more" if len(months) > 6 else ''
    return (f"{fluxcol} has many values outside {lo:g} to {hi:g} {unit} in {shown}{more}. This can "
            f"be a problem of the instrument, and the outlier tests do not find all bad values. "
            f"Look at this period, and remove it with a decision if it is bad.")


def flag_flux_limits(
        data: FluxLevelData,
        outlier_detector: StepwiseOutlierDetection,
) -> bool:
    """Flag the records whose flux is outside the FluxIT limits, as the next test of Level 3.2.

    The test reads the flux without its storage term (``data.meta.fluxcol``, e.g. FC), as
    FluxIT does, and flags the same records in the series of the detector (e.g. NEE).
    Values equal to a limit are kept. The limits are in :data:`FLUXIT_FLUX_LIMITS`. A flux
    without limits there (e.g. FCH4, FN2O) is not tested. Call ``addflag()`` after it, as
    after any test. ``run_chain`` runs it before the Hampel filter
    (``FluxConfig.outlier_absolute_limits``).

    Args:
        data: Chain container after Level 3.1, the one the detector was built from.
        outlier_detector: The Level-3.2 detector from :func:`make_level32_detector`.

    Returns:
        True if the flux has limits and the flag is pending, False if it has none.

    Example::

        data, sod = make_level32_detector(data)
        if flag_flux_limits(data, sod):
            sod.addflag()
        sod.flag_outliers_hampel_test()
        sod.addflag()
        data = run_level32(data, outlier_detector=sod)
    """
    from diive.preprocessing.outlier_detection.absolutelimits import AbsoluteLimits

    fluxcol = data.meta.fluxcol
    limits = FLUXIT_FLUX_LIMITS.get(fluxcol)
    if limits is None:
        info(f"Level 3.2: no absolute limits for {fluxcol} (FluxIT has limits for "
             f"{', '.join(FLUXIT_FLUX_LIMITS)} only)")
        return False
    sod = outlier_detector
    target = sod.series_hires_cleaned
    flux = sod._like_series(data.full_df[fluxcol], 'fluxcol').reindex(target.index)
    lo, hi = limits
    # Named like the series of the detector, so the flag is named as its own tests are.
    test = AbsoluteLimits(series=flux.rename(target.name), minval=lo, maxval=hi,
                          idstr=sod.idstr, verbose=False)
    test.calc(repeat=False)
    flag = test.get_flag()
    sod.set_pending_flag(flag)
    info(f"Level 3.2: {int((flag == 2).sum()):,} record(s) with {fluxcol} outside {lo:g} to "
         f"{hi:g} (absolute limits of FluxIT)")
    return True
