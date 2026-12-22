"""
LEVEL 3.1: STORAGE CORRECTION
==============================

Composable callable that applies single-point storage correction to the
flux and computes the L3.1 QCF by re-aggregating the L2-inherited flags
on the storage-corrected target.

Part of the diive library: https://github.com/holukas/diive
"""

from __future__ import annotations

from dataclasses import replace

import pandas as pd

from diive.core.utils.console import rule
from diive.flux.postprocessingchain.container import FluxLevelData
from diive.flux.postprocessingchain.levels._qcf import finalize_level
from diive.flux.postprocessingchain.levels._rerun import (
    cascade_reset,
    record_added_columns,
)
from diive.flux.lowres.storage_correction import (
    FluxStorageCorrectionSinglePointEddyPro,
    screens_storage_by_default,
)

#: Flux column -> the storage-term column L3.1 auto-detects for it (single-point
#: EddyPro-FLUXNET naming). Mirrors FluxStorageCorrectionSinglePointEddyPro's
#: internal map; lets a caller (e.g. the GUI) show / seed the storage column and
#: check availability, the L3.1 analogue of level2_test_inputs.
_STORAGE_COLS = {
    'FC': 'SC_SINGLE',
    'FH2O': 'SH2O_SINGLE',
    'LE': 'SLE_SINGLE',
    'ET': 'SET_SINGLE',
    'FN2O': 'SN2O_SINGLE',
    'FCH4': 'SCH4_SINGLE',
    'H': 'SH_SINGLE',
}


def level31_storage_col(fluxcol: str) -> str | None:
    """The storage-term column ``run_level31`` auto-detects for ``fluxcol``.

    Returns the EddyPro-FLUXNET single-point storage column name (e.g.
    ``'FC' -> 'SC_SINGLE'``), or ``None`` when the flux is not in the standard
    map (the caller should then ask the user for an explicit ``strgcol``).
    """
    return _STORAGE_COLS.get(fluxcol)


def run_level31(
        data: FluxLevelData,
        *,
        gapfill_storage_term: bool = True,
        set_storage_to_zero: bool = False,
        strgcol: str | None = None,
        screen_storage_term: bool = False,
        storage_screening: dict | None = None,
        concentration_col: str | None = None,
        restart_screening: dict | None = None,
        concentration_valid: str | pd.Series | None = None,
        screen_storage_outliers: bool | None = None,
        storage_interpolation_limit: str | None = '2h',
) -> FluxLevelData:
    """
    Level-3.1: Apply single-point storage correction and compute the L3.1 QCF.

    Requires Level-2 to have been run first (reads ``data.levels.level2_qcf``).

    Produces:

    - ``levels.level31`` — the fitted storage-correction object
      (``FluxStorageCorrectionSinglePointEddyPro``).
    - ``levels.level31_qcf`` — a ``FlagQCF`` re-aggregating the L2-inherited
      flags on the storage-corrected target column. Symmetric with the
      ``level2_qcf`` / ``level32_qcf`` / ``level33_qcf`` fields produced by
      the other levels.
    - ``levels.flux_corrected_col`` — name of the storage-corrected column
      (e.g. ``'NEE_L3.1'``).
    - ``levels.filteredseries_level31_qcf`` — the user-accepted filtered
      series. Same content as ``level31_qcf.filteredseries``.
    - ``levels.filteredseries_hq`` — the strictly-QCF=0 series (overwrites
      whatever L2 wrote, with the storage-correction applied).

    L3.1 introduces **no new quality test**. The ``FLAG_..._ISFILLED`` column
    that ``FluxStorageCorrectionSinglePointEddyPro`` emits when
    ``gapfill_storage_term=True`` is **informational only** (0 = storage was
    measured, 1 = storage was gap-filled with a rolling median, 2 = the screening
    replaced a spike block by its mean, 3 = discarded after an analyser restart
    and gap-filled, 4 = removed by the outlier screen and interpolated, 5 = removed
    by the outlier screen and gap-filled); it does
    *not* end in ``_TEST`` and is therefore deliberately ignored by
    ``FlagQCF``. Whether a record's storage term was measured or filled is
    not a quality criterion — users who care about provenance read the
    ISFILLED column directly from ``data.fpc_df``.

    Args:
        data: FluxLevelData after ``run_level2()``.
        gapfill_storage_term: Gap-fill missing storage values with a rolling
            median before adding the term to the flux.  Default True.
        set_storage_to_zero: Set the storage term to zero instead of using
            measured data.  Use this for fluxes where no storage profile
            exists (e.g. H, LE at low-canopy sites) or where the
            single-point approximation is considered unreliable.
            **Level-3.2 and Level-3.3 require Level-3.1 to have run.**
            Even for H and LE, call this function with
            ``set_storage_to_zero=True`` rather than skipping it entirely,
            so that the chain's ordering guards are satisfied.
        strgcol: Explicit name of the storage-term column in
            ``data.full_df``. Overrides the built-in auto-detection
            (``FC`` -> ``SC_SINGLE``, ``LE`` -> ``SLE_SINGLE``, ...). Pass
            this when your storage column does not follow the FLUXNET /
            Swiss FluxNet naming convention (e.g. EddyPro full-output
            ``co2_strg``, or a custom site-specific name). Default ``None``
            (auto-detect).
        screen_storage_term: Remove spikes from the storage term before it is added,
            and fill them like missing values (needs ``gapfill_storage_term=True``).
            A spike in the storage term would otherwise make a good flux record an
            outlier that Level 3.2 removes. Hampel filter on the double differences,
            13 days, 5.5 sigma, one pass. Only runs of up to 3 spikes are replaced:
            each run with one record on either side, by the mean of that block, so the
            storage sum is kept; longer runs stay as measured. Default False.
        storage_screening: Settings that replace the defaults of the screening, e.g.
            ``{'n_sigma': 7}`` or ``{'max_run': 5}``. See
            ``FluxStorageCorrectionSinglePointEddyPro``.
        concentration_col: The concentration the storage term is calculated from (e.g.
            ``'CO2_MOLAR_DENSITY'``). When given, the storage values after each gap in the
            concentration are discarded until the analyser has recovered, and filled (flag 3).
            An analyser that restarts after a signal loss can read far from the real
            concentration and return to it over hours; the return would count as a one-sided
            storage flux. Needs ``gapfill_storage_term=True``. Default None.
        restart_screening: Settings that replace the defaults of the restart screening, e.g.
            ``{'n_sigma': 4}`` or ``{'skip_after_gaps': 3}`` (the concentration of the first 3
            records after each gap counts as missing). See
            ``FluxStorageCorrectionSinglePointEddyPro``.
        concentration_valid: A boolean column of the input data, or a boolean Series, that
            marks the concentration readings to use (True = valid). Readings marked False count as missing: the storage
            values that use them are discarded and filled (flag 3). For readings known to be
            wrong, e.g. an open-path analyser with a wet or blocked optical path. Needs
            ``concentration_col``. Default None.
        screen_storage_outliers: Screen the storage term for outliers before it is added, as
            RFlux cleanFlux and FluxIT screen the CO2 storage term. None (default) screens only
            the storage term of FC. True also screens LE and H, False screens nothing. Values
            outside the plausible range (SC -100 to 70 umol m-2 s-1, SLE and SH -100 to 100
            W m-2) and values more than 3 interquartile ranges beyond the hinges of their time
            of day are removed. Each removed value is linearly interpolated where its valid
            neighbours are at most ``storage_interpolation_limit`` apart, the others are
            filled with the rolling median (or stay missing without
            ``gapfill_storage_term``). Other fluxes are not screened. For LE and H the screen
            can remove many real values, mostly in summer.
        storage_interpolation_limit: Largest time between the two valid neighbours of a
            removed storage value for the linear interpolation, e.g. ``'2h'``. None gives no
            limit, as FluxIT. Default ``'2h'``.

    Returns:
        Updated FluxLevelData; see the field list above for what is populated.
    """
    if data.levels.level2_qcf is None:
        raise RuntimeError("run_level2() must be called before run_level31().")

    idstr = 'L3.1'

    # Re-run cleanup: drop columns and downstream state from any prior L3.1
    # invocation before producing fresh ones. See levels/_rerun.py.
    if idstr in data.level_ids:
        data = cascade_reset(data, idstr)
    pre_columns = list(data.fpc_df.columns)

    rule("Level 3.1: Storage Correction")
    meta = data.meta

    if screen_storage_outliers is None:
        screen_storage_outliers = screens_storage_by_default(meta.fluxcol)
    level31 = FluxStorageCorrectionSinglePointEddyPro(
        df=data.full_df,
        fluxcol=meta.fluxcol,
        basevar=meta.fluxbasevar,
        gapfill_storage_term=gapfill_storage_term,
        idstr=idstr,
        set_storage_to_zero=set_storage_to_zero,
        strgcol=strgcol,
        screen_storage_term=screen_storage_term,
        storage_screening=storage_screening,
        concentration_col=concentration_col,
        restart_screening=restart_screening,
        concentration_valid=concentration_valid,
        screen_storage_outliers=screen_storage_outliers,
        storage_outlier_screening={'interpolation_limit': storage_interpolation_limit},
    )
    level31.storage_correction()

    flux_corrected_col = level31.flux_corrected_col

    # finalize_level handles: (a) the index-equality check, (b) adding the
    # storage-correction output columns (the corrected flux, the gap-filled
    # storage term, and the informational FLAG_..._ISFILLED provenance flag)
    # to fpc_df, (c) constructing a FlagQCF keyed by idstr=L3.1, (d) running
    # QCF aggregation across the L2-inherited flag columns relevant to the
    # corrected flux, and (e) writing the QCF / QCF0 filtered-series
    # columns. The ISFILLED column does not end in '_TEST' and is therefore
    # not picked up by FlagQCF — gap-filled storage is provenance, not a
    # quality test. Passing outname=meta.outname keeps the user-visible
    # column names compact (e.g. ``NEE_L3.1_QCF`` rather than
    # ``NEE_L3.1_L3.1_QCF``).
    updated, qcf = finalize_level(
        data,
        run_qcf_on_col=flux_corrected_col,
        idstr=idstr,
        level_df=level31.results,
        outname=meta.outname,
    )

    new_levels = replace(
        updated.levels,
        level31=level31,
        level31_qcf=qcf,
        flux_corrected_col=flux_corrected_col,
        filteredseries_level31_qcf=updated.filteredseries.copy(),
        filteredseries_hq=qcf.filteredseries_hq.copy(),
    )
    level_ids = list(updated.level_ids)
    if idstr not in level_ids:
        level_ids.append(idstr)

    final = replace(updated, levels=new_levels, level_ids=level_ids)
    return replace(final, added_columns=record_added_columns(final, idstr, pre_columns))
