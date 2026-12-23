"""
LEVEL 4.2: NEE PARTITIONING (NEE -> GPP + RECO)
================================================

Composable callables for the four faithful NEE partitioning ports: nighttime
ONEFlux / nighttime REddyProc (Reichstein et al. 2005) and daytime REddyProc /
daytime ONEFlux (Lasslop et al. 2010), plus the two ``mode='diive'`` variants
(ONEFlux with diive's fixes, ``*_NT_DV`` / ``*_DT_DV``). Each runs one
partitioning instance per
USTAR scenario produced at Level-3.3 and merges its result columns into
``fpc_df`` with the scenario label appended (so all scenarios coexist).
Daytime ONEFlux runs its scenarios together, because they share the days
removed after a failed fit, as in ONEFlux. ``run_level42_partitioning``
selects one of them with ``method`` and ``mode`` (``'diive'`` by default) and
calls the matching per-variant function. ``run_level42_ustar_reference``
selects the REF of GPP and RECO as ONEFlux does, after the NEE REF of Level
4.1.

Mirrors Level-4.1 gap-filling structurally — same per-scenario loop, same
additive-across-variants semantics, same re-run cleanup and scenario-overwrite
warnings (shared via ``levels/_shared.py``). The difference is what each level
*controls*: L4.1 picks a gap-filling model + feature engineering, L4.2 picks a
partitioning algorithm + its measured/gap-filled meteo driver columns.

Inputs and column-name conventions
----------------------------------

The measured NEE for each USTAR scenario is taken from L3.3
(``filteredseries_level33_qcf[scen]``). Meteorological drivers are read by name
from ``data.full_df`` (as for MDS at L4.1). The site ``lat`` / ``lon`` /
``utc_offset`` come from ``data.meta``.

The **nighttime** variants additionally need a gap-filled NEE for the GPP
residual; ``gapfill_method`` selects which L4.1 output to use (default
``'mds'``). The **daytime** variants fit measured NEE only and do not require
L4.1 to have run. Daytime ONEFlux uses the L4.1 gap-filled NEE when it exists:
ONEFlux reads one gap-filled value per year (the first record), for windows
without measured nighttime NEE.

When MDS removed long gaps (``run_level41_mds(fill_long_gaps=False)``, the
default of ``mode='oneflux'``), the partitioning still gets the gap-filled
NEE with the long gaps filled, as ONEFlux partitions before its FLUXNET
product removes them. The GPP and RECO columns added to ``fpc_df`` then lose
the long gaps of the MDS NEE of the same scenario, as in the FLUXNET product.
The partitioning instances keep their full results.

Part of the diive library: https://github.com/holukas/diive
"""

from __future__ import annotations

from dataclasses import replace
from typing import Callable

import numpy as np
import pandas as pd

from diive.core.utils.console import rule, status
from diive.flux.postprocessingchain.container import FluxLevelData
from diive.flux.postprocessingchain.levels._rerun import (
    clear_partitioning_reference,
    drop_columns_for_key,
    record_added_columns,
)
from diive.flux.postprocessingchain.levels._shared import (
    append_level_id,
    assert_aligned_index,
    select_scenarios,
    warn_scenario_overwrite,
)

_LEVEL42_IDSTR = 'L4.2'
_GAPFILL_METHODS = ('mds', 'rf', 'xgb', 'xgbwn')


def _require_full_df_cols(data: FluxLevelData, cols: dict[str, str]) -> None:
    """Raise a single ``KeyError`` listing every requested column absent from full_df.

    ``cols`` maps a parameter name to the column it points at; partitioning
    drivers — like MDS drivers at L4.1 — must live in ``data.full_df`` (the
    original input), not only in ``data.fpc_df``.
    """
    missing = {param: col for param, col in cols.items()
               if col not in data.full_df.columns}
    if missing:
        pretty = ", ".join(f"{p}={c!r}" for p, c in missing.items())
        raise KeyError(
            f"Partitioning driver column(s) not found in data.full_df: {pretty}. "
            f"Driver columns must exist in the original input DataFrame "
            f"(data.full_df), not only in data.fpc_df. Use add_driver() to "
            f"register a computed driver. "
            f"Available columns: {list(data.full_df.columns)}"
        )


def _mds_long_gaps(data: FluxLevelData, scen: str | None) -> np.ndarray | None:
    """Records the L4.1 MDS of scenario ``scen`` removed as long gaps, on the
    ``fpc_df`` index, or None when it removed none (``fill_long_gaps=True``)
    or MDS did not run for it."""
    inst = data.levels.level41_mds.get(scen) if scen is not None else None
    if inst is None or inst.fill_long_gaps or inst.long_gap_mask_ is None:
        return None
    return inst.long_gap_mask_.reindex(data.fpc_df.index, fill_value=False).to_numpy(bool)


def _full_nee_f(data: FluxLevelData, gapfill_method: str, scen: str,
                series: pd.Series) -> pd.Series:
    """The L4.1 gap-filled NEE ``series`` of ``fpc_df``, with the long gaps
    filled again if MDS removed them from it: ONEFlux partitions the full fill
    and removes long gaps only in its FLUXNET product."""
    if gapfill_method != 'mds' or _mds_long_gaps(data, scen) is None:
        return series
    full = data.levels.level41_mds[scen].get_gapfilled_target(full=True)
    assert_aligned_index(series, full, context=f"long gaps of MDS scenario {scen!r}")
    return pd.Series(full.to_numpy(), index=series.index, name=series.name)


def _resolve_nee_f(data: FluxLevelData, gapfill_method: str,
                   scenarios: list[str]) -> dict[str, pd.Series]:
    """Return the L4.1 gap-filled NEE Series per USTAR scenario, or raise.

    The nighttime partitioning variants need a gap-filled NEE for the GPP
    residual; ``gapfill_method`` selects which L4.1 method's output to use.
    """
    if gapfill_method not in _GAPFILL_METHODS:
        raise ValueError(
            f"gapfill_method must be one of {_GAPFILL_METHODS}; "
            f"got {gapfill_method!r}."
        )
    gf = data.gapfilled_cols()
    if gapfill_method not in gf:
        fn = 'run_level41_xgb_wetnight' if gapfill_method == 'xgbwn' else f'run_level41_{gapfill_method}'
        raise RuntimeError(
            f"Nighttime partitioning needs a gap-filled NEE, but L4.1 method "
            f"{gapfill_method!r} has not been run. Call "
            f"{fn}() first, or pass a "
            f"gapfill_method= that has run (available: {sorted(gf)})."
        )
    out: dict[str, pd.Series] = {}
    for scen in scenarios:
        if scen not in gf[gapfill_method]:
            raise RuntimeError(
                f"USTAR scenario {scen!r} was not gap-filled by L4.1 method "
                f"{gapfill_method!r} (available scenarios: "
                f"{sorted(gf[gapfill_method])})."
            )
        out[scen] = _full_nee_f(data, gapfill_method, scen,
                                data.fpc_df[gf[gapfill_method][scen]])
    return out


def _available_nee_f(data: FluxLevelData, gapfill_method: str | None,
                     scenarios: list[str]) -> dict[str, pd.Series]:
    """Return the L4.1 gap-filled NEE per USTAR scenario where it exists.

    For daytime ONEFlux, which works without it: a method that has not run,
    or a scenario it did not fill, is simply left out. ``None`` uses none.
    """
    if gapfill_method is None:
        return {}
    if gapfill_method not in _GAPFILL_METHODS:
        raise ValueError(
            f"gapfill_method must be one of {_GAPFILL_METHODS} or None; "
            f"got {gapfill_method!r}."
        )
    filled = data.gapfilled_cols().get(gapfill_method, {})
    return {scen: _full_nee_f(data, gapfill_method, scen, data.fpc_df[filled[scen]])
            for scen in scenarios if scen in filled}


def _run_level42(
        data: FluxLevelData,
        *,
        results_attr: str,
        tracking_key: str,
        fn_label: str,
        make_instance: Callable[[str, pd.Series, pd.Series | None], object] | None = None,
        run_instances: Callable[[dict[str, pd.Series]], dict[str, object]] | None = None,
        needs_nee_f: bool,
        gapfill_method: str | None,
        scenarios=None,
        mds_long_gaps: bool = True,
) -> FluxLevelData:
    """Internal: shared per-scenario partitioning loop of the L4.2 variants.

    ``make_instance(scen, nee_meas, nee_f)`` builds the partitioning instance
    for one USTAR scenario; ``nee_f`` is the gap-filled NEE for the nighttime
    variants and ``None`` for the daytime ones. Each instance is run on its own.

    ``run_instances(nee_by_scen)`` replaces that for a variant whose scenarios
    depend on each other (daytime ONEFlux shares removed days): it gets the
    measured NEE of all scenarios and returns ``{scen: instance}``, already
    run. Pass exactly one of the two.

    With ``mds_long_gaps``, the GPP and RECO columns added to ``fpc_df`` are
    NaN in the long gaps that the L4.1 MDS removed from the NEE of the same
    scenario. The instances keep their full results.
    """
    from diive.flux.lowres.common import is_co2_flux
    if not is_co2_flux(data.meta.fluxcol):
        raise ValueError(f"{fn_label}: partitioning into GPP and RECO is only for a CO2 flux, "
                         f"not for {data.meta.fluxcol}.")
    # Require L3.3 *before* mutating state — same ordering guard as L4.1: if we
    # dropped columns first and then raised, a caller recovering from the
    # exception would be left with a half-cleaned container.
    filteredseries_l33 = select_scenarios(data, scenarios)
    scenarios = list(filteredseries_l33)

    # Resolve the gap-filled NEE source for the nighttime variants up front, so
    # a missing L4.1 run fails before any column is dropped.
    nee_f_by_scen: dict[str, pd.Series] = (
        _resolve_nee_f(data, gapfill_method, scenarios) if needs_nee_f else {}
    )

    # Re-run cleanup: drop this variant's previous columns from fpc_df. L4.2 is
    # additive *across variants* (each holds an independent scenario-keyed dict),
    # so this cleanup is per-variant; the other variants' columns are untouched.
    data = drop_columns_for_key(data, tracking_key)
    pre_columns = list(data.fpc_df.columns)
    fpc_df = data.fpc_df.copy()
    results: dict = {}

    if run_instances is not None:
        instances = run_instances(dict(filteredseries_l33))
    else:
        instances = {}
        for i, (scen, nee_meas) in enumerate(filteredseries_l33.items(), start=1):
            status(f"scenario {i} of {len(filteredseries_l33)}")
            instance = make_instance(scen, nee_meas, nee_f_by_scen.get(scen))
            instance.run()
            instances[scen] = instance

    for scen, instance in instances.items():
        res = instance.results
        assert_aligned_index(fpc_df, res,
                             context=f"{fn_label}[{scen!r}] merge into fpc_df")
        # The FLUXNET product of ONEFlux removes GPP and RECO in the long gaps
        # of the NEE they come from (site_data_product.py, finding L397).
        removed = _mds_long_gaps(data, scen) if mds_long_gaps else None
        if removed is not None and removed.any():
            res = res.copy()
            res.loc[removed, [c for c in res.columns
                              if str(c).startswith(('GPP_', 'RECO_'))]] = np.nan
        # Each variant emits fixed result column names (RECO_NT_OF, ...); append
        # the USTAR scenario label so multiple scenarios coexist in fpc_df.
        res = res.add_suffix(f"_{scen}")
        collisions = [c for c in res.columns if c in fpc_df.columns]
        if collisions:
            raise RuntimeError(
                f"{fn_label}[{scen!r}]: partitioning output column(s) "
                f"{collisions} already exist in fpc_df. This should have been "
                f"cleaned by the L4.2 re-run logic — please open an issue."
            )
        fpc_df = pd.concat([fpc_df, res], axis=1)
        results[scen] = instance

    existing = getattr(data.levels, results_attr)
    warn_scenario_overwrite(existing, results,
                            fn_label=fn_label, results_attr=results_attr)
    new_levels = replace(data.levels, **{results_attr: {**existing, **results}})
    final = replace(
        data,
        fpc_df=fpc_df,
        levels=new_levels,
        level_ids=append_level_id(data.level_ids, _LEVEL42_IDSTR),
    )
    return replace(final, added_columns=record_added_columns(final, tracking_key, pre_columns))


def run_level42_nighttime_oneflux(
        data: FluxLevelData,
        *,
        ta: str,
        sw_in: str,
        ta_f: str,
        gapfill_method: str = 'mds',
        scenarios: list[str] | None = None,
        verbose: int = 1,
) -> FluxLevelData:
    """
    Level-4.2: Partition NEE into GPP + RECO with the nighttime method (ONEFlux).

    Faithful port of ONEFlux ``oneflux.partition.nighttime`` (Reichstein et al.
    2005). Runs one partitioning per USTAR scenario found at L3.3; site latitude
    is taken from ``data.meta``.

    Args:
        data: FluxLevelData after ``run_level33_*`` and an L4.1 gap-filling run
            (the nighttime method needs a gap-filled NEE for the GPP residual).
        ta: Measured air temperature column (**deg C**) in ``data.full_df``.
        sw_in: Measured shortwave incoming radiation column (**W m-2**) in
            ``data.full_df`` (used for the day/night split).
        ta_f: Gap-filled air temperature column (**deg C**) in ``data.full_df``
            (used to compute RECO at every record).
        gapfill_method: Which L4.1 gap-filled NEE to use for the GPP residual —
            ``'mds'`` (default), ``'rf'``, ``'xgb'`` or ``'xgbwn'``. Must have
            run at L4.1.
        scenarios: USTAR scenario labels to partition. None (default)
            takes all Level 3.3 scenarios except the 40 REF versions of
            ``reference=True`` (see ``select_scenarios``).
        verbose: Console verbosity passed to the partitioning instance
            (0 silent, 1 warnings, 2 progress + report, 3 debug).

    Returns:
        Updated FluxLevelData; instances accessible via
        ``data.levels.level42_nt_of[ustar_scenario]`` and output column names
        via ``data.partitioned_cols()['nt_of']``.
    """
    return _run_level42_nighttime(data, 'nt_of', ta=ta, sw_in=sw_in, ta_f=ta_f,
                                  gapfill_method=gapfill_method, scenarios=scenarios,
                                  verbose=verbose)


def run_level42_nighttime_diive(
        data: FluxLevelData,
        *,
        ta: str,
        sw_in: str,
        ta_f: str,
        gapfill_method: str = 'mds',
        scenarios: list[str] | None = None,
        verbose: int = 1,
) -> FluxLevelData:
    """
    Level-4.2: Partition NEE into GPP + RECO with the nighttime method (diive).

    The nighttime method of ``mode='diive'``
    (:class:`~diive.flux.partitioning.NighttimePartitioningDiive`). It has no
    fix of ONEFlux behaviour yet, so it gives the numbers of
    :func:`run_level42_nighttime_oneflux`, under ``*_NT_DV`` names. Arguments
    as there.

    Returns:
        Updated FluxLevelData; instances via
        ``data.levels.level42_nt_dv[ustar_scenario]``, columns via
        ``data.partitioned_cols()['nt_dv']``.
    """
    return _run_level42_nighttime(data, 'nt_dv', ta=ta, sw_in=sw_in, ta_f=ta_f,
                                  gapfill_method=gapfill_method, scenarios=scenarios,
                                  verbose=verbose)


def _run_level42_nighttime(data, variant, *, ta, sw_in, ta_f, gapfill_method, scenarios,
                           verbose):
    """Nighttime ONEFlux (``variant='nt_of'``) or diive (``'nt_dv'``)."""
    from diive.flux.partitioning import NighttimePartitioningDiive, NighttimePartitioningOneFlux

    cls, name = ((NighttimePartitioningOneFlux, 'ONEFlux') if variant == 'nt_of'
                 else (NighttimePartitioningDiive, 'diive'))
    rule(f"Level 4.2: NEE Partitioning (Nighttime {name}, Reichstein 2005)")
    _require_full_df_cols(data, {'ta': ta, 'sw_in': sw_in, 'ta_f': ta_f})
    full_df = data.full_df
    lat = data.meta.site_lat

    def make_instance(scen, nee_meas, nee_f):
        return cls(
            nee=nee_meas, ta=full_df[ta], sw_in=full_df[sw_in],
            nee_f=nee_f, ta_f=full_df[ta_f], lat=lat, verbose=verbose,
        )

    return _run_level42(
        data,
        results_attr=f'level42_{variant}',
        tracking_key=f'L4.2_{variant}',
        fn_label=f'run_level42_nighttime_{name.lower()}',
        make_instance=make_instance,
        needs_nee_f=True,
        gapfill_method=gapfill_method,
        scenarios=scenarios,
        mds_long_gaps=gapfill_method == 'mds',
    )


def run_level42_nighttime_reddyproc(
        data: FluxLevelData,
        *,
        ta: str,
        sw_in: str,
        ta_f: str,
        gapfill_method: str = 'mds',
        scenarios: list[str] | None = None,
        verbose: int = 1,
) -> FluxLevelData:
    """
    Level-4.2: Partition NEE into GPP + RECO with the nighttime method (REddyProc).

    Faithful port of REddyProc's ``sMRFluxPartition`` (Reichstein et al. 2005),
    whole-record with a single E0. Runs one partitioning per USTAR scenario;
    site ``lat`` / ``lon`` / ``utc_offset`` are taken from ``data.meta`` (the
    REddyProc day/night split needs longitude and the UTC offset).

    Args:
        data: FluxLevelData after ``run_level33_*`` and an L4.1 gap-filling run.
        ta: Measured air temperature column (**deg C**) in ``data.full_df``.
        sw_in: Measured shortwave incoming radiation column (**W m-2**) in
            ``data.full_df``.
        ta_f: Gap-filled air temperature column (**deg C**) in ``data.full_df``.
        gapfill_method: Which L4.1 gap-filled NEE to use (``'mds'`` default /
            ``'rf'`` / ``'xgb'`` / ``'xgbwn'``). Must have run at L4.1.
        scenarios: USTAR scenario labels to partition. None (default)
            takes all Level 3.3 scenarios except the 40 REF versions of
            ``reference=True`` (see ``select_scenarios``).
        verbose: Console verbosity passed to the partitioning instance.

    Returns:
        Updated FluxLevelData; instances via
        ``data.levels.level42_nt_rp[ustar_scenario]``, columns via
        ``data.partitioned_cols()['nt_rp']``.
    """
    from diive.flux.partitioning import NighttimePartitioningReddyProc

    rule("Level 4.2: NEE Partitioning (Nighttime REddyProc, Reichstein 2005)")
    _require_full_df_cols(data, {'ta': ta, 'sw_in': sw_in, 'ta_f': ta_f})
    full_df = data.full_df
    meta = data.meta

    def make_instance(scen, nee_meas, nee_f):
        return NighttimePartitioningReddyProc(
            nee=nee_meas, ta=full_df[ta], sw_in=full_df[sw_in],
            nee_f=nee_f, ta_f=full_df[ta_f],
            lat=meta.site_lat, lon=meta.site_lon, utc_offset=meta.utc_offset,
            verbose=verbose,
        )

    return _run_level42(
        data,
        results_attr='level42_nt_rp',
        tracking_key='L4.2_nt_rp',
        fn_label='run_level42_nighttime_reddyproc',
        make_instance=make_instance,
        needs_nee_f=True,
        gapfill_method=gapfill_method,
        scenarios=scenarios,
        mds_long_gaps=gapfill_method == 'mds',
    )


def run_level42_daytime_reddyproc(
        data: FluxLevelData,
        *,
        ta_f: str,
        vpd_f: str,
        sw_in_f: str,
        nee_sd: str | None = None,
        vpd_in_kpa: bool = True,
        scenarios: list[str] | None = None,
        verbose: int = 1,
) -> FluxLevelData:
    """
    Level-4.2: Partition NEE into GPP + RECO with the daytime method (REddyProc).

    Faithful port of REddyProc's ``partitionNEEGL`` (Lasslop et al. 2010):
    per-window light-response-curve fit on the measured daytime NEE, with
    gap-filled meteo as drivers. Runs one partitioning per USTAR scenario; site
    ``lat`` / ``lon`` / ``utc_offset`` are taken from ``data.meta``. The daytime
    method uses **measured NEE only** (no L4.1 gap-filled NEE required).

    Args:
        data: FluxLevelData after ``run_level33_*``.
        ta_f: Gap-filled air temperature column (**deg C**) in ``data.full_df``.
        vpd_f: Gap-filled VPD column in ``data.full_df`` — **kPa** by default
            (``vpd_in_kpa=True``; converted to hPa internally).
        sw_in_f: Gap-filled shortwave incoming radiation column (**W m-2**) in
            ``data.full_df`` (day/night split and LRC light driver).
        nee_sd: Optional per-record NEE uncertainty column (umol m-2 s-1) in
            ``data.full_df`` used to weight the LRC fit. ``None`` reproduces
            REddyProc's default ``max(0.7, 0.2*|NEE|)``.
        vpd_in_kpa: Whether ``vpd_f`` is in kPa (default). Set ``False`` if hPa.
        scenarios: USTAR scenario labels to partition. None (default)
            takes all Level 3.3 scenarios except the 40 REF versions of
            ``reference=True`` (see ``select_scenarios``).
        verbose: Console verbosity passed to the partitioning instance.

    Returns:
        Updated FluxLevelData; instances via
        ``data.levels.level42_dt_rp[ustar_scenario]``, columns via
        ``data.partitioned_cols()['dt_rp']``.
    """
    from diive.flux.partitioning import DaytimePartitioningReddyProc

    rule("Level 4.2: NEE Partitioning (Daytime REddyProc, Lasslop 2010)")
    required = {'ta_f': ta_f, 'vpd_f': vpd_f, 'sw_in_f': sw_in_f}
    if nee_sd is not None:
        required['nee_sd'] = nee_sd
    _require_full_df_cols(data, required)
    full_df = data.full_df
    meta = data.meta
    nee_sd_series = full_df[nee_sd] if nee_sd is not None else None

    def make_instance(scen, nee_meas, nee_f):
        return DaytimePartitioningReddyProc(
            nee=nee_meas, ta=full_df[ta_f], vpd=full_df[vpd_f], sw_in=full_df[sw_in_f],
            lat=meta.site_lat, lon=meta.site_lon, utc_offset=meta.utc_offset,
            nee_sd=nee_sd_series, vpd_in_kpa=vpd_in_kpa, verbose=verbose,
        )

    return _run_level42(
        data,
        results_attr='level42_dt_rp',
        tracking_key='L4.2_dt_rp',
        fn_label='run_level42_daytime_reddyproc',
        make_instance=make_instance,
        needs_nee_f=False,
        gapfill_method=None,
        scenarios=scenarios,
    )


def run_level42_daytime_oneflux(
        data: FluxLevelData,
        *,
        ta: str,
        sw_in: str,
        ta_f: str,
        sw_in_f: str,
        vpd_f: str,
        vpd_in_kpa: bool = True,
        gapfill_method: str | None = 'mds',
        scenarios: list[str] | None = None,
        verbose: int = 1,
) -> FluxLevelData:
    """
    Level-4.2: Partition NEE into GPP + RECO with the daytime method (ONEFlux).

    Faithful port of ONEFlux's ``flux_part_gl2010`` (Lasslop et al. 2010,
    FLUXNET2015). Per-window LRC fit with a measured-radiation day/night split
    (no latitude). Runs one partitioning per USTAR scenario. Fits **measured
    NEE only**, so L4.1 is not required. If L4.1 ran ``gapfill_method``, its
    gap-filled NEE of each scenario is passed on as ``nee_f``: ONEFlux reads
    it for windows without measured nighttime NEE (see
    :class:`~diive.flux.partitioning.DaytimePartitioningOneFlux`). Without it
    such windows are not fitted and the partitioning warns.

    The scenarios are partitioned together with
    :func:`~diive.flux.partitioning.partition_nee_daytime_oneflux_scenarios`:
    when a fit fails, the measured NEE in that window's night range is removed
    from every scenario of that year, and the scenarios are partitioned again
    until no fit fails, as ONEFlux shares its error file between u*
    percentiles. The removed ranges are in ``removed_days`` of each instance.
    This equals ONEFlux only when the scenarios are ONEFlux's percentiles in
    its order.

    Args:
        data: FluxLevelData after ``run_level33_*``.
        ta: Measured air temperature column (**deg C**) in ``data.full_df``.
        sw_in: Measured shortwave incoming radiation column (**W m-2**) in
            ``data.full_df`` (Rg-threshold day/night split + uncertainty lookup).
        ta_f: Gap-filled air temperature column (**deg C**) in ``data.full_df``.
        sw_in_f: Gap-filled shortwave incoming radiation column (**W m-2**) in
            ``data.full_df`` (LRC light driver).
        vpd_f: Gap-filled VPD column in ``data.full_df`` — **kPa** by default.
        vpd_in_kpa: Whether ``vpd_f`` is in kPa (default). Set ``False`` if hPa.
        gapfill_method: Which L4.1 gap-filled NEE to pass as ``nee_f``
            (``'mds'`` default / ``'rf'`` / ``'xgb'`` / ``'xgbwn'``), used where
            it has run.
            ``None`` passes none.
        scenarios: USTAR scenario labels to partition. None (default)
            takes all Level 3.3 scenarios except the 40 REF versions of
            ``reference=True`` (see ``select_scenarios``).
        verbose: Console verbosity passed to the partitioning instance.

    Returns:
        Updated FluxLevelData; instances via
        ``data.levels.level42_dt_of[ustar_scenario]``, columns via
        ``data.partitioned_cols()['dt_of']``.
    """
    return _run_level42_daytime(data, 'dt_of', ta=ta, sw_in=sw_in, ta_f=ta_f,
                                sw_in_f=sw_in_f, vpd_f=vpd_f, vpd_in_kpa=vpd_in_kpa,
                                gapfill_method=gapfill_method, scenarios=scenarios,
                                verbose=verbose)


def run_level42_daytime_diive(
        data: FluxLevelData,
        *,
        ta: str,
        sw_in: str,
        ta_f: str,
        sw_in_f: str,
        vpd_f: str,
        vpd_in_kpa: bool = True,
        gapfill_method: str | None = 'mds',
        scenarios: list[str] | None = None,
        verbose: int = 1,
) -> FluxLevelData:
    """
    Level-4.2: Partition NEE into GPP + RECO with the daytime method (diive).

    The daytime method of ``mode='diive'``
    (:class:`~diive.flux.partitioning.DaytimePartitioningDiive`): daytime
    ONEFlux with one fix. GPP is 0 instead of NaN on records where SW_IN is 0
    and ONEFlux's light-response curve divides 0 by 0 (issue #446). All other
    values, the removed days and the shared scenario run are those of
    :func:`run_level42_daytime_oneflux`. Arguments as there. Columns are
    named ``*_DT_DV``.

    Returns:
        Updated FluxLevelData; instances via
        ``data.levels.level42_dt_dv[ustar_scenario]``, columns via
        ``data.partitioned_cols()['dt_dv']``.
    """
    return _run_level42_daytime(data, 'dt_dv', ta=ta, sw_in=sw_in, ta_f=ta_f,
                                sw_in_f=sw_in_f, vpd_f=vpd_f, vpd_in_kpa=vpd_in_kpa,
                                gapfill_method=gapfill_method, scenarios=scenarios,
                                verbose=verbose)


def _run_level42_daytime(data, variant, *, ta, sw_in, ta_f, sw_in_f, vpd_f, vpd_in_kpa,
                         gapfill_method, scenarios, verbose):
    """Daytime ONEFlux (``variant='dt_of'``) or diive (``'dt_dv'``)."""
    from diive.flux.partitioning.daytime_oneflux import (
        DaytimePartitioningDiive, DaytimePartitioningOneFlux, _partition_scenarios,
    )

    cls, name = ((DaytimePartitioningOneFlux, 'ONEFlux') if variant == 'dt_of'
                 else (DaytimePartitioningDiive, 'diive'))
    rule(f"Level 4.2: NEE Partitioning (Daytime {name}, Lasslop 2010)")
    _require_full_df_cols(data, {'ta': ta, 'sw_in': sw_in, 'ta_f': ta_f,
                                 'sw_in_f': sw_in_f, 'vpd_f': vpd_f})
    full_df = data.full_df
    nee_f_by_scen = _available_nee_f(data, gapfill_method,
                                     list(select_scenarios(data, scenarios)))

    def run_instances(nee_by_scen):
        # ONEFlux shares removed days only within one product (CUT or VUT).
        # All scenarios here come from one L3.3 run, which applies either
        # constant or variable thresholds and replaces any earlier scenarios,
        # so they form one product and share every range.
        return _partition_scenarios(
            cls, nee=nee_by_scen, ta=full_df[ta], sw_in=full_df[sw_in],
            ta_f=full_df[ta_f], sw_in_f=full_df[sw_in_f], vpd=full_df[vpd_f],
            vpd_in_kpa=vpd_in_kpa, reject_alpha_at_start=False, nee_f=nee_f_by_scen,
            verbose=verbose,
        )

    return _run_level42(
        data,
        results_attr=f'level42_{variant}',
        tracking_key=f'L4.2_{variant}',
        fn_label=f'run_level42_daytime_{name.lower()}',
        run_instances=run_instances,
        needs_nee_f=False,
        gapfill_method=None,
        scenarios=scenarios,
        mds_long_gaps=gapfill_method in ('mds', None),
    )


#: (method, mode) -> L4.2 variant token, as used by ``data.partitioned_cols()``
#: and ``data.levels.level42_<token>``.
PARTITION_VARIANTS: dict[tuple[str, str], str] = {
    ('nighttime', 'oneflux'): 'nt_of',
    ('nighttime', 'reddyproc'): 'nt_rp',
    ('daytime', 'oneflux'): 'dt_of',
    ('daytime', 'reddyproc'): 'dt_rp',
    ('nighttime', 'diive'): 'nt_dv',
    ('daytime', 'diive'): 'dt_dv',
}

#: Driver-column arguments each variant needs in run_level42_partitioning.
_VARIANT_DRIVERS: dict[str, tuple[str, ...]] = {
    'nt_of': ('ta', 'sw_in', 'ta_f'),
    'nt_rp': ('ta', 'sw_in', 'ta_f'),
    'dt_rp': ('ta_f', 'vpd_f', 'sw_in_f'),
    'dt_of': ('ta', 'sw_in', 'ta_f', 'sw_in_f', 'vpd_f'),
    'nt_dv': ('ta', 'sw_in', 'ta_f'),
    'dt_dv': ('ta', 'sw_in', 'ta_f', 'sw_in_f', 'vpd_f'),
}


def partition_variant(method: str, mode: str = 'diive') -> str:
    """Return the L4.2 variant token (``'nt_of'``, ...) for a method and mode."""
    from diive.flux.partitioning.nee import _check_method_mode
    _check_method_mode(method, mode)
    return PARTITION_VARIANTS[(method, mode)]


def run_level42_partitioning(
        data: FluxLevelData,
        *,
        method: str,
        mode: str = 'diive',
        ta: str | None = None,
        sw_in: str | None = None,
        ta_f: str | None = None,
        sw_in_f: str | None = None,
        vpd_f: str | None = None,
        nee_sd: str | None = None,
        gapfill_method: str = 'mds',
        vpd_in_kpa: bool = True,
        scenarios: list[str] | None = None,
        verbose: int = 1,
) -> FluxLevelData:
    """
    Level-4.2: Partition NEE into GPP + RECO, with the method and mode as switches.

    One entry point for the L4.2 variants, the chain counterpart of
    :class:`~diive.flux.partitioning.PartitioningNEE`. It calls the matching
    per-variant function, so the result is the same as calling that function:

    - ``method='nighttime', mode='oneflux'``: :func:`run_level42_nighttime_oneflux`
      (needs ``ta``, ``sw_in``, ``ta_f`` and an L4.1 run of ``gapfill_method``)
    - ``method='nighttime', mode='reddyproc'``: :func:`run_level42_nighttime_reddyproc`
      (same inputs)
    - ``method='daytime', mode='oneflux'``: :func:`run_level42_daytime_oneflux`
      (needs ``ta``, ``sw_in``, ``ta_f``, ``sw_in_f``, ``vpd_f``; uses the
      L4.1 run of ``gapfill_method`` if there is one)
    - ``method='daytime', mode='reddyproc'``: :func:`run_level42_daytime_reddyproc`
      (needs ``ta_f``, ``sw_in_f``, ``vpd_f``, optional ``nee_sd``)
    - ``mode='diive'``: :func:`run_level42_nighttime_diive` and
      :func:`run_level42_daytime_diive`, ONEFlux with diive's fixes (same
      inputs as ``'oneflux'``, columns ``*_NT_DV`` / ``*_DT_DV``)

    ``mode='diive'`` (ONEFlux with diive's fixes) is the default, ``'oneflux'``
    reproduces ONEFlux bit for bit. Driver
    columns the chosen variant does not use are ignored. Each call adds the
    columns of one variant, so calls with different modes or methods add up,
    as with the per-variant functions.

    Args:
        data: FluxLevelData after ``run_level33_*`` (and an L4.1 run for the
            nighttime method).
        method: ``'nighttime'`` (Reichstein et al. 2005) or ``'daytime'``
            (Lasslop et al. 2010).
        mode: ``'diive'`` (default), ``'oneflux'`` or ``'reddyproc'``.
        ta: Measured air temperature column (**deg C**) in ``data.full_df``.
        sw_in: Measured shortwave incoming radiation column (**W m-2**).
        ta_f: Gap-filled air temperature column (**deg C**).
        sw_in_f: Gap-filled shortwave incoming radiation column (**W m-2**).
        vpd_f: Gap-filled VPD column, **kPa** by default (see ``vpd_in_kpa``).
        nee_sd: Optional NEE uncertainty column, daytime REddyProc only.
        gapfill_method: Which L4.1 gap-filled NEE the nighttime method uses
            (``'mds'`` default / ``'rf'`` / ``'xgb'`` / ``'xgbwn'``). Daytime
            ONEFlux passes it on as ``nee_f`` where it has run.
        vpd_in_kpa: Whether ``vpd_f`` is in kPa (default). Daytime method only.
        scenarios: USTAR scenario labels to partition. None (default) takes all
            Level 3.3 scenarios except the 40 REF versions of ``reference=True``.
        verbose: Console verbosity passed to the partitioning instances.

    Returns:
        Updated FluxLevelData. The variant token for ``data.partitioned_cols()``
        and ``data.levels.level42_<token>`` is ``partition_variant(method, mode)``.
    """
    variant = partition_variant(method, mode)
    given = {'ta': ta, 'sw_in': sw_in, 'ta_f': ta_f, 'sw_in_f': sw_in_f,
             'vpd_f': vpd_f}
    needed = _VARIANT_DRIVERS[variant]
    missing = [name for name in needed if given[name] is None]
    if missing:
        raise ValueError(
            f"run_level42_partitioning(method={method!r}, mode={mode!r}) needs "
            f"the driver column(s) {', '.join(needed)}. "
            f"Missing: {', '.join(missing)}.")
    drivers = {name: given[name] for name in needed}

    if variant in ('nt_of', 'nt_dv'):
        return _run_level42_nighttime(
            data, variant, **drivers, gapfill_method=gapfill_method, scenarios=scenarios,
            verbose=verbose)
    if variant == 'nt_rp':
        return run_level42_nighttime_reddyproc(
            data, **drivers, gapfill_method=gapfill_method, scenarios=scenarios,
            verbose=verbose)
    if variant == 'dt_rp':
        return run_level42_daytime_reddyproc(
            data, **drivers, nee_sd=nee_sd, vpd_in_kpa=vpd_in_kpa, scenarios=scenarios,
            verbose=verbose)
    return _run_level42_daytime(
        data, variant, **drivers, vpd_in_kpa=vpd_in_kpa, gapfill_method=gapfill_method,
        scenarios=scenarios, verbose=verbose)


#: L4.2 variant token -> tag of its result columns (``RECO_<tag>``, ``GPP_<tag>``).
_VARIANT_TAGS: dict[str, str] = {
    'nt_of': 'NT_OF', 'nt_rp': 'NT_RP', 'dt_rp': 'DT_RP', 'dt_of': 'DT_OF',
    'nt_dv': 'NT_DV', 'dt_dv': 'DT_DV',
}


def _series_on_index(series_middle: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """``series_middle`` (TIMESTAMP_MIDDLE grid) on ``index``, whatever its timestamp convention."""
    import numpy as np

    from diive.flux.lowres.ustar_detection import _to_middle
    pos = pd.DataFrame({'_pos': np.arange(len(index))}, index=index)
    mid = _to_middle(pos)
    out = np.full(len(index), np.nan)
    out[mid['_pos'].to_numpy()] = series_middle.reindex(mid.index).to_numpy(float)
    return pd.Series(out, index=index)


def _ure_long_gap_masks(data: FluxLevelData, labels: list[str], ref_scenario: str,
                        lab50: str | None) -> dict[str, np.ndarray] | None:
    """Half-hourly long-gap masks of the ``ure`` table columns, on the
    ``fpc_df`` index, as the FLUXNET product of ONEFlux finds them, or None
    when MDS filled the long gaps.

    ONEFlux masks ``GPP_NT_CUT_REF`` with the QC of the NEE REF
    (``NEE_CUT_REF_QC``), the USTAR50 version with the QC of the NEE USTAR50
    version, each percentile across the versions with the QC ``nee_proc``
    writes for that NEE percentile, and the mean with the union of the 7
    percentile masks (``filter_long_gaps``, ``VARIABLES_DONOT_GAPFILL_LONG``).
    The standard error is not masked.
    """
    from diive.flux.lowres.ustar_reference import URE_PERCENTILES, nee_percentile_qc
    from diive.gapfilling.longgaps import oneflux_long_gap_mask

    ref_mask = _mds_long_gaps(data, ref_scenario)
    if ref_mask is None:
        return None
    index = data.fpc_df.index
    none = np.zeros(len(index), dtype=bool)
    u50 = _mds_long_gaps(data, lab50)
    masks = {'REF': ref_mask, 'USTAR50': u50 if u50 is not None else none}
    mds = data.levels.level41_mds
    nee = pd.DataFrame({lab: mds[lab].get_gapfilled_target(full=True) for lab in labels})
    qc = pd.DataFrame({lab: mds[lab].get_qc(full=True) for lab in labels})
    pqc = nee_percentile_qc(nee, qc).reindex(index)
    mean = none.copy()
    for p in URE_PERCENTILES:
        col = f'{p:02d}'
        masks[col] = oneflux_long_gap_mask(pqc[col]).to_numpy(bool)
        mean |= masks[col]
    masks['MEAN'] = mean
    return masks


def _mask_ure_tables(result, masks: dict[str, np.ndarray], index: pd.DatetimeIndex):
    """``result`` (:class:`PartitioningReferenceResult`) with the long gaps set
    missing in its tables, and the masks per time resolution.

    Half-hourly values are masked record by record. Daily, weekly, monthly
    and yearly values are missing when their period holds a masked record
    (``generate_agg_timestamp_mask``).
    """
    from dataclasses import replace as dc_replace

    from diive.flux.lowres.ustar_detection import _record_step, _to_middle
    from diive.flux.lowres.ustar_reference import oneflux_period_days
    from diive.gapfilling.longgaps import oneflux_long_gap_periods

    frame = pd.DataFrame({c: m.astype(float) for c, m in masks.items()}, index=index)
    mid = _to_middle(frame)
    step = _record_step(mid.index)
    periods = oneflux_period_days(result.years)
    tables, gaps = {}, {}
    for agg, table in result.tables.items():
        gap = pd.DataFrame(False, index=table.index, columns=table.columns)
        for col in masks:
            if agg == 'HH':
                m = mid[col].reindex(table.index).fillna(0.0).to_numpy() > 0
            else:
                first, last = periods[agg]
                if len(first) != len(table):
                    raise RuntimeError(f"{agg}: {len(table)} values but {len(first)} periods.")
                starts = mid.index[mid[col].to_numpy() > 0] - step / 2
                m = oneflux_long_gap_periods(starts, first, last)
            gap[col] = m
        tables[agg] = table.mask(gap)
        gaps[agg] = gap
    return dc_replace(result, tables=tables), gaps


def run_level42_ustar_reference(
        data: FluxLevelData,
        *,
        method: str,
        mode: str = 'diive',
        ta: str | None = None,
        sw_in: str | None = None,
        ta_f: str | None = None,
        sw_in_f: str | None = None,
        vpd_f: str | None = None,
        nee_sd: str | None = None,
        gapfill_method: str = 'mds',
        vpd_in_kpa: bool = True,
        verbose: int = 1,
) -> FluxLevelData:
    """
    Level-4.2: Select the REF of GPP and RECO as ONEFlux does (``GPP_NT_VUT_REF``, ...).

    ONEFlux partitions each of the 40 gap-filled NEE versions of the REF
    selection (u* percentiles 1.25 to 98.75) and selects a REF for GPP and
    one for RECO in its step ``ure``, by the same model efficiency as the NEE
    REF, on half-hourly, daily, weekly, monthly and yearly values. See
    :func:`diive.flux.lowres.ustar_reference.select_partitioning_reference`
    for the method and the ``ure`` details it reproduces.

    This step partitions the 40 versions and the USTAR50 scenario (the
    scenario at percentile 50, e.g. ``CUT_50``) with the variant ``method`` /
    ``mode``, as :func:`run_level42_partitioning` would, cleans the results as
    ONEFlux does before ``ure``
    (:func:`~diive.flux.lowres.ustar_reference.oneflux_ure_cleanup`) and
    selects the REF of each product. Daytime ONEFlux partitions the 41
    versions together in ONEFlux's order (1.25 to 98.75, then 50), so they
    share the days removed after a failed fit as in ONEFlux. The variant's
    own Level 4.2 results (``data.levels.level42_<variant>``) are not changed.

    The partitioning of the 41 versions makes this step slow: about 41 times
    one partitioning. For one year of half-hourly data, nighttime ONEFlux
    took about 7 seconds and daytime ONEFlux about 6 minutes in the parity
    checks.

    Needs the NEE REF: ``run_level33_ustar_detection(..., reference=True)``,
    ``run_level41_mds`` and ``run_level41_ustar_reference``. The long gaps
    that the NEE REF selection left out (``ustar_reference.result.masked``)
    are left out of the 40 versions here as well, as ONEFlux passes them on
    to ``ure``.

    .. important::

        Three differences from the ONEFlux pipeline. First, diive's u* filter
        keeps the first record above the threshold after a period below it,
        ONEFlux removes it (finding L74), so the versions and the REF can
        differ even with ``mode='oneflux'`` in MDS. Second, the ONEFlux
        pipeline gives ``ure`` the long gaps of the other threshold type
        (VUT gets the CUT gaps, CUT the VUT gaps, and with fewer than 3 years
        VUT gets none). The chain holds one threshold type and uses its own
        gaps. Third, for VUT with 3 or more years, ``ure`` takes the start of
        week 52 from the CUT USTAR50 version, here from the VUT one. That
        changes the weekly values only when USTAR50 misses a day in week 51
        (finding L395).

    The half-hourly REF of each product is added to ``fpc_df`` as its own
    series, named like the Level 4.2 columns with the REF label, e.g.
    ``GPP_NT_OF_CUT_REF`` and ``RECO_NT_OF_CUT_REF``. Records left out as
    long gaps are missing there, as in ``ure``. The REF of the daily, weekly,
    monthly and yearly values, and the USTAR50 version, mean, standard error
    and 7 percentiles across the versions (``GPP_NT_CUT_MEAN``, ``_SE``,
    ``_05`` to ``_95`` in FLUXNET), are in
    ``data.levels.partitioning_reference[variant].results[product].tables``.

    When MDS removed the long gaps (``run_level41_mds(fill_long_gaps=False)``,
    the default of ``mode='oneflux'``), the partitioning and the selection
    work on the gap-filled versions with their long gaps filled, as in
    ONEFlux. The results are then cut as in the FLUXNET product of ONEFlux:
    the REF is missing in the long gaps of the NEE REF scenario, the USTAR50
    version in those of the USTAR50 scenario, each percentile across the
    versions in those of the NEE percentile (from the QC ``nee_proc`` gives
    it, see :func:`~diive.flux.lowres.ustar_reference.nee_percentile_qc`)
    and the mean in those of any of the 7 percentiles. The standard error is
    kept. Daily, weekly, monthly and yearly values are missing when their
    period holds a removed record. The removed values are in the
    ``long_gaps`` of the record.

    Without a scenario at percentile 50, the USTAR50 column is missing and
    the weekly values start week 52 at day 351, as ``ure`` would do without
    its USTAR50 version.

    For the REddyProc variants, which ONEFlux does not run, the same
    selection is applied to their results (a diive extension): nighttime
    REddyProc is cleaned like nighttime ONEFlux, daytime REddyProc like
    daytime ONEFlux. The ``mode='diive'`` variants are cleaned and selected
    as their ONEFlux counterparts.

    Args:
        data: FluxLevelData after ``run_level41_ustar_reference``.
        method: ``'nighttime'`` or ``'daytime'``.
        mode: ``'diive'`` (default), ``'oneflux'`` or ``'reddyproc'``.
        ta: Measured air temperature column, as in :func:`run_level42_partitioning`.
        sw_in: Measured shortwave incoming radiation column.
        ta_f: Gap-filled air temperature column.
        sw_in_f: Gap-filled shortwave incoming radiation column.
        vpd_f: Gap-filled VPD column, **kPa** by default (see ``vpd_in_kpa``).
        nee_sd: Optional NEE uncertainty column, daytime REddyProc only.
        gapfill_method: Which L4.1 gap-filled NEE the partitioning uses
            (``'mds'`` default). It must have filled the 40 REF versions,
            which only MDS does by default.
        vpd_in_kpa: Whether ``vpd_f`` is in kPa (default). Daytime method only.
        verbose: Console verbosity passed to the partitioning instances (0
            silent, 1 warnings, 2 progress + report). From 1, the REF of each
            product is printed.

    Returns:
        Updated FluxLevelData with the two REF columns in ``fpc_df`` and
        ``data.levels.partitioning_reference[variant]``
        (:class:`~diive.flux.postprocessingchain.container.PartitioningReference`).
        A second call with the same variant replaces its REF, calls with other
        variants add up.

    Raises:
        RuntimeError: If the NEE REF has not been selected.
    """
    from diive.core.utils.console import console as _console
    from diive.core.utils.console import warn
    from diive.flux.lowres.ustar_reference import (
        REF_AGGREGATIONS, oneflux_ure_cleanup, select_partitioning_reference,
    )
    from diive.flux.postprocessingchain.container import PartitioningReference

    variant = partition_variant(method, mode)
    ref = data.levels.ustar_reference
    scen = data.levels.ustar_scenarios
    if ref is None or scen is None or not scen.reference_labels:
        raise RuntimeError(
            "run_level42_ustar_reference() needs the NEE REF: call "
            "run_level33_ustar_detection(..., reference=True), run_level41_mds() and "
            "run_level41_ustar_reference() first.")
    labels = list(scen.reference_labels)
    lab50 = next((lab for lab, p in scen.percentiles.items() if p == 50.0), None)
    if lab50 is None:
        warn("run_level42_ustar_reference: no u* scenario at percentile 50, so no USTAR50 "
             "version. Its column stays empty and week 52 starts at day 351, as in ure "
             "without USTAR50.", verbose=verbose)
    # Only MDS fills the 40 REF versions. Without this check NT_* failed only
    # after the main partitioning had run, and DT_OF silently partitioned the
    # versions without nee_f (L417).
    if gapfill_method is not None and variant != 'dt_rp':
        filled = data.gapfilled_cols().get(gapfill_method, {})
        needed = labels + ([lab50] if lab50 is not None else [])
        missing = [lab for lab in needed if lab not in filled]
        if missing:
            raise ValueError(
                f"run_level42_ustar_reference(gapfill_method={gapfill_method!r}): L4.1 "
                f"method {gapfill_method!r} did not fill {len(missing)} of the "
                f"{len(needed)} u* versions the REF needs (e.g. {missing[0]}). "
                f"run_level41_mds() fills them all: use gapfill_method='mds'.")

    rule(f"Level 4.2: REF of GPP and RECO (ONEFlux ure), variant {variant}",
         verbose=verbose)
    # Partition the 41 versions in a scratch container, without the variant's
    # own results: they are not touched, and its USTAR50 columns would clash.
    attr = f'level42_{variant}'
    scratch = replace(data, levels=replace(data.levels, **{attr: {}}))
    scratch = run_level42_partitioning(
        scratch, method=method, mode=mode, ta=ta, sw_in=sw_in, ta_f=ta_f, sw_in_f=sw_in_f,
        vpd_f=vpd_f, nee_sd=nee_sd, gapfill_method=gapfill_method, vpd_in_kpa=vpd_in_kpa,
        scenarios=labels + ([lab50] if lab50 else []), verbose=verbose)
    instances = dict(getattr(scratch.levels, attr))
    del scratch

    data = clear_partitioning_reference(data, variant)
    pre_columns = list(data.fpc_df.columns)
    fpc_df = data.fpc_df.copy()
    tag = _VARIANT_TAGS[variant]
    cleaned = {lab: oneflux_ure_cleanup(instances[lab].results[f'RECO_{tag}'],
                                        instances[lab].results[f'GPP_{tag}'], method)
               for lab in instances}
    percentiles = [scen.percentiles[lab] for lab in labels]
    gap_masks = _ure_long_gap_masks(data, labels, ref.scenario, lab50)
    columns, scenarios, results, long_gaps = {}, {}, {}, {}
    for prod, pos in (('GPP', 1), ('RECO', 0)):
        values = pd.DataFrame({lab: cleaned[lab][pos] for lab in labels})
        res = select_partitioning_reference(
            values, percentiles, ust50=cleaned[lab50][pos] if lab50 else None,
            mask=ref.result.masked, threshold_type=scen.threshold_type)
        if gap_masks is not None:
            res, long_gaps[prod] = _mask_ure_tables(res, gap_masks, data.fpc_df.index)
        col = f'{prod}_{tag}_{ref.label}'
        if col in fpc_df.columns:
            raise RuntimeError(f"run_level42_ustar_reference: column {col!r} already exists "
                               f"in fpc_df.")
        fpc_df[col] = _series_on_index(res.tables['HH']['REF'], fpc_df.index)
        columns[prod] = col
        scenarios[prod] = {agg: (labels[res.index[agg]] if res.index[agg] >= 0 else None)
                           for agg in REF_AGGREGATIONS}
        results[prod] = res
        if verbose:
            _console.print(f"{prod} ({variant}):")
            _console.print(res.summary())

    record = PartitioningReference(variant=variant, label=ref.label, columns=columns,
                                   scenarios=scenarios, results=results, instances=instances,
                                   long_gaps=long_gaps)
    refs = {**data.levels.partitioning_reference, variant: record}
    final = replace(data, fpc_df=fpc_df,
                    levels=replace(data.levels, partitioning_reference=refs),
                    level_ids=append_level_id(data.level_ids, _LEVEL42_IDSTR))
    return replace(final, added_columns=record_added_columns(final, f'L4.2_ref_{variant}',
                                                             pre_columns))
