"""
LEVEL INIT: BUILD INITIAL FLUXLEVELDATA CONTAINER
==================================================

Constructs a ``FluxLevelData`` from raw EddyPro data: adds potential
radiation and the day/night flags, and assembles the frozen ``FluxMeta`` record.

Part of the diive library: https://github.com/holukas/diive
"""

from __future__ import annotations

from pandas import DataFrame

from diive.core.utils.console import detail, info, rule
from diive.variables import daytime_nighttime_flag_from_swinpot
from diive.variables.radiation import potrad
from diive.flux.postprocessingchain.container import NIGHTTIME_COL, FluxLevelData, FluxMeta
from diive.flux.lowres.common import detect_fluxbasevar


def init_flux_data(
        df: DataFrame,
        fluxcol: str,
        site_lat: float,
        site_lon: float,
        utc_offset: int,
        nighttime_threshold: float = 20,
        daytime_accept_qcf_below: int = 2,
        nighttime_accept_qcf_below: int = 2,
        ustarcol: str | None = None,
        roles=None,
        decisions=None,
        derived=None,
        **legacy,
) -> FluxLevelData:
    """
    Build the initial FluxLevelData container from raw EddyPro data.

    Adds potential radiation (``SW_IN_POT``) and the day/night flags
    ``NIGHTTIME`` and ``DAYTIME`` to the working dataframe, assembles the frozen
    FluxMeta record, and returns a FluxLevelData ready for the first level
    callable.

    ``NIGHTTIME`` is 1 where ``SW_IN_POT`` is below ``nighttime_threshold`` and
    0 elsewhere (``DAYTIME`` is the opposite). ``SW_IN_POT`` is never missing,
    so every record is day or night. ``NIGHTTIME`` is the one night of all diive
    steps of the chain: the day/night QCF settings, the Level-3.2 tests for day
    and night and for negative values at night, the wet-night gap-filling and
    the reports. It is part of the output (``merged_df()``). A ``NIGHT`` column
    of the input (EddyPro) is not used or changed. The published methods (USTAR
    detection, MDS, partitioning) keep their own night, as in ONEFlux and
    REddyProc.

    Args:
        df: Input DataFrame containing flux and meteorological data.
        fluxcol: Name of the raw flux column (e.g. 'FC', 'LE', 'H').
        site_lat: Site latitude (decimal degrees).
        site_lon: Site longitude (decimal degrees).
        utc_offset: UTC offset in hours.
        nighttime_threshold: Potential radiation threshold (W m-2) below
            which records are nighttime (``NIGHTTIME`` = 1). Defaults to 20.
        daytime_accept_qcf_below: QCF threshold for daytime data retention.
            Records with QCF **below** this value are kept; those at or above
            are set to NaN.  Allowed values:

            - ``1`` — keep only QCF=0 (all tests pass).  Strictest.
            - ``2`` (default) — keep QCF=0 and QCF=1 (soft warnings tolerated).
              This matches the conventional FLUXNET / Swiss FluxNet choice
              (Papale et al. 2006, Reichstein et al. 2005) and maximises
              data availability while still rejecting hard failures.

            **QCF value meanings:**

            - ``QCF=0`` — all quality tests passed; highest confidence.
            - ``QCF=1`` — one or more soft warnings (minor issues); marginal quality.
            - ``QCF=2`` — at least one hard failure or many soft warnings; rejected.

        nighttime_accept_qcf_below: Same as ``daytime_accept_qcf_below`` but
            applied to nighttime records.  Defaults to 2, the conventional
            FLUXNET treatment.
        ustarcol: Name of the friction velocity column. ``None`` (default):
            the column of the ``ustar`` role, else ``'USTAR'``.
        roles: Optional :class:`~diive.flux.postprocessingchain.roles.Roles`
            that say which column holds which driver, and in which unit.
            They are matched to the columns of ``df`` and printed. A role in
            another unit than the chain's gets a converted column in
            ``full_df`` (``VPD_F`` in hPa gives ``VPD_F_kPa``). The matched
            roles are kept in ``data.meta.roles``, and ``run_chain`` fills
            the empty column fields of ``FluxConfig`` from them.
        decisions: Optional :class:`~diive.preprocessing.decisions.DecisionLog`
            (or the path of a decision file) with manual decisions. Decisions
            on other columns (drivers, u*) are applied here, to ``full_df``.
            Removals of the flux are applied as the first Level 3.2 test
            (manual removal, by ``make_level32_detector``), so they show in
            the flags. A ``set_value`` decision on the flux is not allowed.
            A decision on a column also changes the columns calculated from it:
            the converted column of a role (``VPD_F_kPa`` from ``VPD_F``) and
            the columns in ``derived``.
            The decisions and the records they change are kept in
            ``data.meta.decisions``.
        derived: Optional columns of ``df`` that were calculated from another
            column, as in ``[input.derived]`` of a site file: ``{name:
            {'from': column, 'factor': ..., 'offset': ...}}``. Used only to
            apply ``decisions`` to them. They are not calculated here.

    Returns:
        FluxLevelData ready to be passed to run_level2().

    Raises:
        ValueError: If ``df.index`` has no frequency set and its time
            resolution cannot be detected, or if ``df`` already has a column
            ``SW_IN_POT``, ``DAYTIME`` or ``NIGHTTIME``.
        TypeError: For ``swin_col``, which was removed: the day/night flags
            always come from ``SW_IN_POT``.

    Note:
        **Regular time grid:** the levels need a timestamp index without
        missing timestamps. If ``df.index`` has no frequency set, the data are
        put on a regular grid at the detected time resolution: missing
        timestamps are added as empty (NaN) records, and records that are not
        on the grid are removed with a warning that gives their number.
        ``df`` itself is not changed.

        **Timestamp convention:** the levels work on timestamps at the middle
        of the averaging period. An index named ``TIMESTAMP_START`` or
        ``TIMESTAMP_END`` is shifted by half a time step and renamed
        ``TIMESTAMP_MIDDLE``, in ``fpc_df`` and ``full_df``, and all level
        outputs keep these timestamps. An index with any other name is taken
        as the middle of the period and kept as it is. ``df`` itself is not
        changed. To write the results with START or END timestamps, add them
        with ``dv.times.format_timestamp``.

        **FC → NEE rename:** when ``fluxcol='FC'``, the output column produced
        by Level-3.1 (storage-corrected flux) is automatically named ``NEE``
        following the FLUXNET convention.  All subsequent level outputs and
        gap-filling results use ``NEE`` as the base name.  For any other flux
        (e.g. ``'LE'``, ``'H'``, ``'FCH4'``), the original column name is kept.
    """
    if 'swin_col' in legacy:
        raise TypeError(
            "init_flux_data(): 'swin_col' was removed. The chain's day/night flag NIGHTTIME "
            "always comes from potential radiation (SW_IN_POT below nighttime_threshold), "
            "so every step of the chain uses the same night and no record is without one.")
    if legacy:
        raise TypeError(f"init_flux_data() got an unexpected keyword argument "
                        f"'{next(iter(legacy))}'")

    matched = ()
    if roles is not None:
        from diive.flux.postprocessingchain.roles import add_role_columns
        matched = roles.resolve(df.columns)
        df = add_role_columns(df, matched)
        if matched:
            info("Roles" + (f" ({roles.convention} names)" if roles.convention else "") + ": "
                 + ", ".join(f"{m.role} = {m.column} ({m.unit})"
                             + (f" -> {m.chain_column}" if m.chain_column != m.column else "")
                             for m in matched))
        else:
            info("Roles: no role matches a column of the data")
    if ustarcol is None:
        ustarcol = next((m.column for m in matched if m.role == 'ustar'), 'USTAR')

    required = [fluxcol, ustarcol]
    missing = [c for c in required if c not in df.columns]
    if missing:
        from diive.core.utils.names import did_you_mean
        from diive.flux.postprocessingchain.roles import columns_hint
        raise KeyError(
            f"Column(s) not found in the data: {missing}. "
            f"{did_you_mean(missing, df.columns, columns_hint(df.columns))}"
        )

    # Reserved column names this function computes and writes into full_df.
    # full_df is the read-only driver source for downstream levels; silently
    # overwriting a user-supplied column with the same name would mean the
    # user's data is replaced by ours without them noticing.
    reserved = ('SW_IN_POT', 'DAYTIME', NIGHTTIME_COL)
    conflicts = [c for c in reserved if c in df.columns]
    if conflicts:
        raise ValueError(
            f"Input df already contains reserved column(s) {conflicts}. "
            f"init_flux_data() computes these from the site coordinates and "
            f"writes them into full_df, which is treated as a read-only "
            f"driver source by later levels. Rename or drop these columns "
            f"before calling init_flux_data()."
        )

    # The levels need a regular index: L3.2 outlier detection regularizes its
    # series, and its result must line up with fpc_df again. An index without
    # a set frequency (missing timestamps) is put on a regular grid once, here.
    from diive.core.times.times import DetectFrequency, continuous_timestamp_freq
    try:
        detected = DetectFrequency(df.index).get()
    except Exception as e:
        if df.index.freq is None:
            raise ValueError(
                "init_flux_data() cannot detect the time resolution of the input "
                "data, and the chain needs a regular timestamp index. Check the "
                "timestamp index (sorted, no duplicates, mostly one time step), or "
                "set the time step yourself, for example df = df.asfreq('30min')."
            ) from e
        detected = None

    # Frequency sanity check. The flux post-processing chain's defaults
    # (``outlier_window_length=48*13``, ``_default_engineer`` rolling
    # windows of 4/12/48 records, the 13-day Hampel window) assume a
    # half-hourly (30-min) sampling rate. Inputs at a different rate will
    # silently get a window that does not correspond to the documented
    # duration. Warn (don't fail) so users with hourly or finer-resolution
    # data can scale the relevant FluxConfig fields themselves.
    if detected is not None and detected != '30min':
        import warnings
        warnings.warn(
            f"Input timestamp index has detected frequency {detected!r}, but "
            f"the flux post-processing chain's defaults (outlier_window_length, "
            f"_default_engineer rolling windows, Hampel window length) assume "
            f"30-min sampling. The chain will run, but durations expressed in "
            f"records — e.g. ``48 * 13`` records = '13 days at 30 min' — will "
            f"correspond to different time spans at your frequency. Scale "
            f"FluxConfig.outlier_window_length yourself (e.g. ``24 * 13`` for "
            f"hourly to preserve the 13-day window) and consider passing a "
            f"custom FeatureEngineer via the composable API.",
            UserWarning,
            stacklevel=2,
        )

    rule(f"Initializing flux data: {fluxcol}")

    if df.index.freq is None:
        # Records off the grid are removed and announced by the helper.
        # continuous_timestamp_freq returns a new frame, so the caller's df
        # stays unchanged.
        regular = continuous_timestamp_freq(data=df, freq=detected)
        n_added = int((~regular.index.isin(df.index)).sum())
        if n_added:
            info(f"Added {n_added} missing timestamps as empty records "
                 f"(regular {detected} time grid)")
        df = regular

    full_df = df.copy()

    # The levels work on TIMESTAMP_MIDDLE: potential radiation (day/night) is
    # computed at the index timestamps, and the L3.2 detector moves a START or
    # END index to MIDDLE, after which its flags no longer match fpc_df (L441).
    # Shifted on the copy, after the grid is regular, so the frequency is known.
    # An index with another name is taken as MIDDLE, as before.
    if full_df.index.name in ('TIMESTAMP_START', 'TIMESTAMP_END'):
        from diive.core.times.times import convert_series_timestamp_to_middle
        name_before = full_df.index.name
        first_before = full_df.index[0]
        full_df = convert_series_timestamp_to_middle(full_df)
        info(f"Timestamp index converted from {name_before} to TIMESTAMP_MIDDLE "
             f"(first record {first_before} -> {full_df.index[0]}). "
             f"All levels and outputs use TIMESTAMP_MIDDLE.")

    applied = ()
    if decisions is not None:
        from diive.preprocessing.decisions import DecisionLog
        log = decisions if isinstance(decisions, DecisionLog) else DecisionLog.read(decisions)
        log.check_utc_offset(utc_offset)
        bad = [d for d in log.for_variable(fluxcol) if d.action != 'remove']
        if bad:
            raise ValueError(f"Decision on the flux {fluxcol!r}: only action 'remove' is "
                             f"allowed, got {bad[0].action!r} ({bad[0].start} to {bad[0].end}).")
        # The converted and derived columns exist already, and the levels read them.
        from diive.flux.postprocessingchain.roles import role_links
        links = role_links(matched)
        for name, spec in (derived or {}).items():
            links.setdefault(spec['from'], []).append((name, spec['factor'], spec['offset']))
        full_df, applied_other = log.apply(full_df, skip=(fluxcol,), linked=links)
        applied_flux = log.count(full_df, fluxcol)
        order = {id(a.decision): a for a in applied_other + applied_flux}
        applied = tuple(order[id(d)] for d in log.decisions)
        if applied:
            info(f"Decisions: {len(applied)} from the decision log "
                 f"({len(applied_flux)} on {fluxcol}, applied at Level 3.2)")

    fluxbasevar = detect_fluxbasevar(fluxcol=fluxcol)

    # Working dataframe: flux + ustar only at this stage
    fpc_df = full_df[[fluxcol, ustarcol]].copy()

    # One night for all diive steps of the chain: potential radiation below the
    # threshold. Potential radiation is never missing, so every record is day or
    # night. FlagQCF and the Level-3.2 tests read NIGHTTIME from fpc_df.
    swinpot = potrad(timestamp_index=fpc_df.index,
                     lat=site_lat, lon=site_lon, utc_offset=utc_offset)
    swinpot_col = str(swinpot.name)
    fpc_df[swinpot_col] = swinpot
    info(f"Potential radiation calculated ({swinpot_col})")
    daytime_flag, nighttime_flag = daytime_nighttime_flag_from_swinpot(
        swinpot=swinpot, nighttime_threshold=nighttime_threshold,
        daytime_col='DAYTIME', nighttime_col=NIGHTTIME_COL)
    fpc_df[str(daytime_flag.name)] = daytime_flag
    fpc_df[NIGHTTIME_COL] = nighttime_flag
    n_night = int(nighttime_flag.sum())
    info(f"Day/night flag {NIGHTTIME_COL}: 1 where {swinpot_col} < {nighttime_threshold} W m-2 "
         f"({n_night:,} night, {len(fpc_df) - n_night:,} day records)")
    new_cols_to_mirror = [swinpot_col, str(daytime_flag.name), NIGHTTIME_COL]

    # Mirror new columns back into full_df so they are available as ML
    # features in later levels. Reserved-name check above guarantees these
    # do not collide with user-supplied columns.
    for col in new_cols_to_mirror:
        full_df[col] = fpc_df[col].copy()
        detail(f"Added column {col}")

    # CO2 flux (FC) is renamed to NEE during Level-3.1
    outname = 'NEE' if fluxcol == 'FC' else fluxcol

    meta = FluxMeta(
        fluxcol=fluxcol,
        fluxbasevar=fluxbasevar,
        ustarcol=ustarcol,
        swinpot_col=swinpot_col,
        site_lat=site_lat,
        site_lon=site_lon,
        utc_offset=utc_offset,
        nighttime_threshold=nighttime_threshold,
        daytime_accept_qcf_below=daytime_accept_qcf_below,
        nighttime_accept_qcf_below=nighttime_accept_qcf_below,
        outname=outname,
        roles=matched,
        decisions=applied,
    )

    return FluxLevelData(
        fpc_df=fpc_df,
        full_df=full_df,
        filteredseries=None,
        meta=meta,
    )
