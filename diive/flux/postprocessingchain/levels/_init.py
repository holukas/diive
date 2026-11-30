"""
LEVEL INIT: BUILD INITIAL FLUXLEVELDATA CONTAINER
==================================================

Constructs a ``FluxLevelData`` from raw EddyPro data: adds potential
radiation, day/night flags, and assembles the frozen ``FluxMeta`` record.

Part of the diive library: https://github.com/holukas/diive
"""

from __future__ import annotations

from pandas import DataFrame

from diive.core.utils.console import detail, info, rule
from diive.variables import daytime_nighttime_flag_from_swinpot
from diive.variables.radiation import potrad
from diive.flux.postprocessingchain.container import FluxLevelData, FluxMeta
from diive.flux.lowres.common import detect_fluxbasevar


def init_flux_data(
        df: DataFrame,
        fluxcol: str,
        site_lat: float,
        site_lon: float,
        utc_offset: int,
        nighttime_threshold: float = 20,
        daytime_accept_qcf_below: int = 1,
        nighttime_accept_qcf_below: int = 1,
        ustarcol: str = 'USTAR',
        swin_col: str | None = None,
) -> FluxLevelData:
    """
    Build the initial FluxLevelData container from raw EddyPro data.

    Adds potential radiation and day/night flags to the working dataframe,
    assembles the frozen FluxMeta record, and returns a FluxLevelData ready
    for the first level callable.

    Args:
        df: Input DataFrame containing flux and meteorological data.
        fluxcol: Name of the raw flux column (e.g. 'FC', 'LE', 'H').
        site_lat: Site latitude (decimal degrees).
        site_lon: Site longitude (decimal degrees).
        utc_offset: UTC offset in hours.
        nighttime_threshold: Potential radiation threshold (W m-2) below
            which records are treated as nighttime. Defaults to 20.
        daytime_accept_qcf_below: QCF threshold for daytime data retention.
            Records with QCF **below** this value are kept; those at or above
            are set to NaN.  Allowed values:

            - ``1`` (default) — keep only QCF=0 (all tests pass).  Strictest.
            - ``2`` — keep QCF=0 and QCF=1 (soft warnings tolerated).
              This matches the conventional FLUXNET / Swiss FluxNet choice
              (Papale et al. 2006, Reichstein et al. 2005) and maximises
              data availability while still rejecting hard failures.

            **QCF value meanings:**

            - ``QCF=0`` — all quality tests passed; highest confidence.
            - ``QCF=1`` — one or more soft warnings (minor issues); marginal quality.
            - ``QCF=2`` — at least one hard failure or many soft warnings; rejected.

        nighttime_accept_qcf_below: Same as ``daytime_accept_qcf_below`` but
            applied to nighttime records.  Defaults to 1.  Set to 2 for the
            conventional FLUXNET treatment.
        ustarcol: Name of the friction velocity column. Defaults to 'USTAR'.
        swin_col: Optional name of a measured shortwave-incoming radiation
            column in ``df`` (W m-2) to use as the source for day / night
            flag derivation. When ``None`` (default), the chain computes
            potential shortwave radiation from ``site_lat`` / ``site_lon`` /
            ``utc_offset`` via :func:`~diive.variables.radiation.potrad` and
            writes it under the name ``SW_IN_POT`` — this is the
            recommended choice because potential radiation is cloud- and
            sensor-independent and gives reliable diurnal classification
            even under heavy cloud cover. Override this only when you have
            a deliberate reason (e.g. high-latitude topographic shadowing
            that ``potrad`` cannot resolve, or a pre-validated site-specific
            day / night source). The supplied column is then used directly
            (no copy renamed to ``SW_IN_POT``) — ``data.meta.swinpot_col``
            stores whichever column name actually drives the flags.

    Returns:
        FluxLevelData ready to be passed to run_level2().

    Raises:
        ValueError: If ``df.index`` has no frequency set and its time
            resolution cannot be detected.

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
    required = [fluxcol, ustarcol]
    if swin_col is not None:
        required.append(swin_col)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(
            f"Column(s) not found in df: {missing}. "
            f"Available columns: {list(df.columns)}"
        )

    # Reserved column names this function computes and writes into full_df.
    # full_df is the read-only driver source for downstream levels; silently
    # overwriting a user-supplied column with the same name would mean the
    # user's data is replaced by ours without them noticing. ``SW_IN_POT`` is
    # only reserved when we are about to compute potential radiation (i.e.
    # the user did NOT supply their own ``swin_col``).
    reserved = ('DAYTIME', 'NIGHTTIME')
    if swin_col is None:
        reserved = ('SW_IN_POT', *reserved)
    conflicts = [c for c in reserved if c in df.columns]
    if conflicts:
        raise ValueError(
            f"Input df already contains reserved column(s) {conflicts}. "
            f"init_flux_data() computes these from the day/night source and "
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

    fluxbasevar = detect_fluxbasevar(fluxcol=fluxcol)

    # Working dataframe: flux + ustar only at this stage
    fpc_df = full_df[[fluxcol, ustarcol]].copy()

    # Day/night source: by default we compute potential shortwave-incoming
    # radiation from lat/lon/UTC offset (cloud- and sensor-independent). If
    # the user supplied a measured ``swin_col`` we use that directly — they
    # have a deliberate reason (e.g. topographic shadowing not captured by
    # potrad). Either way the chain writes ``DAYTIME`` / ``NIGHTTIME`` flags
    # derived from this source; ``meta.swinpot_col`` records whichever
    # column actually drives them.
    new_cols_to_mirror: list[str] = []
    if swin_col is None:
        swinpot = potrad(timestamp_index=fpc_df.index,
                          lat=site_lat, lon=site_lon, utc_offset=utc_offset)
        swinpot_col = str(swinpot.name)
        fpc_df[swinpot_col] = swinpot
        new_cols_to_mirror.append(swinpot_col)
        info(f"Potential radiation calculated ({swinpot_col})")
        daynight_source = swinpot
    else:
        swinpot_col = swin_col
        # Already in full_df, but FlagQCF reads the day/night source from
        # fpc_df, as it reads SW_IN_POT (L442).
        fpc_df[swinpot_col] = full_df[swin_col].copy()
        daynight_source = fpc_df[swinpot_col]
        info(f"Using measured SW_IN column {swin_col!r} for day/night flags")

    daytime_flag, nighttime_flag = daytime_nighttime_flag_from_swinpot(
        swinpot=daynight_source,
        nighttime_threshold=nighttime_threshold,
        daytime_col='DAYTIME',
        nighttime_col='NIGHTTIME')
    daytime_flag_col = str(daytime_flag.name)
    nighttime_flag_col = str(nighttime_flag.name)
    info(f"Day/night flags: {daytime_flag_col}, {nighttime_flag_col}")

    fpc_df[daytime_flag_col] = daytime_flag.copy()
    fpc_df[nighttime_flag_col] = nighttime_flag.copy()
    new_cols_to_mirror.extend([daytime_flag_col, nighttime_flag_col])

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
    )

    return FluxLevelData(
        fpc_df=fpc_df,
        full_df=full_df,
        filteredseries=None,
        meta=meta,
    )
