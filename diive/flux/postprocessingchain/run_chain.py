"""
RUN CHAIN: SINGLE-CALL FLUX POST-PROCESSING DRIVER
===================================================

Convenience function that drives the full Swiss FluxNet post-processing chain
(L2 -> L3.1 -> L3.2 -> L3.3 -> L4.1, optionally L4.2) from one ``FluxConfig``.

For custom L3.2 outlier pipelines or custom feature engineering, drop down to
the composable per-level API documented in the package docstring.

Part of the diive library: https://github.com/holukas/diive
"""

from __future__ import annotations

import dataclasses

from diive.core.utils.console import info, rule
from diive.flux.postprocessingchain.container import (
    DEFAULT_LEVEL2_TEST_SETTINGS,
    FluxConfig,
    FluxLevelData,
)
from diive.flux.postprocessingchain.levels import (
    flag_flux_limits,
    make_level32_detector,
    run_level2,
    run_level31,
    run_level32,
    run_level33_constant_ustar,
    run_level33_ustar_detection,
    run_level41_mds,
    run_level41_rf,
    run_level41_ustar_reference,
    run_level41_xgb,
    run_level41_xgb_wetnight,
    run_level42_daytime_diive,
    run_level42_daytime_oneflux,
    run_level42_daytime_reddyproc,
    run_level42_nighttime_diive,
    run_level42_nighttime_oneflux,
    run_level42_nighttime_reddyproc,
    run_level42_ustar_reference,
)


#: Random forest settings of run_chain. The cost of the SHAP values goes with the rows and the
#: leaves: with fully grown trees and all rows, one site-year takes hours. Depth 15 gave the same
#: test scores as fully grown trees (CH-LAE 2024, L494).
_RF_SETTINGS = {'max_depth': 15, 'shap_max_rows': 500}

#: Levels of run_chain, in order (``until`` takes one of them).
CHAIN_LEVELS = ('L2', 'L3.1', 'L3.2', 'L3.3', 'L4.1', 'L4.2')

#: L4.2 partitioning: which FluxConfig driver-column fields each variant flag
#: requires. The nighttime variants also need an L4.1 gap-filled NEE — that is
#: validated separately against partition_gapfill_method.
_PARTITION_REQUIRED: dict[str, tuple[str, ...]] = {
    'partition_nighttime_oneflux': ('partition_ta', 'partition_sw_in', 'partition_ta_f'),
    'partition_nighttime_reddyproc': ('partition_ta', 'partition_sw_in', 'partition_ta_f'),
    'partition_daytime_reddyproc': ('partition_ta_f', 'partition_vpd_f', 'partition_sw_in_f'),
    'partition_daytime_oneflux': ('partition_ta', 'partition_sw_in', 'partition_ta_f',
                                  'partition_sw_in_f', 'partition_vpd_f'),
    'partition_nighttime_diive': ('partition_ta', 'partition_sw_in', 'partition_ta_f'),
    'partition_daytime_diive': ('partition_ta', 'partition_sw_in', 'partition_ta_f',
                                'partition_sw_in_f', 'partition_vpd_f'),
}

#: The FluxConfig flag of each L4.1 method; prepare_chain turns on the flag of
#: the main method (gapfill_main), so the checks and roles see it as enabled.
_GAPFILL_FLAGS = {'mds': 'gapfill_mds', 'rf': 'gapfill_rf', 'xgb': 'gapfill_xgb',
                  'xgbwn': 'gapfill_xgb_wetnight'}


# FluxConfig fields of each level: the first level that uses the field.
_CONFIG_FIELDS_BY_LEVEL: dict[str, tuple[str, ...]] = {
    'L2': ('fluxcol', 'level2_test_settings', 'signal_strength_col'),
    'L3.1': ('set_storage_to_zero', 'gapfill_storage_term', 'storage_col',
             'screen_storage_term', 'storage_screening', 'storage_concentration_col',
             'storage_restart_screening', 'storage_concentration_valid',
             'screen_storage_outliers', 'storage_interpolation_limit'),
    'L3.2': ('outlier_window_length', 'outlier_sigma_daytime', 'outlier_sigma_nighttime',
             'outlier_absolute_limits'),
    'L3.3': ('ustar_detection_mode', 'ustar_thresholds', 'ustar_labels',
             'ustar_bootstrap_ta_col', 'ustar_bootstrap_swin_col',
             'ustar_bootstrap_detection_mode', 'ustar_bootstrap_n_iter',
             'ustar_bootstrap_n_jobs', 'ustar_bootstrap_percentiles', 'ustar_nighttime_only',
             'ustar_swin_col', 'ustar_threshold_type', 'ustar_reference'),
    'L4.1': ('gapfill_main', 'gapfill_mds', 'gapfill_rf', 'gapfill_xgb', 'gapfill_xgb_wetnight',
             'gapfilling_features', 'gapfill_reduce_features', 'wetnight_wet', 'wetnight_ta',
             'wetnight_dry', 'wetnight_min_records', 'mds_swin', 'mds_ta', 'mds_vpd',
             'mds_mode', 'mds_fill_long_gaps', 'mds_swin_qc', 'mds_ta_qc', 'mds_vpd_qc'),
    'L4.2': ('partition_nighttime_oneflux', 'partition_nighttime_reddyproc',
             'partition_daytime_reddyproc', 'partition_daytime_oneflux',
             'partition_nighttime_diive', 'partition_daytime_diive', 'partition_method',
             'partition_mode', 'partition_gapfill_method', 'partition_ta', 'partition_sw_in',
             'partition_ta_f', 'partition_sw_in_f', 'partition_vpd_f', 'partition_nee_sd',
             'partition_vpd_in_kpa', 'partition_reference'),
}


class MissingFieldsError(ValueError):
    """``FluxConfig`` fields that the enabled features need are not set.

    ``missing`` lists them, each with the reason. ``config`` is the config after
    the preset and the roles.
    """

    def __init__(self, text: str, missing: list, config: FluxConfig):
        super().__init__(text)
        self.missing = tuple(missing)
        self.config = config


def config_fields_by_level() -> dict[str, tuple[str, ...]]:
    """The ``FluxConfig`` fields of each level of the chain.

    Each field belongs to the first level that uses it. For example
    ``ustar_reference`` belongs to ``'L3.3'`` (it adds the REF percentiles),
    although Level 4.1 reads it too. ``fluxcol`` belongs to ``'L2'``. A
    changed field makes the result of its level and of all later levels out
    of date.

    Returns:
        ``{level: (field, ...)}`` for the levels in ``CHAIN_LEVELS``.
    """
    return dict(_CONFIG_FIELDS_BY_LEVEL)


def _level_index(level: str | None) -> int:
    if level is None:
        return len(CHAIN_LEVELS) - 1
    if level not in CHAIN_LEVELS:
        raise ValueError(f"until must be one of {CHAIN_LEVELS} or None, got {level!r}.")
    return CHAIN_LEVELS.index(level)


def _level2_column_misses(level2_settings: dict, data: FluxLevelData) -> list[str]:
    """Input columns of the enabled Level-2 tests that are not in the data."""
    from diive.flux.postprocessingchain.levels.level2 import level2_test_inputs
    inputs = level2_test_inputs(data.meta.fluxcol, data.meta.fluxbasevar)
    # Setting keys that name another input column than the EddyPro default.
    overrides = {'gas_completeness': ('expect_nr_col', 'basevar_nr_col'),
                 'signal_strength': ('signal_strength_col',)}
    misses = []
    for test, settings in level2_settings.items():
        if not settings['apply']:
            continue
        keys = overrides.get(test, ('col',))
        cols = [settings.get(k) or default
                for k, default in zip(keys, inputs[test]['inputs'] or [None] * len(keys))]
        misses += [f"Level-2 test {test}: column {c!r}" for c in cols
                   if c is not None and c not in data.full_df.columns]
    return misses


def _storage_column_misses(config: FluxConfig, data: FluxLevelData, stop: int) -> list[str]:
    """Input columns of Level 3.1 that are not in the data."""
    if stop < _level_index('L3.1') or config.set_storage_to_zero:
        return []
    from diive.flux.lowres.storage_correction import STORAGE_COLUMNS
    columns = data.full_df.columns
    storage = config.storage_col or STORAGE_COLUMNS.get(config.fluxcol)
    misses = []
    if storage is not None and storage not in columns:
        misses.append(f"storage_col={storage!r} (the storage term of {config.fluxcol}. If the "
                      f"data have none, use set_storage_to_zero = true)")
    for fld in ('storage_concentration_col', 'storage_concentration_valid'):
        value = getattr(config, fld)
        if isinstance(value, str) and value not in columns:
            misses.append(f"{fld}={value!r}")
    return misses


def _filters_ustar(config: FluxConfig) -> bool:
    """True if Level 3.3 detects thresholds or has a threshold above 0."""
    if config.ustar_detection_mode == 'bootstrap':
        return True

    def values(thr):
        for v in (thr.values() if isinstance(thr, dict) else thr or ()):
            if isinstance(v, dict):
                yield from values(v)
            else:
                yield v
    return any(v > 0 for v in values(config.ustar_thresholds))


def _invalid_values(config: FluxConfig, stop: int) -> list[str]:
    """Settings with a value out of its valid range, for the levels up to
    ``stop`` (index in ``CHAIN_LEVELS``). Empty if all are valid."""
    import math
    import numbers

    import pandas as pd

    def number(v) -> bool:
        return isinstance(v, numbers.Real) and not isinstance(v, bool) and math.isfinite(v)

    out = []
    if stop >= _level_index('L3.1'):
        v = config.storage_interpolation_limit
        if v is not None:
            try:
                ok = isinstance(v, str) and pd.Timedelta(v) > pd.Timedelta(0)
            except ValueError:
                ok = False
            if not ok:
                out.append(f"storage_interpolation_limit={v!r} (must be a duration such as "
                           f"'2h', or None)")
    if stop >= _level_index('L3.2'):
        for name in ('outlier_sigma_daytime', 'outlier_sigma_nighttime'):
            v = getattr(config, name)
            if v is not None and not (number(v) and v > 0):
                out.append(f"{name}={v!r} (must be a number above 0)")
        v = config.outlier_window_length
        if v is not None and not (isinstance(v, numbers.Integral) and not isinstance(v, bool)
                                  and v >= 1):
            out.append(f"outlier_window_length={v!r} (must be a number of records, 1 or more)")
    if stop >= _level_index('L3.3'):
        thr = config.ustar_thresholds
        if config.ustar_detection_mode == 'constant' and thr:
            values = (list(thr) if not isinstance(thr, dict) else
                      [x for v in thr.values() for x in (v.values() if isinstance(v, dict) else [v])])
            bad = [x for x in values if not (number(x) and x >= 0)]
            if bad:
                out.append(f"ustar_thresholds {bad} (u* thresholds must be numbers, "
                           f"0 or more, in m s-1)")
            labels = config.ustar_labels
            if labels is not None and not isinstance(thr, dict) and len(labels) != len(thr):
                out.append(f"ustar_labels {list(labels)} ({len(labels)} label(s) for "
                           f"{len(thr)} threshold(s): give one label per threshold)")
        if config.ustar_detection_mode == 'bootstrap':
            bad = [p for p in config.ustar_bootstrap_percentiles if not (number(p) and 0 < p < 100)]
            if bad:
                out.append(f"ustar_bootstrap_percentiles {bad} (must be between 0 and 100)")
    return out


def prepare_chain(data: FluxLevelData, config: FluxConfig, *, preset: str | None = None,
                  until: str | None = None) -> dict:
    """Check ``config`` against ``data`` as ``run_chain`` does, without running a level.

    Applies the preset and the roles, switches off the levels after
    ``until`` and checks every field and column the remaining levels need.
    In the effective config the flag of the main gap-filling method
    (``gapfill_main``) is on, and ``partition_gapfill_method=None`` is
    replaced by the main method.

    Returns:
        Dict with ``config`` (the effective ``FluxConfig``), ``level2`` (the
        Level 2 test settings), ``partitioning`` (the enabled
        ``partition_*`` flags) and ``levels`` (the levels that will run).

    Raises:
        ValueError: A required field is missing or a value is not valid.
        KeyError: A column the levels need is not in ``data.full_df``.
    """
    if preset is not None:
        from diive.flux.postprocessingchain.presets import preset_fields, preset_overrides
        overrides = preset_overrides(config, preset)
        kept = [name for name, value in preset_fields(preset, config.fluxcol).items()
                if name not in overrides and getattr(config, name) != value]
        config = dataclasses.replace(config, **overrides)
        info(f"run_chain: preset {preset!r}"
             + (f", user settings kept: {', '.join(kept)}" if kept else ""))

    if _partition_flags(config) and _level_index(until) >= _level_index('L4.2'):
        from diive.flux.lowres.common import is_co2_flux
        if not is_co2_flux(config.fluxcol):
            raise ValueError(
                f"{config.fluxcol}: partitioning into GPP and RECO is only for a CO2 flux. "
                f"Remove the setting(s) that turn it on: partition_method or the "
                f"partition_* flags.")

    if config.gapfill_main is not None and config.gapfill_main not in _GAPFILL_FLAGS:
        raise ValueError(f"gapfill_main must be one of {tuple(_GAPFILL_FLAGS)} or None, "
                         f"got {config.gapfill_main!r}.")
    if config.gapfill_main is not None:
        config = dataclasses.replace(config, **{_GAPFILL_FLAGS[config.gapfill_main]: True})
        if config.partition_gapfill_method is None:
            config = dataclasses.replace(config, partition_gapfill_method=config.gapfill_main)

    # Levels after ``until`` do not run, so their settings are switched off
    # here: they are neither checked nor filled from the roles.
    stop = _level_index(until)
    if stop < _level_index('L4.1'):
        config = dataclasses.replace(config, gapfill_mds=False, gapfill_rf=False,
                                     gapfill_xgb=False, gapfill_xgb_wetnight=False)
    if stop < _level_index('L4.2'):
        config = dataclasses.replace(config, partition_method=None, partition_reference=False,
                                     **{flag: False for flag in _PARTITION_REQUIRED})

    if getattr(data.meta, "roles", ()):
        from diive.flux.postprocessingchain.roles import config_with_roles
        config, filled = config_with_roles(config, data.meta.roles)
        if filled:
            info("run_chain: from the roles: "
                 + ", ".join(f"{f}={getattr(config, f)!r}" for f in filled))

    if data.meta.fluxcol != config.fluxcol:
        raise ValueError(
            f"data.meta.fluxcol={data.meta.fluxcol!r} does not match "
            f"config.fluxcol={config.fluxcol!r}. Build the FluxLevelData with "
            f"the same fluxcol as the FluxConfig."
        )

    # Contextual validation: each conditional field is required only when its
    # enabling flag is on. Catch all missing fields up front so the caller
    # gets a single clear error rather than a half-completed pipeline.
    if config.ustar_detection_mode not in ('constant', 'bootstrap'):
        raise ValueError(
            f"ustar_detection_mode must be 'constant' or 'bootstrap'; "
            f"got {config.ustar_detection_mode!r}."
        )
    if config.ustar_threshold_type not in ('cut', 'vut'):
        raise ValueError(f"ustar_threshold_type must be 'cut' or 'vut'; "
                         f"got {config.ustar_threshold_type!r}.")
    _thr_by_percentile = isinstance(config.ustar_thresholds, dict)
    if config.ustar_detection_mode == 'constant' and config.ustar_thresholds:
        if config.ustar_threshold_type == 'vut' and not _thr_by_percentile:
            raise ValueError(
                "ustar_threshold_type='vut' with ustar_detection_mode='constant' needs "
                "ustar_thresholds per year: {year: {percentile: threshold}}."
                + (f" The preset {preset!r} sets ustar_threshold_type='vut'. Give the "
                   f"thresholds per year, or use the preset 'diive' (CUT)." if preset else ""))
        if config.ustar_reference and not _thr_by_percentile:
            raise ValueError(
                "ustar_reference=True with ustar_detection_mode='constant' needs "
                "ustar_thresholds keyed by percentile, including the 40 ONEFlux "
                "percentiles (ONEFLUX_REF_PERCENTILES).")
        if config.ustar_reference and stop >= _level_index('L3.3'):
            # Check here, not after L2 to L3.2 have run.
            from diive.flux.lowres.ustar_reference import ONEFLUX_REF_PERCENTILES
            thr = config.ustar_thresholds
            tables = ([v for v in thr.values() if isinstance(v, dict)]
                      if any(isinstance(v, dict) for v in thr.values()) else [thr])
            for table in tables:
                keys = {float(k) for k in table}
                missing = [p for p in ONEFLUX_REF_PERCENTILES if p not in keys]
                if missing:
                    raise ValueError(
                        f"ustar_reference=True needs a threshold for each of the 40 ONEFlux "
                        f"percentiles (ONEFLUX_REF_PERCENTILES: 1.25, 3.75, ..., 98.75). "
                        f"{len(missing)} are missing, for example {missing[0]}.")
    if config.ustar_detection_mode == 'bootstrap':
        from diive.flux.lowres.ustar_detection import USTAR_MODES
        if config.ustar_bootstrap_detection_mode not in USTAR_MODES:
            raise ValueError(
                f"ustar_bootstrap_detection_mode must be one of {USTAR_MODES}; "
                f"got {config.ustar_bootstrap_detection_mode!r}."
            )
    # The u* thresholds and their drivers are needed only when L3.3 runs.
    _ustar_runs = stop >= _level_index('L3.3')
    _missing: list[str] = []
    if config.ustar_reference and not config.gapfill_mds and stop >= _level_index('L4.1'):
        _missing.append("gapfill_mds=True (ustar_reference=True selects the REF "
                        "among the MDS gap-filled scenarios)")
    if not _ustar_runs:
        pass
    elif config.ustar_detection_mode == 'constant':
        if not config.ustar_thresholds:
            _missing.append(
                "ustar_thresholds (ustar_detection_mode='constant')"
            )
        # When the user supplies more than one threshold, requiring explicit
        # labels prevents the auto-generated CUT_0/CUT_1/... fallback from
        # silently labelling percentile-based thresholds with non-percentile
        # names (a real footgun for FLUXNET-style 16/50/84 workflows).
        elif (not _thr_by_percentile and len(config.ustar_thresholds) > 1
              and not config.ustar_labels):
            _missing.append(
                "ustar_labels (required when ustar_thresholds has more than "
                "one entry, to avoid silently mislabelling percentile-based "
                "thresholds; e.g. ['CUT_16', 'CUT_50', 'CUT_84'])"
            )
    else:  # 'bootstrap'
        if not config.ustar_bootstrap_ta_col:
            _missing.append(
                "ustar_bootstrap_ta_col (ustar_detection_mode='bootstrap')"
            )
        if not config.ustar_bootstrap_swin_col:
            _missing.append(
                "ustar_bootstrap_swin_col (ustar_detection_mode='bootstrap')"
            )
    if (_ustar_runs and config.ustar_nighttime_only
            and config.ustar_detection_mode == 'constant' and not config.ustar_swin_col):
        _missing.append("ustar_swin_col (ustar_nighttime_only=True)")
    _invalid = _invalid_values(config, stop)
    if _ustar_runs and _filters_ustar(config):
        from diive.flux.lowres.common import is_co2_flux, is_energy_flux
        if is_energy_flux(data.meta.fluxbasevar):
            # Check here, not after L2 to L3.2 have run.
            _invalid.append(
                f"ustar_thresholds: the u* filter is not for {config.fluxcol}, only for CO2, CH4 "
                f"and N2O fluxes. Set ustar_thresholds = [0] and ustar_labels = [\"CUT_NONE\"], "
                f"and do not set ustar_detection_mode. All records are then kept.")
        elif config.ustar_detection_mode == 'bootstrap' and not is_co2_flux(config.fluxcol):
            _invalid.append(
                f"ustar_thresholds: diive detects u* thresholds only for a CO2 flux, not for "
                f"{config.fluxcol}. Use the thresholds of the CO2 flux of the site. Set "
                f"ustar_thresholds and ustar_labels to the values in the report of the CO2 flux. "
                f"In a site file with a [flux.FC] table, remove the ustar_ lines instead: the "
                f"run then takes the thresholds of FC.")
    if _invalid:
        raise ValueError("FluxConfig has invalid value(s):\n"
                         + "\n".join(f"  - {m}" for m in _invalid))
    # L3.2 runs unconditionally in run_chain (L3.3 depends on it), but the
    # Hampel filter ships its own sensible defaults — window_length=48*13,
    # n_sigma_daytime/nighttime=5.5, use_differencing=True, day/night split.
    # The FluxConfig outlier_* fields are pure overrides; we don't require
    # them.
    if config.gapfill_mds:
        if not (config.mds_swin and config.mds_ta and config.mds_vpd):
            _missing.append("mds_swin / mds_ta / mds_vpd (gapfill_mds=True)")
    _gapfill_ml = config.gapfill_rf or config.gapfill_xgb or config.gapfill_xgb_wetnight
    if _gapfill_ml:
        if not config.gapfilling_features:
            _missing.append(
                "gapfilling_features (random forest or XGBoost runs: gapfill_main="
                f"{config.gapfill_main!r}, or gapfill_rf, gapfill_xgb or "
                "gapfill_xgb_wetnight=True)"
            )
    _wetnight_ta = config.wetnight_ta or config.mds_ta
    if config.gapfill_xgb_wetnight:
        if not config.wetnight_wet:
            _missing.append("wetnight_wet (gapfill_xgb_wetnight=True)")
        if not _wetnight_ta:
            _missing.append("wetnight_ta or mds_ta (gapfill_xgb_wetnight=True)")
    # ----- NEE partitioning (L4.2) -----
    # Each enabled variant requires its driver-column fields. The nighttime
    # variants additionally need the chosen L4.1 gap-filling method to be on
    # (they consume its gap-filled NEE for the GPP residual).
    partition_enabled = _partition_flags(config)
    for flag in partition_enabled:
        reason = (f"{flag}=True" if getattr(config, flag) else
                  f"partition_method={config.partition_method!r}, "
                  f"partition_mode={config.partition_mode!r}")
        for fld in _PARTITION_REQUIRED[flag]:
            if not getattr(config, fld):
                _missing.append(f"{fld} ({reason})")
    if ('partition_nighttime_oneflux' in partition_enabled
            or 'partition_nighttime_reddyproc' in partition_enabled
            or 'partition_nighttime_diive' in partition_enabled):
        _gf_on = {m: getattr(config, flag) for m, flag in _GAPFILL_FLAGS.items()}
        if config.partition_gapfill_method is None:
            _missing.append("partition_gapfill_method (gapfill_main=None: a nighttime "
                            "partitioning variant needs a gap-filled NEE)")
        elif config.partition_gapfill_method not in _gf_on:
            _missing.append(
                f"partition_gapfill_method must be one of 'mds'/'rf'/'xgb'/'xgbwn' "
                f"(got {config.partition_gapfill_method!r})"
            )
        elif not _gf_on[config.partition_gapfill_method]:
            _flag = _GAPFILL_FLAGS[config.partition_gapfill_method]
            _missing.append(
                f"{_flag}=True (required: a "
                f"nighttime partitioning variant reads its gap-filled NEE from "
                f"partition_gapfill_method={config.partition_gapfill_method!r})"
            )
    if config.partition_reference:
        if not config.ustar_reference:
            _missing.append("ustar_reference=True (partition_reference=True selects the "
                            "GPP and RECO REF after the NEE REF)")
        if not partition_enabled:
            _missing.append("a partitioning variant (partition_reference=True needs "
                            "partition_method or a partition_* flag)")
        if (config.partition_gapfill_method != 'mds'
                and any(f.startswith('partition_nighttime') for f in partition_enabled)):
            _missing.append("partition_gapfill_method='mds' (partition_reference=True: "
                            "only MDS fills the 40 REF versions the nighttime method needs)")
    if _missing:
        raise MissingFieldsError(
            "FluxConfig is missing field(s) required by the enabled features:\n"
            + "\n".join(f"  - {m}" for m in _missing)
            + "\nEither set them on the FluxConfig, declare the driver roles in "
              "init_flux_data(roles=...), or change the main gap-filling method "
              "(gapfill_main) or disable the matching extra method "
              "(gapfill_mds=False / gapfill_rf=False / gapfill_xgb=False). "
              "L3.2 cannot be disabled from run_chain — use the composable "
              "per-level API if you genuinely need to skip outlier removal.",
            _missing, config)

    # Resolve effective Level-2 test settings.
    #   - ``level2_test_settings is None``  -> use the chain defaults
    #     (ssitc, gas_completeness, spectral_correction_factor,
    #     raw_data_screening_vm97 with spikes + dropout).
    #   - ``level2_test_settings == {}``    -> user explicitly opted out
    #     of every test; warn loudly because the resulting L2 QCF then
    #     flags only fully-missing records.
    #   - ``level2_test_settings`` is a non-empty dict -> use as-is.
    # The optional ``signal_strength_col`` field opts in to the analyzer-
    # specific signal-strength test on top, with sensible LI-7200-style
    # method='discard below' / threshold=60 defaults. If the user already
    # supplied their own 'signal_strength' entry, that wins (with a
    # warning).
    import copy
    import warnings
    if config.level2_test_settings:
        # Each test with its key 'apply', so check, run and the saved settings agree
        from diive.flux.postprocessingchain.levels.level2 import check_level2_settings
        config = dataclasses.replace(
            config, level2_test_settings=check_level2_settings(config.level2_test_settings))
    if config.level2_test_settings is None:
        effective_l2 = copy.deepcopy(DEFAULT_LEVEL2_TEST_SETTINGS)
    else:
        effective_l2 = copy.deepcopy(config.level2_test_settings)
        if not effective_l2:
            warnings.warn(
                "FluxConfig.level2_test_settings={} — Level-2 will run only "
                "the always-on missing-values test, so the L2 QCF will accept "
                "essentially every record where the flux is non-NaN. This is "
                "almost certainly not what you want for a production chain; "
                "either omit the field to use the chain defaults "
                "(ssitc + gas_completeness + spectral_correction_factor + "
                "raw_data_screening_vm97), or supply your own dict.",
                UserWarning,
                stacklevel=4,
            )

    if config.signal_strength_col:
        if 'signal_strength' in effective_l2:
            warnings.warn(
                "FluxConfig.signal_strength_col is set but "
                "level2_test_settings already contains a 'signal_strength' "
                "entry — the explicit entry in level2_test_settings wins; "
                "signal_strength_col is ignored. To use the convenience "
                "field, drop the 'signal_strength' key from "
                "level2_test_settings.",
                UserWarning,
                stacklevel=4,
            )
        else:
            effective_l2['signal_strength'] = {
                'apply': True,
                'signal_strength_col': config.signal_strength_col,
                'method': 'discard below',
                'threshold': 60,
            }

    # Validate that every driver / feature column the chain will read from
    # data.full_df actually exists there. The per-level functions perform the
    # same check, but failing here lets the user fix all column-name typos
    # in one round instead of after each level runs.
    _column_misses: list[str] = _storage_column_misses(config, data, stop)
    if config.gapfill_mds:
        for _fld, _val in (('mds_swin', config.mds_swin),
                           ('mds_ta', config.mds_ta),
                           ('mds_vpd', config.mds_vpd),
                           ('mds_swin_qc', config.mds_swin_qc),
                           ('mds_ta_qc', config.mds_ta_qc),
                           ('mds_vpd_qc', config.mds_vpd_qc)):
            if _fld.endswith('_qc') and _val is None:
                continue
            if _val not in data.full_df.columns:
                _column_misses.append(f"{_fld}={_val!r}")
    if _ustar_runs and config.ustar_detection_mode == 'bootstrap':
        for _fld, _val in (('ustar_bootstrap_ta_col', config.ustar_bootstrap_ta_col),
                           ('ustar_bootstrap_swin_col', config.ustar_bootstrap_swin_col)):
            if _val not in data.full_df.columns:
                _column_misses.append(f"{_fld}={_val!r}")
    if _gapfill_ml:
        for _val in (config.gapfilling_features or ()):
            if _val not in data.full_df.columns:
                _column_misses.append(f"gapfilling_features entry {_val!r}")
    if config.gapfill_xgb_wetnight:
        for _fld, _val in (('wetnight_wet', config.wetnight_wet),
                           ('wetnight_ta' if config.wetnight_ta else 'mds_ta', _wetnight_ta),
                           ('wetnight_dry', config.wetnight_dry)):
            if _val and _val not in data.full_df.columns:
                _column_misses.append(f"{_fld}={_val!r}")
    # Columns the Level-2 quality tests read (EddyPro FLUXNET names, or the
    # column a test setting names). The tests would stop with a KeyError.
    _column_misses += _level2_column_misses(effective_l2, data)
    # Partitioning driver columns must exist in data.full_df. Dedupe across
    # variants (they share TA / SW_IN columns) so the error lists each once.
    _part_misses: dict[str, None] = {}
    for flag in partition_enabled:
        for fld in _PARTITION_REQUIRED[flag]:
            val = getattr(config, fld)
            if val and val not in data.full_df.columns:
                _part_misses[f"{fld}={val!r}"] = None
    if 'partition_daytime_reddyproc' in partition_enabled and config.partition_nee_sd:
        if config.partition_nee_sd not in data.full_df.columns:
            _part_misses[f"partition_nee_sd={config.partition_nee_sd!r}"] = None
    _column_misses.extend(_part_misses)
    if _column_misses:
        from diive.core.utils.names import did_you_mean
        from diive.flux.postprocessingchain.roles import columns_hint
        columns = data.full_df.columns
        # The first text in quotes of each entry is the column
        hints = [did_you_mean(m.split("'")[1], columns) if "'" in m else ''
                 for m in _column_misses]
        raise KeyError(
            "FluxConfig references column(s) not present in data.full_df:\n"
            + "\n".join(f"  - {m}" + (f". {h}" if h else '')
                        for m, h in zip(_column_misses, hints, strict=True))
            + f"\n{columns_hint(columns)}"
        )

    # Warn when a single threshold is passed without an explicit label —
    # the underlying function will auto-generate 'CUT_0' (positional index,
    # not percentile), and that's almost never what a FLUXNET-style user
    # wants when they supply a real threshold value like 0.18. Same idea as
    # the multi-threshold error above, just softened to a warning for the
    # single-threshold case (no risk of *silent mislabelling between*
    # scenarios — there is only one).
    if (_ustar_runs and config.ustar_detection_mode == 'constant'
            and config.ustar_thresholds
            and not _thr_by_percentile
            and len(config.ustar_thresholds) == 1
            and not config.ustar_labels):
        import warnings
        warnings.warn(
            f"FluxConfig.ustar_thresholds={config.ustar_thresholds} but "
            f"ustar_labels is None — the L3.3 scenario will be labelled "
            f"'CUT_0' (positional index, not percentile). For a "
            f"percentile-based threshold pass an explicit label like "
            f"ustar_labels=['CUT_50']; for a non-percentile threshold "
            f"pass any descriptive name to make the scenario column "
            f"self-documenting.",
            UserWarning,
            stacklevel=4,
        )

    stop = _level_index(until)
    levels = [lvl for lvl in CHAIN_LEVELS[:stop + 1]
              if (lvl != 'L4.1' or config.gapfill_mds or _gapfill_ml)
              and (lvl != 'L4.2' or partition_enabled)]
    return {'config': config, 'level2': effective_l2, 'partitioning': partition_enabled,
            'levels': levels,
            '_thr_by_percentile': _thr_by_percentile, '_gapfill_ml': _gapfill_ml,
            '_wetnight_ta': _wetnight_ta}


def _partition_flags(config: FluxConfig) -> list[str]:
    """The partition_* flags in effect: those set on ``config`` plus the one
    ``partition_method`` / ``partition_mode`` select, in the canonical order."""
    flags = {flag for flag in _PARTITION_REQUIRED if getattr(config, flag)}
    if config.partition_method is not None:
        from diive.flux.partitioning.nee import PARTITION_METHODS, PARTITION_MODES
        if config.partition_method not in PARTITION_METHODS:
            raise ValueError(f"partition_method must be one of {PARTITION_METHODS} "
                             f"or None, got {config.partition_method!r}.")
        if config.partition_mode not in PARTITION_MODES:
            raise ValueError(f"partition_mode must be one of {PARTITION_MODES}, "
                             f"got {config.partition_mode!r}.")
        # The flags are named partition_<method>_<mode>.
        flags.add(f"partition_{config.partition_method}_{config.partition_mode}")
    return [flag for flag in _PARTITION_REQUIRED if flag in flags]


def run_chain(data: FluxLevelData, config: FluxConfig, *,
              preset: str | None = None, until: str | None = None) -> FluxLevelData:
    """Drive the full post-processing chain (L2 -> L3.1 -> L3.2 -> L3.3 -> L4.1 -> L4.2).

    Single-call convenience wrapper for the standard FLUXNET-style workflow.
    Each step is the same composable callable you would otherwise call by hand;
    this function only routes ``FluxConfig`` fields to the per-level arguments
    it considers high-level enough to expose.

    **``run_chain`` is intentionally simple.** It picks fixed defaults for
    every per-level knob that is not on ``FluxConfig``. For full control over
    detectors, model hyperparameters, MDS tolerances, etc., call the
    per-level functions directly — they accept the full set of arguments that
    ``run_chain`` hides.

    Presets
    -------

    ``preset`` sets all method modes at once to reproduce a reference
    processing: ``'oneflux-1.3.7'``, ``'reddyproc-1.3.4'`` or ``'diive'``
    (see :mod:`~diive.flux.postprocessingchain.presets`). A field of
    ``config`` that differs from its ``FluxConfig`` default is a user setting
    and keeps its value, all other fields the preset sets get the preset
    value. Given ``ustar_thresholds`` also keep ``ustar_detection_mode='constant'``,
    so they replace the u* detection of the preset. The column names and the
    other fields still come from ``config``.
    Use :func:`~diive.flux.postprocessingchain.presets.apply_preset` to see the
    resulting ``FluxConfig``. The REF of ``'oneflux-1.3.7'`` equals the ONEFlux
    REF only on input that ONEFlux filtered, because diive keeps the first
    record after a period with low u* (L74).

    Stopping early
    --------------

    ``until`` (``'L2'``, ``'L3.1'``, ``'L3.2'``, ``'L3.3'``, ``'L4.1'`` or
    ``'L4.2'``) stops after that level. The settings of the later levels are
    then not checked, so a config without gap-filling drivers can run up to
    ``'L3.3'``. :func:`prepare_chain` runs the same checks without running a
    level. :func:`run_chain_level` runs one level at a time with the same
    settings, so a run can continue later from the last level that ran, or
    run one level again with other settings.

    Roles
    -----

    If ``data`` was built with ``init_flux_data(roles=...)``, the empty
    column fields of ``config`` for the enabled features are filled from the
    roles after the preset (MDS drivers, ML features, u* detection drivers,
    partitioning drivers). A field set on ``config`` keeps its value. See
    :func:`~diive.flux.postprocessingchain.roles.config_with_roles`.

    Per-level behaviour
    -------------------

    *Level-2 (quality flags)* — runs the tests listed in
    ``config.level2_test_settings``; the always-on missing-values test
    runs regardless. When ``level2_test_settings is None`` (default), the
    chain applies the universal :data:`DEFAULT_LEVEL2_TEST_SETTINGS`
    (``ssitc`` + ``gas_completeness`` + ``spectral_correction_factor`` +
    ``raw_data_screening_vm97`` with spikes + dropout). Setting
    ``config.signal_strength_col`` adds the analyzer-specific
    ``signal_strength`` test on top with ``method='discard below'`` /
    ``threshold=60`` — sensible LI-7200-style defaults.

    *Level-3.1 (storage correction)* — controlled by
    ``config.set_storage_to_zero`` and ``config.gapfill_storage_term``, with
    the optional ``storage_col``, spike screening (``screen_storage_term``)
    and restart screening (``storage_concentration_col``) fields.

    *Level-3.2 (outlier detection)* — **unconditional in ``run_chain``**
    because L3.3 USTAR filtering depends on outlier-screened data. First
    removes the records whose flux without storage term is outside the
    absolute limits of FluxIT (``config.outlier_absolute_limits``, FC, LE, H
    and TAU only). Then uses a single Hampel filter that ships its own sensible defaults
    (``window_length=48*13`` records = 13 days at 30-min sampling,
    Papale 2006; ``n_sigma_daytime=n_sigma_nighttime=5.5``;
    ``use_differencing=True``; ``separate_day_night=True``;
    ``repeat=True``). The optional ``config.outlier_window_length`` /
    ``outlier_sigma_daytime`` / ``outlier_sigma_nighttime`` fields are
    *overrides* — set them only when you want to deviate from the defaults;
    leave them ``None`` (the default) to defer to
    :class:`~diive.preprocessing.outlier_detection.hampel.Hampel`. All
    other Hampel knobs (``k``, ``use_differencing``, ``repeat``, ...) are
    fixed at the underlying function's defaults. If you have screened
    outliers upstream and genuinely want to skip L3.2, use the composable
    per-level API instead of ``run_chain``.

    *Level-3.3 (USTAR filtering)* — dispatches on
    ``config.ustar_detection_mode``:

    - ``'constant'`` (default) — apply pre-computed thresholds from
      ``config.ustar_thresholds`` (e.g. produced by REddyProc externally).
      A list goes to ``run_level33_constant_ustar`` with ``ustar_labels``. A
      percentile-keyed dict (``{16: 0.18, 50: 0.22, 84: 0.27}``, per year for
      VUT) goes to ``run_level33_ustar_detection(thresholds=...)`` and gets
      the labels of detected thresholds (``CUT_16``, ...).
    - ``'bootstrap'`` — detect thresholds from the data with the method in
      ``config.ustar_bootstrap_detection_mode`` (ONEFlux by default). Requires
      ``config.ustar_bootstrap_ta_col`` / ``..._swin_col``; thresholds and
      ``CUT_<p>`` labels are generated from
      ``config.ustar_bootstrap_percentiles`` (default ``(16, 50, 84)``). The
      fitted :class:`UstarThresholdDetection` is attached to
      ``data.levels.ustar_detection``.

    With ``config.ustar_nighttime_only=True`` only nighttime records are
    filtered (as REddyProc), otherwise day and night (as ONEFlux).
    ``config.ustar_threshold_type='vut'`` applies one threshold per year
    (``VUT_<p>``) instead of the constant CUT. ``config.ustar_reference=True``
    adds the 40 ONEFlux REF percentiles as scenarios, and after MDS
    ``run_level41_ustar_reference`` adds the REF series (``CUT_REF`` or
    ``VUT_REF``).

    *Level-4.1 (gap-filling)* — runs the main method ``config.gapfill_main``
    (XGBoost by default) and the extra methods whose ``config.gapfill_*``
    flag is ``True``. The main method is stored in the result
    (:meth:`FluxLevelData.main_gapfill_method`) and feeds the partitioning,
    the annual budget and its random error by default. The extra methods
    give their gap-filled series and annual sums for comparison. MDS runs in
    ``config.mds_mode``
    (default ``'diive'``) with the optional driver QC columns
    ``config.mds_*_qc``. ``config.mds_fill_long_gaps`` keeps or removes the
    long gaps (removed by default with ``mds_mode='oneflux'``, as in the
    FLUXNET product of ONEFlux). MDS uses the :class:`FluxMDS` defaults for
    tolerances and ``avg_min_n_vals``. RF and
    XGBoost are built with a default ``FeatureEngineer`` that ships with
    the symmetric lag window ``[-2, 2]``, first- and second-order
    differencing, 4 / 12 / 48-record rolling median + std, and vectorized
    timestamps (see ``_default_engineer`` for the full rationale). SHAP-based
    feature reduction is **on by default** (controlled by
    ``config.gapfill_reduce_features``) — set to ``False`` for a diagnostic
    run with the raw engineered feature set. ``config.gapfill_xgb_wetnight``
    adds the XGBoost fill whose wet night gaps (``config.wetnight_wet``) come
    from a Lloyd-Taylor model, with the same engineer. Random forest runs
    with ``max_depth=15`` and calculates its SHAP values from at most 500
    records (``shap_max_rows``), to limit the run time. Model hyperparameters
    (``n_estimators``, ``max_depth``, ...) and custom ``FeatureEngineer``
    configurations remain reachable only via the composable API.

    *Level-4.2 (NEE partitioning)* — off by default, and only for a CO2 flux:
    a preset does not turn it on for another flux. Runs each variant with
    its ``config.partition_*`` flag set to ``True``, plus the one selected by
    ``config.partition_method`` / ``config.partition_mode`` (``'diive'`` by
    default). A variant selected both ways runs once.
    ``config.partition_reference=True`` (with ``ustar_reference=True``) then
    selects the REF of GPP and RECO for each variant with
    ``run_level42_ustar_reference``, which partitions the 40 REF versions.

    What ``run_chain`` does *not* expose
    ------------------------------------

    The following knobs are reachable only via the composable per-level API.
    If you need any of them, build the chain step by step with
    ``run_level2`` / ``run_level31`` / ``make_level32_detector`` +
    ``run_level32`` / ``run_level33_constant_ustar`` (or
    ``run_level33_ustar_detection``) / ``run_level41_mds`` /
    ``run_level41_rf`` / ``run_level41_xgb`` / ``run_level42_partitioning``
    instead.

    - **L3.2** — non-Hampel detectors (z-score rolling, abslim, LocalSD,
      manual removal), multi-step pipelines (Hampel + something else with
      sequential ``addflag()``), and Hampel sub-options
      (``use_differencing``, ``repeat``, ``k``, ``window_length`` per call).
    - **L3.3** — diagnostic ``showplot=True`` and ``verbose=True`` (both
      forced to ``False`` here for non-interactive use), extra
      ``detection_kwargs`` in bootstrap mode.
    - **L4.1 MDS** — ``swin_tol`` / ``ta_tol`` / ``vpd_tol`` /
      ``avg_min_n_vals`` (fixed at :class:`FluxMDS` defaults).
    - **L4.1 RF / XGBoost** — model hyperparameters (``n_estimators``,
      ``max_depth``, ``learning_rate``, ...) and the ``FeatureEngineer``
      itself (use ``engineer=`` on the per-level function for the full
      8-stage configuration). SHAP feature reduction *is* reachable from
      ``run_chain`` via ``config.gapfill_reduce_features``.

    Contextual field validation
    ---------------------------

    ``FluxConfig`` makes most fields optional and ``run_chain`` validates
    that each enabled feature has the fields it needs:
    ``mds_swin`` / ``mds_ta`` /
    ``mds_vpd`` are required when MDS runs (``gapfill_main='mds'`` or
    ``gapfill_mds=True``); ``gapfilling_features`` is required when random
    forest or XGBoost runs, which includes the default main method;
    ``wetnight_wet`` and ``wetnight_ta`` (or ``mds_ta``) are required when
    XGBoost with the wet-night fill runs; ``ustar_thresholds`` is required in
    ``'constant'`` mode; ``ustar_bootstrap_ta_col`` / ``..._swin_col`` are
    required in ``'bootstrap'`` mode. Each enabled partitioning variant
    needs its ``partition_*`` driver columns, and the nighttime variants need
    the L4.1 method named by ``partition_gapfill_method`` (by default the
    main method) to run. A single
    ``ValueError`` lists every missing field.

    Args:
        data: Initial container from ``init_flux_data()``.
        config: Per-flux configuration object.
        preset: Optional preset name. ``None`` (default) uses ``config`` as
            it is.
        until: Optional last level to run (see "Stopping early"). ``None``
            (default) runs all levels.

    Returns:
        New ``FluxLevelData`` with all requested levels populated.

    Raises:
        ValueError: If ``config.fluxcol`` does not match
            ``data.meta.fluxcol``, or if any enabled feature is missing the
            fields it needs (see contextual-validation note above).

    See also:
        ``examples/flux/postprocessingchain/postprocessingchain_runchain.py``
        for a runnable end-to-end example.

    Example:
        >>> import diive as dv
        >>> cfg = dv.flux.FluxConfig(
        ...     fluxcol='FC', ustar_thresholds=[0.18], ustar_labels=['CUT_50'],
        ...     outlier_sigma_daytime=5.5, outlier_sigma_nighttime=5.5,
        ...     gapfilling_features=['TA_1_1_1', 'SW_IN_1_1_1', 'VPD_kPa_1_1_1'],
        ...     level2_test_settings={'ssitc': {'apply': True, 'setflag_timeperiod': None}})
        >>> data = dv.flux.init_flux_data(df, fluxcol='FC', site_lat=46.6, site_lon=9.8, utc_offset=1)
        >>> data = dv.flux.run_chain(data, cfg)
    """
    prep = prepare_chain(data, config, preset=preset, until=until)
    rule(f"run_chain: full pipeline for {prep['config'].fluxcol}")
    for level in prep['levels']:
        data = _run_level(data, level, prep)
    return data


def run_chain_level(data: FluxLevelData, config: FluxConfig, level: str, *,
                    preset: str | None = None) -> FluxLevelData:
    """Run one level of the post-processing chain, with the settings of ``run_chain``.

    A loop over ``CHAIN_LEVELS`` with this function gives the same result as
    one call of :func:`run_chain`. Use it to run the chain level by level and
    to look at the result of each level before the next one runs.

    The checks of :func:`prepare_chain` run with ``until=level``, so only the
    settings of ``level`` and the levels before it are checked.

    ``data`` must contain the result of the level before ``level`` (in
    ``data.level_ids``). ``'L2'`` runs on the data of ``init_flux_data``.
    The level before ``'L4.2'`` is ``'L4.1'``, or ``'L3.3'`` if ``config``
    has no gap-filling method.

    If ``level`` or a later level already ran on ``data``, the result of
    ``level`` and of all later levels is removed first, then ``level`` runs
    again. For ``'L4.1'`` and ``'L4.2'`` this removes all methods of the
    level, not only the methods of ``config``.

    Args:
        data: Container from ``init_flux_data()`` (for ``'L2'``) or the result
            of the level before ``level``.
        config: Per-flux configuration object, the same as for ``run_chain``.
        level: The level to run: ``'L2'``, ``'L3.1'``, ``'L3.2'``,
            ``'L3.3'``, ``'L4.1'`` or ``'L4.2'``.
        preset: Optional preset name, as for ``run_chain``.

    Returns:
        New ``FluxLevelData`` with ``level`` added.

    Raises:
        ValueError: ``level`` is not a chain level, the level before it did
            not run, ``config`` does not run ``level`` (``'L4.1'`` without a
            gap-filling method, ``'L4.2'`` without partitioning), or a
            setting is missing or not valid.
        KeyError: A column the levels need is not in ``data.full_df``.

    Example:
        >>> import diive as dv
        >>> from diive.flux.postprocessingchain.run_chain import CHAIN_LEVELS, run_chain_level
        >>> cfg = dv.flux.FluxConfig(
        ...     fluxcol='FC', ustar_thresholds=[0.18], ustar_labels=['CUT_50'],
        ...     gapfill_main='mds', mds_swin='SW_IN_1_1_1', mds_ta='TA_1_1_1',
        ...     mds_vpd='VPD_kPa')
        >>> data = dv.flux.init_flux_data(df, fluxcol='FC', site_lat=46.6, site_lon=9.8, utc_offset=1)
        >>> for level in CHAIN_LEVELS[:5]:
        ...     data = run_chain_level(data, cfg, level)
    """
    if level not in CHAIN_LEVELS:
        raise ValueError(f"level must be one of {CHAIN_LEVELS}, got {level!r}.")
    prep = prepare_chain(data, config, preset=preset, until=level)
    levels = prep['levels']
    if level not in levels:
        if level == 'L4.1':
            why = ("no gap-filling method: gapfill_main is None and gapfill_mds, "
                   "gapfill_rf, gapfill_xgb and gapfill_xgb_wetnight are False")
        else:
            why = "no partitioning: partition_method is None and no partition_* flag is True"
        raise ValueError(f"run_chain_level: the config does not run {level} ({why}).")
    before = levels[levels.index(level) - 1] if level != 'L2' else None
    if before is not None and before not in data.level_ids:
        raise ValueError(f"run_chain_level: {level} needs the result of {before}, "
                         f"but data has only {list(data.level_ids) or 'no level'}. "
                         f"Run {before} first.")
    from diive.flux.postprocessingchain.levels._rerun import clear_from_level
    data = clear_from_level(data, level)
    rule(f"run_chain_level: {level} for {prep['config'].fluxcol}")
    return _run_level(data, level, prep)


def _run_level(data: FluxLevelData, level: str, prep: dict) -> FluxLevelData:
    """Run one level with the settings of ``prep`` (from ``prepare_chain``)."""
    config = prep['config']

    if level == 'L2':
        return run_level2(data, **prep['level2'])

    if level == 'L3.1':
        return run_level31(
            data,
            gapfill_storage_term=config.gapfill_storage_term,
            set_storage_to_zero=config.set_storage_to_zero,
            strgcol=config.storage_col,
            screen_storage_term=config.screen_storage_term,
            storage_screening=config.storage_screening,
            concentration_col=config.storage_concentration_col,
            restart_screening=config.storage_restart_screening,
            concentration_valid=config.storage_concentration_valid,
            screen_storage_outliers=config.screen_storage_outliers,
            storage_interpolation_limit=config.storage_interpolation_limit,
        )

    if level == 'L3.2':
        # Single Hampel filter. Unconditional: L3.3 USTAR filtering depends on
        # outlier-screened data, so the chain cannot skip this step. Users who
        # need a non-Hampel detector, a multi-step pipeline, or want to skip
        # L3.2 entirely must call the composable per-level API directly.
        #
        # Only forward the kwargs the user explicitly overrode on FluxConfig.
        # The Hampel filter has its own defaults (window_length=48*13 records
        # = 13 days at 30-min sampling, n_sigma_daytime/nighttime=5.5,
        # use_differencing=True, separate_day_night=True, repeat=True).
        hampel_kwargs: dict = {'showplot': False, 'verbose': False}
        if config.outlier_window_length is not None:
            hampel_kwargs['window_length'] = config.outlier_window_length
        if config.outlier_sigma_daytime is not None:
            hampel_kwargs['n_sigma_daytime'] = config.outlier_sigma_daytime
        if config.outlier_sigma_nighttime is not None:
            hampel_kwargs['n_sigma_nighttime'] = config.outlier_sigma_nighttime

        data, sod = make_level32_detector(data)
        # The absolute limits of FluxIT come first, on the flux without storage term.
        if config.outlier_absolute_limits and flag_flux_limits(data, sod):
            sod.addflag()
        sod.flag_outliers_hampel_test(**hampel_kwargs)
        sod.addflag()
        return run_level32(data, outlier_detector=sod)

    if level == 'L3.3':
        if config.ustar_detection_mode == 'constant' and prep['_thr_by_percentile']:
            # Percentile-keyed thresholds: same labels and record as detected ones.
            return run_level33_ustar_detection(
                data,
                thresholds=dict(config.ustar_thresholds),
                mode=config.ustar_threshold_type,
                reference=config.ustar_reference,
                nighttime_only=config.ustar_nighttime_only,
                swin_col=config.ustar_swin_col,
                showplot=False,
                verbose=False,
            )
        if config.ustar_detection_mode == 'constant':
            return run_level33_constant_ustar(
                data,
                thresholds=list(config.ustar_thresholds),
                threshold_labels=(list(config.ustar_labels)
                                  if config.ustar_labels is not None else None),
                nighttime_only=config.ustar_nighttime_only,
                swin_col=config.ustar_swin_col,
                showplot=False,
                verbose=False,
            )
        # 'bootstrap': detect thresholds from the data. Slower than constant
        # mode but follows the FLUXNET-standard workflow. The fitted
        # UstarThresholdDetection is attached to data.levels.ustar_detection
        # for post-hoc inspection.
        return run_level33_ustar_detection(
            data,
            ta_col=config.ustar_bootstrap_ta_col,
            swin_col=config.ustar_bootstrap_swin_col,
            detection_mode=config.ustar_bootstrap_detection_mode,
            nighttime_only=config.ustar_nighttime_only,
            n_iter=config.ustar_bootstrap_n_iter,
            n_jobs=config.ustar_bootstrap_n_jobs,
            percentiles=tuple(config.ustar_bootstrap_percentiles),
            mode=config.ustar_threshold_type,
            reference=config.ustar_reference,
            showplot=False,
            verbose=False,
        )

    if level == 'L4.1':
        return _run_level41(data, config, prep)

    if level == 'L4.2':
        return _run_level42(data, config, prep['partitioning'])

    raise ValueError(f"level must be one of {CHAIN_LEVELS}, got {level!r}.")


def _run_level41(data: FluxLevelData, config: FluxConfig, prep: dict) -> FluxLevelData:
    """Level 4.1 of run_chain: the main and the extra gap-filling methods."""
    if config.gapfill_mds:
        data = run_level41_mds(
            data,
            swin=config.mds_swin,
            ta=config.mds_ta,
            vpd=config.mds_vpd,
            mode=config.mds_mode,
            fill_long_gaps=config.mds_fill_long_gaps,
            swin_qc=config.mds_swin_qc,
            ta_qc=config.mds_ta_qc,
            vpd_qc=config.mds_vpd_qc,
        )
        if config.ustar_reference:
            data = run_level41_ustar_reference(data, verbose=False)

    if prep['_gapfill_ml']:
        engineer = _default_engineer(config.gapfilling_features)
        if config.gapfill_rf:
            data = run_level41_rf(
                data,
                features=list(config.gapfilling_features),
                engineer=engineer,
                reduce_features=config.gapfill_reduce_features,
                **_RF_SETTINGS,
            )
        if config.gapfill_xgb:
            data = run_level41_xgb(
                data,
                features=list(config.gapfilling_features),
                engineer=engineer,
                reduce_features=config.gapfill_reduce_features,
            )
        if config.gapfill_xgb_wetnight:
            data = run_level41_xgb_wetnight(
                data,
                features=list(config.gapfilling_features),
                engineer=engineer,
                wet=config.wetnight_wet,
                ta=prep['_wetnight_ta'],
                dry=config.wetnight_dry,
                min_records=config.wetnight_min_records,
                reduce_features=config.gapfill_reduce_features,
            )

    if config.gapfill_main is not None and data.levels.has_level41():
        data = dataclasses.replace(
            data, levels=dataclasses.replace(data.levels, gapfill_main=config.gapfill_main))
    return data


def _run_level42(data: FluxLevelData, config: FluxConfig,
                 partition_enabled: list[str]) -> FluxLevelData:
    """Level 4.2 of run_chain: NEE partitioning and the GPP and RECO REF."""
    main = main_variant(config)
    # Each enabled variant runs once per USTAR scenario. The nighttime
    # variants read their gap-filled NEE from the L4.1 method named by
    # config.partition_gapfill_method (checked in prepare_chain). Daytime
    # ONEFlux uses it too when that method ran, and works without it.
    if 'partition_nighttime_oneflux' in partition_enabled:
        data = run_level42_nighttime_oneflux(
            data,
            ta=config.partition_ta,
            sw_in=config.partition_sw_in,
            ta_f=config.partition_ta_f,
            gapfill_method=config.partition_gapfill_method,
        )
    if 'partition_nighttime_reddyproc' in partition_enabled:
        data = run_level42_nighttime_reddyproc(
            data,
            ta=config.partition_ta,
            sw_in=config.partition_sw_in,
            ta_f=config.partition_ta_f,
            gapfill_method=config.partition_gapfill_method,
        )
    if 'partition_daytime_reddyproc' in partition_enabled:
        data = run_level42_daytime_reddyproc(
            data,
            ta_f=config.partition_ta_f,
            vpd_f=config.partition_vpd_f,
            sw_in_f=config.partition_sw_in_f,
            nee_sd=config.partition_nee_sd,
            vpd_in_kpa=config.partition_vpd_in_kpa,
        )
    if 'partition_daytime_oneflux' in partition_enabled:
        data = run_level42_daytime_oneflux(
            data,
            ta=config.partition_ta,
            sw_in=config.partition_sw_in,
            ta_f=config.partition_ta_f,
            sw_in_f=config.partition_sw_in_f,
            vpd_f=config.partition_vpd_f,
            vpd_in_kpa=config.partition_vpd_in_kpa,
            gapfill_method=config.partition_gapfill_method,
        )
    if 'partition_nighttime_diive' in partition_enabled:
        data = run_level42_nighttime_diive(
            data,
            ta=config.partition_ta,
            sw_in=config.partition_sw_in,
            ta_f=config.partition_ta_f,
            gapfill_method=config.partition_gapfill_method,
        )
    if 'partition_daytime_diive' in partition_enabled:
        data = run_level42_daytime_diive(
            data,
            ta=config.partition_ta,
            sw_in=config.partition_sw_in,
            ta_f=config.partition_ta_f,
            sw_in_f=config.partition_sw_in_f,
            vpd_f=config.partition_vpd_f,
            vpd_in_kpa=config.partition_vpd_in_kpa,
            gapfill_method=config.partition_gapfill_method,
        )

    # GPP and RECO REF: each enabled variant partitions the 40 REF versions
    # and the USTAR50 scenario once more, then ure's selection runs.
    if config.partition_reference:
        for flag in partition_enabled:
            _, method, mode = flag.split('_')
            data = run_level42_ustar_reference(
                data,
                method=method,
                mode=mode,
                ta=config.partition_ta,
                sw_in=config.partition_sw_in,
                ta_f=config.partition_ta_f,
                sw_in_f=config.partition_sw_in_f,
                vpd_f=config.partition_vpd_f,
                nee_sd=config.partition_nee_sd,
                gapfill_method=config.partition_gapfill_method,
                vpd_in_kpa=config.partition_vpd_in_kpa,
                verbose=0,
            )
    return dataclasses.replace(
        data, levels=dataclasses.replace(data.levels, partition_main=main))


def main_variant(config: FluxConfig) -> str | None:
    """The Level 4.2 variant that ``partition_method`` and ``partition_mode`` select, for
    example ``'nt_dv'``. The main sums of GPP and RECO are from it. ``None`` without
    ``partition_method``: the first variant is then the main one."""
    if config.partition_method is None:
        return None
    from diive.flux.postprocessingchain.levels.level42 import partition_variant
    return partition_variant(config.partition_method, config.partition_mode)


def _default_engineer(features: list[str]):
    """Build the default FeatureEngineer for run_chain's ML gap-filling.

    Stages enabled:

    - **Lag**: symmetric two-record window ``[-2, 2]``. For 30-min EC data
      this gives the four neighbouring records (±30 min, ±60 min) around
      each target. Future lags are legitimate here because gap-FILLING
      (unlike forecasting) operates on records bracketed by valid
      neighbours on both sides — matches the MDS / Reichstein 2005 spirit
      of using a symmetric time window.
    - **Differencing**: first- and second-order. Inherently causal; gives
      the ML model autocorrelation structure that raw lags can't fully
      capture.
    - **Rolling**: median and std over 4 / 12 / 48-record windows
      (2 h / 6 h / 24 h at 30 min).
    - **Vectorized timestamps**: encodes seasonal / diurnal structure.

    Other 8-stage knobs (EMA, polynomial, STL, ...) are off — supply a
    custom ``FeatureEngineer`` to ``run_level41_rf`` / ``run_level41_xgb``
    directly if you need them.
    """
    from diive.core.ml.feature_engineer import FeatureEngineer
    return FeatureEngineer(
        target_col='_target_',  # placeholder; ignored by run_level41_*
        # Symmetric lag window: features at t-2, t-1, t+1, t+2 around the
        # target. Future lags are NOT data leakage in a gap-filling context
        # — the gap is by definition bordered by valid records and we can
        # legitimately use them, just like MDS does. Switch to past-only
        # (e.g. [-2, -1]) by building your own FeatureEngineer via the
        # composable API if you prefer a strictly causal model.
        features_lag=[-2, 2],
        features_lag_stepsize=1,
        # First- and second-order differencing — autocorrelation structure
        # that lag features alone don't expose. Strictly causal.
        features_diff=[1, 2],
        features_rolling=[4, 12, 48],
        features_rolling_stats=['median', 'std'],
        vectorize_timestamps=True,
    )
