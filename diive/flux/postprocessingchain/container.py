"""
CONTAINER: STANDARDIZED CONTAINER FOR COMPOSABLE FLUX PROCESSING
=================================================================

Typed data containers passed between the standalone level callables.

Part of the diive library: https://github.com/holukas/diive
"""

from __future__ import annotations

import dataclasses
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import pandas as pd

# The chain's day/night flag (1 night, 0 day), made by init_flux_data from potential
# radiation. Every diive step of the chain reads it; published methods keep their own night.
NIGHTTIME_COL = 'NIGHTTIME'

if TYPE_CHECKING:
    # Type-checking only: gap_stats() imports GapStats inside the function so
    # this module does not pull diive.analysis in at runtime.
    from diive.analysis.gapfinder import GapStats
    from diive.flux.lowres.quality_flags import FluxQualityFlagsEddyPro
    from diive.flux.lowres.storage_correction import (
        FluxStorageCorrectionSinglePointEddyPro,
    )
    from diive.flux.lowres.ustar_detection import UstarThresholdDetection
    from diive.flux.lowres.ustar_reference import UstarReferenceResult
    from diive.flux.lowres.ustarthreshold import (
        FlagMultipleConstantUstarThresholds,
        FlagMultipleVariableUstarThresholds,
    )
    from diive.preprocessing.outlier_detection import StepwiseOutlierDetection
    from diive.preprocessing.qaqc import FlagQCF


# Default Level-2 test configuration applied by ``run_chain`` when
# ``FluxConfig.level2_test_settings`` is ``None``. These four tests are
# universal across IRGA models and FLUXNET-style EC sites; the
# analyzer-specific signal-strength test is *not* included here because
# it depends on a column name and threshold direction the chain can't
# infer — opt into it via ``FluxConfig.signal_strength_col``.
DEFAULT_LEVEL2_TEST_SETTINGS: dict = {
    'ssitc': {'apply': True, 'setflag_timeperiod': None},
    'gas_completeness': {'apply': True},
    'spectral_correction_factor': {'apply': True},
    'raw_data_screening_vm97': {
        'apply': True,
        'spikes': True, 'amplitude': False, 'dropout': True,
        'abslim': False, 'skewkurt_hf': False, 'skewkurt_sf': False,
        'discont_hf': False, 'discont_sf': False,
    },
}


@dataclass
class FluxConfig:
    """
    Per-flux configuration for multi-flux processing loops.

    Captures every setting that differs between fluxes (CO2, H, LE, N2O, CH4, …)
    so that a composable-function loop can process each variable without repeating
    site-level parameters.

    **Consumed by** :func:`~diive.flux.postprocessingchain.run_chain`.  The
    per-level ``run_level*`` functions take their own specific arguments — they
    do **not** accept a ``FluxConfig``.  Use ``run_chain(data, config)`` for the
    standard pipeline, or drop down to the composable per-level API for custom
    L3.2 outlier logic or custom feature engineering.

    **Scope.** ``FluxConfig`` captures the *high-level* decisions a typical
    user makes per flux — which L2 tests, which USTAR-detection mode, which
    gap-filling methods, which MDS / ML driver columns. It does **not** cover
    every knob each level exposes: Hampel sub-options (``use_differencing``,
    ``repeat``, ``k``), non-Hampel L3.2 detectors, MDS tolerances, ML
    hyperparameters, custom ``FeatureEngineer`` configurations, and L3.3
    diagnostic plotting are all reachable only via the composable per-level
    API. See :func:`run_chain` for the full list of what is and is not
    exposed. The composable per-level callables are the path to full control.

    Only ``fluxcol`` is always required. ``run_chain`` checks the other
    fields only for the features they serve: ``ustar_thresholds`` in the
    default ``ustar_detection_mode='constant'``, ``gapfilling_features`` when
    random forest or XGBoost runs (``gapfill_main``, or ``gapfill_rf``,
    ``gapfill_xgb`` or ``gapfill_xgb_wetnight`` is ``True``), ``wetnight_wet``
    when XGBoost with the wet-night fill runs, ``mds_swin`` / ``mds_ta`` /
    ``mds_vpd`` when MDS runs, and the ``partition_*`` driver
    columns for each enabled partitioning variant. The ``outlier_*`` fields
    are optional overrides of the Hampel defaults (L3.2 always runs). So each
    flux declaration needs only the fields for the features it enables.

    Example — NEE, H, and N2O configs::

        from diive.flux.postprocessingchain import FluxConfig

        fc_cfg = FluxConfig(
            fluxcol='FC',
            ustar_thresholds=[0.30],
            ustar_labels=['CUT_50'],
            outlier_sigma_daytime=5.5,
            outlier_sigma_nighttime=5.5,
            gapfilling_features=['TA_1_1_1', 'SW_IN_1_1_1', 'VPD_1_1_1'],
            level2_test_settings={
                'ssitc': {'apply': True, 'setflag_timeperiod': None},
                'gas_completeness': {'apply': True},
                'spectral_correction_factor': {'apply': True},
            },
            mds_swin='SW_IN_1_1_1',
            mds_ta='TA_1_1_1',
            mds_vpd='VPD_kPa_1_1_1',
        )

        h_cfg = FluxConfig(
            fluxcol='H',
            ustar_thresholds=[0.0],   # energy flux — no USTAR filtering
            ustar_labels=['CUT_NONE'],
            outlier_sigma_daytime=5.5,
            outlier_sigma_nighttime=5.5,
            gapfilling_features=['TA_1_1_1', 'SW_IN_1_1_1'],
            level2_test_settings={
                'ssitc': {'apply': True, 'setflag_timeperiod': None},
            },
            mds_swin='SW_IN_1_1_1',
            mds_ta='TA_1_1_1',
            mds_vpd='VPD_kPa_1_1_1',
        )

        n2o_cfg = FluxConfig(
            fluxcol='FN2O',
            ustar_thresholds=[0.30],
            ustar_labels=['CUT_50'],
            outlier_sigma_daytime=4.0,    # chosen by inspecting the N2O record
            outlier_sigma_nighttime=3.5,  # trace gases typically need lower sigma
            gapfilling_features=['TA_1_1_1', 'SW_IN_1_1_1'],
            level2_test_settings={
                'ssitc': {'apply': True, 'setflag_timeperiod': None},
                'gas_completeness': {'apply': True},
            },
        )

    Example — detect USTAR thresholds from the data (ONEFlux, FLUXNET standard)::

        nee_boot_cfg = FluxConfig(
            fluxcol='FC',
            ustar_detection_mode='bootstrap',
            ustar_bootstrap_detection_mode='oneflux',  # or 'reddyproc', ...
            ustar_bootstrap_ta_col='TA_1_1_1',
            ustar_bootstrap_swin_col='SW_IN_1_1_1',
            ustar_bootstrap_percentiles=(16, 50, 84),  # produces CUT_16/50/84
            outlier_sigma_daytime=5.5,
            outlier_sigma_nighttime=5.5,
            gapfilling_features=['TA_1_1_1', 'SW_IN_1_1_1', 'VPD_1_1_1'],
            level2_test_settings={'ssitc': {'apply': True, 'setflag_timeperiod': None}},
            mds_swin='SW_IN_1_1_1', mds_ta='TA_1_1_1', mds_vpd='VPD_kPa_1_1_1',
        )
        # The fitted UstarThresholdDetection is available on
        # data.levels.ustar_detection after run_chain() (per-year thresholds,
        # bootstrap values).
    """

    # ------------------------------------------------------------------ required
    fluxcol: str
    """Target flux column (e.g. ``'FC'``, ``'H'``, ``'FN2O'``)."""

    # ------------------------------------------------------------------ optional
    # Each field below is only consulted when the corresponding feature is
    # enabled. ``run_chain`` validates these contextually — e.g. it raises if
    # an ML method runs but ``gapfilling_features`` is empty, but accepts
    # ``gapfilling_features=None`` when no ML method runs.

    # ----- USTAR filtering (Level-3.3) -----
    ustar_detection_mode: str = 'constant'
    """How USTAR thresholds are obtained for Level-3.3.

    - ``'constant'`` (default) — use the values you provide in
      ``ustar_thresholds`` directly (e.g. previously computed by REddyProc).
      Fastest; no per-call computation. Required field: ``ustar_thresholds``.
    - ``'bootstrap'`` — detect thresholds from the data itself with
      :class:`~diive.flux.lowres.ustar_detection.UstarThresholdDetection`
      (method set by ``ustar_bootstrap_detection_mode``, ONEFlux by
      default). Slower but reproducible within the pipeline. Required
      fields: ``ustar_bootstrap_ta_col`` and ``ustar_bootstrap_swin_col``. ``ustar_thresholds`` /
      ``ustar_labels`` are ignored in this mode — thresholds and
      ``CUT_<p>`` labels are produced from
      ``ustar_bootstrap_percentiles``."""

    ustar_thresholds: list | dict | None = None
    """USTAR threshold(s) in m s-1. Required when
    ``ustar_detection_mode='constant'``. Two forms:

    - A list, one value per scenario, labelled with ``ustar_labels``. Use
      ``[0.0]`` for energy fluxes (H, LE) to keep all records.
    - A dict keyed by percentile, e.g. ``{16: 0.18, 50: 0.22, 84: 0.27}``.
      The scenarios get the labels of detected thresholds (``CUT_16``,
      ``CUT_50``, ``CUT_84``) and ``ustar_labels`` is ignored. With
      ``ustar_threshold_type='vut'`` give one dict per year:
      ``{2021: {16: 0.17, 50: 0.21, 84: 0.26}, 2022: {...}}``. Passed to
      ``run_level33_ustar_detection(thresholds=...)``."""

    ustar_labels: list | None = None
    """Short label per threshold (e.g. ``['CUT_50']``; ``['CUT_NONE']`` for H/LE).

    - With a single threshold, ``None`` is allowed: ``run_chain`` lets the
      underlying function auto-generate the label as ``['CUT_0']``.
    - With **multiple** thresholds, ``run_chain`` **requires** explicit labels
      to avoid silently emitting non-percentile names (``CUT_0``, ``CUT_1``,
      ...) for what are typically percentile-based thresholds. Pass e.g.
      ``['CUT_16', 'CUT_50', 'CUT_84']`` to match the percentile semantics
      used everywhere else in the chain.

    Ignored when ``ustar_detection_mode='bootstrap'`` — labels are derived
    from ``ustar_bootstrap_percentiles`` (e.g. ``CUT_16`` / ``CUT_50`` /
    ``CUT_84``)."""

    ustar_bootstrap_ta_col: str | None = None
    """Air temperature column (deg C) in ``data.full_df`` used by the bootstrap
    detector to stratify nighttime records into temperature classes. Required
    when ``ustar_detection_mode='bootstrap'``; ignored otherwise."""

    ustar_bootstrap_swin_col: str | None = None
    """Shortwave incoming radiation column (W m-2) in ``data.full_df`` used by
    the bootstrap detector to identify nighttime periods. Required when
    ``ustar_detection_mode='bootstrap'``; ignored otherwise."""

    ustar_bootstrap_detection_mode: str = 'oneflux'
    """Detection method when ``ustar_detection_mode='bootstrap'``:
    ``'oneflux'`` (default, moving point and change point pooled, as
    FLUXNET2015 and ICOS), ``'oneflux_mp'``, ``'oneflux_cp'`` or
    ``'reddyproc'``. See :class:`UstarThresholdDetection`."""

    ustar_bootstrap_n_iter: int | None = None
    """Bootstrap draws per year (and method). None uses the reference value of
    the detection mode (100 for ONEFlux, 200 for REddyProc). Used only when
    ``ustar_detection_mode='bootstrap'``."""

    ustar_bootstrap_n_jobs: int = 1
    """Parallel workers for the bootstrap (1 = sequential, -1 = all CPUs).
    Used only when ``ustar_detection_mode='bootstrap'``."""

    ustar_bootstrap_percentiles: tuple = (16, 50, 84)
    """Bootstrap percentiles to compute and use as separate USTAR scenarios.
    Each value ``p`` produces one scenario labelled ``CUT_<p>``. Used only
    when ``ustar_detection_mode='bootstrap'``."""

    ustar_nighttime_only: bool = False
    """If True, u* filtering removes only nighttime records (SW_IN below
    10 W m-2, or missing), as REddyProc does by default. False (default)
    filters day and night, as ONEFlux. Needs ``ustar_swin_col`` in constant
    mode."""

    ustar_swin_col: str | None = None
    """Incoming shortwave radiation column (W m-2) that defines the night for
    ``ustar_nighttime_only`` in constant mode. Bootstrap mode uses
    ``ustar_bootstrap_swin_col`` for both the detection and the filtering."""

    ustar_threshold_type: str = 'cut'
    """``'cut'`` (default): one constant threshold per percentile (CUT_<p>).
    ``'vut'``: one threshold per year and percentile (VUT_<p>). Applies to
    ``ustar_detection_mode='bootstrap'`` and to percentile-keyed per-year
    ``ustar_thresholds``."""

    ustar_reference: bool = False
    """Select the REF threshold as ONEFlux does (model efficiency over 40
    gap-filled versions, ``run_level41_ustar_reference``). Adds the 40 ONEFlux
    percentiles (1.25 to 98.75) as extra u* scenarios, gap-fills them with
    MDS and adds ``CUT_REF`` (or ``VUT_REF``) next to the other scenarios.
    Needs MDS (``gapfill_main='mds'`` or ``gapfill_mds=True``) and either ``ustar_detection_mode='bootstrap'``
    or percentile-keyed ``ustar_thresholds`` that include the 40 percentiles.
    MDS runs in ``mds_mode``: set ``mds_mode='oneflux'`` for the REF ONEFlux
    would select. Random Forest, XGBoost and Level 4.2 run only on the
    requested percentiles and the REF scenario, not on the 40 extra ones."""

    level2_test_settings: dict | None = None
    """Which Level-2 quality tests to run, and the settings for each.

    Shape is a **dict-of-dicts**: each top-level key is a test name, each
    value is that test's settings dict (always including ``'apply': True``
    to enable it). Example::

        level2_test_settings = {
            'ssitc': {'apply': True, 'setflag_timeperiod': None},
            'gas_completeness': {'apply': True},
            'spectral_correction_factor': {'apply': True},
        }

    Recognised top-level keys (each name selects a Level-2 test;
    omit a key to skip that test): ``ssitc``, ``gas_completeness``,
    ``spectral_correction_factor``, ``signal_strength``,
    ``raw_data_screening_vm97``, ``angle_of_attack``,
    ``steadiness_of_horizontal_wind``. See :func:`run_level2` for the
    settings each test accepts.

    ``None`` (the default) runs the four universal tests baked into
    ``DEFAULT_LEVEL2_TEST_SETTINGS``: ``ssitc``, ``gas_completeness``,
    ``spectral_correction_factor``, and ``raw_data_screening_vm97`` (with
    spikes + dropout enabled). Pass an explicit dict to take full control;
    pass ``{}`` to disable every test except the always-on missing-values
    one (a warning fires in that case).

    Use the separate ``signal_strength_col`` field to opt into the
    analyzer-specific signal-strength test on top of the defaults — that
    test is not included unconditionally because it depends on a column
    name and threshold direction the chain can't infer."""

    signal_strength_col: str | None = None
    """Column name of the IRGA signal-strength / AGC diagnostic
    (e.g. ``'CUSTOM_SIGNAL_STRENGTH_IRGA72_MEAN'``). When set,
    ``run_chain`` adds the Level-2 ``signal_strength`` test on top of
    ``level2_test_settings`` (or on top of the defaults if
    ``level2_test_settings`` is ``None``) with
    ``method='discard below'`` and ``threshold=60`` — sensible for the
    LI-7200 / LI-7500 family where *low* AGC signals optical
    contamination. For a different method/threshold (e.g.
    ``'discard above'`` for some analyzer firmwares), supply the full
    ``signal_strength`` entry inside ``level2_test_settings`` and leave
    this field ``None``. Ignored when ``level2_test_settings`` already
    contains a ``'signal_strength'`` key (the user's explicit config
    wins; a warning is emitted to surface the conflict)."""

    outlier_sigma_daytime: float | None = None
    """Hampel filter sigma override for daytime outlier detection.

    ``None`` (the default) defers to
    :class:`~diive.preprocessing.outlier_detection.hampel.Hampel`'s own
    ``n_sigma`` default (currently 5.5). Override only when you have
    inspected the flux record and have a reason to pick a different
    threshold — typical bands are 5–6 for CO2/H/LE and 3–5 for trace gases
    (N2O, CH4). L3.2 always runs in ``run_chain`` because L3.3 USTAR
    filtering depends on outlier-screened data; the override knob does
    not let you skip L3.2."""

    outlier_sigma_nighttime: float | None = None
    """Hampel filter sigma override for nighttime outlier detection.

    ``None`` (the default) defers to
    :class:`~diive.preprocessing.outlier_detection.hampel.Hampel`'s own
    ``n_sigma`` default (currently 5.5). Override only when you
    have a deliberate reason to choose a different nighttime threshold;
    see ``outlier_sigma_daytime`` for typical ranges."""

    outlier_absolute_limits: bool = True
    """Remove the records whose flux without storage term is outside the absolute
    limits of FluxIT and RFlux cleanFlux, in Level 3.2 before the Hampel filter:
    FC -100 to 70 umol m-2 s-1, LE and H -300 to 1000 W m-2, TAU -7 to 0.1
    kg m-1 s-2. Other fluxes have no limits. See
    :func:`~diive.flux.postprocessingchain.levels.level32.flag_flux_limits`."""

    gapfilling_features: list | None = None
    """Predictor column names for ML gap-filling (RF, XGBoost). Must exist in
    ``data.full_df``. Required when random forest or XGBoost runs (as the
    main method or as an extra method); ignored otherwise."""

    set_storage_to_zero: bool = False
    """Set to ``True`` when no storage measurement is available for this flux.
    The storage correction (L3.1) still runs; it just adds zero."""

    gapfill_storage_term: bool = True
    """Whether L3.1 should gap-fill missing storage values with a rolling
    median before adding the storage term to the flux. Default ``True``
    matches ``run_level31``'s own default. Set to ``False`` to add only the
    raw (non-gap-filled) storage term — any nighttime record with missing
    storage then becomes NaN. Ignored when ``set_storage_to_zero=True``."""

    storage_col: str | None = None
    """Storage-term column in ``data.full_df``. ``None`` (default) detects it
    from the flux name (``FC`` -> ``SC_SINGLE``, ...). ``strgcol`` in
    :func:`run_level31`."""

    screen_storage_term: bool = False
    """Replace short spike runs in the storage term before it is added (needs
    ``gapfill_storage_term=True``). See :func:`run_level31`."""

    storage_screening: dict | None = None
    """Settings that replace the screening defaults, e.g. ``{'n_sigma': 7}``.
    See :func:`run_level31`."""

    storage_concentration_col: str | None = None
    """Concentration column the storage term is calculated from. When given,
    storage values after analyser restarts are discarded and filled (needs
    ``gapfill_storage_term=True``). ``concentration_col`` in
    :func:`run_level31`."""

    storage_restart_screening: dict | None = None
    """Settings that replace the restart screening defaults, e.g.
    ``{'n_sigma': 4}``. ``restart_screening`` in :func:`run_level31`."""

    storage_concentration_valid: str | None = None
    """Boolean column in ``data.full_df``, True where the concentration reading
    is valid. Needs ``storage_concentration_col``. ``concentration_valid`` in
    :func:`run_level31`."""

    screen_storage_outliers: bool | None = None
    """Screen the storage term for outliers before it is added, as FluxIT and
    RFlux cleanFlux screen the CO2 storage term. ``None`` (the default) screens
    only the storage term of FC, as FluxIT. ``True`` also screens LE and H,
    ``False`` screens nothing. The screen removes values outside the
    plausible range (SC -100 to 70 umol m-2 s-1, SLE and SH -100 to 100 W m-2) and
    values more than 3 interquartile ranges beyond the hinges of their time of day,
    then interpolates them (see ``storage_interpolation_limit``). For LE and H it
    can remove many real values, mostly in summer. See :func:`run_level31`."""

    storage_interpolation_limit: str | None = '2h'
    """Largest time between the two valid neighbours of a storage value that the
    outlier screen removed, for its linear interpolation. Removed values that are
    not interpolated are filled with the rolling median. None gives no limit, as
    FluxIT."""

    outlier_window_length: int | None = None
    """Hampel filter rolling window length override, **expressed as a record
    count** (not a duration).

    ``None`` (the default) defers to
    :class:`~diive.preprocessing.outlier_detection.hampel.Hampel`'s own
    ``window_length`` default, ``48 * 13 = 624`` records — that's 13 days
    of half-hourly data, matching Papale et al. 2006. Override only when
    you have a reason to widen or narrow the local-window MAD computation.

    For non-half-hourly inputs (the chain is designed for 30-min EddyPro
    output), scale this value yourself — e.g. for hourly data use
    ``24 * 13`` to preserve a 13-day window. The value is forwarded
    verbatim to :meth:`StepwiseOutlierDetection.flag_outliers_hampel_test`
    and is always interpreted in records, never in time units."""

    gapfill_main: str | None = 'xgb'
    """Main gap-filling method of the chain (L4.1): ``'xgb'`` (default,
    XGBoost), ``'mds'``, ``'rf'`` (random forest) or ``'xgbwn'`` (XGBoost with
    the wet-night fill, see ``gapfill_xgb_wetnight``). The main method always
    runs, and by default the partitioning (``partition_gapfill_method``), the
    annual budget and its random error use it. Other methods run only as extra
    methods for comparison, with the ``gapfill_mds``, ``gapfill_rf``,
    ``gapfill_xgb`` and ``gapfill_xgb_wetnight`` flags. ``None``: no main
    method, only the flags decide which methods run, and nighttime
    partitioning needs ``partition_gapfill_method``. The chain stores the main
    method in the result, see :meth:`FluxLevelData.main_gapfill_method`."""

    gapfill_rf: bool = False
    """Also run random forest gap-filling (L4.1) as an extra method, with trees
    of at most 15 levels and SHAP values from at most 500 records."""

    gapfill_xgb: bool = False
    """Also run XGBoost gap-filling (L4.1) as an extra method. XGBoost is
    the default main method (``gapfill_main``)."""

    gapfill_xgb_wetnight: bool = False
    """Also run XGBoost gap-filling with the wet night gaps filled from a
    Lloyd-Taylor model (L4.1, ``run_level41_xgb_wetnight``, columns ending in
    ``_gfXGWN``) as an extra method. For an open-path analyser, which cannot
    measure in rain and fog. Uses the same features and settings as XGBoost
    and runs with or without it. Needs ``wetnight_wet``. Off by default."""

    wetnight_wet: str | None = None
    """Boolean column in ``data.full_df``, True where a record counts as wet (for
    example rain in the previous hours or a wet-window signal). Required when
    XGBoost with the wet-night fill runs."""

    wetnight_ta: str | None = None
    """Air temperature column (deg C) in ``data.full_df`` for the Lloyd-Taylor
    model. Default ``None``: ``mds_ta``."""

    wetnight_dry: str | None = None
    """Optional boolean column in ``data.full_df`` of the measured nights the
    Lloyd-Taylor model is fitted to. Default ``None``: the records that are not
    wet."""

    wetnight_min_records: int = 30
    """Fewest dry measured nights for a monthly reference respiration and for a
    yearly fit (see ``run_level41_xgb_wetnight``)."""

    gapfill_mds: bool = False
    """Also run MDS gap-filling (L4.1) as an extra method. The presets
    ``'oneflux-1.3.7'`` and ``'reddyproc-1.3.4'`` make MDS the main method
    (``gapfill_main='mds'``)."""

    gapfill_reduce_features: bool = True
    """SHAP-based feature reduction for the ML gap-fillers (RF / XGBoost).
    Default ``True`` — the chain's L4.1 ML methods are designed around SHAP
    importance ranking; with reduction disabled the model trains on every
    engineered feature regardless of contribution and is typically weaker.
    Set to ``False`` only when you want the raw (unreduced) feature set,
    e.g. for diagnostic comparison. Ignored when no ML method runs."""

    mds_swin: str | None = None
    """Shortwave incoming radiation column for MDS (W m-2; must be in ``data.full_df``)."""

    mds_ta: str | None = None
    """Air temperature column for MDS (deg C; must be in ``data.full_df``)."""

    mds_vpd: str | None = None
    """VPD column for MDS (**kPa**; must be in ``data.full_df``)."""

    mds_mode: str = 'diive'
    """MDS mode: ``'diive'`` (default, Vekuri et al. 2023 symmetric mean in
    daytime), ``'oneflux'`` (bit for bit as ONEFlux) or ``'reddyproc'`` (as
    REddyProc). See
    :class:`diive.gapfilling.mds.FluxMDS`."""

    mds_fill_long_gaps: bool | None = None
    """Keep long gaps filled (True) or set them missing as the FLUXNET product
    of ONEFlux does (False). ``None`` (default) means False for
    ``mds_mode='oneflux'`` and True otherwise. The REF selection and the
    partitioning use the filled gaps. Their NEE, GPP and RECO output columns
    lose them. See ``fill_long_gaps`` in :func:`run_level41_mds`."""

    mds_swin_qc: str | None = None
    """Optional QC flag column of ``mds_swin`` (0 = measured, above 0 =
    gap-filled, e.g. ``FLAG_..._ISFILLED`` or FLUXNET ``SW_IN_F_QC``; must be
    in ``data.full_df``). Only records with flag 0 serve as similar samples,
    as in ONEFlux's NEE gap-filling. Default ``None``: no QC."""

    mds_ta_qc: str | None = None
    """Optional QC flag column of ``mds_ta``; see ``mds_swin_qc``."""

    mds_vpd_qc: str | None = None
    """Optional QC flag column of ``mds_vpd``; see ``mds_swin_qc``."""

    # ----- NEE partitioning (Level-4.2) -----
    # Each ``partition_*`` flag enables one partitioning variant: the four
    # faithful ports and the two ``mode='diive'`` variants. They are off by default — partitioning needs gap-filled meteo
    # driver columns the chain does not itself produce, so it is opt-in.
    partition_nighttime_oneflux: bool = False
    """Run nighttime partitioning, ONEFlux port (Reichstein 2005) — emits
    ``*_NT_OF`` columns. Needs ``partition_ta`` / ``partition_sw_in`` (measured)
    and ``partition_ta_f`` (gap-filled), plus a gap-filled NEE from L4.1
    (``partition_gapfill_method``)."""

    partition_nighttime_reddyproc: bool = False
    """Run nighttime partitioning, REddyProc port (Reichstein 2005) — emits
    ``*_NT_RP`` columns. Same inputs as the ONEFlux nighttime variant; uses the
    site ``lat`` / ``lon`` / ``utc_offset`` from ``init_flux_data``."""

    partition_daytime_reddyproc: bool = False
    """Run daytime partitioning, REddyProc port (Lasslop 2010) — emits
    ``*_DT_RP`` columns. Needs gap-filled meteo only: ``partition_ta_f`` /
    ``partition_vpd_f`` / ``partition_sw_in_f`` (and the optional
    ``partition_nee_sd``). Measured NEE per USTAR scenario comes from L3.3 — no
    L4.1 gap-filled NEE needed."""

    partition_daytime_oneflux: bool = False
    """Run daytime partitioning, ONEFlux port (Lasslop 2010) — emits ``*_DT_OF``
    columns. Needs ``partition_ta`` / ``partition_sw_in`` (measured) and
    ``partition_ta_f`` / ``partition_sw_in_f`` / ``partition_vpd_f``
    (gap-filled). Measured NEE per USTAR scenario comes from L3.3. If L4.1 ran
    ``partition_gapfill_method``, its gap-filled NEE is passed on: ONEFlux reads
    it for windows without measured nighttime NEE."""

    partition_nighttime_diive: bool = False
    """Run nighttime partitioning, ``mode='diive'`` — emits ``*_NT_DV``
    columns. The ONEFlux nighttime port unchanged (same inputs, same
    numbers), under its own column names."""

    partition_daytime_diive: bool = False
    """Run daytime partitioning, ``mode='diive'`` — emits ``*_DT_DV``
    columns. The ONEFlux daytime port (same inputs), with GPP 0 instead of
    NaN where ONEFlux divides 0 by 0 in the dark (issue #446)."""

    partition_method: str | None = None
    """Select one partitioning variant with two switches instead of a flag:
    ``'nighttime'`` or ``'daytime'``, combined with ``partition_mode``. It
    turns on the matching ``partition_*`` flag and needs the same driver
    columns. ``None`` (default): only the flags decide. Flags that are also
    set still run, so the variants add up, and a variant selected both ways
    runs once. The variant selected here is the main one: the sums of GPP and
    RECO in the report are from it."""

    partition_mode: str = 'diive'
    """Implementation for ``partition_method``: ``'diive'`` (default, ONEFlux
    with diive's fixes), ``'oneflux'`` (the ICOS and FLUXNET2015 approach,
    bit for bit) or ``'reddyproc'``. Ignored while ``partition_method`` is
    ``None``."""

    partition_gapfill_method: str | None = None
    """Which L4.1 gap-filled NEE feeds the *nighttime* partitioning variants
    (they need a gap-filled NEE for the GPP residual): ``None`` (default, the
    main method ``gapfill_main``), ``'mds'`` (FLUXNET standard), ``'rf'``,
    ``'xgb'`` or ``'xgbwn'`` (XGBoost with the wet nights from Lloyd-Taylor).
    The chosen method must run at L4.1. Daytime ONEFlux uses it too where that
    method ran (for windows without measured nighttime NEE), daytime REddyProc
    ignores it."""

    partition_ta: str | None = None
    """Measured air temperature column (deg C) for partitioning, in
    ``data.full_df``. Required by the nighttime variants and daytime ONEFlux."""

    partition_sw_in: str | None = None
    """Measured shortwave incoming radiation column (W m-2) for partitioning, in
    ``data.full_df``. Required by the nighttime variants and daytime ONEFlux."""

    partition_ta_f: str | None = None
    """Gap-filled air temperature column (deg C) for partitioning, in
    ``data.full_df``. Required by every partitioning variant."""

    partition_sw_in_f: str | None = None
    """Gap-filled shortwave incoming radiation column (W m-2) for partitioning,
    in ``data.full_df``. Required by the daytime variants."""

    partition_vpd_f: str | None = None
    """Gap-filled VPD column for partitioning, in ``data.full_df``. **kPa** by
    default (``partition_vpd_in_kpa=True``). Required by the daytime variants."""

    partition_nee_sd: str | None = None
    """Optional per-record NEE uncertainty column (umol m-2 s-1) in
    ``data.full_df``, used to weight the daytime REddyProc LRC fit. ``None``
    reproduces REddyProc's default ``max(0.7, 0.2*|NEE|)``."""

    partition_vpd_in_kpa: bool = True
    """Whether ``partition_vpd_f`` is in kPa (default). The daytime LRC ports
    expect hPa and convert internally; set ``False`` if the column is already
    hPa."""

    partition_reference: bool = False
    """Select the REF of GPP and RECO as ONEFlux does (``GPP_NT_VUT_REF``,
    ...), with ``run_level42_ustar_reference`` after each enabled partitioning
    variant. Each variant then also partitions the 40 REF versions (and the
    USTAR50 scenario), which takes about 40 times as long as one scenario.
    Needs ``ustar_reference=True`` and at least one partitioning variant."""

    def to_toml(self, path=None) -> str:
        """Write this configuration as TOML text.

        The text lists ``fluxcol`` and every field that differs from its
        default, one key per field (the field name). Dict fields become
        tables. TOML has no null value: a ``None`` inside a dict is left out,
        and the key then reads as missing, which the chain treats as ``None``.
        ``gapfill_main=None`` (no main gap-filling method) is written as
        ``gapfill_main = "none"`` and read back as ``None``. Dict keys that
        are numbers (percentiles, years) are written as TOML
        keys and read back as numbers.

        Args:
            path: Optional file path. If given, the text is also written to
                this file (UTF-8).

        Returns:
            The TOML text.

        Example::

            cfg.to_toml('CH-LAE_FC.toml')
            cfg2 = FluxConfig.from_toml('CH-LAE_FC.toml')
            assert cfg2 == cfg
        """
        from pathlib import Path
        from diive.flux.postprocessingchain.codegen import _config_to_toml
        text = _config_to_toml(self)
        if path is not None:
            Path(path).write_text(text, encoding='utf-8')
        return text

    @classmethod
    def from_toml(cls, path) -> FluxConfig:
        """Read a configuration from a TOML file, as written by :meth:`to_toml`.

        Fields not in the file get their default value. An unknown key raises
        ``ValueError``.

        Args:
            path: Path of the TOML file.

        Returns:
            A new ``FluxConfig``.
        """
        from diive.flux.postprocessingchain.codegen import _config_from_toml
        return _config_from_toml(path, cls)


#: Gap-filling methods of Level 4.1, in the order
#: :meth:`FluxLevelData.main_gapfill_method` picks a main method from when the
#: result does not name one.
MAIN_GAPFILL_ORDER = ('xgb', 'mds', 'rf', 'xgbwn')


@dataclass(frozen=True)
class FluxMeta:
    """Frozen site and processing metadata, shared by all levels."""
    fluxcol: str
    fluxbasevar: str
    ustarcol: str
    swinpot_col: str
    site_lat: float
    site_lon: float
    utc_offset: int
    nighttime_threshold: float
    daytime_accept_qcf_below: int
    nighttime_accept_qcf_below: int
    outname: str
    night_col: str = NIGHTTIME_COL
    # Driver roles matched by init_flux_data(roles=...): a tuple of RoleColumn.
    roles: tuple = ()
    # Manual decisions of init_flux_data(decisions=...): a tuple of AppliedDecision.
    # Removals of the flux are applied by make_level32_detector, the others at init.
    decisions: tuple = ()


@dataclass
class LevelResults:
    """
    Typed bag of per-level outputs accumulated as the chain progresses.

    All fields default to ``None`` / empty so a partial pipeline (e.g. L2 only)
    leaves later fields unset.

    **Treat as immutable.** Unlike :class:`FluxMeta`, this dataclass is not
    declared ``frozen=True`` — freezing would block field reassignment but
    leave the nested dicts (``level41_mds`` / ``_rf`` / ``_xgb``) and Series
    fields mutable, so it would only be half a guarantee. The chain instead
    enforces immutability by convention: every ``run_level*`` function rebuilds
    a fresh ``LevelResults`` via ``dataclasses.replace(data.levels, …)``.  Do
    not set fields, append to ``level41_*`` dicts, or modify ``filteredseries_*``
    in place — use ``replace`` if you need to extend the container.

    **L4.1 additive semantics.** The ``level41_mds`` / ``_rf`` / ``_xgb``
    dicts deliberately *accumulate* across method calls (``run_level41_*``
    merges via ``{**existing, **new}``) so running RF then XGBoost leaves
    both populated. From the field's perspective the value still changes
    only via ``dataclasses.replace`` — the merged dict is a *new* object —
    but logically the L4.1 fields are a write-then-extend record rather
    than write-once. See
    :func:`~diive.flux.postprocessingchain.levels._shared.warn_scenario_overwrite`
    for the same-scenario re-run case.

    **High-quality vs. accepted-quality series:**

    - ``filteredseries_hq`` — flux with QCF=0 *only* (strictest filter, no
      soft warnings tolerated).  A reference series only: gap-filling trains
      on ``filteredseries_level33_qcf``.  Written by L2 (where the QCF=0
      mask is computed) and by L3.1 (which reapplies that same L2 QCF=0 mask to the
      storage-corrected flux — L3.1 itself has no new QC test).  L3.2 stores
      its QCF=0 series only in ``filteredseries_level32_qcf``-adjacent
      attributes (it does not overwrite this field), and L3.3 keeps the
      per-USTAR-scenario HQ series in ``filteredseries_level33_hq`` instead.
    - ``filteredseries_level*_qcf`` — flux accepted at QCF < threshold (set by
      ``daytime_accept_qcf_below`` / ``nighttime_accept_qcf_below`` in
      ``init_flux_data``).  The threshold is usually 1 or 2 depending on the
      level and site protocol.

    The corresponding columns in ``data.fpc_df`` carry the same distinction in
    their suffixes: ``..._QCF`` for the user-accepted series and ``..._QCF0``
    for the strictly-QCF=0 series.  With ``daytime_accept_qcf_below=1`` and
    ``nighttime_accept_qcf_below=1`` (the defaults are 2) the two contain identical
    values, but the names stay distinct so that the
    *intent* of each column is preserved across re-runs with different
    thresholds.

    **USTAR scenario dicts:** ``level33_qcf``, ``filteredseries_level33_qcf``,
    ``filteredseries_level33_hq``, ``level41_*`` and ``level42_*`` are keyed by
    the L3.3 scenario labels (e.g. ``'CUT_16'``, ``'CUT_50'``, ``'CUT_84'`` for
    the 16th, 50th, and 84th percentiles of a bootstrap USTAR threshold
    distribution).

    ``filteredseries_level33_hq`` holds the QCF=0-only (strictest quality) series
    per USTAR scenario — the analogue of ``filteredseries_hq`` at the L3.3 level.
    """

    # Level-2
    level2: FluxQualityFlagsEddyPro | None = None
    level2_qcf: FlagQCF | None = None
    filteredseries_level2_qcf: pd.Series | None = None
    filteredseries_hq: pd.Series | None = None
    """Flux filtered at strictly QCF=0 (highest-quality reference). Written by
    Level-2 (initial QCF=0 mask on the raw flux) and by Level-3.1 (same mask
    reapplied to the storage-corrected flux). The series name uses the
    ``_QCF0`` suffix to mark the strict-zero filter (contrast with ``_QCF``
    for the user-accepted series).

    **Lifecycle vs. L3.2 / L3.3.** L3.2 does run a QCF but does not overwrite
    this field — its QCF=0 series can be read from ``levels.level32_qcf``
    directly if needed. L3.3 does not touch this field at all and stores the
    per-USTAR-scenario HQ series in ``filteredseries_level33_hq``. Therefore
    once L3.2 or L3.3 has run, ``filteredseries_hq`` reflects only the
    *L3.1-stage* HQ series — it is **stale** for downstream use. Reach for
    ``levels.filteredseries_level33_hq[<scen>]`` post-L3.3."""

    # Level-3.1
    level31: FluxStorageCorrectionSinglePointEddyPro | None = None
    level31_qcf: FlagQCF | None = None
    """``FlagQCF`` re-aggregating the L2-inherited flags on the
    storage-corrected target. **L3.1 introduces no new quality test** —
    storage availability is provenance, not quality, and the
    ``FLAG_..._ISFILLED`` column the storage correction emits is
    deliberately not picked up by ``FlagQCF`` (no ``_TEST`` suffix).
    Provides the overall ``FLAG_L3.1_<outname>_QCF`` column and the
    per-record ``SUM`` aggregates the other levels also expose."""
    flux_corrected_col: str | None = None
    filteredseries_level31_qcf: pd.Series | None = None
    """User-accepted QCF-filtered storage-corrected flux. Equals
    ``level31_qcf.filteredseries`` — kept as a separate field for symmetry
    with the other levels."""

    # Level-3.2
    level32: StepwiseOutlierDetection | None = None
    level32_qcf: FlagQCF | None = None
    filteredseries_level32_qcf: pd.Series | None = None

    # Level-3.3
    # Either class can land here: run_level33_constant_ustar stores the constant
    # flagger, run_level33_variable_ustar (and the VUT detection path) the variable one.
    level33: 'FlagMultipleConstantUstarThresholds | FlagMultipleVariableUstarThresholds | None' = None
    level33_qcf: dict[str, FlagQCF] = field(default_factory=dict)
    filteredseries_level33_qcf: dict[str, pd.Series] = field(default_factory=dict)
    filteredseries_level33_hq: dict[str, pd.Series] = field(default_factory=dict)
    ustar_detection: 'UstarThresholdDetection | None' = None
    """``UstarThresholdDetection`` instance when ``run_level33_ustar_detection``
    detected the thresholds; ``None`` otherwise (also when the thresholds were
    given, see ``ustar_scenarios``)."""
    ustar_scenarios: 'UstarScenarios | None' = None
    """Record of the u* scenarios ``run_level33_ustar_detection`` applied:
    detected or given, CUT or VUT, the percentile and threshold of each label.
    ``None`` after ``run_level33_constant_ustar`` / ``run_level33_variable_ustar``."""

    # Level-4.1 — one dict per gap-filling method, keyed by USTAR scenario
    level41_mds: dict[str, Any] = field(default_factory=dict)
    level41_rf: dict[str, Any] = field(default_factory=dict)
    level41_xgb: dict[str, Any] = field(default_factory=dict)
    level41_xgbwn: dict[str, Any] = field(default_factory=dict)
    """XGBoost with a Lloyd-Taylor fill of the wet night gaps (``run_level41_xgb_wetnight``)."""
    ustar_reference: 'UstarReference | None' = None
    """REF u* scenario selected by ``run_level41_ustar_reference`` (ONEFlux
    model efficiency over the MDS gap-filled versions); ``None`` otherwise."""
    gapfill_main: str | None = None
    """Main gap-filling method (``'mds'``, ``'rf'``, ``'xgb'``, ``'xgbwn'``)
    as set by ``run_chain`` from ``FluxConfig.gapfill_main``. ``None`` after
    the composable ``run_level41_*`` functions. Read it with
    :meth:`FluxLevelData.main_gapfill_method`."""
    partition_main: str | None = None
    """Main partitioning variant (``'nt_dv'``, ...) as set by ``run_chain`` from
    ``FluxConfig.partition_method`` and ``partition_mode``. ``None`` after the
    composable ``run_level42_*`` functions. :meth:`level42_variants` gives it first."""

    def has_level41(self) -> bool:
        """True if any L4.1 method has produced results."""
        return bool(self.level41_mds or self.level41_rf or self.level41_xgb or self.level41_xgbwn)

    def level41_methods(self) -> dict[str, dict[str, Any]]:
        """Return all L4.1 method dicts that have results, keyed by short method name.

        Keys are ``'mds'``, ``'rf'``, ``'xgb'``, ``'xgbwn'`` — matching the suffixes of
        the underlying ``level41_*`` attributes and the keys used by
        ``gapfilled_cols()`` and the plot helpers.
        """
        out: dict[str, dict[str, Any]] = {}
        if self.level41_mds:
            out['mds'] = self.level41_mds
        if self.level41_rf:
            out['rf'] = self.level41_rf
        if self.level41_xgb:
            out['xgb'] = self.level41_xgb
        if self.level41_xgbwn:
            out['xgbwn'] = self.level41_xgbwn
        return out

    # Level-4.2 — NEE -> GPP + RECO partitioning. One dict per partitioning
    # variant, keyed by USTAR scenario (additive across variants, exactly like
    # the L4.1 gap-filling methods). The short variant key matches the column
    # token: 'nt_of' (nighttime ONEFlux), 'nt_rp' (nighttime REddyProc),
    # 'dt_rp' (daytime REddyProc), 'dt_of' (daytime ONEFlux), 'nt_dv' and
    # 'dt_dv' (nighttime and daytime, mode='diive').
    level42_nt_of: dict[str, Any] = field(default_factory=dict)
    level42_nt_rp: dict[str, Any] = field(default_factory=dict)
    level42_dt_rp: dict[str, Any] = field(default_factory=dict)
    level42_dt_of: dict[str, Any] = field(default_factory=dict)
    level42_nt_dv: dict[str, Any] = field(default_factory=dict)
    level42_dt_dv: dict[str, Any] = field(default_factory=dict)
    partitioning_reference: dict[str, 'PartitioningReference'] = field(default_factory=dict)
    """REF of GPP and RECO per partitioning variant (``'nt_of'``, ...),
    selected by ``run_level42_ustar_reference`` (ONEFlux ``ure``)."""

    def has_level42(self) -> bool:
        """True if any L4.2 partitioning variant has produced results."""
        return bool(self.level42_nt_of or self.level42_nt_rp
                    or self.level42_dt_rp or self.level42_dt_of
                    or self.level42_nt_dv or self.level42_dt_dv)

    def level42_variants(self) -> dict[str, dict[str, Any]]:
        """Return all L4.2 variant dicts that have results, keyed by variant token.

        Keys are ``'nt_of'``, ``'nt_rp'``, ``'dt_rp'``, ``'dt_of'``,
        ``'nt_dv'``, ``'dt_dv'`` — matching
        the suffixes of the underlying ``level42_*`` attributes and the keys
        used by ``partitioned_cols()``. The main variant (``partition_main``)
        is first: the main sums of GPP and RECO are from it.
        """
        out: dict[str, dict[str, Any]] = {}
        if self.level42_nt_of:
            out['nt_of'] = self.level42_nt_of
        if self.level42_nt_rp:
            out['nt_rp'] = self.level42_nt_rp
        if self.level42_dt_rp:
            out['dt_rp'] = self.level42_dt_rp
        if self.level42_dt_of:
            out['dt_of'] = self.level42_dt_of
        if self.level42_nt_dv:
            out['nt_dv'] = self.level42_nt_dv
        if self.level42_dt_dv:
            out['dt_dv'] = self.level42_dt_dv
        if self.partition_main in out:
            out = {self.partition_main: out[self.partition_main], **out}
        return out


@dataclass(frozen=True)
class UstarScenarios:
    """The u* scenarios applied at Level 3.3 by ``run_level33_ustar_detection``.

    Attributes:
        source: ``'detected'`` (by ``UstarThresholdDetection``, see
            ``LevelResults.ustar_detection``) or ``'given'`` (``thresholds=``).
        threshold_type: ``'cut'`` (one threshold per percentile) or ``'vut'``
            (one per year and percentile).
        percentiles: ``{label: percentile}`` of every scenario, in scenario order.
        thresholds: ``{label: threshold}`` in m s-1, for VUT
            ``{label: {year: threshold}}``.
        reference_labels: Labels of the 40 ONEFlux REF versions
            (``reference=True``), in percentile order. Empty otherwise.
        main_labels: Labels of the requested percentiles (e.g. ``CUT_16``,
            ``CUT_50``, ``CUT_84``). With ``reference=True`` Level 4.1 machine
            learning and Level 4.2 run only on these and the REF scenario by
            default, not on the 40 REF versions.
    """
    source: str
    threshold_type: str
    percentiles: dict
    thresholds: dict
    reference_labels: tuple = ()
    main_labels: tuple = ()


@dataclass(frozen=True)
class UstarReference:
    """REF u* scenario of the chain, selected by ``run_level41_ustar_reference``.

    Attributes:
        label: Label of the REF output, ``'CUT_REF'`` or ``'VUT_REF'``.
        scenario: L3.3 scenario label the half-hourly REF maps to.
        percentile: Its percentile.
        threshold: Its u* threshold (m s-1), for VUT ``{year: threshold}``.
        gapfilled_col: ``fpc_df`` column with the gap-filled REF NEE.
        flag_col: ``fpc_df`` column with its gap-filling flag.
        scenarios: REF scenario label per time resolution (``'HH'``,
            ``'DD'``, ``'WW'``, ``'MM'``, ``'YY'``), None where ONEFlux finds none.
        result: Full :class:`~diive.flux.lowres.ustar_reference.UstarReferenceResult`
            (scores, model efficiency matrices, removed records).
    """
    label: str
    scenario: str
    percentile: float
    threshold: Any
    gapfilled_col: str
    flag_col: str
    scenarios: dict
    result: 'UstarReferenceResult'


@dataclass(frozen=True)
class PartitioningReference:
    """REF of GPP and RECO of one partitioning variant, selected by
    ``run_level42_ustar_reference`` (ONEFlux ``ure``).

    Attributes:
        variant: Partitioning variant (``'nt_of'``, ``'nt_rp'``, ``'dt_of'``,
            ``'dt_rp'``, ``'nt_dv'``, ``'dt_dv'``).
        label: REF label, ``'CUT_REF'`` or ``'VUT_REF'``.
        columns: ``fpc_df`` column of the half-hourly REF per product, e.g.
            ``{'GPP': 'GPP_NT_OF_CUT_REF', 'RECO': 'RECO_NT_OF_CUT_REF'}``.
        scenarios: Per product, the L3.3 scenario label of the REF per time
            resolution (``'HH'``, ``'DD'``, ``'WW'``, ``'MM'``, ``'YY'``), None
            where there is no REF.
        results: Per product the full
            :class:`~diive.flux.lowres.ustar_reference.PartitioningReferenceResult`
            (scores, versions used, and the REF, USTAR50, mean, standard error
            and percentiles across the versions per time resolution).
        instances: The partitioning instances of the 40 REF versions and of
            the USTAR50 scenario, by scenario label.
        long_gaps: Per product and time resolution, the values set missing
            as long gaps (True), as a DataFrame with the columns of the
            tables in ``results``. Empty when MDS filled the long gaps
            (``fill_long_gaps=True``). See ``run_level42_ustar_reference``.
    """
    variant: str
    label: str
    columns: dict
    scenarios: dict
    results: dict
    instances: dict = field(repr=False)
    long_gaps: dict = field(default_factory=dict, repr=False)


@dataclass
class FluxLevelData:
    """
    Container passed between composable level callables.

    Each level callable returns a *new* ``FluxLevelData``; the input is never
    mutated.

    **Two DataFrames — which one to use?**

    - ``fpc_df`` — the *processing* dataframe.  Starts with just the flux and
      USTAR columns, then grows as each level appends its flag, QCF, and
      gap-filled columns.  Use this for inspecting chain outputs, exporting
      results, or plotting quality-controlled fluxes.
    - ``full_df`` — the *full input* dataframe (original EddyPro columns plus
      potential radiation and day/night flags added by ``init_flux_data``).
      Level-2 reads EddyPro diagnostic columns from here. Level-4.1 reads
      meteorological driver columns (e.g. ``TA_1_1_1``, ``SW_IN``) from here
      as gap-filling features, and Level-4.2 its partitioning drivers.  Do not
      modify this dataframe. Level callables use it read-only.

    Need a new driver mid-pipeline (e.g. a computed VPD column for MDS)?
    Use ``add_driver(data, series, name=...)`` — it adds the column to
    ``full_df`` where L4.1 and L4.2 look for it, not to ``fpc_df``.
    """

    fpc_df: pd.DataFrame
    full_df: pd.DataFrame
    filteredseries: pd.Series | None
    """QCF-filtered flux from the most recently completed level (accepted-quality
    threshold, not QCF=0-only).  ``None`` before any level has run."""
    meta: FluxMeta
    levels: LevelResults = field(default_factory=LevelResults)
    level_ids: list[str] = field(default_factory=list)
    """Ordered list of level idstrs that have run (``'L2'``, ``'L3.1'``,
    ``'L3.2'``, ``'L3.3'``, ``'L4.1'``, ``'L4.2'``). Records the
    *cascade-aware* level boundaries only. For L4.1 the single entry
    ``'L4.1'`` is appended whichever subset of MDS / RF / XGBoost ran, so it
    does not tell you which methods produced output, and the same holds for
    the L4.2 variants. To find out, use :meth:`gapfilled_cols` /
    :meth:`LevelResults.level41_methods` and :meth:`partitioned_cols` /
    :meth:`LevelResults.level42_variants`. Cleared by the re-run cascade
    (see ``levels/_rerun.py``)."""
    added_columns: dict[str, list[str]] = field(default_factory=dict)
    """Columns each level added to ``fpc_df``, keyed by level idstr (``'L2'``,
    ``'L3.1'``, ``'L3.2'``, ``'L3.3'``), per-method L4.1 key
    (``'L4.1_mds'``, ``'L4.1_rf'``, ``'L4.1_xgb'``) or per-variant L4.2 key
    (``'L4.2_nt_of'``, ``'L4.2_nt_rp'``, ``'L4.2_dt_rp'``, ``'L4.2_dt_of'``,
    ``'L4.2_nt_dv'``, ``'L4.2_dt_dv'``).
    Used to clean up stale columns when a level is re-run."""

    def __repr__(self) -> str:
        rows, cols = self.fpc_df.shape
        fs = self.filteredseries
        if fs is not None:
            n_valid = int(fs.dropna().count())
            n_total = len(fs)
            fs_str = f"{fs.name!r} ({n_valid}/{n_total} valid)"
        elif 'L3.3' in self.level_ids:
            # filteredseries is deliberately cleared by L3.3 because there is
            # no single unambiguous filtered series across USTAR scenarios.
            fs_str = "None (L3.3 ran; use data.levels.filteredseries_level33_qcf[<ustar_scenario>])"
        else:
            # No level has run yet — filteredseries simply isn't populated.
            fs_str = "None (no level has run yet)"
        all_cols = self.fpc_df.columns.tolist()
        _max_shown = 12
        if len(all_cols) <= _max_shown:
            col_str = ", ".join(all_cols)
        else:
            col_str = ", ".join(all_cols[:_max_shown]) + f", ... (+{len(all_cols) - _max_shown} more)"
        return (
            f"FluxLevelData(\n"
            f"  flux        = {self.meta.fluxcol!r}\n"
            f"  levels run  = {self.level_ids}\n"
            f"  fpc_df      = {rows} rows x {cols} cols\n"
            f"  columns     = [{col_str}]\n"
            f"  filtered    = {fs_str}\n"
            f")"
        )

    def summary(self) -> str:
        """
        Return a concise data-availability summary across all completed levels.

        Shows the number of valid (non-NaN) records per QCF-filtered series,
        split by daytime and nighttime where available.  Useful for quickly
        assessing how much data each level removes.

        Returns:
            Multi-line string ready for ``print()``.
        """
        m = self.meta
        lines = [
            f"Data availability summary  —  flux: {m.fluxcol!r}",
            f"Site: lat={m.site_lat}, lon={m.site_lon}, UTC+{m.utc_offset}",
            f"QCF thresholds: daytime accept QCF < {m.daytime_accept_qcf_below}  |  "
            f"nighttime accept QCF < {m.nighttime_accept_qcf_below}",
            f"  (QCF=0: all tests pass; QCF=1: soft warnings; QCF=2: hard failure)",
            f"Total records: {len(self.fpc_df)}",
        ]

        # Day / night masks from the chain's NIGHTTIME flag
        has_dn = m.night_col in self.fpc_df.columns
        if has_dn:
            night_mask = self.fpc_df[m.night_col] == 1
            day_mask = self.fpc_df[m.night_col] == 0
            lines.append(f"  Daytime records:    {int(day_mask.sum())}")
            lines.append(f"  Nighttime records:  {int(night_mask.sum())}")
        lines.append("")

        def _row(label: str, s: pd.Series | None) -> str:
            if s is None:
                return f"  {label:<32s}  not yet run"
            n = int(s.dropna().count())
            pct = 100 * n / max(len(s), 1)
            if has_dn:
                nd = int(s[day_mask].dropna().count())
                nn = int(s[night_mask].dropna().count())
                return (f"  {label:<32s}  {n:5d} valid ({pct:5.1f}%)"
                        f"  |  day: {nd:5d}  night: {nn:5d}")
            return f"  {label:<32s}  {n:5d} valid ({pct:5.1f}%)"

        lvl = self.levels
        lines.append(_row("L2  (after QC flags)", lvl.filteredseries_level2_qcf))
        lines.append(_row("L2  (QCF=0 only, high-quality)", lvl.filteredseries_hq))
        lines.append(_row("L3.1 (storage-corrected)", lvl.filteredseries_level31_qcf))
        lines.append(_row("L3.2 (outlier-cleaned)", lvl.filteredseries_level32_qcf))
        for scen, s in lvl.filteredseries_level33_qcf.items():
            lines.append(_row(f"L3.3 USTAR={scen}", s))
            if scen in lvl.filteredseries_level33_hq:
                lines.append(_row(f"L3.3 USTAR={scen} (QCF=0 only)", lvl.filteredseries_level33_hq[scen]))

        # L4.1 gap-filling stats
        if lvl.has_level41():
            lines.append("")
            lines.append("Gap-filling (L4.1)  [measured / gap-filled / fallback]:")
            for method, col in self.gapfilled_cols().items():
                for scen, gf_col in col.items():
                    flag_col = f"FLAG_{gf_col}_ISFILLED"
                    if flag_col in self.fpc_df.columns:
                        flags = self.fpc_df[flag_col]
                        n_measured = int((flags == 0).sum())
                        n_filled = int((flags == 1).sum())
                        n_fallback = int((flags == 2).sum())
                        n_total = n_measured + n_filled + n_fallback
                        pct = 100 * n_filled / max(n_total, 1)
                        lines.append(
                            f"  {method} {scen:<10s}  total: {n_total:5d}  |  "
                            f"measured: {n_measured:5d}  |  gap-filled: {n_filled:5d} ({pct:.1f}%)"
                            + (f"  |  fallback: {n_fallback}" if n_fallback else "")
                        )

        # L4.2 partitioning stats (RECO / GPP availability per variant + scenario)
        if self.levels.has_level42():
            lines.append("")
            lines.append("Partitioning (L4.2)  [RECO / GPP valid records]:")
            for variant, scen_dict in self.levels.level42_variants().items():
                tag = variant.upper()  # 'nt_of' -> 'NT_OF'
                for scen in scen_dict:
                    reco_col = f"RECO_{tag}_{scen}"
                    gpp_col = f"GPP_{tag}_{scen}"
                    n_reco = (int(self.fpc_df[reco_col].dropna().count())
                              if reco_col in self.fpc_df.columns else 0)
                    n_gpp = (int(self.fpc_df[gpp_col].dropna().count())
                             if gpp_col in self.fpc_df.columns else 0)
                    lines.append(
                        f"  {variant} {scen:<10s}  RECO: {n_reco:5d}  |  GPP: {n_gpp:5d}"
                    )

        lines.append("")
        lines.append(f"fpc_df columns ({len(self.fpc_df.columns)}): "
                     + ", ".join(self.fpc_df.columns.tolist()))
        return "\n".join(lines)

    def gap_stats(self,
                 level: str = 'L3.3',
                 long_gap_records: int = 48) -> dict[str, 'GapStats']:
        """Return gap statistics for the QCF-filtered series at the given level.

        Creates a :class:`~diive.analysis.GapStats` instance for each series
        available at the requested level.  For levels with USTAR scenarios
        (L3.3) one entry is returned per scenario.

        Args:
            level: Level whose QCF-filtered series to analyse. Use the
                dotted idstrs that match the rest of the chain:
                ``'L2'``, ``'L3.1'``, ``'L3.2'``, ``'L3.3'``.
                Defaults to ``'L3.3'`` — the series that goes into gap-filling.
            long_gap_records: Gaps >= this many consecutive records are
                flagged as *long gaps* in the report and figure.  Default 48
                equals one day at 30-min resolution.

        Returns:
            ``{label: GapStats}`` — a flat mapping whose keys are whichever
            label uniquely identifies each result at that level:

            - L2 / L3.1 / L3.2: one entry keyed by the level name itself
              (``{'L2': gs}`` / ``{'L3.1': gs}`` / ``{'L3.2': gs}``).
            - L3.3: one entry per USTAR scenario keyed by the scenario label
              (``{'CUT_16': gs, 'CUT_50': gs, 'CUT_84': gs}``).

            The label vocabulary differs by level on purpose: at L2/L3.1/L3.2
            there is only one filtered series so the level name is the
            natural key, whereas at L3.3 the scenario label is the
            distinguishing axis. A generic loop
            ``for label, gs in data.gap_stats(level).items(): ...``
            therefore works at every level — the ``label`` you get back is
            the right caption to render alongside each ``GapStats``.

        Raises:
            ValueError: If the requested level has not been run yet, or if
                an unknown level idstr is passed.

        Example::

            # Analyse gaps just before gap-filling
            for scen, gs in data.gap_stats('L3.3').items():
                print(scen)
                gs.report()
                gs.showfig(title=f"Gap stats -- {scen}")

            # Single-level access
            gs = data.gap_stats('L2')['L2']
            gs.report()
        """
        from diive.analysis.gapfinder import GapStats

        # Accept the dotted form as the canonical input. The pre-harmonization
        # dotless variants ('L31', 'L32', 'L33') are silently normalised to
        # their dotted equivalents so existing code that still uses them keeps
        # working — but they are not the recommended form.
        _alias = {'L31': 'L3.1', 'L32': 'L3.2', 'L33': 'L3.3'}
        level = _alias.get(level, level)

        lvl = self.levels
        _single = {
            'L2':   lvl.filteredseries_level2_qcf,
            'L3.1': lvl.filteredseries_level31_qcf,
            'L3.2': lvl.filteredseries_level32_qcf,
        }

        if level in _single:
            series = _single[level]
            if series is None:
                raise ValueError(
                    f"Level {level!r} has not been run yet — "
                    f"call the corresponding run_level*() function first."
                )
            return {level: GapStats(series, long_gap_records=long_gap_records)}

        if level == 'L3.3':
            if not lvl.filteredseries_level33_qcf:
                raise ValueError(
                    "Level 'L3.3' has not been run yet — "
                    "call run_level33_constant_ustar() first."
                )
            return {
                scen: GapStats(s, long_gap_records=long_gap_records)
                for scen, s in lvl.filteredseries_level33_qcf.items()
            }

        raise ValueError(
            f"Unknown level {level!r}. "
            f"Valid options: 'L2', 'L3.1', 'L3.2', 'L3.3'."
        )

    def plot_cumulative_comparison(
            self,
            ustar_scenario: str | None = None,
            conv_factor: float = 1.0,
            units: str = '',
            show_measured: bool = True,
            title: str | None = None,
            saveplot: bool = False,
            path: str | None = None,
            showplot: bool = True,
            ax=None,
            fig=None,
    ) -> None:
        """Overlay cumulative sums of all gap-filled methods for direct comparison.

        Plots one line per gap-filling method (RF, XGBoost, MDS — whichever have
        been run) for the requested USTAR scenario on the same axes.  Optionally
        adds a dashed reference line for the measured-only series (gaps contribute
        zero, leaving flat segments) so the impact of gap-filling is visible.

        Call this after at least one ``run_level41_*`` function has completed.

        Args:
            ustar_scenario: USTAR scenario label to compare across methods (e.g.
                ``'CUT_50'``).  Defaults to the first available scenario.
            conv_factor: Multiply every flux value by this factor before
                accumulating.  For 30-min NEE in µmol CO₂ m⁻² s⁻¹ → gC m⁻²,
                use ``12.011 * 1e-6 * 1800``.  Default 1.0 (no conversion).
            units: Unit string shown in the y-axis label and legend, e.g.
                ``'gC m-2'``.
            show_measured: Add a dashed grey reference line for the L3.3
                QCF-filtered series before gap-filling (gaps counted as zero).
                Defaults to ``True``.
            title: Figure title.  Defaults to an auto-generated title.
            saveplot: Save the figure to disk.  Defaults to ``False``.
            path: Output directory when ``saveplot=True``.
            showplot: Call ``plt.show()`` after rendering.  Set to ``False``
                for headless / batch use or when embedding the figure into
                a larger composite.  Defaults to ``True``.
            ax: Existing matplotlib ``Axes`` to draw into (two-phase pattern,
                for embedding in a GUI canvas).  A new figure is created when
                ``None``.  When supplied, ``tight_layout`` / ``plt.show`` are
                skipped — the host owns the figure layout.
            fig: Figure that owns ``ax`` (only used together with ``ax`` for
                ``saveplot``).  Defaults to ``ax.figure``.

        Raises:
            RuntimeError: If no L4.1 method has been run yet.
            ValueError: If the requested USTAR scenario is not found.

        Example::

            UMOL_TO_GC = 12.011 * 1e-6 * 1800
            data.plot_cumulative_comparison(
                ustar_scenario='CUT_50',
                conv_factor=UMOL_TO_GC,
                units='gC m-2',
            )
        """
        import matplotlib.pyplot as plt

        cols = self.gapfilled_cols()
        if not cols:
            raise RuntimeError(
                "No gap-filled columns found. "
                "Run at least one run_level41_*() function first."
            )

        # Resolve USTAR scenario
        all_scenarios = sorted({s for mc in cols.values() for s in mc})
        if ustar_scenario is None:
            from diive.flux.postprocessingchain.levels._shared import reference_helpers
            helpers = reference_helpers(self)
            ustar_scenario = next(s for s in all_scenarios if s not in helpers)
        elif ustar_scenario not in all_scenarios:
            raise ValueError(
                f"USTAR scenario {ustar_scenario!r} not found. "
                f"Available: {all_scenarios}"
            )

        import diive.core.plotting.styles.chainplots as cp

        # Each method's own hue, as in the other chain plots; RF and XGBoost were both blue (L430).
        _COLORS = {m: shades[1] for m, shades in cp.METHOD_COLORS.items()}
        _LABELS = {'rf': 'Random Forest', 'xgb': 'XGBoost', 'mds': 'MDS'}

        # Two-phase: draw into a caller-supplied ax (GUI embedding) or own a
        # fresh figure. own_fig gates the layout/show steps the host handles.
        own_fig = ax is None
        if own_fig:
            fig, ax = plt.subplots(figsize=(14, 5.5), layout='constrained')
        elif fig is None:
            fig = ax.figure
        unit_str = f' {units}' if units else ''
        ends = []  # (x, y, colour, text): labelled after all lines are drawn

        # Measured-only reference (L3.3 QCF series; gaps = 0 contribution)
        if show_measured:
            meas = self.levels.filteredseries_level33_qcf.get(ustar_scenario)
            if meas is not None:
                meas_cumul = (meas * conv_factor).fillna(0).cumsum()
                ax.plot(meas_cumul.index, meas_cumul.values, color=cp.KEPT, linewidth=1.2,
                        linestyle=(0, (4, 3)), label="measured records only, gaps counted as zero",
                        zorder=2)
                ends.append((meas_cumul.index[-1], meas_cumul.iloc[-1], cp.MUTED,
                             f"{meas_cumul.iloc[-1]:,.0f}"))

        # One line per gap-filling method
        import warnings
        for method_key, scen_cols in cols.items():
            if ustar_scenario not in scen_cols:
                continue
            gf_col = scen_cols[ustar_scenario]
            s = self.fpc_df[gf_col]
            # Gap-filling is expected to leave no NaN — but in edge cases an
            # ML model may fail to predict a stretch (e.g. an entire year
            # missing all features). The cumulative line below treats any
            # residual NaN as zero, which can mislead the reader into thinking
            # nothing was missing. Warn so the user knows the line is not a
            # complete record.
            n_missing = int(s.isna().sum())
            if n_missing:
                warnings.warn(
                    f"Gap-filled series {gf_col!r} still has {n_missing} NaN "
                    f"record(s) for USTAR scenario {ustar_scenario!r}; the "
                    f"cumulative line treats these as zero contribution. "
                    f"Inspect data.levels.level41_{method_key}[{ustar_scenario!r}] "
                    f"to see why the gap-filler could not produce a value there.",
                    UserWarning,
                    stacklevel=2,
                )
            cumul = (s * conv_factor).fillna(0).cumsum()
            color = _COLORS.get(method_key, cp.INK)
            ax.plot(cumul.index, cumul.values, color=color, linewidth=2.2,
                    label=f"gap-filled, {_LABELS.get(method_key, method_key.upper())}", zorder=3)
            ends.append((cumul.index[-1], cumul.iloc[-1], color, f"{cumul.iloc[-1]:,.0f}"))

        ax.axhline(0, color=cp.INK, linewidth=0.8, alpha=0.5, zorder=1)
        for x, y, color, text in ends:
            ax.plot(x, y, 'o', color=color, markersize=6, zorder=4)
            ax.annotate(text, (x, y), xytext=(8, 0), textcoords='offset points', va='center',
                        fontsize=10, fontweight='bold', color=color)
        ax.set_ylabel(f"Cumulative {self.meta.outname}{f' ({units})' if units else ''}")
        cp.style_axes(ax)
        ax.margins(x=0.06)
        ax.legend(loc='best', frameon=False, fontsize=9)
        from diive.core.plotting.plotfuncs import nice_date_ticks
        nice_date_ticks(ax=ax)

        from diive.flux.postprocessingchain.levels._shared import scenario_name
        auto_title = (f"Cumulative gap-filled {self.meta.outname}, USTAR scenario "
                      f"{scenario_name(self, ustar_scenario)}")
        if own_fig:
            cp.figure_title(fig, title or auto_title,
                            f"Sum over {cumul.index[0]:%Y-%m-%d} to {cumul.index[-1]:%Y-%m-%d}"
                            f"{f', in {units}' if units else ''}")
        else:
            ax.set_title(title or auto_title, fontsize=11, loc='left', color=cp.INK)

        if saveplot:
            from diive.core.plotting.plotfuncs import save_fig
            save_fig(fig=fig, title=title or auto_title, path=path)

        if own_fig and showplot:
            plt.show()

    def plot_gapfilled_heatmaps(
            self,
            ustar_scenario: str | None = None,
            vmin: float | None = None,
            vmax: float | None = None,
            cmap: str | None = None,
            units: str = '',
            title: str | None = None,
            saveplot: bool = False,
            path: str | None = None,
            showplot: bool = True,
            fig=None,
    ) -> None:
        """Multi-panel heatmap: measured flux + one panel per gap-filling method.

        Shows the L3.3 QCF-filtered (pre-gap-filling) series in the first panel,
        followed by one heatmap per gap-filling method that has been run (RF,
        XGBoost, MDS). When only one method has run, a last panel shows only the
        records it filled. All panels share the same colour scale so differences
        between methods are visually comparable.

        Call this after at least one ``run_level41_*`` function has completed.

        Args:
            ustar_scenario: USTAR scenario label (e.g. ``'CUT_50'``).  Defaults
                to the first available scenario.
            vmin: Minimum colour value. When ``None`` and the flux crosses zero, the
                scale is centred on zero at the 99th percentile of the absolute values;
                otherwise the 2nd percentile of all series.
            vmax: Maximum colour value, set the same way (98th percentile when the flux
                does not cross zero).
            cmap: Matplotlib colourmap. Defaults to ``'RdYlBu_r'``, the diive heatmap
                default (blue for low values, uptake for NEE, red for high ones).
            units: Unit string shown on each colourbar (e.g. ``'umol m-2 s-1'``).
            title: Figure suptitle.  Auto-generated when ``None``.
            saveplot: Save the figure to disk.  Defaults to ``False``.
            path: Output directory when ``saveplot=True``.
            showplot: Call ``plt.show()`` after rendering.  Set to ``False``
                for headless / batch use or when embedding the figure into
                a larger composite.  Defaults to ``True``.
            fig: Existing matplotlib ``Figure`` to render into (two-phase
                pattern, for embedding in a GUI canvas — mirrors
                ``RidgeLinePlot.plot(fig=...)``).  The whole figure is used
                for the side-by-side gridspec, so exactly one USTAR scenario
                may resolve; pass ``ustar_scenario`` when several exist.  The
                figure is cleared before drawing; ``plt.show`` is skipped.

        Raises:
            RuntimeError: If no L4.1 method has been run yet.
            ValueError: If the requested USTAR scenario is not found, or if
                ``fig`` is supplied while more than one scenario resolves.

        Example::

            data.plot_gapfilled_heatmaps(
                ustar_scenario='CUT_50',
                units='umol m-2 s-1',
            )
        """

        cols = self.gapfilled_cols()
        if not cols:
            raise RuntimeError(
                "No gap-filled columns found. "
                "Run at least one run_level41_*() function first."
            )

        all_scenarios = sorted({s for mc in cols.values() for s in mc})
        if ustar_scenario is not None:
            if ustar_scenario not in all_scenarios:
                raise ValueError(
                    f"USTAR scenario {ustar_scenario!r} not found. "
                    f"Available: {all_scenarios}"
                )
            scenarios_to_plot = [ustar_scenario]
        else:
            # Not the REF versions that serve only the REF selection.
            from diive.flux.postprocessingchain.levels._shared import reference_helpers
            helpers = reference_helpers(self)
            scenarios_to_plot = [s for s in all_scenarios if s not in helpers]

        # An external figure backs a single side-by-side gridspec, so it can
        # only host one scenario; refuse to silently drop the others.
        if fig is not None and len(scenarios_to_plot) > 1:
            raise ValueError(
                f"plot_gapfilled_heatmaps(fig=...) renders into a single figure, "
                f"but {len(scenarios_to_plot)} USTAR scenarios resolved "
                f"({scenarios_to_plot}). Pass ustar_scenario= to pick one."
            )

        for scen in scenarios_to_plot:
            self._plot_heatmaps_one_scenario(
                scen, cols=cols, vmin=vmin, vmax=vmax,
                cmap=cmap, units=units, title=title,
                saveplot=saveplot, path=path, showplot=showplot, fig=fig,
            )

    def _plot_heatmaps_one_scenario(
            self, ustar_scenario, *, cols, vmin, vmax,
            cmap, units, title, saveplot, path, showplot, fig=None,
    ) -> None:
        import numpy as np
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec
        from diive.core.plotting.heatmap_datetime import HeatmapDateTime
        from diive.core.plotting.styles.format import FormatStyle

        import diive.core.plotting.styles.chainplots as cp

        _LABELS = {'rf': 'Random Forest', 'xgb': 'XGBoost', 'mds': 'MDS'}

        # Panels: the measured series, then each method's gap-filled series. With a single
        # method a third panel shows only the records it filled, so the reader sees where
        # the model, and not the instrument, produced the values.
        panels = []
        meas = self.levels.filteredseries_level33_qcf.get(ustar_scenario)
        if meas is not None:
            panels.append((meas, "Measured"))
        filled = []
        for method_key, scen_cols in cols.items():
            if ustar_scenario not in scen_cols:
                continue
            gf = self.fpc_df[scen_cols[ustar_scenario]]
            label = _LABELS.get(method_key, method_key.upper())
            panels.append((gf, f"Gap-filled, {label}"))
            filled.append((gf, label))
        if meas is not None and len(filled) == 1:
            gf, label = filled[0]
            panels.append((gf.where(meas.isna()), f"Filled records only, {label}"))

        if not panels:
            return

        # One colour scale for all panels. A flux that crosses zero gets a scale centred on
        # zero (the 99th percentile of |values|), so uptake and release read as two colours.
        _vmin, _vmax = vmin, vmax
        if _vmin is None or _vmax is None:
            combined = pd.concat([s for s, _ in panels]).dropna()
            if combined.min() < 0 < combined.max():
                limit = cp.symmetric_limit(combined)
                _vmin = -limit if _vmin is None else _vmin
                _vmax = limit if _vmax is None else _vmax
            else:
                _vmin = float(np.nanpercentile(combined, 2)) if _vmin is None else _vmin
                _vmax = float(np.nanpercentile(combined, 98)) if _vmax is None else _vmax
        cmap = cmap or cp.HEATMAP_CMAP

        n = len(panels)
        zlabel = units or self._flux_varname(ustar_scenario)
        # Two-phase: render into a caller-supplied figure (GUI embedding,
        # cleared first like RidgeLinePlot) or own a fresh one.
        own_fig = fig is None
        if own_fig:
            fig = plt.figure(figsize=(n * 4.6, 6), layout='constrained')
        else:
            fig.clear()
        gs = gridspec.GridSpec(1, n, figure=fig)

        first_ax = None
        for i, (series, subtitle) in enumerate(panels):
            ax = fig.add_subplot(gs[0, i], sharey=first_ax)
            first_ax = first_ax or ax
            hm = HeatmapDateTime(series=series, verbose=False)
            hm.plot(ax=ax, fig=fig, format_style=cp.heatmap_style(subtitle), vmin=_vmin, vmax=_vmax,
                    cmap=cmap, zlabel=zlabel, cb_extend='both', cb_digits_after_comma='auto',
                    cb_labelsize=8, color_bad=cp.NAN_COLOR, as_image=True)
            if i:
                plt.setp(ax.get_yticklabels(), visible=False)
                ax.yaxis.get_label().set_visible(False)

        from diive.flux.postprocessingchain.levels._shared import scenario_name
        auto_title = (f"{self._flux_varname(ustar_scenario)} before and after gap-filling, "
                      f"USTAR scenario {scenario_name(self, ustar_scenario)}")
        if own_fig:
            subtitle = None
            if meas is not None:
                n_all, n_meas = len(meas), int(meas.notna().sum())
                subtitle = (f"{n_meas:,} of {n_all:,} records measured "
                            f"({100 * n_meas / n_all:.1f} %), the rest filled. Grey: no value.")
            cp.figure_title(fig, title or auto_title, subtitle)
        else:
            fig.suptitle(title or auto_title, fontsize=12, fontweight='bold')

        if saveplot:
            from diive.core.plotting.plotfuncs import save_fig
            save_fig(fig=fig, title=title or auto_title, path=path)

        if own_fig and showplot:
            plt.show()

    def gapfilled_cols(self) -> dict[str, dict[str, str]]:
        """
        Return the gap-filled output column names per L4.1 method and USTAR scenario.

        Saves the user from digging into the level instances to find which column
        in ``fpc_df`` holds the gap-filled flux.

        Returns:
            Nested dict ``{method: {ustar_scenario: column_name}}``.
            Keys present only when that method has been run.

        Example::

            cols = data.gapfilled_cols()
            # {'mds': {'CUT_50': 'NEE_L3.1_L3.3_CUT_50_QCF_gfMDS'},
            #  'rf':  {'CUT_50': 'NEE_L3.1_L3.3_CUT_50_QCF_gfRF'},
            #  'xgb': {'CUT_50': 'NEE_L3.1_L3.3_CUT_50_QCF_gfXG'}}
            # The 'L3.1' tag is the storage-correction provenance (kept through
            # every later level); 'L3.3_CUT_50' is the USTAR scenario.

            gapfilled = data.fpc_df[cols['rf']['CUT_50']]
        """
        out: dict[str, dict[str, str]] = {}
        # Insert in the canonical method order ('mds', 'rf', 'xgb', 'xgbwn') so the
        # iteration order is identical to LevelResults.level41_methods() and
        # the plot helpers — consumers can iterate either dict and get the
        # same sequence.
        #
        # Defensive lookup: the column name reported here is derived from
        # the underlying model instance (``.get_gapfilled_target().name``
        # for MDS, ``.gapfilled_.name`` for RF/XGB). That name must agree
        # with the column that was actually merged into ``fpc_df``; if a
        # future change to the underlying class ever returned a renamed
        # copy, callers would silently get a column name that doesn't
        # exist. Verify each reported name is in ``fpc_df.columns`` and
        # raise a clear error otherwise.
        lvl = self.levels
        _missing: list[str] = []

        def _check(method: str, scen: str, name: str) -> str:
            if name not in self.fpc_df.columns:
                _missing.append(f"{method}/{scen}: {name!r}")
            return name

        if lvl.level41_mds:
            out['mds'] = {scen: _check('mds', scen, inst.get_gapfilled_target().name)
                          for scen, inst in lvl.level41_mds.items()}
        if lvl.level41_rf:
            out['rf'] = {scen: _check('rf', scen, inst.gapfilled_.name)
                         for scen, inst in lvl.level41_rf.items()}
        if lvl.level41_xgb:
            out['xgb'] = {scen: _check('xgb', scen, inst.gapfilled_.name)
                          for scen, inst in lvl.level41_xgb.items()}
        if lvl.level41_xgbwn:
            out['xgbwn'] = {scen: _check('xgbwn', scen, inst.gapfilled_.name)
                            for scen, inst in lvl.level41_xgbwn.items()}

        if _missing:
            raise RuntimeError(
                "gapfilled_cols(): model instance reported a column name "
                "that is not present in data.fpc_df:\n"
                + "\n".join(f"  - {m}" for m in _missing)
                + "\nThis indicates the gap-filled column was renamed "
                  "between L4.1 emission and now (e.g. the underlying class "
                  "returned a renamed copy). Re-run the affected L4.1 method."
            )

        return out

    def main_gapfill_method(self) -> str | None:
        """Main gap-filling method of this result: ``'mds'``, ``'rf'``,
        ``'xgb'`` or ``'xgbwn'``.

        The method ``run_chain`` stored (``FluxConfig.gapfill_main``) if it
        ran. Otherwise, as after the composable ``run_level41_*`` functions,
        the first method that ran in the order ``'xgb'``, ``'mds'``, ``'rf'``,
        ``'xgbwn'``. ``None`` before Level 4.1.
        """
        ran = self.levels.level41_methods()
        main = self.levels.gapfill_main
        if main in ran:
            return main
        return next((m for m in MAIN_GAPFILL_ORDER if m in ran), None)

    def nongapfilled_cols(self) -> dict[str, dict[str, str]]:
        """
        Return the measured target column each L4.1 method gap-filled.

        The symmetric twin of :meth:`gapfilled_cols`: same keys, but the column
        holding the flux *before* gap-filling. Several methods usually share one
        target — they all fill the same QCF-filtered series.

        Returns:
            Nested dict ``{method: {ustar_scenario: column_name}}``.
            Keys present only when that method has been run.

        Example::

            data.nongapfilled_cols()
            # {'rf': {'CUT_50': 'NEE_L3.1_L3.3_CUT_50_QCF'}}
        """
        out: dict[str, dict[str, str]] = {}
        for method, scenarios in self.levels.level41_methods().items():
            out[method] = {scen: inst.target_col for scen, inst in scenarios.items()}
        return out

    def merged_df(self, verbose: int | bool | None = None) -> pd.DataFrame:
        """
        Return the full input data with every column the chain produced.

        Combines ``full_df`` (the untouched input) with the columns ``fpc_df``
        added along the way — flags, QCF, gap-filled series, partitioning
        output. Nothing in the input is overwritten; the chain only adds
        columns. This is the export path: one dataframe holding input and
        results together.

        Args:
            verbose: Verbosity for the console listing of added columns.

        Returns:
            DataFrame with ``full_df``'s columns first, then the new ones.

        Example::

            df = data.merged_df()
            dv.save_parquet(data=df, filename='chain_results', outpath='.')
        """
        from diive.core.utils.console import detail, info

        new_cols = [c for c in self.fpc_df.columns if c not in self.full_df.columns]
        # One line per level instead of one per column: a full chain adds dozens of columns,
        # and the list itself is available at debug verbosity.
        levels = Counter(self._column_level(c) for c in new_cols)
        order = ['L2', 'L3.1', 'L3.2', 'L3.3', 'L4.1', 'L4.2', 'other']
        breakdown = ", ".join(f"{lvl}: {levels[lvl]}" for lvl in order if lvl in levels)
        info(f"New variables from the flux post-processing chain: {len(new_cols)} ({breakdown})",
             verbose=verbose)
        for c in new_cols:
            detail(c, verbose=verbose)
        info("No variables in the input data were overwritten, only new variables added.",
             verbose=verbose)
        return pd.concat([self.full_df, self.fpc_df[new_cols]], axis=1)

    def _flux_varname(self, ustar_scenario: str | None = None) -> str:
        """Variable name of the flux for plot titles: the Level-3.3 series of the USTAR scenario,
        else the flux with the storage term, else the input flux."""
        used = self.levels.filteredseries_level33_qcf
        if ustar_scenario in used:
            return str(used[ustar_scenario].name)
        return str(self.levels.flux_corrected_col or self.meta.fluxcol)

    @staticmethod
    def _column_level(col: str) -> str:
        """The chain level a produced column belongs to, for the merged_df() summary."""
        name = str(col)
        if any(tag in name for tag in ('_NT_OF', '_NT_RP', '_DT_OF', '_DT_RP',
                                       '_NT_DV', '_DT_DV')):
            return 'L4.2'
        if re.search(r'_gf(XG|RF|MDS)', name):
            return 'L4.1'
        for level in ('L3.3', 'L3.2', 'L3.1', 'L2'):
            if f'_{level}' in name:
                return level
        return 'other'

    def partitioned_cols(self) -> dict[str, dict[str, list[str]]]:
        """
        Return the L4.2 partitioning output columns per variant and USTAR scenario.

        Each partitioning variant emits a fixed set of result columns
        (``RECO_NT_OF``, ``GPP_NT_OF``, ...); to coexist across USTAR scenarios
        every column is merged into ``fpc_df`` with the scenario label appended
        (``RECO_NT_OF_CUT_50``). This helper saves the user from reconstructing
        those names by hand.

        Returns:
            Nested dict ``{variant: {ustar_scenario: [column_name, ...]}}``.
            Variant keys are ``'nt_of'`` / ``'nt_rp'`` / ``'dt_rp'`` /
            ``'dt_of'`` / ``'nt_dv'`` / ``'dt_dv'`` and present only when that
            variant has been run.

        Example::

            cols = data.partitioned_cols()
            # {'nt_of': {'CUT_50': ['NEE_NIGHT_OF_CUT_50', 'RECO_NT_OF_CUT_50',
            #                       'GPP_NT_OF_CUT_50', ...]}}
            reco = data.fpc_df[cols['nt_of']['CUT_50'][1]]
        """
        out: dict[str, dict[str, list[str]]] = {}
        _missing: list[str] = []
        for variant, scen_dict in self.levels.level42_variants().items():
            out[variant] = {}
            for scen, inst in scen_dict.items():
                cols = [f"{c}_{scen}" for c in inst.results.columns]
                for c in cols:
                    if c not in self.fpc_df.columns:
                        _missing.append(f"{variant}/{scen}: {c!r}")
                out[variant][scen] = cols
        if _missing:
            raise RuntimeError(
                "partitioned_cols(): partitioning instance reported a column "
                "name that is not present in data.fpc_df:\n"
                + "\n".join(f"  - {m}" for m in _missing)
                + "\nRe-run the affected L4.2 partitioning variant."
            )
        return out


def add_driver(
        data: FluxLevelData,
        series: pd.Series,
        name: str | None = None,
) -> FluxLevelData:
    """Add a Series as a driver column to ``data.full_df``.

    L4.1 gap-filling and L4.2 partitioning read their driver / feature
    columns from ``data.full_df``, not ``data.fpc_df``. This is easy to get
    wrong, because the working dataframe (``fpc_df``) is the one that grows
    level by level and feels like the natural place to add a new variable.
    Use this helper to put the column where L4.1 and L4.2 look for it.

    Args:
        data: Current FluxLevelData.
        series: Driver series. Its index must match ``data.full_df.index``.
        name: Column name to register the series under. Defaults to
            ``series.name``; required if ``series.name`` is ``None``.

    Returns:
        New ``FluxLevelData`` with the column added to ``full_df``.  The input
        is not mutated.

    Raises:
        ValueError: If ``series`` has no name and ``name`` is not supplied,
            its index does not match ``data.full_df.index``, or a column
            with the resolved name already exists in ``full_df``.

    Example:
        >>> import diive as dv
        >>> vpd = dv.variables.calc_vpd_from_ta_rh(df=data.full_df, rh_col='RH', ta_col='TA')
        >>> data = dv.flux.add_driver(data, vpd, name='VPD_kPa')
    """
    col_name = name if name is not None else (
        str(series.name) if series.name is not None else None
    )
    if col_name is None:
        raise ValueError(
            "series has no name and no name= argument was supplied; cannot "
            "decide which column to register the driver under."
        )

    if not series.index.equals(data.full_df.index):
        # Strict equality is intentional: a silent reindex would mask
        # legitimate caller mistakes (wrong frequency, off-by-one start, a
        # subset that was meant to be full coverage). Surface the mismatch
        # and tell the user how to opt in to a reindex if that is what they
        # actually wanted.
        only_in_series = series.index.difference(data.full_df.index)
        only_in_full = data.full_df.index.difference(series.index)
        raise ValueError(
            f"series index does not match data.full_df.index "
            f"(series: {len(series)} rows, full_df: {len(data.full_df)} rows; "
            f"{len(only_in_series)} timestamps only in series, "
            f"{len(only_in_full)} only in full_df). "
            f"If the series is a subset (e.g. daytime-only) and the missing "
            f"timestamps should become NaN, reindex it first: "
            f"add_driver(data, series.reindex(data.full_df.index), name=...). "
            f"Otherwise check the frequency / start / end of the series."
        )

    if col_name in data.full_df.columns:
        raise ValueError(
            f"Column {col_name!r} already exists in data.full_df. Pick a "
            f"different name= or drop the existing column before adding."
        )

    new_full_df = data.full_df.copy()
    # Assign the Series itself rather than ``series.values``: indexes are
    # already equal so alignment is a no-op, and this preserves extension
    # dtypes (Int64, boolean, nullable string) that ``.values`` would
    # silently demote to object / float.
    new_full_df[col_name] = series
    return dataclasses.replace(data, full_df=new_full_df)
