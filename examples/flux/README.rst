Eddy Covariance Flux Processing Examples
========================================

Examples demonstrating flux processing, quality control, and gap-filling for averaged (e.g. 30-minute) eddy
covariance data. Raw high-frequency (10/20 Hz) tooling lives in `dyco <https://github.com/holukas/dyco>`_.

Terminology
-----------

**Directory abbreviations** used throughout flux processing examples:

- ``lowres/`` — Low-resolution (e.g., 30-minute) flux data processing. Typically averaged or aggregated time series.

Contents
--------

Post-Processing Chain
~~~~~~~~~~~~~~~~~~~~~

- **postprocessingchain/postprocessingchain_level2.py** — Level 2 in isolation: load a real EddyPro FLUXNET output file, ``init_flux_data``, then ``run_level2`` to expand the EddyPro quality diagnostics into per-test flags and one overall QCF. Shows ``level2_test_inputs`` (which column each test reads), the QCF-filtered vs. high-quality (QCF=0) series, and the effect of the accept threshold. The smallest standalone entry point into the chain.
- **postprocessingchain/postprocessingchain_runchain.py** — Single-call ``run_chain(data, FluxConfig)`` example. Minimal config drives the full L2→L4.2 pipeline with sensible defaults. The easy path; use this when you want the chain to "just work".
- **postprocessingchain/postprocessingchain_composable.py** — Full L2→L4.2 pipeline using composable callables; storage term screening at L3.1 (``plot_screening()``); RF, XGBoost, and MDS gap-filling from the same L3.3 state; on-demand ``gap_stats()`` after L3.3; ``plot_gapfilled_heatmaps()`` (side-by-side heatmap comparison) and ``plot_cumulative_comparison()`` (all methods on one axes) after L4.1; then all four ``run_level42_*`` partitioning callables (``run_level42_partitioning`` selects one by method and mode). The full-control path — every detector class, model hyperparameter, MDS tolerance, and diagnostic flag is reachable here.
- **postprocessingchain/postprocessingchain_partitioning.py** — Level 4.2 on the ``run_chain`` path: all four partitioning ports enabled through the ``partition_*`` flags of ``FluxConfig`` (``partition_method`` / ``partition_mode`` select one instead). Shows which driver columns each port reads, ``partition_gapfill_method`` (which L4.1 gap-filled NEE feeds the nighttime variants), and how the per-USTAR-scenario output columns are named (``RECO_NT_OF_CUT_50``).

NEE Partitioning (Level 4.2)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **partitioning/partitioning_nighttime_oneflux.py** — Nighttime method (Reichstein et al. 2005), ONEFlux port → ``*_NT_OF``. Fits a Lloyd & Taylor temperature response to nighttime NEE, extrapolates to daytime for RECO, then ``GPP = RECO - NEE``.
- **partitioning/partitioning_nighttime_reddyproc.py** — Nighttime method (Reichstein et al. 2005), REddyProc ``sMRFluxPartition`` port → ``*_NT_RP``. A second, independent port of the same paper: differs in the day/night split (potential radiation, needs longitude + UTC offset), the E0 fitting, and it partitions the whole record with a single E0.
- **partitioning/partitioning_daytime_reddyproc.py** — Daytime method (Lasslop et al. 2010), REddyProc ``partitionNEEGL`` port → ``*_DT_RP``. Fits a rectangular-hyperbola light-response curve to daytime NEE in short windows, with E0 held fixed from a nighttime estimate.
- **partitioning/partitioning_daytime_oneflux.py** — Daytime method (Lasslop et al. 2010), ONEFlux ``flux_part_gl2010`` / FLUXNET2015 port → ``*_DT_OF``. Uses both measured and gap-filled drivers; the day/night split is measured ``Rg > 4``, with no solar geometry or latitude.
- **partitioning/partitioning_comparison.py** — All four ports on the same input, compared against each other and against the bundled REddyProc reference columns. Best for choosing a method, or seeing how much the choice matters.

``dv.flux.PartitioningNEE(method=..., mode=...)`` runs any of the four ports: ``method='nighttime'`` or ``'daytime'``, ``mode='oneflux'`` (default) or ``'reddyproc'``.

Low-Resolution Flux Processing
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **lowres/flux_timelag_analysis.py** — Time lag detection and visualization for gas concentrations
- **lowres/flux_common.py** — Flux variable base detection and nomenclature
- **lowres/flux_hqflux.py** — Highest-quality flux filtering with Hampel outlier detection
- **lowres/flux_selfheating.py** — SCOP self-heating correction (quick demo)
- **lowres/flux_selfheating_production.py** — Complete production workflow: scaling factors from parallel measurements, applied to long-term data
- **lowres/flux_uncertainty.py** — Random uncertainty estimation (PAS20 method)
- **lowres/flux_ustar_detection.py** — u* threshold detection as in ONEFlux (moving point and change point pooled), VUT and CUT
- **lowres/flux_ustar_method_comparison.py** — Comparison of the u* detection modes ``oneflux``, ``oneflux_mp``, ``oneflux_cp`` and ``reddyproc``
- **lowres/flux_ustar_data_availability.py** — Share of NEE records a u* threshold removes, by day and by night, and the gaps of the USTAR scenarios
- **lowres/flux_footprint.py** — Flux footprint after Kljun et al. (2015) for a single record and as a footprint climatology (``ffp_footprint``, ``ffp_climatology``)

Related Documentation
---------------------

Available classes and functions in ``dv.flux``:

- **TimeLagAnalysis** — Time lag detection and visualization for gas concentrations
- **RandomUncertaintyPAS20** — Measurement uncertainty quantification
- **FlagMultipleConstantUstarThresholds** — USTAR filtering with multiple constant thresholds
- **FlagMultipleVariableUstarThresholds** — USTAR filtering with time-varying (per-record, e.g. per-year VUT) thresholds. It backs ``run_level33_variable_ustar``, which is the usual way to reach it; the instance ends up in ``data.levels.level33``.
- **UstarThresholdDetection** — u* threshold detection with bootstrap. ``mode`` selects ``'oneflux'`` (default, moving point and change point pooled, as FLUXNET2015 and ICOS), ``'oneflux_mp'``, ``'oneflux_cp'`` or ``'reddyproc'``. Returns **VUT** (one threshold per year, ``run()`` / ``get_vut_thresholds()``) and **CUT** (one threshold for all years, ``get_cut_threshold()``)
- **UstarMovingPointDetection** — ONEFlux moving point method (Papale et al. 2006) for one calendar year
- **UstarChangePointDetection** — ONEFlux change point method (Barr et al. 2013) for one calendar year
- **UstarReddyProcDetection** — u* threshold detection as in REddyProc 1.3.4
- **UstarBootstrapThresholds**, **UstarVekuriThresholdDetection** — deprecated, use ``UstarThresholdDetection``
- **ScopApplicator** — SCOP self-heating correction for open-path IRGA. Not re-exported on ``dv.flux``; import it from ``diive.flux.lowres`` (``from diive.flux.lowres import ScopApplicator``).
- **run_chain / FluxConfig** — Single-call driver for the full L2→L4.2 flux post-processing pipeline; one ``FluxConfig`` per flux variable. L4.2 partitioning is opt-in via the ``partition_*`` flags (``partition_nighttime_oneflux``, ``partition_daytime_oneflux``, …) or via ``partition_method`` + ``partition_mode`` for one variant
- **Composable level callables** — ``init_flux_data``, ``run_level2``, ``run_level31``, ``make_level32_detector`` + ``run_level32``, ``run_level33_constant_ustar`` / ``run_level33_variable_ustar`` / ``run_level33_ustar_detection`` (mode ``'cut'``/``'vut'``), ``run_level41_mds`` / ``_rf`` / ``_xgb`` / ``_xgb_wetnight``, ``run_level42_nighttime_oneflux`` / ``_nighttime_reddyproc`` / ``_daytime_reddyproc`` / ``_daytime_oneflux``, or ``run_level42_partitioning`` (``method`` + ``mode``); pure functions on a typed ``FluxLevelData`` container. Import them from ``diive.flux.postprocessingchain`` — only ``init_flux_data``, ``add_driver``, ``run_chain`` and ``FluxConfig`` are also re-exported on ``dv.flux``
- **Partitioning ports** — ``NighttimePartitioningOneFlux`` (``*_NT_OF``), ``NighttimePartitioningReddyProc`` (``*_NT_RP``), ``DaytimePartitioningReddyProc`` (``*_DT_RP``), ``DaytimePartitioningOneFlux`` (``*_DT_OF``), plus the ``partition_nee_*`` function wrappers. The standalone classes behind Level 4.2; usable on their own dataframe outside the chain
- **PartitioningNEE / partition_nee** — One entry point for the four ports: ``method='nighttime'`` or ``'daytime'``, ``mode='diive'`` (default, ONEFlux with diive's fixes), ``'oneflux'`` (the ICOS and FLUXNET2015 approach) or ``'reddyproc'``
- **ffp_footprint / ffp_climatology** — Flux footprint after Kljun et al. (2015) for one record or many records (footprint climatology)
- **add_driver(data, series)** — Add a computed driver column to ``data.full_df``, where L4.1 gap-filling and the L4.2 ``partition_*`` drivers read from (not ``fpc_df``)
- Flux variable detection and nomenclature

Use Cases
---------

**Process eddy covariance flux data — single-call driver:**

.. code-block:: python

   from diive.flux.postprocessingchain import (
       FluxConfig, init_flux_data, run_chain,
   )

   cfg = FluxConfig(
       fluxcol='FC',
       ustar_thresholds=[0.18], ustar_labels=['CUT_50'],
       outlier_sigma_daytime=5.5, outlier_sigma_nighttime=5.5,
       gapfilling_features=['TA_1_1_1', 'SW_IN_1_1_1', 'VPD_kPa_1_1_1'],
       level2_test_settings={'ssitc': {'apply': True, 'setflag_timeperiod': None}},
       mds_swin='SW_IN_1_1_1', mds_ta='TA_1_1_1', mds_vpd='VPD_kPa_1_1_1',
   )
   data = init_flux_data(df, fluxcol='FC', site_lat=47.48, site_lon=8.36, utc_offset=1)
   data = run_chain(data, cfg)

   results = data.fpc_df          # all per-level and gap-filled columns
   cols = data.gapfilled_cols()   # {'xgb': {'CUT_50': '...'}}: XGBoost is the main method (gapfill_main)

**Composable per-level API** — for custom L3.2 outlier pipelines, custom feature engineering, or per-level inspection, call each ``run_level*`` directly. See ``examples/flux/postprocessingchain/postprocessingchain_composable.py``.

**Analyze time lag and measurement quality:**

.. code-block:: python

   import diive as dv

   # Detect optimal time lags for gas concentrations
   analysis = dv.flux.TimeLagAnalysis(
       df=df,
       ignore_fringe_bins=[5, 10],
       lag_window_min=0.10,
       lag_window_max=1.00
   )
   co2_results = analysis.analyze_gas('CO2')
   fig = analysis.plot_gas('CO2', outdir='output/')

   # Quantify measurement uncertainty (VPD in kPa; pass vpd_in_kpa=False for hPa)
   randunc = dv.flux.RandomUncertaintyPAS20(
       df=df,
       fluxcol='NEE_CUT_REF_orig',        # measured flux
       fluxgapfilledcol='NEE_CUT_REF_f',  # gap-filled flux
       tacol='Tair_f',
       vpdcol='VPD_f',
       vpd_in_kpa=False,                  # VPD_f is in hPa in the example data
       swincol='Rg_f',
   )
   randunc.run()
   uncertainty = randunc.randunc_series

Running Examples
----------------

.. code-block:: bash

   # Complete multi-level processing workflow (recommended starting point)
   uv run python examples/flux/postprocessingchain/postprocessingchain_composable.py

   # NEE partitioning (Level 4.2)
   uv run python examples/flux/postprocessingchain/postprocessingchain_partitioning.py
   uv run python examples/flux/partitioning/partitioning_nighttime_oneflux.py
   uv run python examples/flux/partitioning/partitioning_nighttime_reddyproc.py
   uv run python examples/flux/partitioning/partitioning_daytime_reddyproc.py
   uv run python examples/flux/partitioning/partitioning_daytime_oneflux.py
   uv run python examples/flux/partitioning/partitioning_comparison.py

   # Low-resolution (30-min) processing
   uv run python examples/flux/lowres/flux_timelag_analysis.py
   uv run python examples/flux/lowres/flux_selfheating.py
   uv run python examples/flux/lowres/flux_uncertainty.py
   uv run python examples/flux/lowres/flux_ustar_detection.py
   uv run python examples/flux/lowres/flux_ustar_method_comparison.py
   uv run python examples/flux/lowres/flux_ustar_data_availability.py
   uv run python examples/flux/lowres/flux_footprint.py

   # Run all flux examples
   uv run python examples/run_all_examples.py

Standards & Best Practices
--------------------------

- **Swiss FluxNet levels** — Data flows through 6 levels (L2→L3.1→L3.2→L3.3→L4.1→L4.2). L4.2 (NEE→GPP+RECO partitioning) is optional
- **Swiss FluxNet methodology** — Quality flags, storage correction, USTAR filtering
- **Units** — MDS, partitioning and ``RandomUncertaintyPAS20`` expect air temperature in °C, VPD in kPa (pass ``vpd_in_kpa=False`` for hPa) and radiation in W m-2. They do not check units
- **QC/QF flags** — Combine multiple quality tests into single QCF flag
- **Uncertainty propagation** — Random + systematic uncertainty estimation
