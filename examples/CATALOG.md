# Examples Catalog

Find examples by topic and use case.
New to diive? Start with the **[Cookbook](COOKBOOK.md)** — 6 minimal workflows that cover the most common tasks.

## Quick Navigation

- [Visualization & Plotting](#visualization--plotting)
- [Data Analysis](#data-analysis)
- [Events](#events)
- [Timestamp & Time Series Handling](#timestamp--time-series-handling)
- [Data Processing & Corrections](#data-processing--corrections)
- [Quality Control](#quality-control)
- [Feature Engineering](#feature-engineering)
- [Flux Processing](#flux-processing)
- [Gap-Filling](#gap-filling)
- [Curve Fitting](#curve-fitting)
- [File I/O](#file-io)

---

## Visualization & Plotting

| Example | Description |
|---------|-------------|
| [**plot_heatmap_datetime_basic.py**](visualization/plot_heatmap_datetime_basic.py) | Datetime heatmaps: vertical/horizontal orientations |
| [**plot_heatmap_advanced.py**](visualization/plot_heatmap_advanced.py) | Year-month heatmaps: aggregation method comparison (mean/max/std), rank mode, multi-variable side-by-side |
| [**plot_heatmap_xyz_basic.py**](visualization/plot_heatmap_xyz_basic.py) | Pre-aggregated 2D heatmaps from GridAggregator: mean and std aggregation, flux binned by two variables |
| [**plot_scatter_xy_basic.py**](visualization/plot_scatter_xy_basic.py) | 2D scatter plots for exploring variable relationships |
| [**plot_scatter_xy_colored.py**](visualization/plot_scatter_xy_colored.py) | 3D scatter with color coding, bin aggregation, trend visualization |
| [**plot_timeseries.py**](visualization/plot_timeseries.py) | Time series line plots with matplotlib |
| [**plot_timeseries_interactive.py**](visualization/plot_timeseries_interactive.py) | Interactive Bokeh plots with zoom, pan, export |
| [**plot_timeseries_rangetool.py**](visualization/plot_timeseries_rangetool.py) | Interactive Bokeh plot with a RangeTool overview for navigating long series |
| [**plot_cumulative_basic.py**](visualization/plot_cumulative_basic.py) | Cumulative flux across all time, scenario comparison |
| [**plot_cumulative_year.py**](visualization/plot_cumulative_year.py) | Yearly cumulative sums with reference bands, annual budgets |
| [**plot_waterfall.py**](visualization/plot_waterfall.py) | Daily CO2 uptake/release waterfall building a running flux budget |
| [**plot_dielcycle.py**](visualization/plot_dielcycle.py) | Diurnal cycles by month and for all data |
| [**plot_hexbin_basic.py**](visualization/plot_hexbin_basic.py) | 2D hexagonal binning with percentile normalization, sparse-bin filtering (mincnt) |
| [**plot_hexbin_advanced.py**](visualization/plot_hexbin_advanced.py) | Advanced hexbin with absolute values and overlays |
| [**plot_histogram_basic.py**](visualization/plot_histogram_basic.py) | Distribution histograms with z-score overlay, custom bin edges |
| [**plot_histogram_yearly.py**](visualization/plot_histogram_yearly.py) | Yearly comparison histograms for temporal patterns |
| [**plot_ridgeline_basic.py**](visualization/plot_ridgeline_basic.py) | Ridge line plots with weekly grouping |
| [**plot_ridgeline_advanced.py**](visualization/plot_ridgeline_advanced.py) | Ridge line plots with monthly grouping |
| [**plot_shifted_distribution.py**](visualization/plot_shifted_distribution.py) | Distribution shift between a reference and comparison period with color-coded zones |
| [**plot_other_plots.py**](visualization/plot_other_plots.py) | Yearly anomalies against a reference period |
| [**plot_treering_temperature.py**](visualization/plot_treering_temperature.py) | Tree-ring spiral plot: annual rings with color-coded values, month labels, year separators, colorbar extension |
| [**plot_treering_line_temperature.py**](visualization/plot_treering_line_temperature.py) | Tree-ring radial line plot: each year as a line trace around its own ring, colored by value |
| [**plot_windrose_basic.py**](visualization/plot_windrose_basic.py) | Wind rose: a variable aggregated into wind-direction sectors (mean/median/min/max/sum/std/count) drawn as polar bars, with a per-sector results table |
| [**plot_footprint.py**](visualization/plot_footprint.py) | `FootprintPlot`: map of a single flux footprint or footprint climatology (Kljun et al. 2015) with labelled source-area contours, peak and range rings, a crosswind-integrated profile, and unstable vs stable footprints side by side |
| [**plot_compound_extremes.py**](visualization/plot_compound_extremes.py) | `CompoundExtremesPlot`: quadrant scatter of two z-scores coloured/marked by compound-extreme category with threshold lines (Wang et al., Fig. 2); from a fitted analysis, custom styling, or pre-classified data |

See: [visualization/README.rst](visualization/README.rst)

---

## Data Analysis

| Example | Description |
|---------|-------------|
| [**analysis_daily_correlation.py**](analysis/analysis_daily_correlation.py) | Daily correlation coefficients between time series, quality checks, relationship analysis |
| [**analysis_driveranalysis.py**](analysis/analysis_driveranalysis.py) | _(experimental)_ Evidence-triangulation driver attribution by epistemic level: SHAP + ALE (association), lagged/scale-resolved/stratified importance (temporal), Granger (causal), with a convergence/divergence summary |
| [**analysis_granger.py**](analysis/analysis_granger.py) | Granger causality testing for predictive relationships between time series |
| [**analysis_seasonaltrend.py**](analysis/analysis_seasonaltrend.py) | Seasonal-trend decomposition with the harmonic method: detrending, residual anomalies, deseasonalized series, trend |
| [**analysis_decoupling.py**](analysis/analysis_decoupling.py) | Stratified binning to reveal how ecosystem responses change across temperature ranges |
| [**analysis_gapfinder.py**](analysis/analysis_gapfinder.py) | Identify and characterize consecutive missing data periods in time series |
| [**analysis_gapstats.py**](analysis/analysis_gapstats.py) | Extended gap analysis: monthly/annual breakdown, long-gap listing, Rich report, four-panel figure |
| [**analysis_gridaggregator.py**](analysis/analysis_gridaggregator.py) | 2D grid aggregation with quantile, equal-width, and custom binning methods |
| [**analysis_histogram_distribution.py**](analysis/analysis_histogram_distribution.py) | Histogram binning methods: fixed bins, unique values, fringe bin removal |
| [**analysis_optimumrange.py**](analysis/analysis_optimumrange.py) | Find optimal value ranges, condition-based filtering |
| [**analysis_keep_records_where.py**](analysis/analysis_keep_records_where.py) | `keep_records_where`: keep records of a target variable where a condition variable falls in a [lower, upper] range, non-destructive |
| [**analysis_quantiles.py**](analysis/analysis_quantiles.py) | Percentile and quantile calculations, non-parametric statistics |
| [**analysis_harmonic.py**](analysis/analysis_harmonic.py) | `harmonic_analysis` + `spectrogram`: diel/annual cycles, window effect, time-frequency map |
| [**analysis_compound_extremes.py**](analysis/analysis_compound_extremes.py) | `CompoundExtremes` + `CompoundExtremesPlot`: classify months/days into none/air/soil/compound dry-hot extremes from VPD & SWC z-scores |

See: [analysis/README.rst](analysis/README.rst)

---

## Events

| Example | Description |
|---------|-------------|
| [**events_event.py**](events/events_event.py) | Create instant/period `Event`s, encode them as 0/1 data columns with `event_to_flag`, overlay them on plots with `overlay_events`, and apply a custom category palette |

See: [events/README.rst](events/README.rst)

---

## Timestamp & Time Series Handling

| Example | Description |
|---------|-------------|
| [**times_timestamp_sanitizer.py**](times/times_timestamp_sanitizer.py) | Clean, validate, regularize datetime indices, gap filling, frequency detection |
| [**times_keep_daterange.py**](times/times_keep_daterange.py) | Non-destructive date-range subselection (keep a time window, open or closed bounds) |
| [**times_resample_daily.py**](times/times_resample_daily.py) | Resample a sub-daily series to one value per calendar day (mean/sum/min/max, completeness filter) |
| [**times_frequency_detection.py**](times/times_frequency_detection.py) | Auto-detect time resolution with confidence scoring and alternative frequencies |
| [**times_diel_cycles.py**](times/times_diel_cycles.py) | Calculate hourly aggregation patterns (annual and monthly diel cycles) |
| [**times_temporal_matrices.py**](times/times_temporal_matrices.py) | Convert time series to year × month matrix for heatmap visualization |
| [**times_statistics.py**](times/times_statistics.py) | Quick statistical profiling and data quality assessment |

See: [times/README.rst](times/README.rst)

---

## Data Processing & Corrections

### Offset Corrections

| Example | Description |
|---------|-------------|
| [**correction_relativehumidity_offset.py**](preprocessing/corrections/correction_relativehumidity_offset.py) | Fix RH measurements exceeding 100% due to sensor saturation |
| [**correction_radiation_offset.py**](preprocessing/corrections/correction_radiation_offset.py) | Remove radiation nighttime offset, non-zero readings at night |
| [**correction_measurement_offset_replicate.py**](preprocessing/corrections/correction_measurement_offset_replicate.py) | Detect constant bias between two instruments |
| [**correction_winddir_offset.py**](preprocessing/corrections/correction_winddir_offset.py) | Correct wind direction calibration drift |

### Value Replacement & Clipping

| Example | Description |
|---------|-------------|
| [**correction_set_exact_values_to_missing.py**](preprocessing/corrections/correction_set_exact_values_to_missing.py) | Replace exact values with NaN (error codes, sentinel values) |
| [**correction_setto_value.py**](preprocessing/corrections/correction_setto_value.py) | Replace values in time periods with constant (malfunction times) |
| [**correction_setto_threshold.py**](preprocessing/corrections/correction_setto_threshold.py) | Clip values to physically realistic min/max bounds |

See: [preprocessing/corrections/README.rst](preprocessing/corrections/README.rst)

---

## Quality Control

### Outlier Detection

| Example | Method | Use |
|---------|--------|-----|
| [**outlier_hampel.py**](preprocessing/outlier_detection/outlier_hampel.py) | Hampel filter (MAD-based) | Robust spike detection |
| [**outlier_zscore.py**](preprocessing/outlier_detection/outlier_zscore.py) | Z-score (global, day/night, rolling) | Statistical thresholding |
| [**outlier_localsd.py**](preprocessing/outlier_detection/outlier_localsd.py) | Local standard deviation | Adaptive thresholds |
| [**outlier_absolutelimits.py**](preprocessing/outlier_detection/outlier_absolutelimits.py) | Min/max thresholds | Known physical limits |
| [**outlier_incremental.py**](preprocessing/outlier_detection/outlier_incremental.py) | Increment-based detection | Abrupt changes |
| [**outlier_lof.py**](preprocessing/outlier_detection/outlier_lof.py) | Local Outlier Factor | Density-based anomalies |
| [**outlier_manualremoval.py**](preprocessing/outlier_detection/outlier_manualremoval.py) | Manual point/range removal | Known issues |
| [**outlier_negative_nights.py**](preprocessing/outlier_detection/outlier_negative_nights.py) | Night values and night medians against their random uncertainty | Nighttime NEE clearly below zero |
| [**outlier_trim.py**](preprocessing/outlier_detection/outlier_trim.py) | Trimmed mean approach | Symmetric removal |
| [**outlier_stepwise.py**](preprocessing/outlier_detection/outlier_stepwise.py) | Chain multiple methods | Multi-stage QA/QC |

### Overall Quality Flags

| Example | Description |
|---------|-------------|
| [**qc_overall_flag.py**](preprocessing/qaqc/qc_overall_flag.py) | Combine multiple test flags into overall QCF (0=good, 1=marginal, 2=poor) |
| [**qc_eddypro_flags.py**](preprocessing/qaqc/qc_eddypro_flags.py) | Extract EddyPro quality flags (VM97 tests, signal strength, completeness) |
| [**qaqc_detect_timestamp_shifts.py**](preprocessing/qaqc/qaqc_detect_timestamp_shifts.py) | Detect clock/timestamp errors via radiation phase analysis: FFT phase shift, cross-correlation, and noon-shift peak detection |

See: [preprocessing/outlier_detection/README.rst](preprocessing/outlier_detection/README.rst) and [preprocessing/qaqc/README.rst](preprocessing/qaqc/README.rst)

---

## Feature Engineering

| Example | Description |
|---------|-------------|
| [**feature_engineer.py**](features/feature_engineer.py) | `FeatureEngineer` 8-stage pipeline: temporal encoding, lags, rolling stats, differencing, EMA, polynomial terms, STL decomposition, record numbering |
| [**feature_sonic_temp_conversion.py**](features/feature_sonic_temp_conversion.py) | Air temperature from sonic temperature and water vapor (eddy covariance correction) |
| [**feature_latent_heat.py**](features/feature_latent_heat.py) | Latent heat of vaporization from air temperature |
| [**feature_evapotranspiration.py**](features/feature_evapotranspiration.py) | Evapotranspiration from latent heat flux |
| [**feature_daynightflag.py**](features/feature_daynightflag.py) | Daytime/nighttime classification from solar geometry |
| [**feature_vpd.py**](features/feature_vpd.py) | Vapor Pressure Deficit calculation |
| [**feature_air.py**](features/feature_air.py) | Air properties (aerodynamic resistance, dry air density) |
| [**feature_potentialradiation.py**](features/feature_potentialradiation.py) | Potential radiation (SW_IN_POT) from solar geometry, ONEFlux/FLUXNET parity |
| [**feature_laggedvariants.py**](features/feature_laggedvariants.py) | Lagged and shifted variable creation for modeling |
| [**feature_timesince.py**](features/feature_timesince.py) | Time-since-event features |
| [**feature_noise.py**](features/feature_noise.py) | Synthetic noise generation |

See: [features/README.rst](features/README.rst)

---

## Flux Processing

### Multi-Level Post-Processing Chain

| Example | Description |
|---------|-------------|
| [**postprocessingchain_level2.py**](flux/postprocessingchain/postprocessingchain_level2.py) | Level 2 in isolation — load a real EddyPro FLUXNET output file, `init_flux_data`, `run_level2`; expand EddyPro quality diagnostics into per-test flags + one overall QCF. `level2_test_inputs` (column each test reads), QCF-filtered vs. high-quality (QCF=0) series, accept-threshold effect. The smallest standalone entry into the chain |
| [**postprocessingchain_runchain.py**](flux/postprocessingchain/postprocessingchain_runchain.py) | Single-call `run_chain(data, FluxConfig)` — minimal config drives the full L2→L4.2 pipeline with sensible defaults. Shows the easy path; for full control over per-detector / per-model knobs use the composable example below |
| [**postprocessingchain_composable.py**](flux/postprocessingchain/postprocessingchain_composable.py) | Full L2→L4.2 pipeline using composable level callables; storage term screening at L3.1; RF, XGBoost, and MDS gap-filling from the same L3.3 state; `gap_stats()` after L3.3; `plot_gapfilled_heatmaps()` and `plot_cumulative_comparison()` after L4.1, then the four L4.2 partitioning variants |
| [**postprocessingchain_partitioning.py**](flux/postprocessingchain/postprocessingchain_partitioning.py) | Level 4.2 NEE→GPP+RECO partitioning wired into the chain; all four variants (`run_level42_nighttime_oneflux` / `_nighttime_reddyproc` / `_daytime_reddyproc` / `_daytime_oneflux`) via `run_chain`, one fit per USTAR scenario (`partition_method` / `partition_mode` select one variant); `partitioned_cols()` to discover the `*_NT_OF` / `*_NT_RP` / `*_DT_RP` / `*_DT_OF` output columns |

### NEE Partitioning (GPP / RECO)

`dv.flux.PartitioningNEE(method=..., mode=...)` runs any of the four ports below: `method='nighttime'` or `'daytime'`, `mode='oneflux'` (default) or `'reddyproc'`.

| Example | Description |
|---------|-------------|
| [**partitioning_nighttime_oneflux.py**](flux/partitioning/partitioning_nighttime_oneflux.py) | Partition NEE into GPP and RECO with the nighttime method ONEFlux (Reichstein et al. 2005), a faithful Python port of ONEFlux (`NighttimePartitioningOneFlux`, `_NT_OF` columns); sanity-checked against the independent, ReddyProc-derived `Reco_CUT_REF`/`GPP_CUT_REF_f` columns |
| [**partitioning_nighttime_reddyproc.py**](flux/partitioning/partitioning_nighttime_reddyproc.py) | Partition NEE into GPP and RECO with the nighttime method REddyProc (Reichstein et al. 2005), a faithful Python port of REddyProc's `sMRFluxPartition` (`NighttimePartitioningReddyProc`, `_NT_RP` columns); whole-record single-E0 processing; matches a native REddyProc run on identical inputs to about 1e-15 (the bundled `Reco_CUT_REF`/`GPP_CUT_REF_f` come from a different setup and are a plausibility check) |
| [**partitioning_daytime_reddyproc.py**](flux/partitioning/partitioning_daytime_reddyproc.py) | Partition NEE into GPP and RECO with the daytime method REddyProc (Lasslop et al. 2010), a faithful Python port of REddyProc's `partitionNEEGL` (`DaytimePartitioningReddyProc`, `_DT_RP` columns); fits a rectangular-hyperbola light-response curve to daytime NEE with E0 fixed from nighttime, matching a native REddyProc run on identical inputs (half-hourly values mostly within 1e-4 µmol m⁻² s⁻¹, annual sums within 0.001 %) (GPP r≈0.97 vs the provenance-different bundled `GPP_DT_CUT_REF`) |
| [**partitioning_daytime_oneflux.py**](flux/partitioning/partitioning_daytime_oneflux.py) | Partition NEE into GPP and RECO with the daytime method ONEFlux (Lasslop et al. 2010), a faithful Python port of ONEFlux's `flux_part_gl2010` / FLUXNET2015 (`DaytimePartitioningOneFlux`, `_DT_OF` columns); per-window light-response-curve fit with a measured-radiation day/night split (no latitude) and an internal NEE-uncertainty look-up, matching a native ONEFlux run on identical inputs fit for fit, RECO/GPP to about 1e-5 (provenance-different vs the bundled `GPP_DT_CUT_REF`) |
| [**partitioning_comparison.py**](flux/partitioning/partitioning_comparison.py) | Run all four diive partitioning ports — ONEFLUX nighttime `_NT_OF`, REddyProc nighttime `_NT_RP`, REddyProc daytime `_DT_RP`, ONEFLUX daytime `_DT_OF` — on identical inputs and compare them against each other and the bundled references for each method (daily-mean + cumulative panels for RECO and GPP); shows how the reference implementation and the nighttime-temperature vs daytime-light approach affect the partitioning |

### Low-Resolution (30-min) Processing

| Example | Description |
|---------|-------------|
| [**flux_timelag_analysis.py**](flux/lowres/flux_timelag_analysis.py) | Time lag detection and visualization for gas concentrations |
| [**flux_common.py**](flux/lowres/flux_common.py) | Flux variable base detection and nomenclature |
| [**flux_hqflux.py**](flux/lowres/flux_hqflux.py) | Extract highest-quality flux using Hampel filter |
| [**flux_selfheating.py**](flux/lowres/flux_selfheating.py) | SCOP self-heating correction workflow (quick demo with 5/5 settings) |
| [**flux_selfheating_production.py**](flux/lowres/flux_selfheating_production.py) | Complete production workflow: create scaling factors table + apply to long-term data |
| [**flux_uncertainty.py**](flux/lowres/flux_uncertainty.py) | Random uncertainty estimation (PAS20 method) |
| [**flux_ustar_detection.py**](flux/lowres/flux_ustar_detection.py) | u* threshold detection as in ONEFlux (`UstarThresholdDetection`, moving point and change point pooled), VUT and CUT, bootstrap thresholds per method |
| [**flux_ustar_method_comparison.py**](flux/lowres/flux_ustar_method_comparison.py) | Compare the u* detection modes `oneflux`, `oneflux_mp`, `oneflux_cp` and `reddyproc`, with the share of nighttime NEE records each CUT p50 removes |
| [**flux_ustar_data_availability.py**](flux/lowres/flux_ustar_data_availability.py) | Impact of the u* threshold on data availability: share of NEE records kept by day and by night over a range of constant thresholds (`UstarThresholdConstantScenarios`), and the gaps of the CUT_16/50/84 scenarios |
| [**flux_footprint.py**](flux/lowres/flux_footprint.py) | Flux footprint after Kljun et al. (2015): a single record, how stability moves the footprint, and the footprint climatology of one month of measurements (`ffp_footprint`, `ffp_climatology`) |

See: [flux/README.rst](flux/README.rst)

---

## Gap-Filling

| Example | Method | Training |
|---------|--------|----------|
| [**gapfill_interpolate_conservative.py**](gapfilling/gapfill_interpolate_conservative.py) | Linear interpolation | No |
| [**gapfill_interpolate_generous.py**](gapfilling/gapfill_interpolate_generous.py) | Linear interpolation | No |
| [**gapfill_randomforest.py**](gapfilling/gapfill_randomforest.py) | Random Forest | Yes |
| [**gapfill_randomforest_longterm.py**](gapfilling/gapfill_randomforest_longterm.py) | Random Forest with long-term year pooling | Yes |
| [**gapfill_quickfill.py**](gapfilling/gapfill_quickfill.py) | Quick Random Forest | Yes |
| [**gapfill_optimize_randomforest.py**](gapfilling/gapfill_optimize_randomforest.py) | Random Forest with hyperparameter tuning | Yes |
| [**gapfill_xgboost.py**](gapfilling/gapfill_xgboost.py) | XGBoost | Yes |
| [**gapfill_xgboost_wetnight.py**](gapfilling/gapfill_xgboost_wetnight.py) | Long-term XGBoost with the wet night gaps filled from a Lloyd-Taylor model, compared with plain XGBoost | Yes |
| [**gapfill_optimize_xgboost.py**](gapfilling/gapfill_optimize_xgboost.py) | XGBoost with hyperparameter tuning | Yes |
| [**gapfill_mds.py**](gapfilling/gapfill_mds.py) | Marginal Distribution Sampling; compares the default `mode='diive'` (Vekuri et al. 2023 symmetric mean) with `mode='oneflux'` (bit for bit as ONEFlux `gf_mds`) | No |
| [**gapfill_mds_comparison.py**](gapfilling/gapfill_mds_comparison.py) | MDS reproducibility / determinism check | No |
| [**gapfill_comparison.py**](gapfilling/gapfill_comparison.py) | Compare all methods side-by-side | Mixed |
| [**gapfill_swin.py**](gapfilling/gapfill_swin.py) | SW_IN physics + XGBoost (nighttime zero, daytime ML) | Yes |

See: [gapfilling/README.rst](gapfilling/README.rst)

---

## Curve Fitting

| Example | Description |
|---------|-------------|
| [**fit_binfittercp.py**](fits/fit_binfittercp.py) | Binned curve fitting with confidence/prediction intervals, result exploration |
| [**fit_fitter.py**](fits/fit_fitter.py) | Ecosystem driver-response fitting, NEE-VPD relationship, uncertainty quantification |

See: [fits/README.rst](fits/README.rst)

---

## File I/O

| Example | Description |
|---------|-------------|
| [**io_load_save_parquet.py**](io/io_load_save_parquet.py) | Save and reload DataFrames as Parquet files with automatic timestamp sanitization |
| [**io_read_single_file_with_datafilereader.py**](io/io_read_single_file_with_datafilereader.py) | Read single EddyPro CSV with manual parameter specification |
| [**io_read_multiple_files_with_multidatafilereader.py**](io/io_read_multiple_files_with_multidatafilereader.py) | Load and merge multiple EddyPro CSV files with pre-defined filetype |
| [**io_read_single_file_with_readfiletype.py**](io/io_read_single_file_with_readfiletype.py) | Read single EddyPro CSV with pre-defined filetype configuration |
| [**io_extract.py**](io/io_extract.py) | Binary value extraction, bit-level data manipulation |

See: [io/README.rst](io/README.rst)
