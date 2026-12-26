# Changelog

![diive](images/logo_diive1_256px.png)


## [0.93.0] - unreleased

The flux chain runs from a site file on the command line (`diive fluxchain`), level by level. Each
run has a run record, a report and a run viewer. diive detects USTAR thresholds and selects the REF of
NEE, GPP and RECO as ONEFlux and REddyProc do, and calculates the flux footprint of Kljun et al.
(2015). Entries marked "changes results" change the output, mainly the main gap-filling method (now
XGBoost), the FluxIT limits, the USTAR thresholds, the partitioning default and ML gap-filling.

![plotFootprint_diive_v0.93.0](images/plotFootprint_diive_v0.93.0.png)
*Flux footprint climatology after Kljun et al. (2015): one month of half-hourly data at a grassland
site, with source-area contour lines.*

### Added

USTAR thresholds and REF:

- **USTAR threshold detection:** `UstarThresholdDetection` detects CUT and VUT thresholds per year.
  The results are the same as ONEFlux (`mode='oneflux'`, default) or REddyProc 1.3.4
  (`mode='reddyproc'`).
- **Change point and REddyProc methods:** `UstarChangePointDetection` and `UstarReddyProcDetection`
  give the same thresholds as ONEFlux and REddyProc.
- **USTAR thresholds in the chain:** `run_level33_ustar_detection` takes `detection_mode=` and
  known `thresholds=`. `FluxConfig` has the same options and `ustar_threshold_type='vut'`.
- **Nighttime-only USTAR filter:** `nighttime_only=True` removes only the nighttime records below
  the threshold, as REddyProc does.
- **REF of NEE:** `run_level41_ustar_reference` selects the REF from 40 gap-filled NEE versions,
  as ONEFlux does. Run `run_level33_ustar_detection(reference=True)` first, or use
  `FluxConfig(ustar_reference=True)`.
- **REF of GPP and RECO:** `run_level42_ustar_reference` (`FluxConfig(partition_reference=True)`)
  partitions the 40 versions as ONEFlux does. It takes about 40 times as long as one partitioning.
- **Scenarios for slow steps:** random forest, XGBoost and NEE partitioning take `scenarios=`. By
  default they run only the requested percentiles and the REF.

Flux footprint:

- **Flux footprint:** `ffp_footprint` and `ffp_climatology` give the same results as the code of
  Kljun et al. (2015), except for three documented fixes.
- **Footprint of a dataset:** `ffp_climatology_from_data` calculates the climatology from data
  columns, with a date range, a record filter and one or more boundary-layer heights.
  `FootprintPlot` draws the map.
- **Boundary-layer height:** `boundary_layer_height` estimates the height from USTAR, Obukhov
  length, sensible heat flux and air temperature, after Kljun et al. (2015), Appendix B
  ([#454](https://github.com/holukas/diive/issues/454)).
- **GUI, flux footprint:** the new tab Flux ▸ Flux footprint draws the footprint of single values
  or of the loaded data. **Copy Python** gives the script.

Quality control and outliers:

- **Negative nighttime tests:** `NegativeNighttime` removes nighttime records below `-z` times
  their random uncertainty. `NegativeNights` removes nights with a median clearly below zero.
- **Nighttime uncertainty:** `nighttime_uncertainty` gives four random uncertainties per record.
  It shows how many nighttime records each one removes.
- **Storage term screening:** `run_level31(screen_storage_term=True)` replaces isolated spikes and
  keeps the sum. `concentration_col=` removes storage values after analyser restarts.
- **Outlier test options:** `nighttime_threshold` sets the nighttime limit (was 20 W m-2). The
  signal strength test takes a `(lower, upper)` range. `showplot_overview()` shows all removed
  records.
- **Spike test of the outlier settings:** `spike_test()` adds synthetic spikes of known size to a
  copy of the Level 3.2 input and runs the Hampel filter of the chain on it. The result gives the
  share of the spikes found, per size and for day and night. It also gives the number of real
  records that the settings remove, and counts apart the good records removed next to a spike.
  The data do not change. The run record and the Level 3.2 summary of a chain run give the share
  of the spikes found ([#462](https://github.com/holukas/diive/issues/462)).
- **Decision log:** `DecisionLog` keeps manual QC decisions in a TOML file per site. A decision
  removes a period or sets it to a value, with variable, reason, author and date.
  `init_flux_data(decisions=...)` and the site file apply the decisions on every run. The flux
  removals run as the first Level 3.2 test. A decision on a column also changes the columns that
  the chain calculates from it, for example VPD in kPa from VPD in hPa. In a site file, a decision on
  a flux applies only to that flux. Dates have the form
  `2024-07-03`. Other forms such as `03.07.2024` are refused. A decision that matches no data gives
  a warning. The record, the methods text and the report list the decisions
  ([#465](https://github.com/holukas/diive/issues/465)).
- **Review queue:** `review_queue()` lists the periods and results of a chain run that need a
  decision: high QCF rejection, long gaps, a wide spread of the annual sums and years without a
  u\* threshold. It ranks them by the number of records they affect. Each item gives the arguments
  for a decision log entry ([#465](https://github.com/holukas/diive/issues/465)).
- **GUI, review queue:** the new tab Flux ▸ Review queue lists the review items of a result
  folder and shows the period of each item. It writes a decision with its reason into the decision
  file of the site. `add_decision()` and `remove_decision()` change a decision file and keep its
  comments ([#465](https://github.com/holukas/diive/issues/465)).

Gap-filling and partitioning:

- **Wet nights of open-path analysers:** `run_level41_xgb_wetnight` fills the wet-night gaps of NEE
  from a Lloyd-Taylor model of the dry nights. XGBoost fills all other gaps
  ([#445](https://github.com/holukas/diive/issues/445)).
- **Number of trees:** `run_level41_xgb(n_estimators_cv=True)` selects one number of trees for all
  models, by cross-validation on 14-day blocks.
- **One feature set for all USTAR scenarios:** with `reduce_features=True`, random forest and
  XGBoost use the same features in all scenarios.
- **Scores per gap length:** `scores_traintest_by_class_` and
  `report_traintest_scores_by_gap_length` give the test scores of the ML gap-filling models per
  gap length, by day and night ([#461](https://github.com/holukas/diive/issues/461)).
- **Main gap-filling method:** `FluxConfig.gapfill_main` sets the main gap-filling method of the
  chain. `data.main_gapfill_method()` returns it for a result. The run record states it. The
  methods text names it first and the other methods as comparisons. Annual budgets list the annual
  sum of each method that ran (`method_sums`) ([#472](https://github.com/holukas/diive/issues/472)).
- **Progress:** from `verbose=1`, long-term gap-filling shows the current step and the elapsed
  time.
- **Partitioning mode `diive`:** `mode='diive'` is ONEFlux with the fixes of diive, in `*_NT_DV`
  and `*_DT_DV` columns. GPP is now 0 at night where ONEFlux gives a missing value
  ([#446](https://github.com/holukas/diive/issues/446)).
- **Fit windows of the partitioning:** the four partitioning ports count their fit windows per
  year (skipped, rejected, accepted) in `window_counts`. The results do not change.
- **GUI, flux chain partitioning:** the flux chain tab partitions NEE into GPP and RECO at
  Level 4.2, with the REF as an option.

Flux chain setup and runs:

- **Chain presets:** `run_chain(data, config, preset=...)` sets all method modes at once for
  `'oneflux-1.3.7'`, `'reddyproc-1.3.4'` or `'diive'`. The settings you give in `FluxConfig` keep
  their values ([#466](https://github.com/holukas/diive/issues/466)).
- **Settings file:** `FluxConfig.to_toml()` writes the configuration to a TOML file.
  `FluxConfig.from_toml()` reads it back ([#463](https://github.com/holukas/diive/issues/463)).
- **Storage options in `FluxConfig`:** `run_chain` also takes the storage column, the spike
  screening and the restart screening of `run_level31` from `FluxConfig`.
- **Driver roles:** declare once which column holds USTAR, TA, SW_IN and VPD (measured and
  gap-filled), and in which unit. Use `init_flux_data(roles=...)` or a `[roles]` table in the site
  file. `Roles.fluxnet()` finds FLUXNET and ICOS names. diive converts a VPD in hPa or Pa to kPa
  once. `run_chain` fills the empty driver settings of `FluxConfig` from the roles
  ([#467](https://github.com/holukas/diive/issues/467)).
- **Site file and command line:** `diive fluxchain run CH-LAE.toml` runs the flux chain for the
  fluxes in a site file. It writes the result folder `CH-LAE_fluxchain.diive`, which the GUI can
  open, with the data of all fluxes and a run report in Markdown and HTML. The commands are grouped
  by workflow (`diive fluxchain ...`). The site file names its workflow (`workflow = "fluxchain"`)
  ([#463](https://github.com/holukas/diive/issues/463)).
- **Templates for a new site:** `diive fluxchain setup [FOLDER]` (`write_site_template()`) writes
  a site file to fill in, an empty decision file and a README with the next steps. On the
  untouched site file, `diive fluxchain check` lists the values to fill in.
- **Site file from the data:** `diive fluxchain setup --data "data/*.csv"` (`write_site_from_data()`)
  fills in the site file from the input files: file type, coordinates, UTC offset, drivers and
  fluxes. It marks what the files do not have.
- **Result folders without personal paths:** the reports and records give the names of the input files,
  not the user name or the folders of the computer.
- **Input files in another format:** an `[[input.source]]` table in the site file adds the columns of
  other files, for example meteo data as CSV or parquet, to the EddyPro files.
  `diive fluxchain setup --data` and **New site** in the run viewer write these tables and suggest
  the columns for radiation, air temperature and VPD.
- **List of the settings:** `diive fluxchain settings` (`settings_text()`) shows each setting of the
  `[flux.*]` tables with its value, default and meaning.
- **Help for errors in the site file:** `check` and `run` show the problems of all tables at once,
  the wrong line of the file, a similar name for an unknown name, and the lines to add for a missing
  setting.
- **Fluxes without u\* filter:** a `[flux.*]` table for LE, ET, FH2O or H without u\* lines gets no
  u\* filter, also with a preset.
- **u\* thresholds for CH4 and N2O:** these fluxes use the thresholds of the CO2 flux. The chain
  detects u\* thresholds only for a CO2 flux. In a site file with a `[flux.FC]` table, FCH4 and FN2O
  take the thresholds of FC from the same run.
- **Shorter input for the commands:** `--level 3.3`, `--flux fc` and `--flux FC,LE` are valid.
  `summary`, `diff`, `export` and `view --compare` also take a site file.
- **Protection of your files:** `diive fluxchain run` writes only into a new folder or a result
  folder of the same site. It checks before the run that it can write the result files.
  `diive fluxchain setup --force` keeps the decision file.
- **Check before a run:** `diive fluxchain check SITE_FILE` (also `diive fluxchain plan`,
  `plan_site()`) reads the input without a run of the chain. Per flux, it shows the time
  resolution, the levels that will run and each missing setting or column. It also reports:

  - the records and the gaps of each input file
  - site values and chain settings out of range
  - missing input columns of the Level 2 tests and a missing storage term
  - a u\* filter for LE, ET, FH2O or H, which these fluxes do not have
  - a flux or a driver without values, and missing drivers for the gap-filling
  - the range and the missing values of each driver in `[roles]`, and the units in which diive reads
    the other drivers
  - signs of wrong input: other coordinates than in the EddyPro files, measured radiation at night,
    records without a readable timestamp, input files that overlap with other values

  `run_chain(until=...)`, `run_site(until=...)` and `diive fluxchain run --until L3.3` stop after
  a given level. They need no settings of the later levels
  ([#463](https://github.com/holukas/diive/issues/463)).
- **One level at a time:** `run_chain_level(data, config, level)` runs one level of the chain with
  the settings that `run_chain` uses. If the level ran before, diive first removes its results and
  the results of the later levels. The results are the same as with `run_chain`.
- **Level by level from the command line:** each `diive fluxchain run` saves the result of each
  level in the result folder (`chain/<flux>/`). The folder stores the input data once, in
  `data.parquet`, so copy or move it as a whole. After a change of the site file, the decisions or the
  input, `diive fluxchain run` runs only the levels that changed, with the same results as a run of
  all levels. Other options:

  - `--fresh` runs all levels again
  - `--level L3.3` runs one level from the saved results of the levels before it
  - `--step` runs level by level. After each summary, it asks you to continue, to run the level
    again after a change of the site file, or to stop

  When a run stops with an error, the message gives the command to continue. The other commands say
  that the last run did not finish. With `--level`, diive stops with a message when the input, the
  settings of an earlier level or the diive version changed after the saved run.
- **Saved gap-filling models:** the saved Level 4.1 results also hold the trained random forest
  and XGBoost models. A loaded model gives the same predictions as before. diive stops with a
  message when a model file is missing or changed. Random forest models are large:
  `save_models = false` in the `[output]` table of the site file (or
  `save_level(..., models=False)`) leaves the models out.
- **Results at the end of a run:** `diive fluxchain run` ends with the sum per year of each flux and
  its range over the u\* scenarios, the share of measured records, the report to open and the next
  command (`format_results()`).
- **Short console text:** `diive fluxchain run` shows one line per flux and level, the warnings and
  the results. All text is in `run.log` in the result folder, and `--verbose` shows it on the console.
- **Summary per level:** `diive fluxchain summary RESULT` shows a short summary of each level: records
  kept, u\* thresholds, gaps to fill and annual sums. The report shows it as a table
  (`level_summary()`, `format_summary()`).
- **Run record and methods text:** `run_record(data)` records how diive made a chain result:
  software versions, input file hashes, settings of each level, u\* thresholds, seeds and record
  counts. `methods_text()` writes a methods paragraph with references from it, for Level 2 to
  Level 4.2. `diive fluxchain run` saves the record as `record.json` and adds the paragraph to the
  report ([#468](https://github.com/holukas/diive/issues/468)).
- **Diagnostics in the run record:** the run record, the summary per level and
  `diive fluxchain diff` include these values:

  - the records that each Level 2 test flagged and that the QCF rejected, by day and night
  - the test scores of the ML gap-filling models per u\* scenario and year
  - the fit windows of the partitioning
  - the FluxIT limits and the number of flux and storage records that they remove (also in the
    methods text)

- **Comparison of two runs:** `diive fluxchain diff OLD NEW` (`format_diff()`) shows the changed
  settings, input files and versions, and the changed sums per year. `--all` (`compare_records()`)
  lists each change, also of the thresholds, seeds and record counts per level
  ([#468](https://github.com/holukas/diive/issues/468)).
- **Change report on a new run:** you can run `diive fluxchain run` again into the result folder
  of an earlier run. diive then lists what changed against the earlier record: settings, inputs,
  thresholds, record counts and annual sums. The list goes into `changes.txt` and into the report. The earlier
  `record.json` goes into `history/` ([#469](https://github.com/holukas/diive/issues/469)).
- **Annual budget with its range:** `annual_budget()` gives the annual sums of NEE, GPP or RECO
  over all u\* scenarios and gap-filling methods, or over all partitioning variants of a run. It
  gives the sum of the main u\* scenario, the median, the range, the share of the spread from each
  source and a tornado plot. The run record and the report of `diive fluxchain run` include it
  ([#464](https://github.com/holukas/diive/issues/464)).
- **Random error in the annual budget:** `annual_budget(random_error=True)` adds the PAS20 random
  uncertainty (1 sigma) of the annual sum of one reference member, from its measured records. The
  budget shows it apart from the spread over processing choices
  ([#464](https://github.com/holukas/diive/issues/464)).
- **Budget over a grid of settings:** `sweep()` runs the chain for each combination of settings in
  a grid, for example the QC threshold and the sigma of the Hampel filter. It gives one annual
  budget over all runs, with each setting as a source of the spread and its share of the
  variance. The plot of a budget shows no bar for a source with only one value
  ([#464](https://github.com/holukas/diive/issues/464)).
- **Results first in the run report:** the report starts with the sums per year, the records that each
  level kept and the cumulative sums of each flux. The details come after that.
- **Sums per year of one u\* scenario:** the console, the report and `diff` show the sums of the REF
  or of the 50th percentile with the range over all scenarios. NEE, GPP and RECO belong together.
- **Warning about months with bad data:** `diive fluxchain check`, `run` and the report name the
  months in which more than 5 % of the values of a flux are outside the absolute limits.
- **Figures in the run report:** `diive fluxchain run` and `run_site` add the annual budget and
  the cumulative sums of each flux to the report. The PNG files are linked in `report.md` and
  embedded in `report.html`. `--no-figures` (`figures=False`) leaves them out.
- **CSV export of a run:** `diive fluxchain export RESULT` (`export_csv()`) writes the data of a
  result folder to `data.csv`. With `--levels`, it also writes one file per flux and level, with
  the other values of the level objects, for example the quality of the MDS gap-filling.
- **Table of the main results:** `diive fluxchain run` writes `results.csv` with short names, and
  `results_columns.csv` with the unit and the content of each column (`results_table()`).
- **Short output names:** `short_name_mapping()` and `short_name_df()` export the main results
  with short FLUXNET-style names (`NEE_CUT_50`, `NEE_F_CUT_50`, `NEE_F_CUT_50_QC`,
  `GPP_NT_CUT_REF`, ...). They use a fixed mapping and the main gap-filling method by default. The
  long names, which record the processing steps, stay in `fpc_df`
  ([#471](https://github.com/holukas/diive/issues/471)).
- **Flux chain reports and plots:** `report_annual_sums`, `report_gaps`, `report_gapfilling_input`,
  `report_gapfilling_comparison`, `report_model_overview` and five `plot_*` functions show sums,
  gaps, quality classes and the differences between methods.

Run viewer:

- **Run viewer:** `diive fluxchain view RESULT` (also **File > Open run result** in the GUI) opens
  the result folder of a run in a small window. It shows the levels of each flux, and the summary
  and the settings of each level. It shows the series of a level as a time series and a heatmap,
  with the records that the level removed or filled (`read_result()`, `level_views()`).
- **Site setup in the run viewer:** `diive fluxchain view` without a result folder makes a new
  site. You fill in its site file: site, input files, roles, and the fluxes with their settings by
  level. The viewer checks the file and shows each problem next to its value. Then it saves the
  file with its comments and runs it (`siteedit`).
- **Manual decisions in the run viewer:** select a bad period of the flux or of a driver in the plot,
  give a reason and save the decision into the decision file of the site. **Run again** runs only the
  levels that need it.
- **Change settings and run again:** the viewer shows the settings of the site file as they are
  now, and marks the settings and levels that changed after the run (`check_site()`). It saves
  changed values into the `[flux.*]` table of the site file and keeps its comments
  (`set_flux_settings()`). **Re-run from** runs `diive fluxchain run --level` for the selected
  level and shows the output.
- **Defaults in the run viewer:** the site file does not set all settings. For each of these, the
  viewer shows in grey the value that the run uses, for example the Hampel window of 624 records
  (`setting_defaults()`).
- **How the outlier test decided:** for Level 3.2, the viewer first shows the Hampel test of the
  run. It shows the series with the rejected records, the double differences of day and night with
  the band of each setting, and the distance of each record from the median. Use it to adjust the
  window and `n_sigma` (`HampelDecision`, `level32_decision()`).
- **Compare two runs:** **Compare with** (or `diive fluxchain view RESULT --compare OTHER`) shows a
  run next to another run. It shows the settings and the summary of both runs and the changes in
  the run record. It also shows each series of both runs and their difference (`compare_views()`,
  `pair_stats()`).
  After **Re-run from**, the viewer compares with the levels from before the run.
- **Open a level in the GUI:** **Open L3.2 in the GUI** gives the input data and the results up to
  the selected level to the main window of diive. The site details of the run go with them
  (`level_frame()`). With `diive fluxchain view`, the button opens a main window.

Other:

- **Agent interface:** `diive-mcp` (extra `mcp`) is a local MCP server for AI assistants. Its
  tools do these steps:

  - write the templates of a new site
  - inspect a data file and list the valid settings
  - check and run a site file, or run one level or a range of levels from the saved levels
  - show the summary per level, read the results and compare two runs

  The docs page "AI assistants" explains the setup for Claude Code and Claude Desktop. The docs
  also have an `llms.txt` file ([#470](https://github.com/holukas/diive/issues/470)).
- **Yearly means with a coverage check:** `dv.times.resample_to_yearly_mean` leaves out the years
  with a month below `min_month_coverage` (default 50 %).
- **Examples:** new examples show the flux footprint, wet-night gap-filling, USTAR data loss and
  negative nighttime NEE. The composable chain example screens the storage term.
- **Validation page:** the new docs page "Validation against reference codes" shows how closely
  the ONEFlux and REddyProc partitioning ports agree with ONEFlux and REddyProc, and how long each
  port takes.
- **Third-party notices:** `NOTICE.md` gives the copyright notices and license texts of the code
  that diive ports from ONEFlux, REddyProc, the Kljun et al. (2015) footprint model and other
  projects. The Windows app includes it, and the license texts of all bundled packages in its
  `licenses` folder.

### Changed

- **XGBoost is the main gap-filling method (changes results):** `run_chain` fills gaps with XGBoost
  by default (`gapfill_main='xgb'`). MDS and random forest run only as extra methods, with
  `gapfill_mds=True` or `gapfill_rf=True`. The presets `'oneflux-1.3.7'` and `'reddyproc-1.3.4'`
  keep MDS as the main method ([#472](https://github.com/holukas/diive/issues/472)).
- **Partitioning and budget use the main method (changes results):** by default, nighttime
  partitioning uses the gap-filled NEE of the main method (`partition_gapfill_method=None`).
  `annual_budget`, `chain_budgets`, the random error and the budget check of the review queue also
  use only the main method by default. `methods='all'` gives the spread over all methods
  ([#472](https://github.com/holukas/diive/issues/472)).
- **FluxIT limits in the flux chain (changes results):** Level 3.2 has a new test before the
  Hampel filter. It removes the records with a flux (without storage term) outside the absolute
  limits of FluxIT and RFlux: FC -100 to 70 umol m-2 s-1, LE and H -300 to 1000 W m-2, TAU -7 to 0.1. Level 3.1
  screens the storage term of FC as FluxIT does:

  - a storage value outside -100 to 70 umol m-2 s-1 is removed
  - a storage value more than 3 interquartile ranges from the hinges of its time of day is
    removed
  - diive interpolates a removed value if its neighbours are at most 2 h apart, and else fills it

  `FluxConfig(outlier_absolute_limits=False, screen_storage_outliers=False)` turns the two steps
  off. `screen_storage_outliers=True` also screens the storage term of LE and H (range -100 to 100
  W m-2). For LE, nearly all of the values it removes are real. The flux chain tab of the GUI
  has both options. In a project saved before, the absolute limits are off.
- **Random forest in the flux chain (changes results):** `run_chain` limits the trees to 15 levels
  and calculates the SHAP values from at most 500 records. Before, one year of data
  could take hours. At CH-LAE 2024, the test scores stay the same.
- **Test records of ML gap-filling (changes results):** random forest and XGBoost now test on
  artificial gaps with the lengths of the real gaps (`test_split='gaps'`), not on random single
  records. The old scores were too good for real gaps, so the test scores are now lower: RMSE is
  1 % to 23 % higher at 8 sites. Gap-filled values change where you use feature reduction, early
  stopping or the blocked tree selection, also in the GUI. `test_split='random'` gives the old
  split ([#461](https://github.com/holukas/diive/issues/461)).
- **Site file keys win over the preset (changes results):** a key in a `[flux.*]` table keeps its
  value also when the value is the `FluxConfig` default. Before, the preset replaced it. For
  example, `ustar_threshold_type = "cut"` with `preset = "oneflux-1.3.7"` ran VUT.
  `diive fluxchain check` lists the keys that differ from the preset (`apply_preset(keep=...)`).
- **Given u\* thresholds and presets (changes results):** `ustar_thresholds` in the config now
  replace the u\* detection of a preset. Before, the preset detected the thresholds and ignored the
  given ones. The presets `'oneflux-1.3.7'` and `'reddyproc-1.3.4'` need the thresholds per year.
- **USTAR detection in the chain (changes results):** `run_level33_ustar_detection` and `run_chain`
  detect the thresholds per year as ONEFlux does, not with the moving point method on 3-year
  blocks.
- **Moving point method (changes results):** `UstarMovingPointDetection` gives the same thresholds
  as the compiled ONEFlux code and is about 6 times faster.
- **Partitioning default (changes results):** the default is `mode='diive'`. Use `mode='oneflux'`
  for ONEFlux output. GUI projects saved before keep ONEFlux.
- **ML gap-filling refits on all records (changes results):** random forest, XGBoost and Level 4.1
  fill the gaps with a model fitted on all complete records, not only on the training split.
- **Early stopping without the test set (changes results):** XGBoost early stopping uses 10 % of
  the training data, not the test set.
- **Reproducible long-term gap-filling (changes results):** the yearly models use
  `random_state=42` and the same test records in all years and USTAR scenarios.
- **MDS in ONEFlux mode removes long gaps (changes results):** `FluxMDS(mode='oneflux')` removes
  the fills in gaps longer than 15 days, as ONEFlux does since 2025. `fill_long_gaps=True` keeps
  them.
- **Hampel window (changes results):** the window covers a fixed time, so it no longer reaches
  across long gaps.
- **Quality flag defaults (changes results):** `init_flux_data` and the flux chain tab of the GUI
  keep the records with QCF 0 and 1 by day and by night (was QCF 0 only), as `FlagQCF` and the
  notebook do ([#457](https://github.com/holukas/diive/issues/457)).
- **Lag range of `TimeLagAnalysis` (changes results):** the suggested EddyPro lag range is now the
  part of the histogram peak above the background of the histogram. Before, the range stopped at
  the flat top of the peak. It was often only 0.2 s wide, so many good periods were outside it.
  `peak_fraction` and `smooth_seconds` replace `gradient_threshold`, also in the GUI tab.
- **Meteo screening resampling (changes results):** the default of `mincounts_perc` is 0.5 in
  `StepwiseMeteoScreeningDb.resample()` (was 0.25), in the meteo screening tab of the GUI (was 0.9)
  and in the generated code. With 1-min data, a half-hour needs at least 15 records. The screening
  notebook `DatabaseInfluxStepwiseMeteoScreening` is version 21: it has shorter text, the raw
  bucket as a setting, and all tests and corrections commented out.
- **Colour-coded scatter (changes results):** `ScatterXY` is about 2.5 times faster. The marker
  outlines are within 8 of 255 colour levels of matplotlib.
- **One night in the flux chain:** the QCF, the Level 3.2 tests, the wet-night gap-filling and the
  reports all use the chain flag `NIGHTTIME` (`SW_IN_POT` below `nighttime_threshold`). The results
  include this flag ([#460](https://github.com/holukas/diive/issues/460)).
- **Given day/night flag:** `FlagQCF(night_col=...)` and `StepwiseOutlierDetection(night=...)` take
  a day/night flag in place of potential radiation.
- **Faster:** `import diive` takes 0.02 s instead of 1 s. Ridgeline plots, shifted distribution
  plots, `rank_drivers`, `diel_cycle`, the VM97 flags and many GUI tabs are faster.
- **Heatmaps:** flux heatmaps use `RdYlBu_r`, with grey for missing values. Colour bars select
  their decimals from the tick spacing.
- **Flux chain reports and plots:** each report prints one compact table. Each gap-filling method
  has its own colour in the plots.
- **Outlier plots:** each test draws one figure with the series before and after the test, with day
  and night in different colours.
- **Generated scripts:** diive writes constant thresholds with percentile labels as
  `run_level33_ustar_detection(thresholds=...)`.
- **Exported columns:** `merged_df()` shows a summary of the added columns per level.
- **Time lag analysis:** `TimeLagAnalysis.analyze_gas()` and `plot_gas()` take `column=`. The GUI
  tab accepts all time lag columns.
- **Examples:** the USTAR examples use `UstarThresholdDetection` and compare its four modes.
- **Notebook:** `FluxPostProcessingChain.ipynb` runs a full year with storage screening, the
  negative-night test, USTAR detection, both partitioning methods and the uncertainty.
- **Dependencies:** numba is a direct dependency, below 0.63 on Intel Macs.
- **pyarrow:** diive needs pyarrow 23.0.1 or newer (was below 20). This version fixes a security
  issue of pyarrow when it reads Arrow IPC files.

### Deprecated

- **`UstarBootstrapThresholds`:** use `UstarThresholdDetection`.
- **`UstarVekuriThresholdDetection`:** not a published method. Use `UstarThresholdDetection`.
- **`detector_class` and `detector_kwargs`:** use `detection_mode` and `detection_kwargs` in
  `run_level33_ustar_detection`.

### Removed

- **Workbench notebooks:** the old test and site notebooks in `notebooks/Workbench` are no longer
  in the repository.
- **`init_flux_data(swin_col=...)`:** the night of the chain always comes from `SW_IN_POT`, so the
  QCF and Level 3.2 use the same night ([#460](https://github.com/holukas/diive/issues/460)).

### Fixed

- **Daytime partitioning of a part of a year (changes results):** the methods `diive` and `oneflux`
  gave wrong GPP and RECO for a year that starts later than 1 January or has missing rows. For
  CH-DAV 2016 from 1 May, RECO was 595 instead of 808 gC m-2. Complete years do not change.
- **u\* detection in the flux chain (changes results):** the detection uses only the records that the
  quality and outlier tests kept. Before, it also used the rejected records. For CH-OE2 2021-2023,
  the thresholds change from 0.084, 0.103 and 0.114 to 0.092, 0.110 and 0.150 m s-1 (percentiles 16,
  50 and 84). Runs with given thresholds do not change.
- **Main USTAR scenario of given thresholds (changes results):** the chain reads the percentile from
  the label. Thresholds with the labels `CUT_50` and `CUT_84` have `CUT_50` as the main scenario.
- **Main partitioning method (changes results):** the main sums of GPP and RECO are always from
  `partition_method` and `partition_mode`, also if other partitioning methods run too.
- **Level 2 test settings (changes results):** a test without the key `apply` runs. Before,
  `diive fluxchain check` listed it, but it did not run. An unknown test or key is an error.
- **Main method switched off in a site file:** for example, `gapfill_xgb = false` with XGBoost as the
  main method is now an error. Before, XGBoost ran.
- **Decisions without effect:** a decision on a variable that is not in the data stops `diive fluxchain
  check` and `run`. The methods text names only decisions that changed data.
- **`diive fluxchain run --step` without a terminal:** the command stops before it runs or deletes a
  level.
- **Run after an interrupted run:** `diive fluxchain run --flux` and `--until` no longer mix the
  data of the interrupted run with the record of the run before it.
- **Two runs in one result folder:** the second `diive fluxchain run` stops with a message.
- **Decimal comma in a CSV file:** the site file commands refuse the file, also if the comma comes
  after many rows. For all files, a warning gives the text values that are not numbers.
- **Duplicate timestamps in a file (changes results):** diive always keeps the last record. Before,
  it could keep another one. A warning gives the number of records with other values.
- **Warnings about the input:** `diive fluxchain check` and `run` warn about drivers with many missing
  records or impossible values, a storage term without values, and input files without records. The
  warning about radiation at night names the timestamps of the meteo files.
- **`diive fluxchain setup --data`:** diive no longer selects columns such as `RG_OUT` or `TA_SOIL` for
  a driver, and the console names the columns to check.
- **Same column in two `[[input.source]]` tables:** diive joins the files of two loggers if they do
  not have values at the same timestamps.
- **`diive fluxchain diff`:** it also shows changes of `[input.derived]`, `[[input.source]]` and the file
  type.
- **Report and methods text:** no text about a bootstrap for given u\* thresholds or about filled
  storage values without a storage term. The report tells you when NEE is not RECO minus GPP, and
  gives the sums of the REF of GPP and RECO.
- **`diive fluxchain run --no-figures`:** the report no longer shows figures of an earlier run.
- **`diive fluxchain run --flux`:** a warning on the console, in the report and in the summary names
  each flux that did not run and has results that are out of date, with the reason.
- **Reading files, empty timestamp:** one empty timestamp no longer makes the whole file unreadable.
- **False extra year:** the last file of a year can hold the first records of the next year. Annual
  budgets, the run record and the report no longer show less than one day of records as a year. The
  records stay in the data.
- **Cumulative plots:** the title and the axis of gap-filled fluxes show `NEE`, not `NEE_L3.1`.
- **Reading files:** a warning gives the number of records that diive removes because their timestamp
  cannot be read, and the number of records that are in more than one file with other values. The data
  do not change.
- **Z-score increments at gaps (changes results):** `zScoreIncrements` now tests the records next
  to a gap, at a series end and next to an earlier removal.
- **GUI, yearly anomalies (changes results):** the Seasonal trend tab leaves out the years with a
  month below **Min. month coverage** ([#449](https://github.com/holukas/diive/issues/449)).
- **u\* detection without a threshold:** `diive fluxchain run` shows a short message with the
  reason per year, not a traceback (`UstarDetectionError`). `diive fluxchain check` lists the years
  with few nighttime records.
- **Partitioning only for CO2 (changes results):** a preset no longer partitions LE, H, FCH4 or
  FN2O into GPP and RECO. A partitioning setting for such a flux gives an error.
- **`diive fluxchain run --flux`:** the other fluxes of the result folder stay in `record.json`,
  `data.parquet` and the report. Before, the run removed them.
- **Values of the wrong type in the site file:** `diive fluxchain check`, `diive fluxchain run` and
  **Save to site file** in the run viewer refuse a value of the wrong type, for example text for a
  number. They also refuse u\* labels that do not agree with the number of thresholds. Before, the
  viewer saved such a value and the run failed later.
- **Run into an existing result folder:** the report of the earlier run goes into `history/` with
  its record. `diive fluxchain run` warns about the saved levels that it removes and does not run
  again.
- **Level 3.2 run again:** `make_level32_detector` also works when Level 3.2 ran before and
  Level 3.3 did not. Before, it stopped with an error.
- **START or END timestamps:** `init_flux_data` moves the index to `TIMESTAMP_MIDDLE`, so Level 3.2
  no longer fails and day and night are correct.
- **Memory of the flux chain:** Level 3.3 with the REF scenarios uses about 0.19 GB instead of
  1.2 GB per year of half-hourly data ([#450](https://github.com/holukas/diive/issues/450)).
- **Mixed time resolutions:** `zScoreIncrements`, `Hampel`, `LocalSD` and `zScoreRolling` give a
  warning when the records mix time resolutions.
- **Daytime partitioning (REddyProc):** no longer stops with a division by zero on a flat
  likelihood.
- **Percentile labels with decimals:** `percentiles=(2.5, 50, 97.5)` gives `CUT_0250`, `CUT_50` and
  `CUT_9750`.
- **Random uncertainty summary:** the method shares in `report_method_summary` no longer add up to
  more than 100 %.
- **Failed project save:** a failed `save_project` keeps the saved project unchanged.
- **Reading several files:** a file with one record no longer stops the read.
- **Time lag and self-heating plots in Jupyter:** after `TimeLagAnalysis.plot_gas()` or a
  self-heating plot, the notebook shows all later figures again. Before, the plot style turned off
  the interactive mode of the inline backend when the plot was the first figure of the session.
- **Time lag plot:** the time series uses the histogram range, so negative lags are visible. The
  two time series panels use short date labels, so the labels no longer overlap.
- **Plots with infinite or missing values:** `Cumulative`, `ScatterXY`, `ShiftedDistributionPlot`,
  `HeatmapXYZ` and `TreeRingPlot` leave out infinite values. They show a note if no value is left.
- **Borderless heatmap export:** `export_borderless_heatmap` works without `plot()` and takes
  `vmin` and `vmax`.
- **Plot details:** the USTAR scenario bars show their thresholds, and the z-score axes of the
  histogram no longer overlap. Random forest and XGBoost have different colours.
- **Hampel example:** the example counts the outliers of all iterations.
- **GUI, flux chain tab:** "Add to dataset" and columns from other tabs keep the chain results.
- **GUI, 3D surface tabs:** added or removed columns keep the selected variables.
- **GUI, Spectrogram hover:** the tooltip shows the value under the cursor.
- **GUI, hover at 125 %, 150 % or 175 % display scaling:** the hover tooltip no longer leaves
  white lines on the plots.
- **Windows app, several cores:** the footprint climatology and USTAR detection run on several
  cores and no longer open a second window.
- **N2O example of `FluxConfig`:** the example uses the flux column `FN2O`, so it no longer raises
  a KeyError ([#458](https://github.com/holukas/diive/issues/458)).
- **Flux chain notebook, export:** the output has the random uncertainty next to the joint
  uncertainty ([#459](https://github.com/holukas/diive/issues/459)).

## [0.92.0] - 2026-10-21

This release focuses on updates and improvements to MDS gap-filling and NEE partitioning. Both
now produce results comparable to other community tools such as [ONEFlux](https://github.com/fluxnet/ONEFlux)
and [REddyProc](https://github.com/EarthyScience/REddyProc). Many fixes stop data from being dropped or
changed without notice, in loading, outlier detection, meteo screening and the desktop app. Many parts 
were improved (faster execution, better plots) or refined. Some results change: look for entries marked
"changes results".

### Added

Library (also used by the notebook and the GUI):

- **NEE partitioning:** `PartitioningNEE` and `partition_nee()` choose the method (`'nighttime'`,
  `'daytime'`) and the mode (`'oneflux'`, the default, or `'reddyproc'`), also in the chain with
  `run_level42_partitioning()` and `FluxConfig(partition_method=, partition_mode=)`.
- **MDS gap-filling, driver QC:** optional QC flag columns for SW_IN, TA and VPD let only measured
  driver values count as similar conditions, as in ONEFlux.
- **Driver flag columns:** `dv.variables.driver_flag_columns` finds the QC flag columns of a driver.
- **Daytime partitioning (ONEFlux), gap-filled NEE:** `DaytimePartitioningOneFlux` takes an optional
  gap-filled NEE (`nee_f`), which the chain passes from Level 4.1, as in ONEFlux.
- **Time-span windows:** Hampel, Local SD and rolling z-score take the window as a time span,
  e.g. `'7D'`.
- **Meteo screening, new methods:** `set_corrections()`, `records_count()`, `resolutions()` and
  `meteoscreening_to_code()`, which writes a script of the screening.
- **Meteo screening, options:** Local SD and z-score take separate daytime and nighttime thresholds,
  `showplot=False` turns correction plots off, and the nighttime zero-offset correction takes
  `clamp_negatives`.
- **Nighttime zero offset:** `remove_nighttime_zero_offset` takes an optional `swin_pot`.
- **Offset correction figures:** `showplot=True` shows a new figure for the nighttime zero offset and
  the relative humidity offset, with every step and its counts, and
  `relativehumidity_offset_diagnostics()` returns the intermediate series.
- **Time series plot, statistics:** `TimeSeries.plot()` shows the time resolution, period and basic
  statistics above the plot (`show_stats`).
- **Time resolution text:** `describe_time_resolution()` describes the time resolution of an index
  as text.
- **Documentation:** the meteo screening methods and the outlier classes have usage examples.
- **Database upload:** `upload_singlevar` can delete a whole period before the upload
  (`delete_start`, `delete_stop`).

GUI only:

- **Screening tabs:** absolute limits can be added as a step.

Packaging:

- **New `all` extra:** `diive[all]` installs the desktop app, database access and JupyterLab.

### Changed

Library (also used by the notebook and the GUI):

- **Flux post-processing chain:** the flux processing chain is now called the flux post-processing
  chain, in `diive.flux.postprocessingchain`, with renamed examples and notebook.
- **MDS gap-filling, modes (changes results):** `FluxMDS`, `run_level41_mds` and
  `FluxConfig(mds_mode=)` take `mode='diive'` (new default), `'oneflux'` or `'reddyproc'`.
  - `'diive'` fills daytime gaps with the symmetric mean of Vekuri et al. (2023), which removes a
    bias (CH-DAV 2020: daytime bias from +0.041 to +0.004 µmol m⁻² s⁻¹).
  - `'oneflux'` is the old default and matches ONEFlux exactly.
  - `'reddyproc'` fills gaps as REddyProc does and leaves gaps longer than 60 days unfilled.
  - The scores of `'diive'` leave each record out of its own prediction, so they are lower than
    those of `'oneflux'`.
- **Daytime partitioning (ONEFlux), u\* scenarios:** after a failed fit, the measured NEE around it
  is removed from all u\* scenarios of that year, as in ONEFlux, and `removed_days` lists the days.
- **Local outlier factor (changes results):** it runs a single pass by default, in the class, in
  stepwise screening and in the GUI tab, because repeated passes removed most of a series.
- **`Hampel`, daytime and nighttime (changes results):** with `separate_day_night=True`, each period
  is judged against its own median and spread, as in ONEFlux, so a quiet night no longer removes
  too many daytime records.
- **`Hampel`, ends and gaps (changes results):** records at the series ends and next to gaps are
  tested like the others.
- **Outlier classes:** they are plain classes, so `isinstance` and subclassing work and their
  arguments show in the documentation.
- **Console output:** outlier tests, corrections and resampling no longer print a
  `running <name> ...` line.
- **Meteo screening, dates:** manual removal and `correction_setto_value` take dates as they appear
  in the downloaded data (local time, end of each period), and dates without a record give a warning.
- **Meteo screening, checks:** records a few seconds off the time grid and data too small to screen
  raise a clear error, and fewer than three records at one resolution stay unscreened with a warning.
- **Meteo screening, time resolutions (changes results):** short blocks at a resolution that fits
  the data around them are kept, and only odd resolutions and stray timestamps are dropped, each with
  a warning.
- **Meteo screening, resampling coverage (changes results):** coverage is the time the kept records
  cover, so other resolutions in a download no longer change which periods are kept.
- **Meteo screening, freq tag:** differences between the detected resolution and the `freq` tag are
  listed in a warning, and the detected resolution is used.
- **Meteo screening, short fields:** a field with fewer than 2 records is skipped with a warning.
- **Meteo screening, new detection round:** calling `start_outlier_detection()` again tests all
  records again.
- **Meteo screening, warnings:** `resample()` warns about flags that are not applied yet, and
  finalize warns when a test ran but its flag was not added.
- **Meteo screening, outdated results:** after a change to the screened data, `resampled_detailed`
  raises an error until `resample()` runs again, so outdated values cannot be uploaded.
- **Meteo screening, sums:** resampled sums are rounded to 12 significant digits to remove
  floating-point noise.
- **Meteo screening, speed:** screening is about 20-50 % faster, with identical results.
- **Set exact value to missing:** values match within a relative tolerance of 1e-6, so float32
  values such as 0.1 are found.
- **Time series plot, look:** without a `FormatStyle`, `TimeSeries.plot()` draws a cleaner plot with
  concise date labels and a thinner line.
- **QCF reports:** the `FlagQCF` reports print aligned tables with more detail, such as the time
  resolution, the accept rule and daytime and nighttime counts.
- **Projects, timestamps:** `load_project` returns the time index as it was saved, without converting
  `TIMESTAMP_END` to `TIMESTAMP_MIDDLE`.
- **Database upload:** writes are retried on connection and server errors.
- **Database download and config:** the download summary lists each variable with its records and
  time resolution, a variable stored with several tag sets keeps the later series with a warning,
  and an incomplete config folder names the missing file.

GUI only:

- **Flux menu:** the chain tab is called "Flux post-processing chain", and saved projects still open
  it.
- **UTC offset:** it is set only in Project settings, and other tabs show it read-only, with a red
  mark when it is missing.
- **NEE partitioning:** one tab with a Method choice (nighttime, daytime) and a Mode choice (ONEFlux,
  REddyProc) replaces the four tabs, and older projects open in it with their settings.
- **MDS gap-filling:** the MDS tab and Level 4.1 of the chain have a Mode choice ("diive" by default)
  instead of the symmetric-mean checkbox, take optional QC flag columns for the drivers, and older
  projects load with the matching mode.
- **Hampel step:** it separates daytime and nighttime by default when the site is set, and the
  daytime and nighttime thresholds follow the global value until they are edited.
- **Database tabs:** **File ▸ Database** appears only with the `db` extra, and the config directory
  is saved with the project.
- **Meteo screening (database):** the tab works like the library class, Copy Python writes a
  matching script, results that do not fit the dataset's time grid are refused, and the status line
  says what happened.

Notebook (meteo screening notebook v20):

- **Run All:** it no longer applies outlier tests with example settings.
- **Settings:** windows are time spans (e.g. `'7D'`), and `mincounts_perc` is 0.5 (was 0.25).
- **Upload safety:** nothing is uploaded unless `UPLOAD = True`, the upload stops before anything is
  deleted when settings, time range or frequency do not match, and the stored values are checked
  afterwards.
- **Upload period:** the whole screened period is deleted before the upload, so older values at its
  edges are removed.
- **Notes:** shorter texts with links to the documentation, and notes on the UTC offset, the Hampel
  test, wind direction means and when outlier detection can be skipped.

Packaging:

- **Desktop app with 3-D views:** `diive[gui]` now includes the 3-D surface tabs.
- **Windows app:** the release build has no database tabs.
- **`threadpoolctl`:** it is now a declared dependency.
- **Installation guide:** the README covers the library, the desktop app and the Windows app, and
  links to the full guide.

### Deprecated

- **Old import path:** `diive.flux.fluxprocessingchain` still works with a `FutureWarning` and will
  be removed later. Use `diive.flux.postprocessingchain`.

### Removed

- **`sym_mean`:** `FluxMDS(sym_mean=)` raises an error. Use `mode=` instead.
- **`gui3d` extra:** the 3-D views come with `diive[gui]`.
- **`db` dependency group:** use `uv sync --extra db` instead of `uv sync --group db`.

### Fixed

Library (also used by the notebook and the GUI):

- **Nighttime partitioning (ONEFlux):** results match ONEFlux exactly, also at polar day and night
  (annual GPP at FI-Var was up to 1.5 % off).
- **Daytime partitioning (ONEFlux):** every fit matches ONEFlux, including failed fits, sparse nights
  and hourly data, and annual sums agree to 0.0001 % (hourly data were up to 7.8 % off).
- **Nighttime partitioning (REddyProc):** results match REddyProc, with REddyProc's upper limit of
  450 for E0 (350 before, which lowered annual GPP on CH-DAV 2016 by 1.3 %).
- **Daytime partitioning (REddyProc):** results match REddyProc (annual sums mostly within
  0.001 %), the SD of E0 is no longer 50-84 % too low, and results no longer depend on the number of
  BLAS threads.
- **MDS gap-filling:** with `mode='oneflux'`, results match ONEFlux `gf_mds` exactly, also for the
  mean diurnal cycle (annual NEE moved by up to 3 gC m⁻² on CH-LAE) and for VPD in hPa.
- **MDS gap-filling, missing timestamps:** `FluxMDS` fills missing timestamps instead of silently
  changing the fills.
- **Flux post-processing chain, missing timestamps:** missing timestamps are added as empty records
  instead of stopping the chain at Level 3.2.
- **u\* filtering for H and LE (changes results):** with the no-filter setting (threshold 0,
  `CUT_NONE`), records without a u\* value are kept.
- **u\* scenarios:** `UstarThresholdConstantScenarios` removes records with missing USTAR from every
  scenario.
- **EddyPro drop-out test (changes results):** a failed VM97 drop-out test is a hard flag, so these
  records are rejected at Level 2.
- **Generated L4.2 scripts:** they keep `gapfill_method=None`.
- **Loading, records off the time grid:** records off the regular time grid are no longer dropped
  silently, and those that do not fit are reported in a warning.
- **Several parquet files with a gap:** loading them fills the gap with empty records.
- **Expected time resolution:** `nominal_freq` and `data_freq` accept any spelling of the same step,
  e.g. `'1h'`, `'60min'` or `'D'`.
- **File readers:** units belong to the right variables, files separated by `;` or tabs can be
  read, and timestamp columns given by position (e.g. `[0, 1]`) work.
- **Time resolution detection:** records next to a change of resolution or in data with regular
  outages get the right resolution, and an empty index no longer fails.
- **Outlier detection, records off the time grid:** a single off-grid record no longer makes outlier
  detection lose all data.
- **`Hampel` with differencing:** spikes at the series ends and next to gaps are flagged, and
  `repeat=True` no longer removes good records next to removed ones.
- **`Hampel`:** a whole-number nighttime threshold with a decimal daytime threshold no longer raises
  a `TypeError`.
- **Absolute limits, day/night:** with repeat on, the test no longer runs forever.
- **Local outlier factor, too few values:** too few values are left untested with a warning instead
  of raising an error.
- **`setto_value`:** a bare date covers the whole day, and an unsorted index works.
- **Set to threshold or value:** a decimal value works on integer data.
- **Set-to corrections:** their console reports follow `verbose`.
- **Nighttime zero offset, polar day:** a day without night records gets an offset of 0 instead of
  losing its values.
- **Wind direction offset:** reference years without data raise an error, and a year without a valid
  correlation stays uncorrected with a warning.
- **Offset from a replicate:** no overlap with the replicate raises an error instead of applying the
  first candidate offset.
- **Offset corrections:** `WindDirOffset` and `MeasurementOffsetFromReplicate` take `verbose`.
- **RH offset correction:** its description says what the correction does.
- **TimeSince (changes results):** a limit that is not given is open, so the largest or smallest
  value is no longer missed with `include_lim=False`.
- **Timestamp shift detection:** the FFT method works on hourly data, and the noon peak method on
  data with empty days.
- **Linear interpolation:** it is much faster on long records (10 years of 30-min data in 0.02 s
  instead of 15 s), with the same results.
- **Time-lag analysis:** a narrow histogram range keeps all bins with a warning instead of failing.
- **Histogram:** the `'uniques'` method gives the largest value its own bin.
- **Plots:** yearly cumulative, histogram and ridgeline plots handle infinite or missing values, and
  `has_twin`, `ScatterXY`, `CompoundExtremesPlot(legend=False)` and standalone diel cycle plots work
  as intended.
- **Heatmaps:** they work for data finer than one minute, and an orientation in `plot()` that differs
  from the one set at creation raises an error instead of mislabelling the axes.
- **Driver analysis plots:** titles go through `format_style=FormatStyle(...)` like in the other
  plots.
- **Bin fits:** `BinFitterCP.showplot` works without bins, and its bin points follow `bins_y_agg`.
- **Decoupling:** saving the plot works when an `ax` is passed.
- **No changes to inputs:** `remove_after_date`, `resample_to_monthly_agg_matrix` and
  `get_encoded_value_series` no longer modify their input.
- **QCF summary:** the period is no longer one day short.
- **Meteo screening, timestamps:** data already at the target resolution are no longer uploaded half
  a period early.
- **Meteo screening, mixed time resolutions:** coarse records are no longer counted several times
  in sums, missed by manual removal, wrongly tested or dropped.
- **Meteo screening, gaps:** records next to gaps in the timestamps are no longer dropped (almost
  half of the records were lost with 30 % missing).
- **Meteo screening, corrections:** corrections made before finalizing are kept, and corrections
  after finalizing no longer bring back removed records.
- **Meteo screening, finalize:** a second run with looser thresholds brings records back, the QCF
  accept thresholds take effect, and finalizing first raises a clear error.
- **Meteo screening, resampling:** `resample('1D')` works under pandas 3, a single result period
  works, records off the clock grid go into the right period, and a failed resample leaves all
  variables unchanged.
- **Meteo screening, manual removal and set to value:** removed records stay removed, unreadable
  dates raise an error, and grids with an odd number of seconds hit the right record.
- **Meteo screening, Hampel window:** `flag_outliers_hampel_test` defaults to 13 days instead of
  13 records.
- **Meteo screening, other fixes:** `fields` as a single string, repeated `addflag()` and finalize
  calls, LOF on fewer than 200 records, and missing tags uploaded as the text "nan".
- **Meteo screening, upload:** screening again no longer leaves older values at the period edges.
- **Database upload:** the delete before an upload no longer removes the variable for other sites, a
  failed write raises an error, empty data raise before anything is deleted, and missing `gain` and
  `offset` tags are written as 1.0 and 0.0.
- **Database download:** a variable stored with two tag sets no longer mixes old and new values.

GUI only:

- **Unsaved changes:** the app asks whether to save before it closes, opens another project,
  replaces the data or loads the example data.
- **Projects:** reopening a project returns the data exactly as saved, and a reset variable subset
  stays reset.
- **Flux post-processing chain:** the tab uses the coordinates from Project settings instead of fixed
  Swiss coordinates.
- **Stepwise screening:** Local SD with separate daytime and nighttime no longer fails, and steps
  that separate daytime and nighttime wait until a site is set.
- **Screening tabs:** corrections saved in a project are kept when it opens again.
- **Add to current data:** data with another time resolution are refused, and the time between two
  periods is filled with empty records.
- **New variables:** adding a variable with the name of an existing one asks before it replaces it.
- **Rename after delete:** renaming a variable to the name of a deleted one works.
- **Events:** events with the same name all mark their records.
- **Overview:** text columns no longer freeze the app, and every new numeric column is selected.
- **Plot tabs:** they keep their variables and settings when the data change, and *Update plot* no
  longer turns on without a change.
- **Select records by condition:** only numeric variables are offered as the condition.
- **Memory:** the first tab that loaded the machine-learning libraries is freed when it is closed.
- **Meteo screening (database):** day and night are classed correctly on 30-min data, and
  mixed-resolution downloads keep all records.

Examples:

- **VPD units:** several examples passed VPD in hPa where kPa was expected, or the other way round,
  which skewed their results.
- **Site coordinates:** the CH-LAE and CH-DAV examples and the chain notebook used coordinates of
  other sites.

## [0.91.2] - 2026-09-24

The ONEFlux partitioning ports now agree more closely with ONEFlux, and the desktop GUI is
faster.

### New features

- **Daytime partitioning (ONEFlux):** the new option `reject_alpha_at_start=True` applies a window
  check that ONEFlux intends but never runs. The default still matches ONEFlux output.
- **Plotting:** `HeatmapDateTime.plot(as_image=True)` draws the heatmap as an image, and
  `decimate_line` thins long lines for faster drawing.

### Changes

- **Faster plots:** `WaterfallPlot`, `ScatterXY`, `Cumulative`, `HistogramPlot`,
  `HeatmapDateTime` and legends on large datasets draw faster. `WaterfallPlot` bars are now in
  `ax.collections` instead of `ax.patches`.
- **Faster GUI:** the GUI starts faster, and only the visible tab updates when the data change.
  Projects, exports and several analysis tabs load and compute in the background. The Overview
  also fits smaller windows.
- **GUI from a script:** starting the GUI from your own script now needs a main guard, see the
  user manual.

### Packaging

- New releases are published to PyPI automatically.
- The source distribution no longer includes notebooks and images.

### Bugfixes

- **Daytime partitioning (ONEFlux):** results change and now match ONEFlux closely (annual GPP
  within 0.1% on CH-DAV 2016). Hourly data are handled correctly, and RECO and GPP are NaN where
  a gap-filled driver is missing.
- **Nighttime partitioning (ONEFlux):** results change and now match ONEFlux closely (RECO RMSE
  0.0003 µmol m⁻² s⁻¹ on CH-DAV 2016).
- **`DielCycle.plot`** no longer hides the x tick labels of other axes that share its x-axis.
  Extra keyword arguments now go to matplotlib instead of pandas.
- **`RandomUncertaintyPAS20.showplot_random_uncertainty`** no longer raises a `TypeError`.
- **`dv.events.overlay_events(axis='y')`** draws events above heatmap cells instead of hiding
  them below.

## [0.91.1] - 2026-09-19

### Bugfixes

A small release with bugfixes for meteo screening and a cleaner meteoscreening notebook
template.

### Bugfixes

- **Potential radiation correlation:** `StepwiseMeteoScreeningDb.analysis_potential_radiation_correlation()`
  failed with a `TypeError` about `showplot`. It works again and returns one correlation series
  per field, as documented (`diive/preprocessing/qaqc/meteoscreening.py`).
- **QCF report:** the flag distribution printed by `FlagQCF.report_qcf_series()` counted missing
  records as `QCF=2`, so its shares added up to more than 100%. It now counts measured records
  only (`diive/preprocessing/qaqc/qcf.py`).
- **Time resolutions report:** `StepwiseMeteoScreeningDb` printed the header *Found frequencies:*
  but not the list below it. The list is now shown. It also names any resolution group that is
  dropped from the screening (`diive/preprocessing/qaqc/meteoscreening.py`).
- **Notebook parameter names:** the meteoscreening notebook still used parameter names removed
  in v0.91.0 and failed when run. It now uses `separate_day_night` and the `AbsoluteLimits` limits
  `minval_daytime`, `maxval_daytime`, `minval_nighttime` and `maxval_nighttime`
  (`notebooks/DatabaseInfluxStepwiseMeteoScreening.ipynb`).

### Changes

- **Meteoscreening notebook template v11**
  (`notebooks/DatabaseInfluxStepwiseMeteoScreening.ipynb`):
    - Each outlier method now has three cells: a description, the test, and `mscr.addflag()`.
      You can re-run the test as often as needed. Only `addflag()` commits the flag.
    - The descriptions are shorter and general, with no site-specific advice. The
      `SHOW_PARAM_HELP` cells are removed. Each description names the class to pass to `help()`.
    - New notes: `interactive=True` opens a Bokeh plot in the browser, and outlier detection
      (and the QCF section) can be skipped when the data need no cleaning.
    - Smaller cleanups: the notebook uses `showplot_outlier_detection_cleaned()` and
      `dv.__version__`, and has fewer setup cells.

## [0.91.0] - 2026-08-20

### Highlights

- `diive` now features the first version of a new desktop application with a graphical user interface that can be
  used to quickly visualize and analyze flux data
- Several new and improved plotting functions, with harmonized parameter handling
- The API has been reorganized into ten namespaces to make it easier to find certain functions
- New and improved partitioning methods for NEE fluxes from eddy covariance
- Improved flux processing chain for eddy covariance fluxes
- New and improved outlier detection methods
- Many speed improvements and bug fixes
- Version 0.91.0 is the largest release so far, with 905 commits since v0.90.0, adding many new
  and improved features. It is an important milestone towards a 1.0 release, but it is still a
  work-in-progress

![diive](images/diive-gui_v0.91.0_20260820.png)

*The new desktop application, showing the Overview tab for ten years of half-hourly NEE at CH-DAV.*

### Important

- Raw high-frequency data processing has moved to the separate [dyco](https://github.com/holukas/dyco) package, because
  the focus on `diive` are averaged (e.g. half-hourly) data
- Method details and validation numbers are in the docstrings and in `examples/`.

### Breaking changes

- **Imports**: ten namespaces replace the flat namespace. Update all imports to `dv.outliers`,
  `dv.gapfilling`, `dv.flux`, `dv.analysis`, `dv.plotting`, `dv.times`, `dv.variables`,
  `dv.corrections`, `dv.qaqc`, `dv.events`.
- **Raw high-frequency tooling moved to [dyco](https://github.com/holukas/dyco)**:
    - `WindDoubleRotation`, `reynolds_decomposition`, `MaxCovariance`, `FluxDetectionLimit` and the
      PWB time-lag classes are no longer part of `dv.flux`.
    - The four `diive-tlag-*` commands are now `dyco-*`, leaving `diive-gui` as the only command
      diive installs.
    - `TimeLagAnalysis` remains in diive, because it reads EddyPro's `*_TLAG_ACTUAL` columns rather
      than raw data.
- **Plot styling**: the individual chrome keywords (`title`, `xlabel`, `ylabel`, `series_units`,
  `legend_loc`, `show_grid` and others) were removed from `plot()`. Pass
  `format_style=dv.plotting.FormatStyle(...)` instead, and use `.merged(**overrides)` to vary a
  single field. Colours, colormaps and colorbar arguments are unchanged.
- **Day/nighttime settings in outlier detection** are now the same across all methods:
    - The switch is `separate_day_night` everywhere.
    - One global value covers both periods, with optional `*_daytime` and `*_nighttime` overrides.
    - Removed: the `[day, night]` lists in `LocalSD` and `AbsoluteLimits`, the duplicate `n_sigma_dt`
      and `n_sigma_nt` in `Hampel`, and `zScoreDaytimeNighttime`, now
      `zScore(separate_day_night=True)`.
    - Defaults are unchanged, results do not move, and every removed name raises an error naming its
      replacement.
- **`AbsoluteLimitsDaytimeNighttime` and `LocalOutlierFactorDaytimeNighttime`** now separate daytime
  from nighttime data. Both were aliases for their base class and inherited a switch that defaults
  to off, so they ran on the whole series despite their name.
- **`combine_variables`** always works on the overlap of both variables, `keep_overlap_only` was
  removed. The old option substituted the operation's identity for a missing operand, so
  `NEE - RECO` returned `-RECO` wherever NEE was missing. Use `method='fillgaps'` to fill a gap on
  purpose.
- **Feature settings** moved out of the gap-filling classes into `FeatureEngineer`, which is built
  first and then passed to `RandomForestTS` or `XGBoostTS`.
- **MDS gap-filling flag** is now `method * 1000 + time_window`, with 0 for measured values,
  replacing the old levels 1 to 60. The ONEFlux quality codes 1, 2 and 3 are available in
  `.PREDICTIONS_QUALITY`, and `avg_min_n_vals` defaults to 2 instead of 5.
- **Self-heating correction (SCOP)** is no longer offered for latent heat. `flux_type` was removed
  from `ScopPhysics`, `ScopOptimizer` and `ScopApplicator`. Whether a open-path self-heating correction applies
  to LE is still unresolved in eddy covariance, and the removed code path was broken.
- Smaller ones: `DailyCorrelation` is a class instead of a function, `HeatmapXYZ` requires
  pre-aggregated input, plotting aliases use the `plot_` prefix, `make_level32_detector` returns
  `(data, sod)`, and `gapfill_storage_term` defaults to *True*. `FluxProcessingChain` still works
  but is superseded by `run_chain`; its `finalize_level*()` methods do nothing and warn.

#### Silent result changes

These changes affect numbers calculated with earlier versions.

- **`potrad`** now implements a faithful port of the ONEFlux routine behind FLUXNET's `SW_IN_POT`.
  The signature is unchanged, so existing calls run and return different values: 20 W m-2 RMSE
  against the previous version, annual sums 1.1% higher, and 2.3% of half-hours classified
  differently as daytime or nighttime. Everything that uses potential radiation moves with it: the
  flux processing chain, u\* detection, gap-filling, partitioning, meteoscreening and all
  day/nighttime outlier methods.
- **u\* filtering** rejects records with a missing u\* value, as ONEFlux does. These records were
  previously accepted, with turbulence unknown. How much data this removes depends on the gaps in
  the u\* record.
- **Outlier flags** are `NaN` for records without data, previously `0`. A flag reports a test
  result, and no test can run where there is no value. Code counting `(flag == 0)` will see
  different numbers. `FlagQCF` output is unchanged, so the flux processing chain is unaffected.
- **MDS gap-filling** is more accurate near the start and end of a record. Positions outside the
  search window were folded back onto the first or last record, so one value could enter an average
  hundreds of times. Repeated values carry no spread, so the reported uncertainty at both ends was
  too small by almost half. The window now stops at the edge; fills in the middle are unchanged.
- **`harmonic_analysis`** returned amplitudes about half their real size, because the window applied
  to the signal was never divided back out, and it also read the wrong frequency, so a tone sitting
  exactly on one returned zero. A test signal with amplitude 3.0 now returns 3.0 for all windows.
- **Seasonal-trend decomposition** works on gappy series. It previously returned all-`NaN`
  components if a single value was missing, which applies to most flux data. Anything built on
  `features_stl` changes as a result.
- **`Hampel`** no longer rejects flat stretches. Where more than half the values in a window are
  identical there is no spread to measure, and the filter flagged everything else as an outlier: one
  soil moisture record lost 19.4% of an era, 97'085 values, at any `n_sigma`. It also no longer
  compares values across a gap, which made the records flanking a gap look like spikes.
- **`ManualRemoval`** removes the full day for a date given without a time, previously only the
  midnight record.
- **`HexbinPlot`**: `mincnt` defaults to 1 and rejects 0, which previously passed empty cells to the
  reducer and drew them as measured zeros.
- Smaller ones: `harmonic_decompose` selects spectral peaks instead of the strongest bins,
  `StratifiedAnalysis` keeps records and z bins it previously dropped, and all numbers reported by
  `DriverAnalysis` change.

### New features

- **Desktop application** (`pip install 'diive[gui]'`, then `diive-gui`):
    - 67 tabs for plotting, outlier detection, corrections, gap-filling, a guided flux processing
      chain, NEE partitioning, uncertainty, analyses, an InfluxDB browser, per-variable metadata,
      event markers and portable `.diive` project folders.
    - The app calls the library, it does not reimplement it.
    - Every tab has a **Copy Python** button that writes out the Python code for the settings
      currently on screen, so an analysis set up by clicking can be continued as a script. The
      `*_to_code` functions behind it are part of the library and can be called directly.
    - Every colormap dropdown offers the same list. The plotting tabs keep their own per-plot
      colormap; the heatmaps other tabs draw as previews follow one app-wide setting in
      **Appearance**.
    - **Combine variables** got a colormap for its three heatmaps, and, for the difference, an
      option to mark the cells where both variables hold the identical value. The count is always
      stated, since exact equality of two measured values is rarer than it looks.
    - The optional `gui3d` extra adds two 3D surface tabs.
    - Manual: `diive/gui/MANUAL.md`. A standalone Windows application can be built from
      `packaging/`.
- **NEE partitioning into GPP and RECO**, four faithful ports, each validated against its reference
  implementation:
    - `NighttimePartitioningOneFlux` (`*_NT_OF`), `NighttimePartitioningReddyProc` (`*_NT_RP`),
      `DaytimePartitioningReddyProc` (`*_DT_RP`), `DaytimePartitioningOneFlux` (`*_DT_OF`).
    - Correlations against the original implementations are 0.999 to 0.9999 for RECO and GPP.
    - Output columns are tagged, so all four can be kept in one dataframe and compared.
    - Also available as `partition_nee_*` functions and as Level-4.2 of the flux processing chain.
    - Bootstrap uncertainty is not yet emitted.
    - Still need more testing before v1.0.
- **Composable flux processing chain**:
    - `run_chain(data, FluxConfig)` runs the standard pipeline, or one function per level
      (`run_level2`, `run_level31`, `run_level32`, `run_level33_*`, `run_level41_*`, `run_level42_*`)
      gives full control over each detector and flag.
    - Re-running a level resets the levels after it, so a chain cannot end up half stale.
    - u\* detection can now run inside the chain, and `add_driver` puts a variable where the
      gap-filling methods look for it.
- **u\* threshold detection**: `UstarMovingPointDetection` (moving-point method, Papale 2006),
  `UstarVekuriThresholdDetection` (quantile-based) and `UstarBootstrapThresholds` (per-year
  p16/p50/p84).
- **`SWINGapFillerXGBoost`** fills gaps in incoming shortwave radiation:
    - Nighttime gaps are set to zero, daytime gaps are modelled from potential radiation and
      timestamp features. Only the series and site coordinates are required.
    - Without a second radiation measurement every feature is a function of the timestamp, so the
      model reproduces a climatology and cannot know whether a gap was cloudy or clear. Passing a
      second sensor (pyranometer or PPFD) through `context_df` removes that limit: on the bundled
      example data it reduced the error on gaps from 138 to 26 W m-2.
- **`JointUncertaintyPAS20`** combines random uncertainty per record with the spread across u\*
  scenarios, a port of the ONEFlux routine.
- **New plots**: `WindRosePlot`, `WaterfallPlot`, `TreeRingPlot`, `ShiftedDistributionPlot`,
  `CompoundExtremesPlot`, `DateTimeSurface` (3D), and `TimeSeries.plot_rangetool()` for an
  interactive Bokeh plot.
- **New analyses**: `CompoundExtremes`, `GapStats`, `GrangerCausality`, `SeasonalTrendDecomposition`,
  `StratifiedAnalysis`, `DetectTimestampShifts`, `spectrogram`, `harmonic_analysis`, `rank_drivers`,
  `profile_dataframe`, `keep_records_where`. `DriverAnalysis` is included provisionally in
  `dv.analysis.experimental` and emits an `ExperimentalWarning`.
- **Events** (`dv.events`): `Event`, `event_to_flag` and `overlay_events` turn dated notes, such as a
  sensor change or a management operation, into 0/1 columns and plot overlays.
- **Per-variable metadata and projects**: tags, description and provenance for each variable
  (`diive.core.metadata`), and the `.diive` project format (`diive.core.io.project`) to save and
  reload a full working state.
- **InfluxDB engine `InfluxIO`** (`pip install 'diive[db]'` or `uv sync --group db`) for download,
  upload, delete and schema browsing, replacing the external `dbc-influxdb` dependency.
  `influxdb-client` is imported lazily.
- **`resample_series_to_freq`** generalizes `resample_series_to_30MIN` to any time resolution.

- **Reporting for the flux processing chain** (`diive.flux.fluxprocessingchain`): ten functions
  over a finished chain, each taking the `FluxLevelData` container —
  `report_gapfilling_variables`, `report_gapfilling_model_scores`, `report_traintest_model_scores`,
  `report_traintest_details`, `report_gapfilling_feature_importances`,
  `report_gapfilling_poolyears`, `gapfilled_variables`, `plot_gapfilled_cumulative`,
  `plot_feature_ranks_per_year` and `plot_mds_gapfilling_qualities`. A method that does not produce
  a given result (MDS has no train/test split, no year pools and no SHAP importances) is reported
  as unavailable instead of raising. `FluxLevelData` gained `nongapfilled_cols()`, the counterpart
  of `gapfilled_cols()`, and `merged_df()`, which returns the input data together with every column
  the chain added.

### Changes

- **MDS gap-filling is now a faithful ONEFlux port**: the 6-stage expanding-window cascade, the
  `>=2` sample acceptance, N-1 standard deviation and the ONEFlux SWIN tolerance. Filled values
  agree with native ONEFlux to r ~ 0.9997. The similarity search is shared with random uncertainty
  through `diive.gapfilling.similarity`, so there is one implementation instead of two. It also runs
  4x faster, bit-identical to before.
- **`RandomUncertaintyPAS20`** was aligned to the ONEFlux C reference (methods 1 and 2), runs ~35x
  faster with bit-identical output, and takes `vpd_in_kpa=True`.
- **`UstarMovingPointDetection`** was rewritten for ONEFlux parity (calendar-quarter seasons,
  tie-aware class boundaries, the one-big-season fallback) and runs ~8x faster.
- **`import diive` is faster**, 2.35 s to 0.96 s. The ten namespaces load on first attribute access,
  so a script that only reads a parquet file no longer imports scikit-learn, XGBoost, SHAP and
  statsmodels. All documented import paths behave as before.
- **Feature importances** are calculated from a capped subsample (`shap_max_rows`, 10'000 rows for
  `SWINGapFillerXGBoost`, all rows elsewhere). Mean importance converges long before the full
  record: on 10 years of half-hourly data the subsample reproduced the ranking exactly, with values
  within 2%. Predictions and scores use the full record.
- **`FeatureEngineer`** can be used on its own as an 8-stage pipeline. All gap-filling classes expose
  `.results`, the machine learning classes have `plot_feature_importances()`, and `verbose>=2` prints
  a full report during the run.
- `OptimizeParamsRFTS` was generalized to `OptimizeParamsTS` for any scikit-learn compatible
  regressor.
- Heatmaps and `HexbinPlot` follow the two-phase pattern (data in `__init__`, styling in `plot()`),
  and `.run()` / `.result` behave the same across the outlier, gap-filling and analysis classes.
- Console output was migrated to Rich and now renders correctly in Jupyter.
- The nighttime threshold was standardized to 20 W m-2 (was 50).
- `shap` was raised to `>=0.50.0` and the XGBoost `base_score` monkey-patch removed.

### Removed and renamed

- Removed:
    - `UstarDetectionMPT`, which never stored the threshold it found. `UstarMovingPointDetection`
      implements the same algorithm.
    - `quality_weighted_decompose` and the STL weighting arguments, which never weighted anything.
    - `reconstruct_harmonics`, `periodogram`, `fft_decompose` and `multi_scale_harmonics`, which had
      no callers.
    - `potrad_eot`, with no replacement.
    - The `'iterations'` key from the `stl_decompose` result, which reported a shape, not a count.
- Renamed:
    - `remove_radiation_zero_offset` to `remove_nighttime_zero_offset`, since it suits any variable
      that reads zero at night. New optional parameter `clamp_negatives=True`.
    - `FCT_UNSC_gfRF` to `FCT_UNSC_gfXG` in the `ScopPhysics` results, since the gap-filling is done
      with XGBoost. `ScopApplicator` now exposes its input as `FCT_UNSC`, because it gap-fills
      nothing.
    - `histogram_startbin` / `histogram_endbin` to `histogram_start_seconds` /
      `histogram_end_seconds` in `TimeLagAnalysis`, since the values are seconds, never bin indices.
    - `nighttimetime_accept_qcf_below` to `nighttime_accept_qcf_below`.
    - The `level41_methods()` keys to `'rf'` and `'xgb'`.
- A `.diive` project file saved with an earlier version still loads, the renames are handled when the
  project is read.

### Bugfixes

- **`Hampel`** ignored `n_sigma` in daytime/nighttime mode: the per-period parameters defaulted to
  the literal `5.5` instead of `None`, so the fallback to the global value never ran.
- **Ridgeline plots** failed with `unhashable type: 'numpy.ndarray'` whenever their colours came from
  a colormap.
- **`StepwiseMeteoScreeningDb`** failed on any variable whose logger changed sampling rate partway
  through the record, on an invalid pandas frequency string built from float seconds.
- **`verbose=True` printed no statistics** in `Hampel`, `zScore`, `LocalSD`, `LocalOutlierFactor` and
  `AbsoluteLimits`. The "Total found outliers" lines went through `detail()`, which only prints at
  `VERBOSE_DEBUG`, so the one number requested was never shown.
- **Console reports crashed on a redirected Windows stdout**, because `FlagQCF.report_qcf_flags()`
  printed box-drawing characters that cp1252 cannot encode.
- **A falsy `idstr` leaked the text "None" into column names**, producing names such as
  `FLAGNone_FC_QCF`.
- **Three corrections renamed the caller's Series**: `setto_threshold`,
  `set_exact_values_to_missing` and `remove_relativehumidity_offset` set `series.name` on the
  parameter itself, so the caller's own object came back named `"input_data"`.
- Further fixes: `import diive` no longer forces the matplotlib `Agg` backend, `sstats` handles empty
  and all-`NaN` series, `lagged_variants` no longer silently produces no lags for a single-column
  dataframe, `default_format` no longer writes the string "False" into axis labels, cumulative random
  uncertainty is no longer poisoned by a single `NaN`, and `TrimLow` no longer requires coordinates
  when no day/night split is used.

### Notebooks

- Added `DatabaseInfluxDownloadSpecificVars`, `DatabaseInfluxDownloadAllVarsOfMeasurements`,
  `DatabaseInfluxStepwiseMeteoScreening` and `DatabaseInfluxDeleteData` for working with the InfluxDB
  database.
- `FluxProcessingChain` was rewritten for the composable per-level API. It runs on the bundled
  example data and covers L2 to L4.1 with all three gap-filling methods, the model reports, the
  result plots and the export.
- 21 older notebooks were archived, their content was migrated to `examples/`.

### Examples

- 113 examples in 10 folders, in Sphinx Gallery format, with new examples for the flux processing
  chain, all four partitioning methods, u\* detection, SW_IN gap-filling, compound extremes, gap
  statistics, events and file I/O.
- `examples/CATALOG.md` lists all of them.

### Documentation

- Sphinx documentation on [Read the Docs](https://diive.readthedocs.io/), built as HTML, PDF and
  EPUB.
- The API reference documents the ten namespaces, including members inherited from shared base
  classes, so `run()`, `fillgaps()` and the score attributes appear on the gap-filling pages.
- The example gallery is generated from `examples/` with Sphinx Gallery: one page per example, one
  index per category, and `docs/examples.rst` as the landing page.
- The gallery is executed during the build, including on Read the Docs, so each example page carries
  its figures at full size and the console output it produced. Thumbnails are generated from those
  figures, not committed. 32 examples produce no figure: the data, times, io and qaqc ones compute
  and print, and the two Bokeh ones build interactive plots outside matplotlib. Those fall back to
  the diive logo via `default_thumb_file`. A full build takes about 7.5 minutes.
- Gallery headers are `README.rst`. Sphinx Gallery copies a header file verbatim into the
  `index.rst` it generates and does not convert Markdown.
- `docs/conf.py` reads the version from `diive.__version__` and the copyright year from the clock.

### Environment

- Switched from poetry to `uv` for dependency management.
- Python 3.12 and 3.13 are supported.

### Unittests

- 1070/1070 unittests ran successfully (859 subtests).

## [0.90.0] - 2026-01-13

**Feature Highlights and Logic Changes**

### Time Series and Date Handling

* **Vectorize timestamps**:
    * Renamed function `include_timestamp_as_cols` to `vectorize_timestamps`.
    * The function now supports generating sine/cosine variants for cyclical timestamp attributes (e.g., DOY) (18).
    * Added new notebook `VectorizeTimestamps` (17).
    * Added new unit test `test_vectorize_timestamps` (30).
    * The same function is used as parameter `vectorize_timestamps` in machine learning approaches to include timestamp
      attributes in feature vectors, i.e., timestamp info is converted to columns. Notebooks and unit tests that use
      XGBoost or random forest were updated (if necessary) and re-run accordingly (31)(32)(33)(34)(35)(36).
* **Insert season**: Refactored `insert_season` for better performance (11).

### Outlier Detection

* `LocalSD`:
    * Added an option to `LocalSD` to run the outlier filter separately for daytime and nighttime
      periods (13).
    * Updated `FluxProcessingChain` (15) and `StepwiseMeteoScreeningFromDatabase` (16) notebooks, as well as relevant
      unit tests (14), to support the new `LocalSD` functionality.
* `HampelDaytimeNighttime`:
    * Refactored `HampelDaytimeNighttime` outlier removal method, it now runs 100x faster.
    * Also added parameter `use_differencing` to calculate outliers from the double-differenced time series instead of
      the original data (23).
    * Also added parameter `separate_day_night` to run the filter without the separation into daytime/nighttime data.
    * The original Hampel class is therefore now implemented here and was removed (24).
    * Updated notebook accordingly (37).
    * Also added unit test for double-difference option (25).
    * Also added unit test for basic Hampel filtering (26).
    * Removed old Hampel test case (27).
    * Removed old notebook for Hampel filtering.
    * The filter was also implemented in step-wise outlier detection (28), flux processing chain (Level-3.2) (29) and in
      meteoscreening from database (38).
* All outlier detection classes: Harmonized the creation of daytime/nighttime flags across all outlier detection
  methods (12).
* `StepwiseOutlierDetection`:
    * Fixed `flag_outliers_hampel_test`: the `n_sigma_daytime`/`n_sigma_nighttime` parameters defaulted to the literal
      `5.5` instead of `None`, which shadowed the global `n_sigma` so changing it alone had no effect in
      daytime/nighttime mode. They now default to `None` and fall back to `n_sigma`, matching the `Hampel` class.
    * Added the missing `flag_missingvals_test()` method (it was documented in the class but not implemented).
    * Added the `output_middle_timestamp` parameter (default `True`, unchanged behaviour). Set it to `False` to keep the
      input timestamp convention (e.g. `TIMESTAMP_END`) instead of shifting to the middle of the averaging period, so
      the
      resulting flags align to an existing dataframe on merge.
    * Fixed the `last_flag` property guard, which never raised when no test had been run yet.
    * Extended the example to show how to calculate the overall quality flag (`QCF`) from the accumulated test flags.

### Eddy Covariance and Flux Processing

* **Flux detection limit**:
    * Refactored `FluxDetectionLimit`.
    * **Important**: The logic for time lags has been inverted to be more intuitive; a positive time lag now means the
      lagged variable (e.g., a gas) lags *behind* the reference variable (turbulent vertical wind) (9).
    * **Performance Boost**: Maximum covariance for high-res data is now calculated using the [polars](https://pola.rs/)
      library. ~3x speed improvements on half-hourly 10Hz data, depending on CPU (4).
    * Added new notebook `FluxDetectionLimit` (8)
    * Added unit test (10)
* **Self-heating correction for fluxes from open-path IRGAs (SCOP)**:
    * Added classes in `selfheating.py` for the correction of the self-heating effect in open-path infrared gas
      analyzers, based on parallel measurements from an (en)closed-path IRGA (40).
    * Generally, the SCOP code implements a physics-based correction to remove spurious flux biases caused by instrument
      surface heating observed for eddy covariance fluxes from open-path infrared gas analyzers. It calculates an
      unscaled correction term based on environmental drivers like air temperature and wind speed, optimizes it using
      parallel enclosed-path reference data through bootstrapping, and applies the final scaled correction to produce
      corrected gas flux measurements.
    * There are several classes: `ScopPhysics` implements the physical modeling of instrument self-heating for open-path
      IRGAs,`ScopOptimizer` optimizes scaling factors for the self-heating correction using parallel enclosed-path
      reference data and statistical minimization, and `ScopApplicator` applies the optimized scaling factors to
      open-path flux data. These three classes are designed to be used in a pipeline, see notebook examples.
    * Added 2 notebooks:
        * `SelfHeatingCorrectionNEE_1_CreateScalingFactorsTable` shows how the table of scaling factors is created and
          applied during a time period of parallel measurements (41).
        * `SelfHeatingCorrectionNEE_2_ApplyScalingFactors` shows how a previously created scaling factors table is
          applied to open-path flux data outside the time period of parallel measurements (42).
* Update notebook `FluxProcessingChain` (15)
* Added option to set storage to zero when applying storage correction in Level-3.1. If *True*, sets the storage term to
  zero, in which case the storage data in the dataframe is ignored. Normally not needed, but can be useful during
  testing or when developing a correction method for FC (the CO2 flux not corrected for storage) but still needing
  outlier-removed values from the FluxProcessingChain. (22)

### Physics and Variable Conversions

* **New Function**: Added functionality to calculate air temperature derived from sonic temperature (5). Added
  `Calculate_air_temp_from_sonic_temp` notebook (7) and associated unit tests (6).
* Added new function `potrad_eot` for an alternative to `potrad` to calculate potential radiation. Takes into account
  the equation of time. (19)
* Added new function to calculate `aerodynamic_resistance` (21)
* Added new function to calculate `dry_air_density` (20)

### System and Visualization Improvements

#### Visualization

* **Heatmaps**: Added `cb_extend` parameter to allow colorbar extensions in heatmap plots (3).
* **Bugfix**: Fixed an issue with incorrect parameter naming for min/max ticks (1).

#### Quality Control and System

* **Thresholds**: Increased the percentage threshold required for a time resolution to be considered valid to 0.2% (2).
* **Environment**: Updated all packages to the newest possible versions.
* **Testing**: Currently, 71/71 unit tests are passing successfully.

### Experimental

* I am testing a method to detect potential time shifts in time series data using FFT. The `execute_phase_shift_fft`
  function detects time-series drift by using a targeted Discrete Fourier Transform to compare the phase angle of the
  24-hour diurnal cycle in measured radiation against theoretical potential radiation. It quantifies these timing errors
  and generates a visualization to analyze the distribution and seasonal patterns of the detected shifts.Looks promising
  so far, but not fully tested.(39)

### References

* (1) `diive.pkgs.preprocessing.qaqc.meteoscreening.StepwiseMeteoScreeningDb.showplot_resampled`
* (2) `diive.pkgs.preprocessing.qaqc.meteoscreening.StepwiseMeteoScreeningDb._validate_n_grouprecords`
* (3) `diive.core.plotting.heatmap_base.py`
* (4) `diive.pkgs.flux.hires.lag.MaxCovariance._find_max_cov_peak`
* (5) `diive.pkgs.createvar.conversions.air_temp_from_sonic_temp`
* (6) `tests.test_createvar.TestCreateVar.test_air_temp_from_sonic_temp`
* (7) `notebooks/CalculateVariable/Calculate_air_temp_from_sonic_temp.ipynb`
* (8) `notebooks/CalculateVariable/FluxDetectionLimit/FluxDetectionLimit.ipynb`
* (9) `diive.pkgs.flux.hires.fluxdetectionlimit.FluxDetectionLimit`
* (10) `tests.test_echires.TestEcHires`
* (11) `diive.core.times.times.insert_season`
* (12) `diive.pkgs.preprocessing.outlier_detection.common.create_daytime_nighttime_flags`
* (13) `diive.pkgs.preprocessing.outlier_detection.localsd.LocalSD`
* (14) `tests.test_outlierdetection.TestOutlierDetection.test_localsd_daytime_nighttime`
* (15) `notebooks/FluxProcessingChain/FluxProcessingChain.ipynb`
* (16) `notebooks/MeteoScreening/StepwiseMeteoScreeningFromDatabase.ipynb`
* (17) `notebooks/TimeFunctions/VectorizeTimestamps.ipynb`
* (18) `diive.core.times.times.vectorize_timestamps`
* (19) `diive.pkgs.createvar.potentialradiation.potrad_eot`
* (20) `diive.pkgs.createvar.air.dry_air_density`
* (21) `diive.pkgs.createvar.air.aerodynamic_resistance`
* (22) `diive.pkgs.fluxprocessingchain.level31_storagecorrection.FluxStorageCorrectionSinglePointEddyPro`
* (23) `diive.pkgs.preprocessing.outlier_detection.hampel.HampelDaytimeNighttime`
* (24) `diive.pkgs.preprocessing.outlier_detection.hampel.Hampel`
* (25) `tests.test_outlierdetection.TestOutlierDetection.test_hampel_filter_daytime_nighttime_doublediff`
* (26) `tests.test_outlierdetection.TestOutlierDetection.test_hampel_filter_basic`
* (27) `tests.test_outlierdetection.TestOutlierDetection.test_hampel_filter`
* (28)
  `diive.pkgs.preprocessing.outlier_detection.stepwiseoutlierdetection.StepwiseOutlierDetection.flag_outliers_hampel_dtnt_test`
* (29) `diive.pkgs.fluxprocessingchain.fluxprocessingchain.FluxProcessingChain.level32_flag_outliers_hampel_dtnt_test`
* (30) `tests.test_time.TestTime.test_vectorize_with_default_parameters`
* (31) `notebooks/GapFilling/LongTermRandomForestGapFilling.ipynb`
* (32) `notebooks/GapFilling/QuickRandomForestGapFilling.ipynb`
* (33) `notebooks/GapFilling/RandomForestGapFilling.ipynb`
* (34) `notebooks/GapFilling/RandomForestParamOptimization.ipynb`
* (35) `notebooks/GapFilling/XGBoostGapFillingExtensive.ipynb`
* (36) `notebooks/GapFilling/XGBoostGapFillingMinimal.ipynb`
* (37) `notebooks/OutlierDetection/HampelDaytimeNighttime.ipynb`
* (38) `diive.pkgs.preprocessing.qaqc.meteoscreening.StepwiseMeteoScreeningDb.flag_outliers_abslim_dtnt_test`
* (39) `diive.pkgs.preprocessing.qaqc.experimental_indev.detect_timestamp_shifts.execute_phase_shift_fft`
* (40) `diive/pkgs/flux/selfheating.py`
* (41)
  `notebooks/FluxProcessingChain/self-heating_correction/SelfHeatingCorrectionNEE_1_CreateScalingFactorsTable.ipynb`
* (42) `notebooks/FluxProcessingChain/self-heating_correction/SelfHeatingCorrectionNEE_2_ApplyScalingFactorsTable.ipynb`

## [0.89.0] - 2025-07-23

Version 0.89.0 introduces a new `GridAggregator` class for 2D data aggregation with support for quantile,
equal-width, and custom binning methods, along with comprehensive documentation improvements and major dependency
updates including shapiq integration for enhanced analysis capabilities.

See the [notebook](https://github.com/holukas/diive/blob/main/notebooks/Analyses/GridAggregator.ipynb) for example
usage.

### Added

- New `GridAggregator` class for 2D grid data aggregation (`diive/pkgs/analyses/gridaggregator.py`)
    - Supports quantile, equal-width, and custom binning methods
    - Flexible aggregation functions
    - Comprehensive input validation and error handling
    - Added unit tests covering core functionality
    - Added example notebook:
        - `notebooks/Examples/GridAggregator.ipynb` - demonstrates 2D data aggregation and binning

### Enhanced

- Improved documentation across modules
    - Added detailed docstrings for methods and classes
    - Updated example notebooks for better clarity
    - Streamlined notebook structure in Overview

### Dependencies

- Updated multiple Python dependencies to their latest versions
- Added new dependencies:
    - shapiq (>=1.3.1,<2.0.0)
    - galois
    - networkx
    - sparse-transform

### Unittests

- Added unittests for `dv.heatmap_xyz`
- 66/66 unittests ran successfully

## [0.88.0] - 2025-07-18

![plotHeatmapYearMonthMaxTA_diive_v0.88.0](images/plotHeatmapYearMonthMaxTA_diive_v0.88.0.png)
*Heatmaps can now be plotted in horizontal orientation by setting the parameter `ax_orientation='horizontal'`. This
example plot shows the monthly maximum air temperature.*

### Changes

#### Heatmap updates

- There are several improvements for heatmap visualizations:
    - More consistent heatmap creation: The `.heatmapdatetime()`, `.heatmapyearmonth()` and `.heatmapxyz()` functions
      now offer a more unified experience for generating heatmaps.
    - Flexible orientation: heatmaps can now be displayed vertically or horizontally using the new parameter
      `ax_orientation`.
    - The rank plot introduced in the previous version can now be created using the parameter `ranks=True` when using
      `.heatmapyearmonth()`.

Fyi, `.heatmapdatetime()` is an alias for the `diive.core.plotting.heatmap_datetime.HeatmapDateTime` class,
`.heatmapyearmonth()` is an alias for `diive.core.plotting.heatmap_datetime.HeatmapYearMonth`, `.heatmapxyz()` is an
alias for `diive.core.plotting.heatmap_xyz.HeatmapXYZ`. All of these classes use
`diive.core.plotting.heatmap_base.HeatmapBase` or `diive.core.plotting.heatmap_base.HeatmapBaseXYZ` as base class for
their core functionality.

### Notebooks

- Updated notebook for `QuantileGridAggregator` (formerly `CalculateZaggregatesInQuantileClassesOfXY`)
- Updated notebook for `HeatmapDateTime`
- Updated notebook for `HeatmapYearMonth`

### Unittests

- Updated test case for `tests.test_analyses.TestAnalyses.test_quantilegridaggregator`
- 56/56 unittests ran successfully

## [0.87.1] - 2025-06-12

### New features

- Added new function `.set_exact_values_to_missing()` to set specific values in a time series to missing values (
  `diive.pkgs.preprocessing.corrections.setto_missing.set_exact_values_to_missing`)

### Additions

- Added parameters when plotting diel cycles:
    - Added parameter `show_xticklabels` for showing grid
    - Added parameter `show_xlabel` for showing x-ticklabels
    - Added parameter `show_legend` for showing legend
    - (`diive.core.plotting.dielcycle.DielCycle.plot`)
- Similarly, added more params for plotting cumulatives (`diive.core.plotting.cumulative.Cumulative`)

### Changes

- In `.quickplot()`, other rows now use the same scaling for x-axis as the plot in the first row (
  `diive.core.plotting.plotfuncs.quickplot`)
- Scaling of the y-axis is now slightly extended (by 5%) when plotting cumulatives (
  `diive.core.plotting.cumulative.Cumulative`)

### Notebooks

- Updated `StepwiseMeteoScreeningFromDatabase.ipynb`, added new correction `.set_exact_values_to_missing()`

### Unittests

- Added test case for `.set_exact_values_to_missing()` (`tests.test_corrections.TestCorrections.test_settomissing`)
- 56/56 unittests ran successfully

## [0.87.0] - 2025-05-17

### Heatmap rank plot

`diive` can now create heatmap rank plots.

![plotHeatmapYearMonthRank_diive_v0.87.0.png](images/plotHeatmapYearMonthRank_diive_v0.87.0.png)

*Example heatmap rank plot for air temperatures. This heatmap displays the rank of average monthly air temperatures
compared across different years. For instance, May 2022 had the highest average temperature among all Mays on record (
rank 1), as did October 2022 for Octobers. Conversely, January 2019 recorded the lowest average temperature for January
within the 26-year period shown.*

Heatmap rank plots display the relative ranking of monthly aggregated values across multiple years. Essentially, it
shows how each month's overall value compares to the same month in other years. By default, the plot ranks the monthly
mean (average) of the selected variable.

Other aggregation methods commonly used in the `pandas` library are possible, such as `median`, `min`, `max` and `std`,
among others.

Basic example:

```
import diive as dv
hm = dv.heatmapyearmonth(ranks=True, ...)  # Use parameter  
hm.plot()  # Generate basic plot
```

See the notebook here for more examples:
`notebooks/Plotting/HeatmapYearMonth.ipynb`

### New features

- Now deprecated: ~~Added new class `.heatmapyearmonth_ranks()` to plot monthly ranks of an aggregated value across
  years (`diive.core.plotting.heatmap_datetime.HeatmapYearMonthRanks`)~~ Use `.heatmapyearmonth(ranks=True, ...)`
  instead
- Added new function `.resample_to_monthly_agg_matrix()` to calculate a matrix of monthly aggregates across years (
  `diive.core.times.resampling.resample_to_monthly_agg_matrix`)
- Added new function `.transform_yearmonth_matrix_to_longform()` to convert monthly aggregation matrix to long-form time
  series (`diive.core.dfun.frames.transform_yearmonth_matrix_to_longform`)
- Added new function to calculate ET (evapotranspiration in mm h-1) from LE (latent heat flux in W m-2). (
  `diive.pkgs.createvar.conversions.et_from_le`)
- Added new function to calculate latent heat of vaporization. Originally needed for calculating ET from LE. (
  `diive.pkgs.createvar.conversions.latent_heat_of_vaporization`)

### Additions

- Heatmap plotting:
    - Heatmaps can now show the z-value for each rectangle in the plot, using the parameters `show_values` and
      `show_values_n_dec_places`. This makes more sense for data that are plotted month vs. year than for e.g.
      half-hourly data.
    - Simplified API to call heatmap plots: after `import diive as dv`, the heatmaps can now be called via
      `dv.heatmapyearmonth()` and `dv.heatmapdatetime()`.
- `SortingBinsMethod`:
    - The counts per bin are now also part of the bin stats
    - Sometimes the required number of bins cannot be generated, in this case the stats for the respective bin are now
      skipped and the bin is missing from the output (`.calcbins`)
    - All parameters were renamed to better reflect what is going on
    - (`diive.pkgs.analysis.decoupling.SortingBinsMethod`)
    - Added `agg` parameter to define aggregation method used in binning the data
    - Renamed and reworked `conversion` paramater, now allows conversion to z-scores in addition to percentiles
- Added new filetype `FLUXNET-FULLSET-HR-CSV-60MIN` for reading FLUXNET files with 60MIN time resolution

### Notebooks

- Added new notebook for calculating a monthly aggregation matrix (`notebooks/Resampling/ResamplingMonthlyMatrix.ipynb`)
- Updated notebook `HeatmapDateTime`
- Updated notebook `HeatmapYearMonth`
- Changed name of notebook `ridgeline` to camel-case `RidgeLine`

### Unittests

- Added test case for `.et_from_le()` (`tests.test_createvar.TestCreateVar.test_conversion_et_from_le`)
- Added test case for `.resample_to_monthly_agg_matrix()`, this test also includes the transformation to long-form time
  series using `.transform_yearmonth_matrix_to_longform()` (
  `tests.test_resampling.TestResampling.test_resample_to_monthly_agg_matrix`)
- 55/55 unittests ran successfully

### Environment

- `diive` is now using Python version `3.11` upwards
- Updated environment, poetry `pyproject.toml` file now has the currently used structure

## [0.86.0] - 2025-03-20

### New features

### Ridgeline plot

`diive` can now create ridgeline plots.

![plotRidgeLinePlot_diive_v0.86.0.png](images/plotRidgeLinePlot_diive_v0.86.0.png)

The ridgeline plot visualizes the distribution of a quantitative variable by stacking overlapping density plots,
creating a "ridged" landscape. I think this is quite pleasing to look at. With the implementation in `diive`, it
facilitates the comparison of distributional shapes and changes of time series data across weeks, months and years.
Ridgeline plots are quite space-efficient and hopefully visually intuitive for revealing patterns and trends in data.

This is also the first function that uses a simplified API. After importing `diive`, the plot can simply be accessed via
`.ridgeline()`. This is a shortcut to access the class `RidgeLinePlot` that is otherwise deeply buried in the code
here: `diive.core.plotting.ridgeline.RidgeLinePlot`. In the future, other classes and functions will also be
accessible via similar shortforms.

Basic example:

```
import diive as dv
rp = dv.ridgeline(series=series)  # Initialize instance, series is a pandas Series
rp.plot()  # Generate basic plot
```

See the notebook here for more examples:
`notebooks/Plotting/RidgeLine.ipynb`

### Additions

- Additions to the flux processing chain:
    - Added two methods to get details about training and testing when using machine-learning models in the flux
      processing chain: `.report_traintest_model_scores()` and `.report_traintest_details()`
    - Added parameter `setflag_timeperiod` to set the flag for the SSITC to another value during certain time periods,
      for example when a time period needs stricter filtering (e.g. due to issues with the sonic anemometer). In this
      case the parameter can be used to set all values where flag=1 (medium quality data) to flag=2 (bad data).
        - Example from docstring:```
      Set flag 1 to value 2 between '2022-05-01' and '2023-09-30', and between 
      '2024-04-02' and '2024-04-19' (dates inclusive): 
      setflag_timeperiod={2: [ [1, '2022-05-01', '2023-09-30'], [1, '2024-04-02', '2024-04-19'] ]}
      ``` (`diive.pkgs.preprocessing.qaqc.eddyproflags.flag_ssitc_eddypro_test`)
    - Added params to export some gap-filling results (e.g. model scores) to csv files (e.g.,
      `.report_gapfilling_model_scores(outpath=...)`)
    - (`diive.pkgs.fluxprocessingchain.fluxprocessingchain.FluxProcessingChain`)
- Added check if time series has a name when plotting heatmaps. If time series does not have a name, it is automatically
  assigned the name `data`. Implemented in class `HeatmapBase` that is used by all heatmap plotters. (
  `diive.core.plotting.heatmap_base.HeatmapBase`)
- Added new filetype for 60MIN EddyPro output (`diive/configs/filetypes/EDDYPRO-FLUXNET-CSV-60MIN.yml`)

### Notebooks

- Added notebook for ridgeline plot (`notebooks/Plotting/ridgeline.ipynb`)

### Bugfixes

- Fixed bug where the flux processing chain would crash when a variable with the same name as one of the automatically
  generated variables was already present in the input data. For example, the potential radiation `SW_IN_POT` is
  generated when the flux processing chain starts and then it is added also to the input data. If the input data already
  has a variable with the same name, the processing chain would crash. Now, the automatically generated `SW_IN_POT` is
  given priority, which means the variable in the input data is overwritten. (
  `diive.pkgs.fluxprocessingchain.fluxprocessingchain.FluxProcessingChain`)

### Environment

- Updated packages

### Unittests

- 53/53 unittests ran successfully

## [0.85.7] - 2025-02-26

### New features

- Added class for formatting meteo data for upload to FLUXNET (`diive.pkgs.formats.meteo.FormatMeteoForFluxnetUpload`)

### Notebooks

- Added new notebook `notebooks/Formats/FormatMeteoForFluxnetUpload.ipynb`

## [0.85.6] - 2025-02-25

### New features

- Added class to format meteo data as input file for EddyPro flux calcs (
  `diive.pkgs.formats.meteo.FormatMeteoForEddyProFluxProcessing`)

### Changes

- Updated formatting for FLUXNET upload (`diive.pkgs.formats.fluxnet.FormatEddyProFluxnetFileForUpload`)
- `HeatmapYearMonth` plot now shows every year on y-axis (`diive.core.plotting.heatmap_datetime.HeatmapYearMonth`)
- Improved check for excluded columns when creating lagged variants (
  `diive.pkgs.createvar.laggedvariants.lagged_variants`)
- More text output when reducting features (`diive.core.ml.common.MlRegressorGapFillingBase.reduce_features`)
- Fixed colorwheel running out of colors when plotting feature ranks (
  `diive.pkgs.gapfilling.longterm.LongTermGapFillingBase.showplot_feature_ranks_per_year`)
- Less text output when filling storage term (
  `diive.pkgs.fluxprocessingchain.level31_storagecorrection.FluxStorageCorrectionSinglePointEddyPro._gapfill_storage_term`)
- Smaller fixes

### Notebooks

- Added new notebook `notebooks/Formats/FormatMeteoForEddyProFluxProcessing.ipynb`
- Updated notebook `notebooks/Formats/notebooks/Formats/FormatEddyProFluxnetFileForUpload.ipynb`

## [0.85.5] - 2025-02-03

### Updates to MDS gap-filling

The community-standard MDS gap-filling method for eddy covariance ecosystem fluxes (e.g., CO2 flux) is now integrated
into the `FluxProcessingChain`. MDS is used during gap-filling in flux Level-4.1.

- **Example notebook** using MDS as part of the flux processing chain where it is used together with random
  forest: [Flux Processing Chain](/notebooks/FluxProcessingChain/FluxProcessingChain.ipynb)
- **Example notebook** using MDS as stand alone class
  `FluxMDS`: [MDS gap-filling of ecosystem fluxes](/notebooks/GapFilling/FluxMDSGapFilling.ipynb)

The `diive` implementation of the MDS gap-filling method adheres to the descriptions in Reichstein et al. (2005) and
Vekuri et al. (2023), similar to the standard gap-filling procedures used by FLUXNET, ICOS, ReddyProc, and other similar
platforms. This method fills gaps by substituting missing flux values with average flux values observed under comparable
meteorological conditions.

![diive](images/plotMDS_diive_v0.85.5.png)

#### Background: different flux levels

- The class `FluxProcessingChain` in `diive` follows the flux processing steps as shown in
  the [Flux Processing Chain](https://www.swissfluxnet.ethz.ch/index.php/data/ecosystem-fluxes/flux-processing-chain/)
  outlined by [Swiss FluxNet](https://www.swissfluxnet.ethz.ch/).
-
- The flux processing chain uses different levels for different steps in the chain:
    - Level-0: preliminary flux calculations, e.g. during the year,
      using [EddyPro](https://www.licor.com/products/eddy-covariance/eddypro)
    - Level-1: final flux calculations, e.g. for complete year,
      using [EddyPro](https://www.licor.com/products/eddy-covariance/eddypro)
    - Level-2: quality flag expansion (flagging)
    - Level-3.1: storage correction (using one point measurement only, from profile not included by default)
    - Level-3.2: outlier removal (flagging)
    - Level-3.3: USTAR filtering (constant threshold, must be known, detection process not included by default)  (
      flagging)
    - Following Level 3.3, a comprehensive quality flag (`QCF`) is generated by combining individual quality flags.
      Prior to subsequent processing steps, low-quality data (flag=2) is removed. Medium-quality data (flag=1) can be
      retained if necessary, while the highest quality data (flag=0) is always kept.
    - Level-4.1: gap-filling (MDS, long-term random forest)

### Changes

- Changes in `FluxMDS`:
    - Added parameter `avg_min_n_vals` in MDS gap-filling
    - Renamed tolerance parameters for MDS gap-filling to `*_tol`
    - (`diive.pkgs.gapfilling.mds.FluxMDS`)
- When reading a parquet file, sanitizing the timestamp is now optional (`diive.core.io.files.load_parquet`)
- The function for creating lagged variants is now found in `diive.pkgs.createvar.laggedvariants.lagged_variants`

### Additions

- Added more text output for fill quality during gap-filling with MDS (`diive.pkgs.gapfilling.mds.FluxMDS`)
- Added MDS gap-filling to flux processing chain (
  `diive.pkgs.fluxprocessingchain.fluxprocessingchain.FluxProcessingChain`)
- Allow fitting to unbinned data (`diive.pkgs.fits.fitter.BinFitterCP`)
- Added parameter to edit y-label (`diive.core.plotting.dielcycle.DielCycle`)
- Added preliminary USTAR filtering for NEE to quick flux processing chain (
  `diive.pkgs.fluxprocessingchain.fluxprocessingchain.QuickFluxProcessingChain`)
- `FileSplitter`:
    - Added parameter to directly output splits as `parquet` files in `FileSplitter` and `FileSplitterMulti`. These two
      classes split longer time series files (e.g., 6 hours) into several smaller splits (e.g., 12 half-hourly files).
      Usage of parquet speeds up not only the splitting part, but also the process when later re-reading the files for
      other processing steps.
    - After splitting, missing values in the split files are numpy NAN (`diive.core.io.filesplitter.FileSplitter`)
- Added parameter to hide default plot when called. The method `defaultplot` is used e.g. by outlier detection methods
  to plot the data after outlier removal, to show flagged vs. unflagged values. (
  `diive.core.base.flagbase.FlagBase.defaultplot`)
- Added new filetype `ETH-SONICREAD-BICO-MOD-CSV-20HZ`
- Added `fig` property that contains the default plot for outlier removal methods. This is useful when the default plot
  is needed elsewhere, e.g. saved to a file. At the moment, the parameter `showplot` must be `True` for the property to
  be accessible. (`diive.core.base.flagbase.FlagBase`)
    - Example for class `zScoreRolling`:
      ```
      zsr = zScoreRolling(..., showplot=True, ...)
      zsr.calc(repeat=True)
      fig = zsr.fig  # Contains the figure instance
      fig.savefig(...)  # Figure can then be saved to a file etc.
      ```  

### Notebooks

- Added notebook example for creating lagged variants of variables (
  `notebooks/CalculateVariable/Create_lagged_variants.ipynb`)
- Updated flux processing chain notebook to `v9.0`: added option for MDS gap-filling, more descriptions
- Bugfix: import for loading from `Path` was missing in flux processing chain notebook
- Updated MDS gap-filling notebook to `v1.1`, added more descriptions and example for `min_n_vals_nt` parameter
- Updated quick flux processing chain notebook

### Unittests

- Added test case `tests.test_createvar.TestCreateVar.test_lagged_variants`
- Updated test case `tests.test_gapfilling.TestGapFilling.test_fluxmds`
- Updated test case `tests.test_fluxprocessingchain.TestFluxProcessingChain.test_fluxprocessingchain`
- 53/53 unittests ran successfully

### Bugfixes

- The setting for features that should not be lagged was not properly implemented (
  `diive.pkgs.fluxprocessingchain.fluxprocessingchain.FluxProcessingChain._get_ml_feature_settings`)
- Fixed bug when plotting (`diive.pkgs.preprocessing.outlier_detection.localsd.LocalSD`)

## [0.84.2] - 2024-11-08

### Changes

- Adjust version number to avoid publishing conflict

## [0.84.1] - 2024-11-08

### Bugfixes

- Removed invalid imports

### Tests

- Added test case for `diive` imports (`tests.test_imports.TestImports.test_imports`)
- 52/52 unittests ran successfully

## [0.84.0] - 2024-11-07

### New features

- New class `BinFitterCP` for fitting function to binned data, includes confidence interval and prediction interval (
  `diive.pkgs.fits.fitter.BinFitterCP`)

![diive](images/BinFitterCP_diive_v0.84.0.png)

### Additions

- Added small function to detect duplicate entries in lists (`diive.core.funcs.funcs.find_duplicates_in_list`)
- Added new filetype (`diive/configs/filetypes/ETH-MERCURY-CSV-20HZ.yml`)
- Added new filetype (`diive/configs/filetypes/GENERIC-CSV-HEADER-1ROW-TS-END-FULL-NS-20HZ.yml`)

### Bugfixes

- Not directly a bug fix, but when reading EddyPro fluxnet files with `LoadEddyProOutputFiles` (e.g., in the flux
  processing chain) duplicate columns are now automatically renamed by adding a numbered suffix. For example, if two
  variables are named `CUSTOM_CH4_MEAN` in the output file, they are automatically renamed to `CUSTOM_CH4_MEAN_1` and
  `CUSTOM_CH4_MEAN_2` (`diive.core.dfun.frames.compare_len_header_vs_data`)

### Notebooks

- Added notebook example for `BinFitterCP` (`notebooks/Fits/BinFitterCP.ipynb`)
- Updated flux processing chain notebook to `v8.6`, import for loading EddyPro fluxnet output files was missing

### Tests

- Added test case for `BinFitterCP` (`tests.test_fits.TestFits.test_binfittercp`)
- 51/51 unittests ran successfully

## [0.83.2] - 2024-10-25

From now on Python version `3.11.10` is used for developing Python (up to now, version `3.9` was used). All unittests
were successfully executed with this new Python version. In addition, all notebooks were re-run, all looked good.

[JupyterLab](https://jupyterlab.readthedocs.io/en/4.2.x/index.html) is now included in the environment, which makes it
easier to quickly install `diive` (`pip install diive`) in an environment and directly use its notebooks, without the
need to install JupyterLab separately.

### Environment

- `diive` will now be developed using Python version `3.11.10`
- Added [JupyterLab](https://jupyterlab.readthedocs.io/en/4.2.x/index.html)
- Added [jupyter bokeh](https://github.com/bokeh/jupyter_bokeh)

### Notebooks

- All notebooks were re-run and updated using Python version `3.11.10`

### Tests

- 50/50 unittests ran successfully with Python version `3.11.10`

### Changes

- Adjusted flags check in QCF flag report, the progressive flag must be the same as the previously calculated overall
  flag (`diive.pkgs.preprocessing.qaqc.qcf.FlagQCF.report_qcf_evolution`)

## [0.83.1] - 2024-10-23

### Changes

- When detecting the frequency from the time delta of records, the inferred frequency is accepted if the most frequent
  timedelta was found for more than 50% of records (`diive.core.times.times.timestamp_infer_freq_from_timedelta`)
- Storage terms are now gap-filled using the rolling median in an expanding time window (
  `FluxStorageCorrectionSinglePointEddyPro._gapfill_storage_term`)

### Notebooks

- Added notebook example for using the flux processing chain for CH4 flux from a subcanopy eddy covariance station (
  `notebooks/Workbench/CH-DAS_2023_FluxProcessingChain/FluxProcessingChain_NEE_CH-DAS_2023.ipynb`)

### Bugfixes

- Fixed info for storage term correction report to account for cases when more storage terms than flux records are
  available (`FluxStorageCorrectionSinglePointEddyPro.report`)

### Tests

- 50/50 unittests ran successfully

## [0.83.0] - 2024-10-04

### MDS gap-filling

Finally it is possible to use the `MDS` (`marginal distribution sampling`) gap-filling method in `diive`. This method is
the current default and widely used gap-filling method for eddy covariance ecosystem fluxes. For a detailed description
of the method see Reichstein et al. (2005) and Pastorello et al. (2020; full references given below).

The implementation of `MDS` in `diive` (`FluxMDS`) follows the description in Reichstein et al. (2005) and should
therefore yield results similar to other implementations of this algorithm. `FluxMDS` can also easily output model
scores, such as r2 and error values.

At the moment it is not yet possible to use `FluxMDS` in the flux processing chain, but during the preparation of this
update the flux processing chain code was already refactored and prepared to include `FluxMDS` in one of the next
updates.

At the moment, `FluxMDS` is specifically tailored to gap-fill ecosystem fluxes, a more general implementation (e.g., to
gap-fill meteorological data) will follow.

### New features

- Added new gap-filling class `FluxMDS`:
    - `MDS` stands for `marginal distribution sampling`. The method uses a time window to first identify meteorological
      conditions (short-wave incoming radiation, air temperature and VPD) similar to those when the missing data
      occurred. Gaps are then filled with the mean flux in the time window.
    - `FluxMDS` cannot be used in the flux processing chain, but will be implemented soon.
    - (`diive.pkgs.gapfilling.mds.FluxMDS`)

### Changes

- **Storage correction**: By default, values missing in the storage term are now filled with a rolling mean in an
  expanding time window. Testing showed that the (single point) storage term is missing for between 2-3% of the data,
  which I think is reason enough to make filling these gaps the default option. Previously, it was optional to fill the
  gaps using random forest, however, results were not great since only the timestamp info was used as model features.
  Plots generated during Level-3.1 were also updated, now better showing the storage terms (gap-filled and
  non-gap-filled) and the flag indicating filled values (
  `diive.pkgs.fluxprocessingchain.level31_storagecorrection.FluxStorageCorrectionSinglePointEddyPro`)

### Notebooks

- Added notebook example for `FluxMDS` (`notebooks/GapFilling/FluxMDSGapFilling.ipynb`)

### Tests

- Added test case for `FluxMDS` (`tests.test_gapfilling.TestGapFilling.test_fluxmds`)
- 50/50 unittests ran successfully

### Bugfixes

- Fixed bug: overall quality flag `QCF` was not created correctly for the different USTAR scenarios (
  `diive.core.base.identify.identify_flagcols`) (`diive.pkgs.preprocessing.qaqc.qcf.FlagQCF`)
- Fixed bug: calculation of `QCF` flag sums is now strictly done on flag columns. Before, sums were calculated across
  all columns in the flags dataframe, which resulted in erroneous overall flags after USTAR filtering (
  `diive.pkgs.preprocessing.qaqc.qcf.FlagQCF._calculate_flagsums`)

### Environment

- Added [polars](https://pola.rs/)

### References

- Pastorello, G. et al. (2020). The FLUXNET2015 dataset and the ONEFlux processing pipeline
  for eddy covariance data. 27. https://doi.org/10.1038/s41597-020-0534-3
- Reichstein, M., Falge, E., Baldocchi, D., Papale, D., Aubinet, M., Berbigier, P., Bernhofer, C., Buchmann, N.,
  Gilmanov, T., Granier, A., Grunwald, T., Havrankova, K., Ilvesniemi, H., Janous, D., Knohl, A., Laurila, T., Lohila,
  A., Loustau, D., Matteucci, G., … Valentini, R. (2005). On the separation of net ecosystem exchange into assimilation
  and ecosystem respiration: Review and improved algorithm. Global Change Biology, 11(9),
  1424–1439. https://doi.org/10.1111/j.1365-2486.2005.001002.x

## [0.82.1] - 2024-09-22

### Notebooks

- Added notebook showing an example for `LongTermGapFillingRandomForestTS` (
  `notebooks/GapFilling/LongTermRandomForestGapFilling.ipynb`)
- Added notebook example for `MeasurementOffset` (`notebooks/Corrections/MeasurementOffset.ipynb`)

### Tests

- Added unittest for `LongTermGapFillingRandomForestTS` (
  `tests.test_gapfilling.TestGapFilling.test_gapfilling_longterm_randomforest`)
- Added unittest for `WindDirOffset` (`tests.test_corrections.TestCorrections.test_winddiroffset`)
- Added unittest for `DaytimeNighttimeFlag` (`tests.test_createvar.TestCreateVar.test_daytime_nighttime_flag`)
- Added unittest for `calc_vpd_from_ta_rh` (`tests.test_createvar.TestCreateVar.test_calc_vpd`)
- Added unittest for `percentiles101` (`tests.test_analyses.TestAnalyses.test_percentiles`)
- Added unittest for `GapFinder` (`tests.test_analyses.TestAnalyses.test_gapfinder`)
- Added unittest for `SortingBinsMethod` (`tests.test_analyses.TestAnalyses.test_sorting_bins_method`)
- Added unittest for `daily_correlation` (`tests.test_analyses.TestAnalyses.test_daily_correlation`)
- Added unittest for `QuantileXYAggZ` (`tests.test_analyses.TestCreateVar.test_quantilexyaggz`)
- 49/49 unittests ran successfully

### Bugfixes

- Fixed bug that caused results from long-term gap-filling to be inconsistent *despite* using a fixed random state. I
  found the following: when reducing features across years, the removal of duplicate features from a list of found
  features created a list where the order of elements changed each run. This in turn produced slightly different
  gap-filling results each time the long-term gap-filling was executed. Used Python version where this issue occurred
  was `3.9.19`.
    - Here is a simplified example, where `input_list` is a list of elements with some duplicate elements:
    - Running `output_list = list(set(input_list))` generates `output_list` where the elements would have a different
      output order each run. The elements were otherwise the same, only their order changed.
    - To keep the order of elements consistent it was necessary to `output_list.sort()`.
    - (`diive.pkgs.gapfilling.longterm.LongTermGapFillingBase.reduce_features_across_years`)
- Corrected wind direction could be 360°, but will now be 0° (
  `diive.pkgs.preprocessing.corrections.winddiroffset.WindDirOffset._correct_degrees`)

## [0.82.0] - 2024-09-19

### Long-term gap-filling

It is now possible to gap-fill multi-year datasets using the class `LongTermGapFillingRandomForestTS`. In this approach,
data from neighboring years are pooled together before training the random forest model for gap-filling a specific year.
This is especially useful for long-term, multi-year datasets where environmental conditions and drivers might change
over years and decades.

Why random forest? Because it performed well and to me it looks like the first choice for gap-filling ecosystem fluxes,
at least at the moment.

Long-term gap-filling using random forest is now also built into the flux processing chain (Level-4.1). This allows to
quickly gap-fill the different USTAR scenarios and to create some useful plots (I
hope). [See the flux processing chain notebook for how this looks like](https://github.com/holukas/diive/blob/main/notebooks/FluxProcessingChain/FluxProcessingChain.ipynb).

In a future update it will be possible to either directly switch to `XGBoost` for gap-filling, or to use it (and other
machine-learning models) in combination with random forest in the flux processing chain.

### Example

Here is an example for a dataset containing CO2 flux (`NEE`) measurements from 2005 to 2023:

- for gap-filling the year 2005, the model is trained on data from 2005, 2006 and 2007 (*2005 has no previous year*)
- for gap-filling the year 2006, the model is trained on data from 2005, 2006 and 2007 (same model as for 2005)
- for gap-filling the year 2007, the model is trained on data from 2006, 2007 and 2008
- ...
- for gap-filling the year 2012, the model is trained on data from 2011, 2012 and 2013
- for gap-filling the year 2013, the model is trained on data from 2012, 2013 and 2014
- for gap-filling the year 2014, the model is trained on data from 2013, 2014 and 2015
- ...
- for gap-filling the year 2021, the model is trained on data from 2020, 2021 and 2022
- for gap-filling the year 2022, the model is trained on data from 2021, 2022 and 2023 (same model as for 2023)
- for gap-filling the year 2023, the model is trained on data from 2021, 2022 and 2023 (*2023 has no next year*)

### New features

- Added new method for long-term (multiple years) gap-filling using random forest to flux processing chain (
  `diive.pkgs.fluxprocessingchain.fluxprocessingchain.FluxProcessingChain.level41_gapfilling_longterm`)
- Added new class for long-term (multiple years) gap-filling using random forest (
  `diive.pkgs.gapfilling.longterm.LongTermGapFillingRandomForestTS`)
- Added class for plotting cumulative sums across all data, for multiple columns (
  `diive.core.plotting.cumulative.Cumulative`)
- Added class to detect a constant offset between two measurements (
  `diive.pkgs.preprocessing.corrections.measurementoffset.MeasurementOffset`)

### Changes

- Creating lagged variants creates gaps which then leads to incomplete features in machine learning models. Now, gaps
  are filled using simple forward and backward filling, limited to the number of values defined in *lag*. For example,
  if variable TA is lagged by -2 value this creates two missing values for this variant at the start of the time series,
  which then are then gap-filled using the simple backwards fill with `limit=2`. (
  `diive.core.dfun.frames.lagged_variants`)

### Notebooks

- Updated flux processing chain notebook to include long-term gap-filling using random forest (
  `notebooks/FluxProcessingChain/FluxProcessingChain.ipynb`)
- Added new notebook for plotting cumulative sums across all data, for multiple columns (
  `notebooks/Plotting/Cumulative.ipynb`)

### Tests

- Unittest for flux processing chain now includes many more methods (
  `tests.test_fluxprocessingchain.TestFluxProcessingChain.test_fluxprocessingchain`)
- 39/39 unittests ran successfully

### Bugfixes

- Fixed deprecation warning in (`diive.core.ml.common.prediction_scores_regr`)

## [0.81.0] - 2024-09-11

### Expanding Flux Processing Capabilities

This update brings advancements for post-processing eddy covariance data in the context of the `FluxProcessingChain`.
The goal is to offer a complete chain for post-processing ecosystem flux data, specifically designed to work seamlessly
with the standardized `_fluxnet` output file from the
widely-used [EddyPro](https://www.licor.com/env/products/eddy-covariance/eddypro) software.

Now, diive offers the option for USTAR filtering based on *known* constant thresholds across the entire dataset (similar
to the `CUT` scenarios in FLUXNET data). While seasonal (DJF, MAM, JJA, SON) thresholds are calculated internally,
applying them on a seasonal basis or using variable thresholds per year (like FLUXNET's `VUT` scenarios) isn't yet
implemented.

With this update, the `FluxProcessingChain` class can handle various data processing steps:

- Level-2: Quality flag expansion
- Level-3.1: Storage correction
- Level-3.2: Outlier removal
- Level-3.3: (new) USTAR filtering (with constant thresholds for now)
- (upcoming) Level-4.1: long-term gap-filling using random forest and XGBoost
- For info about the different flux levels
  see [Swiss FluxNet flux processing chain](https://www.swissfluxnet.ethz.ch/index.php/data/ecosystem-fluxes/flux-processing-chain/)

### New features

- Added class to apply multiple known constant USTAR (friction velocity) thresholds, creating flags that indicate time
  periods characterized by low turbulence for multiple USTAR scenarios. The constant thresholds must be known
  beforehand, e.g., from an earlier USTAR detection run, or from results from FLUXNET (
  `diive.pkgs.flux.ustarthreshold.FlagMultipleConstantUstarThresholds`)
- Added class to apply one single known constant USTAR thresholds (
  `diive.pkgs.flux.ustarthreshold.FlagSingleConstantUstarThreshold`)
- Added `FlagMultipleConstantUstarThresholds` to the flux processing chain (
  `diive.pkgs.fluxprocessingchain.fluxprocessingchain.FluxProcessingChain.level33_constant_ustar`)
- Added USTAR detection algorithm based on Papale et al., 2006 (`diive.pkgs.flux.ustarthreshold.UstarDetectionMPT`)
- Added function to analyze high-quality ecosystem fluxes that helps in understanding the range of highest-quality data(
  `diive.pkgs.flux.hqflux.analyze_highest_quality_flux`)

### Additions

- `LocalSD` outlier detection can now use a constant SD:
    - Added parameter to use standard deviation across all data (constant) instead of the rolling SD to calculate the
      upper and lower limits that define outliers in the median rolling window (
      `diive.pkgs.preprocessing.outlier_detection.localsd.LocalSD`)
    - Added to step-wise outlier detection (
      `diive.pkgs.preprocessing.outlier_detection.stepwiseoutlierdetection.StepwiseOutlierDetection.flag_outliers_localsd_test`)
    - Added to meteoscreening from database (
      `diive.pkgs.preprocessing.qaqc.meteoscreening.StepwiseMeteoScreeningDb.flag_outliers_localsd_test`)
    - Added to flux processing chain (
      `diive.pkgs.fluxprocessingchain.fluxprocessingchain.FluxProcessingChain.level32_flag_outliers_localsd_test`)

### Changes

- Replaced `.plot_date()` from the Matplotlib library with `.plot()` due to deprecation

### Notebooks

- Added notebook for plotting cumulative sums per year (`notebooks/Plotting/CumulativesPerYear.ipynb`)
- Added notebook for removing outliers based on the z-score in rolling time window (
  `notebooks/OutlierDetection/zScoreRolling.ipynb`)

### Bugfixes

- Fixed bug when saving a pandas Series to parquet (`diive.core.io.files.save_parquet`)
- Fixed bug when plotting `doy_mean_cumulative`: no longer crashes when years defined in parameter
  `excl_years_from_reference` are not in dataset (`diive.core.times.times.doy_mean_cumulative`)
- Fixed deprecation warning when plotting in `bokeh` (interactive plots)

### Tests

- Added unittest for `LocalSD` using constant SD (
  `tests.test_outlierdetection.TestOutlierDetection.test_localsd_with_constantsd`)
- Added unittest for rolling z-score outlier removal (
  `tests.test_outlierdetection.TestOutlierDetection.test_zscore_rolling`)
- Improved check if figure and axis were created in (`tests.test_plots.TestPlots.test_histogram`)
- 39/39 unittests ran successfully

### Environment

- Added new package `scikit-optimize`
- Added new package `category_encoders`

## [0.80.0] - 2024-08-28

### Additions

- Added outlier tests to step-wise meteoscreening from database: `Hampel`, `HampelDaytimeNighttime` and `TrimLow` (
  `diive.pkgs.preprocessing.qaqc.meteoscreening.StepwiseMeteoScreeningDb`)
- Added parameter to control whether or not to output the middle timestamp when loading parquet files with
  `load_parquet()`. By default, `output_middle_timestamp=True`. (`diive.core.io.files.load_parquet`)

### Environment

- Re-created environment and created new `lock` file
- Currently using Python 3.9.19

### Notebooks

- Added new notebook for creating a flag that indicates missing values (
  `notebooks/OutlierDetection/MissingValues.ipynb`)
- Updated notebook for meteoscreening from database (
  `notebooks/MeteoScreening/StepwiseMeteoScreeningFromDatabase.ipynb`)
- Updated notebook for loading and saving parquet files (`notebooks/Formats/LoadSaveParquetFile.ipynb`)

### Tests

- Added unittest for flagging missing values (`tests.test_outlierdetection.TestOutlierDetection.test_missing_values`)
- 37/37 unittests ran successfully

### Bugfixes

- Fixed links in README, needed absolute links to notebooks
- Fixed issue with return list in (`diive.pkgs.analysis.histogram.Histogram.peakbins`)

## [0.79.1] - 2024-08-26

### Additions

- Added new function to apply quality flags to certain time periods only (
  `diive.pkgs.preprocessing.qaqc.flags.restrict_application`)
- Added to option to restrict the application of the angle-of-attack flag to certain time periods (
  `diive.pkgs.fluxprocessingchain.level2_qualityflags.FluxQualityFlagsEddyPro.angle_of_attack_test`)

### Changes

- Test options in `FluxProcessingChain` are now always passed as dict. This has the advantage that in addition to run
  the test by setting the dict key `apply` to `True`, various other test settings can be passed, for example the new
  parameter `application dates` for the angle-of-attack flag. (
  `diive.pkgs.fluxprocessingchain.fluxprocessingchain.FluxProcessingChain`)

### Tests

- Added unittest for Flux Processing Chain up to Level-2 (
  `tests.test_fluxprocessingchain.TestFluxProcessingChain.test_fluxprocessingchain_level2`)
- 36/36 unittests ran successfully

## [0.79.0] - 2024-08-22

This version introduces a histogram plot that has the option to display z-score as vertical lines superimposed on the
distribution, which helps in assessing z-score settings used by some outlier removal functions.

![diive](images/plotHistogram_diive_v0.79.0.png)

*Histogram plot of half-hourly air temperature measurements at the ICOS Class 1 ecosystem
station [Davos](https://www.swissfluxnet.ethz.ch/index.php/sites/site-info-ch-dav/) between 2013 and 2022, displayed in
20 equally-spaced bins. The dashed vertical lines show the z-score and the corresponding value calculated based on the
time series. The bin with most counts is highlighted orange.*

### New features

- Added new class `HistogramPlot`for plotting histograms, based on the Matplotlib
  implementation (`diive.core.plotting.histogram.HistogramPlot`)
- Added function to calculate the value for a specific z-score, e.g., based on a time series it calculates the value
  where z-score = `3` etc. (`diive.core.funcs.funcs.val_from_zscore`)

### Additions

- Added histogram plots to `FlagBase`, histograms are now shown for all outlier methods (
  `diive.core.base.flagbase.FlagBase.defaultplot`)
- Added daytime/nighttime histogram plots to (
  `diive.pkgs.preprocessing.outlier_detection.hampel.HampelDaytimeNighttime`)
- Added daytime/nighttime histogram plots to (
  `diive.pkgs.preprocessing.outlier_detection.zscore.zScoreDaytimeNighttime`)
- Added daytime/nighttime histogram plots to (
  `diive.pkgs.preprocessing.outlier_detection.lof.LocalOutlierFactorDaytimeNighttime`)
- Added daytime/nighttime histogram plots to (
  `diive.pkgs.preprocessing.outlier_detection.absolutelimits.AbsoluteLimitsDaytimeNighttime`)
- Added option to calculate the z-score with sign instead of absolute (`diive.core.funcs.funcs.zscore`)

### Changes

- Improved daytime/nighttime outlier plot used by various outlier removal classes (
  `diive.core.base.flagbase.FlagBase.plot_outlier_daytime_nighttime`)

### Notebooks

- Added notebook for plotting histograms (`notebooks/Plotting/Histogram.ipynb`)
- Added notebook for manual removal of data points (`notebooks/OutlierDetection/ManualRemoval.ipynb`)
- Added notebook for outlier detection using local outlier factor, separately during daytime and nighttime (
  `notebooks/OutlierDetection/LocalOutlierFactorDaytimeNighttime.ipynb`)
- Updated notebook (`notebooks/OutlierDetection/HampelDaytimeNighttime.ipynb`)
- Updated notebook (`notebooks/OutlierDetection/AbsoluteLimitsDaytimeNighttime.ipynb`)
- Updated notebook (`notebooks/OutlierDetection/zScoreDaytimeNighttime.ipynb`)
- Updated notebook (`notebooks/OutlierDetection/LocalOutlierFactorAllData.ipynb`)

### Tests

- Added unittest for plotting histograms (`tests.test_plots.TestPlots.test_histogram`)
- Added unittest for calculating histograms (without plotting) (`tests.test_analyses.TestCreateVar.test_histogram`)

## [0.78.1.1] - 2024-08-19

### Additions

- Added CITATIONS file

## [0.78.1] - 2024-08-19

### Changes

- Added option to set different `n_sigma` for daytime and nightime data
  in `HampelDaytimeNighttime` (`diive.pkgs.preprocessing.outlier_detection.hampel.HampelDaytimeNighttime`)
- Updated `flag_outliers_hampel_dtnt_test` in step-wise outlier detection
- Updated `level32_flag_outliers_hampel_dtnt_test` in flux processing chain

### Notebooks

- Updated notebook `HampelDaytimeNighttime`
- Updated notebook `FluxProcessingChain`

### Tests

- Updated unittest `test_hampel_filter_daytime_nighttime`
- 35/35 unittests ran successfully

## [0.78.0] - 2024-08-18

### New features

- Added new class for outlier removal, based on the rolling z-score. It can also be used in step-wise outlier detection
  and during meteoscreening from the
  database. (`diive.pkgs.preprocessing.outlier_detection.zscore.zScoreRolling`,
  `diive.pkgs.preprocessing.outlier_detection.stepwiseoutlierdetection.StepwiseOutlierDetection`,
  `diive.pkgs.preprocessing.qaqc.meteoscreening.StepwiseMeteoScreeningDb`).
- Added Hampel filter for outlier removal (`diive.pkgs.preprocessing.outlier_detection.hampel.Hampel`)
- Added Hampel filter (separate daytime, nighttime) for outlier
  removal (`diive.pkgs.preprocessing.outlier_detection.hampel.HampelDaytimeNighttime`)
- Added function to plot daytime and nighttime outliers during outlier
  tests (`diive.core.plotting.outlier_dtnt.outlier_daytime_nighttime`)

### Changes

- Flux processing chain:
    - Several changes to the flux processing chain to make sure it can also work with data files not directly output by
      EddyPro. The class `FluxProcessingChain` can now handle files that have a different format than the two EddyPro
      output files `EDDYPRO-FLUXNET-CSV-30MIN` and `EDDYPRO-FULL-OUTPUT-CSV-30MIN`. See following notes.
    - Removed option to process EddyPro `_full_output_` files, since it as an older format and its variables do not
      follow FLUXNET conventions.
    - Removed keyword `filetype` in class `FluxProcessingChain`. It is now assumed that the variable names follow the
      FLUXNET convention. Variables used in FLUXNET are
      listed [here](https://fluxnet.org/data/fluxnet2015-dataset/fullset-data-product/) (
      `diive.pkgs.fluxprocessingchain.fluxprocessingchain.FluxProcessingChain`)
    - When detecting the base variable from which a flux variable was calculated, the variables defined for
      filetype `EDDYPRO-FLUXNET-CSV-30MIN` are now assumed by default. (`diive.pkgs.flux.common.detect_basevar`)
    - Renamed function that detects the base variable that was used to calculate the respective
      flux  (`diive.pkgs.flux.common.detect_fluxbasevar`)
    - Renamed `gas` in functions related to completeness tests to `fluxbasevar` to better reflect that the completeness
      test does not necessarily require a gas (e.g. `T_SONIC` is used to calculate the completeness for sensible heat
      flux) (`flag_fluxbasevar_completeness_eddypro_test`)
- Removing the radiation offset now uses `0.001` (W m-2) instead of `50` as the threshold value to flag nighttime values
  for the correction (`diive.pkgs.preprocessing.corrections.offsetcorrection.remove_radiation_zero_offset`)
- The database tag for meteo data screened with `diive` is
  now `meteoscreening_diive` (`diive.pkgs.preprocessing.qaqc.meteoscreening.StepwiseMeteoScreeningDb.resample`)
- During noise generation, function now uses the absolute values of the min/max of a series to calculate minimum noise
  and maximum noise (`diive.pkgs.createvar.noise.add_impulse_noise`)

### Notebooks

- Added new notebook for outlier detection using class `zScore` (`notebooks/OutlierDetection/zScore.ipynb`)
- Added new notebook for outlier detection using
  class `zScoreDaytimeNighttime` (`notebooks/OutlierDetection/zScoreDaytimeNighttime.ipynb`)
- Added new notebook for outlier removal using trimming (`notebooks/OutlierDetection/TrimLow.ipynb`)
- Updated notebook (`notebooks/MeteoScreening/StepwiseMeteoScreeningFromDatabase_v7.0.ipynb`)
- When uploading screened meteo data to the database using the notebook `StepwiseMeteoScreeningFromDatabase`, variables
  with the same name, measurement and data version as the screened variable(s) are now deleted from the database before
  the new data are uploaded. Implemented in the Python package `dbc-influxdb` to avoid duplicates in the database. Such
  duplicates can occur when one of the tags of an otherwise identical variable changed, e.g., when one of the tags of
  the originally uploaded data was wrong and needed correction. The database `InfluxDB` stores a new time series
  alongside the previous time series when one of the tags is different in an otherwise identical time series.

### Tests

- Added test case for `Hampel` filter (`tests.test_outlierdetection.TestOutlierDetection.test_hampel_filter`)
- Added test case for `HampelDaytimeNighttime`
  filter (`tests.test_outlierdetection.TestOutlierDetection.test_hampel_filter_daytime_nighttime`)
- Added test case for `zScore` (`tests.test_outlierdetection.TestOutlierDetection.test_zscore`)
- Added test case for `TrimLow` (`tests.test_outlierdetection.TestOutlierDetection.test_trim_low_nt`)
- Added test case
  for `zScoreDaytimeNighttime` (`tests.test_outlierdetection.TestOutlierDetection.test_zscore_daytime_nighttime`)
- 33/33 unittests ran successfully

### Environment

- Added package [sktime](https://www.sktime.net/en/stable/index.html), a unified framework for machine learning with
  time series.

## [0.77.0] - 2024-06-11

### Additions

- Plotting cumulatives with `CumulativeYear` now also shows the cumulative for the reference, i.e. for the mean over the
  reference years (`diive.core.plotting.cumulative.CumulativeYear`)
- Plotting `DielCycle` now accepts `ylim` parameter (`diive.core.plotting.dielcycle.DielCycle`)
- Added long-term dataset for local testing purposes (internal
  only) (`diive.configs.exampledata.load_exampledata_parquet_long`)
- Added several classes in preparation for long-term gap-filling for a future update

### Changes

- Several updates and changes to the base class for regressor decision
  trees (`diive.core.ml.common.MlRegressorGapFillingBase`):
    - The data are now split into training set and test set at the very start of regressor setup. This test set is used
      to evaluate models on unseen data. The default split is 80% training and 20% test data.
    - Plotting (scores, importances etc.) is now generally separated from the method where they are calculated.
    - the same `random_state` is now used for all processing steps
    - refactored code
    - beautified console output
- When correcting for relative humidity values above 100%, the maximum of the corrected time series is now set to 100,
  after the (daily) offset was removed (
  `diive.pkgs.preprocessing.corrections.offsetcorrection.remove_relativehumidity_offset`)
- During feature reduction in machine learning regressors, features with permutation importance < 0 are now always
  removed (`diive.core.ml.common.MlRegressorGapFillingBase._remove_rejected_features`)
- Changed default parameters for quick random forest gap-filling (`diive.pkgs.gapfilling.randomforest_ts.QuickFillRFTS`)
- I tried to improve the console output (clarity) for several functions and methods

### Environment

- Added package [dtreeviz](https://github.com/parrt/dtreeviz?tab=readme-ov-file) to visualize decision trees

### Notebooks

- Updated notebook (`notebooks/GapFilling/RandomForestGapFilling.ipynb`)
- Updated notebook (`notebooks/GapFilling/LinearInterpolation.ipynb`)
- Updated notebook (`notebooks/GapFilling/XGBoostGapFillingExtensive.ipynb`)
- Updated notebook (`notebooks/GapFilling/XGBoostGapFillingMinimal.ipynb`)
- Updated notebook (`notebooks/GapFilling/RandomForestParamOptimization.ipynb`)
- Updated notebook (`notebooks/GapFilling/QuickRandomForestGapFilling.ipynb`)

### Tests

- Updated and fixed test case (`tests.test_outlierdetection.TestOutlierDetection.test_zscore_increments`)
- Updated and fixed test case (`tests.test_gapfilling.TestGapFilling.test_gapfilling_randomforest`)

## [0.76.2] - 2024-05-23

### Additions

- Added function to calculate absolute double differences of a time series, which is the sum of absolute differences
  between a data record and its preceding and next record. Used in class `zScoreIncrements` for finding (isolated)
  outliers that are distant from neighboring records. (`diive.core.dfun.stats.double_diff_absolute`)
- Added small function to calculate z-score stats of a time series (`diive.core.dfun.stats.sstats_zscore`)
- Added small function to calculate stats for absolute double differences of a time
  series (`diive.core.dfun.stats.sstats_doublediff_abs`)

### Changes

- Changed the algorithm for outlier detection when using `zScoreIncrements`. Data points are now flagged as outliers if
  the z-scores of three absolute differences (previous record, next record and the sum of both) all exceed a specified
  threshold.  (`diive.pkgs.preprocessing.outlier_detection.incremental.zScoreIncrements`)

### Notebooks

- Added new notebook for outlier detection using
  class `LocalOutlierFactorAllData` (`notebooks/OutlierDetection/LocalOutlierFactorAllData.ipynb`)

### Tests

- Added new test case
  for `LocalOutlierFactorAllData` (`tests.test_outlierdetection.TestOutlierDetection.test_lof_alldata`)

## [0.76.1] - 2024-05-17

### Additions

- It is now possible to set a fixed random seed when creating impulse
  noise (`diive.pkgs.createvar.noise.add_impulse_noise`)

### Changes

- In class `zScoreIncrements`, outliers are now detected by calculating the sum of the absolute differences between a
  data point and its respective preceding and next data point. Before, only the non-absolute difference of the preceding
  data point was considered. The sum of absolute differences is then used to calculate the z-score and in further
  consequence to flag outliers. (`diive.pkgs.preprocessing.outlier_detection.incremental.zScoreIncrements`)

### Notebooks

- Added new notebook for outlier detection using
  class `zScoreIncrements` (`notebooks/OutlierDetection/zScoreIncremental.ipynb`)
- Added new notebook for outlier detection using
  class `LocalSD` (`notebooks/OutlierDetection/LocalSD.ipynb`)

### Tests

- Added new test case for `zScoreIncrements` (`tests.test_outlierdetection.TestOutlierDetection.test_zscore_increments`)
- Added new test case for `LocalSD` (`tests.test_outlierdetection.TestOutlierDetection.test_localsd`)

## [0.76.0] - 2024-05-14

### Diel cycle plot

The new class `DielCycle` allows to plot diel cycles per month or across all data for time series data. At the moment,
it plots the (monthly) diel cycles as means (+/- standard deviation). It makes use of the time info contained in the
datetime timestamp index of the data. All aggregates are calculated by grouping data by time and (optional) separately
for each month. The diel cycles have the same time resolution as the time component of the timestamp index, e.g. hourly.

![diive](images/plotDielCycle_diive_v0.76.0.png)

### New features

- Added new class `DielCycle` for plotting diel cycles per month (`diive.core.plotting.dielcycle.DielCycle`)
- Added new function `diel_cycle` for calculating diel cycles per month. This function is also used by the plotting
  class `DielCycle` (`diive.core.times.resampling.diel_cycle`)

### Additions

- Added color scheme that contains 12 colors, one for each month. Not perfect, but better than
  before. (`diive.core.plotting.styles.LightTheme.colors_12_months`)

### Notebooks

- Added new notebook for plotting diel cycles (per month) (`notebooks/Plotting/DielCycle.ipynb`)
- Added new notebook for calculating diel cycles (per month) (`notebooks/Resampling/ResamplingDielCycle.ipynb`)

### Tests

- Added test case for new function `diel_cycle` (`tests.test_resampling.TestResampling.test_diel_cycle`)

## [0.75.0] - 2024-04-26

### XGBoost gap-filling

[XGBoost](https://xgboost.readthedocs.io/en/stable/index.html) can now be used to fill gaps in time series data.
In `diive`, `XGBoost` is implemented in class `XGBoostTS`, which adds additional options for easily including e.g.
lagged variants of feature variables, timestamp info (DOY, month, ...) and a continuous record number. It also allows
direct feature reduction by including a purely random feature (consisting of completely random numbers) and calculating
the 'permutation importance'. All features where the permutation importance is lower than for the random feature can
then be removed from the dataset, i.e., the list of features, before building the final model.

`XGBoostTS` and `RandomForestTS` both use the same base class `MlRegressorGapFillingBase`. This base class will also
facilitate the implementation of other gap-filling algorithms in the future.

Another fun (for me) addition is the new class `TimeSince`. It allows to calculate the time since the last occurrence of
specific conditions. One example where this class can be useful is the calculation of 'time since last precipitation',
expressed as number of records, which can be helpful in identifying dry conditions. More examples: 'time since freezing
conditions' based on air temperature; 'time since management' based on management info, e.g. fertilization events.
Please see the notebook for some illustrative examples.

**Please note that `diive` is still under developement and bugs can be expected.**

### New features

- Added gap-filling class `XGBoostTS` for time series data,
  using [XGBoost](https://xgboost.readthedocs.io/en/stable/index.html) (`diive.pkgs.gapfilling.xgboost_ts.XGBoostTS`)
- Added new class `TimeSince`: counts number of records (inceremental number / counter) since the last time a time
  series was inside a specified range, useful for e.g. counting the time since last precipitation, since last freezing
  temperature, etc. (`diive.pkgs.createvar.timesince.TimeSince`)

### Additions

- Added base class for machine learning regressors, which is basically the code shared between the different
  methods. At the moment used by `RandomForestTS` and `XGBoostTS`. (`diive.core.ml.common.MlRegressorGapFillingBase`)
- Added option to change line color directly in `TimeSeries` plots (`diive.core.plotting.timeseries.TimeSeries.plot`)

### Notebooks

- Added new notebook for gap-filling using `XGBoostTS` with mininmal
  settings (`notebooks/GapFilling/XGBoostGapFillingMinimal.ipynb`)
- Added new notebook for gap-filling using `XGBoostTS` with more extensive
  settings (`notebooks/GapFilling/XGBoostGapFillingExtensive.ipynb`)
- Added new notebook for creating `TimeSince` variables (`notebooks/CalculateVariable/TimeSince.ipynb`)

### Tests

- Added test case for XGBoost gap-filling (`tests.test_gapfilling.TestGapFilling.test_gapfilling_xgboost`)
- Updated test case for random forest gap-filling (`tests.test_gapfilling.TestGapFilling.test_gapfilling_randomforest`)
- Harmonized test case for XGBoostTS with test case of RandomForestTS
- Added test case for `TimeSince` variable creation (`tests.test_createvar.TestCreateVar.test_timesince`)

## [0.74.1] - 2024-04-23

This update adds the first notebooks (and tests) for outlier detection methods. Only two tests are included so far and
both tests are relatively simple, but both notebooks already show in principle how outlier removal is handled. An
important aspect is that `diive` single outlier methods do not remove outliers by default, but instead a flag is created
that shows where the outliers are located. The flag can then be used to remove the data points.  
This update also includes the addition of a small function that creates artificial spikes in time series data and is
therefore very useful for testing outlier detection methods.  
More outlier removal notebooks will be added in the future, including a notebook that shows how to combine results from
multiple outlier tests into one single overall outlier flag.

### New features

- **Added**: new function to add impulse noise to time series (`diive.pkgs.createvar.noise.impulse`)

### Notebooks

- **Added**: new notebook for outlier detection: absolute limits, separately for daytime and nighttime
  data (`notebooks/OutlierDetection/AbsoluteLimitsDaytimeNighttime.ipynb`)
- **Added**: new notebook for outlier detection: absolute limits (`notebooks/OutlierDetection/AbsoluteLimits.ipynb`)

### Tests

- **Added**: test case for outlier detection: absolute limits, separately for daytime and
  nighttime data (`tests.test_outlierdetection.TestOutlierDetection.test_absolute_limits`)
- **Added**: test case for outlier detection: absolute
  limits (`tests.test_outlierdetection.TestOutlierDetection.test_absolute_limits`)

## [0.74.0] - 2024-04-21

### Additions

- **Added**: new function to remove rows that do not have timestamp
  info (`NaT`) (`diive.core.times.times.remove_rows_nat` and `diive.core.times.times.TimestampSanitizer`)
- **Added**: new settings `VARNAMES_ROW` and `VARUNITS_ROW` in filetypes YAML files, allows better and more specific
  configuration when reading data files (`diive/configs/filetypes`)
- **Added**: many (small) example data files for various filetypes, e.g. `ETH-RECORD-TOA5-CSVGZ-20HZ`
- **Added**: new optional check in `TimestampSanitizer` that compares the detected time resolution of a time series with
  the nominal (expected) time resolution. Runs automatically when reading files with `ReadFileType`, in which case
  the `FREQUENCY` from the filetype configs is used as the nominal time
  resolution. (`diive.core.times.times.TimestampSanitizer`, `diive.core.io.filereader.ReadFileType`)
- **Added**: application of `TimestampSanitizer` after inserting a timestamp and setting it as index with
  function `insert_timestamp`, this makes sure the freq/freqstr info is available for the new timestamp
  index (`diive.core.times.times.insert_timestamp`)

### Notebooks

- General: Ran all notebook examples to make sure they work with this version of `diive`
- **Added**: new notebook for reading EddyPro _fluxnet_ output file with `DataFileReader`
  parameters (`notebooks/ReadFiles/Read_single_EddyPro_fluxnet_output_file_with_DataFileReader.ipynb`)
- **Added**: new notebook for reading EddyPro _fluxnet_ output file with `ReadFileType` and pre-defined
  filetype `EDDYPRO-FLUXNET-CSV-30MIN` (
  `notebooks/ReadFiles/Read_single_EddyPro_fluxnet_output_file_with_ReadFileType.ipynb`)
- **Added**: new notebook for reading multiple EddyPro _fluxnet_ output files with `MultiDataFileReader` and pre-defined
  filetype `EDDYPRO-FLUXNET-CSV-30MIN` (
  `notebooks/ReadFiles/Read_multiple_EddyPro_fluxnet_output_files_with_MultiDataFileReader.ipynb`)

### Changes

- **Renamed**: function `get_len_header` to `parse_header`(`diive.core.dfun.frames.parse_header`)
- **Renamed**: exampledata files (`diive/configs/exampledata`)
- **Renamed**: filetypes YAML files to always include the file extension in the file name (`diive/configs/filetypes`)
- **Reduced**: file size for most example data files

### Tests

- **Added**: various test cases for loading filetypes (`tests/test_loaddata.py`)
- **Added**: test case for loading and merging multiple
  files (`tests.test_loaddata.TestLoadFiletypes.test_load_exampledata_multiple_EDDYPRO_FLUXNET_CSV_30MIN`)
- **Added**: test case for reading EddyPro _fluxnet_ output file with `DataFileReader`
  parameters (
  `tests.test_loaddata.TestLoadFiletypes.test_load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN_datafilereader_parameters`)
- **Added**: test case for resampling series to 30MIN time
  resolution (`tests.test_time.TestTime.test_resampling_to_30MIN`)
- **Added**: test case for inserting timestamp with a different convention (middle, start,
  end) (`tests.test_time.TestTime.test_insert_timestamp`)
- **Added**: test case for inserting timestamp as index (`tests.test_time.TestTime.test_insert_timestamp_as_index`)

### Bugfixes

- **Fixed**: bug in class `DetectFrequency` when inferred frequency is `None` (`diive.core.times.times.DetectFrequency`)
- **Fixed**: bug in class `DetectFrequency` where `pd.Timedelta()` would crash if the input frequency does not have a
  number. `Timedelta` does not accept e.g. the frequency string `min` for minutely time resolution, even though
  e.g. `pd.infer_freq()` outputs `min` for data in 1-minute time resolution. `TimeDelta` requires a number, in this
  case `1min`. Results from `infer_freq()` are now checked if they contain a number and if not, `1` is added at the
  beginning of the frequency string. (`diive.core.times.times.DetectFrequency`)
- **Fixed**: bug in notebook `WindDirectionOffset`, related to frequency detection during heatmap plotting
- **Fixed**: bug in `TimestampSanitizer` where the script would crash if the timestamp contained an element that could
  not be converted to datetime, e.g., when there is a string mixed in with the regular timestamps. Data rows with
  invalid timestamps are now parsed as `NaT` by using `errors='coerce'`
  in `pd.to_datetime(data.index, errors='coerce')`.  (`diive.core.times.times.convert_timestamp_to_datetime`
  and `diive.core.times.times.TimestampSanitizer`)
- **Fixed**: bug when plotting heatmap (`diive.core.plotting.heatmap_datetime.HeatmapDateTime`)

## [0.73.0] - 2024-04-17

### New features

- Added new function `trim_frame` that allows to trim the start and end of a dataframe based on available records of a
  variable (`diive.core.dfun.frames.trim_frame`)
- Added new option to export borderless
  heatmaps (`diive.core.plotting.heatmap_base.HeatmapBase.export_borderless_heatmap`)

### Additions

- Added more info in comments of class `WindRotation2D` (`diive.pkgs.flux.hires.windrotation.WindRotation2D`)
- Added example data for EddyPro full_output
  files (`diive.configs.exampledata.load_exampledata_eddypro_full_output_CSV_30MIN`)
- Added code in an attempt to harmonize frequency detection from data: in class `DetectFrequency` the detected
  frequency strings are now converted from `Timedelta` (pandas) to `offset` (pandas) to `.freqstr`. This will yield
  the frequency string as seen by (the current version of) pandas. The idea is to harmonize between different
  representations e.g. `T` or `min` for minutes (
  see [here](https://pandas.pydata.org/docs/reference/api/pandas.Timedelta.html)). (
  `diive.core.times.times.DetectFrequency`)

### Changes

- Updated class `DataFileReader` to comply with new `pandas` kwargs when
  using `.read_csv()` (`diive.core.io.filereader.DataFileReader._parse_file`)
- Environment: updated `pandas` to v2.2.2 and `pyarrow` to v15.0.2
- Updated date offsets in config filetypes to be compliant with `pandas` version 2.2+ (
  see [here](https://pandas.pydata.org/docs/reference/api/pandas.Timedelta.html)
  and [here](https://pandas.pydata.org/docs/user_guide/timeseries.html#dateoffset-objects)), e.g., `30T` was changed
  to `30min`. This seems to work without raising a warning, however, if frequency is inferred from available data,
  the resulting frequency string shows e.g. `30T`, i.e. still showing `T` for minutes instead
  of `min`. (`diive/configs/filetypes`)
- Changed variable names in `WindRotation2D` to be in line with the variable names given in the paper by Wilczak et
  al. (2001) https://doi.org/10.1023/A:1018966204465

### Removals

- Removed function `timedelta_to_string` because this can be done with pandas `to_offset().freqstr`
- Removed function `generate_freq_str` (unused)

### Tests

- Added test case for reading EddyPro full_output
  files (`tests.test_loaddata.TestLoadFiletypes.test_load_exampledata_eddypro_full_output_CSV_30MIN`)
- Updated test for frequency detection (`tests.test_timestamps.TestTime.test_detect_freq`)

## [0.72.1] - 2024-03-26

- `pyproject.toml` now uses the inequality syntax `>=` instead of caret syntax `^` because the version capping is
  restrictive and prevents compatibility in conda installations. See [#74](https://github.com/holukas/diive/pull/74)
- Added badges in `README.md`
- Smaller `diive` logo in `README.md`

## [0.72.0] - 2024-03-25

### New feature

- Added new heatmap plotting class `HeatmapYearMonth` that allows to plot a variable in year/month
  classes(`diive.core.plotting.heatmap_datetime.HeatmapYearMonth`)

![diive](images/plotHeatmapYearMonth_diive_v0.72.0.png)

### Changes

- Refactored code for class `HeatmapDateTime` (`diive.core.plotting.heatmap_datetime.HeatmapDateTime`)
- Added new base class `HeatmapBase` for heatmap plots. Currently used by `HeatmapYearMonth`
  and `HeatmapDateTime` (`diive.core.plotting.heatmap_base.HeatmapBase`)

### Notebooks

- Added new notebook for `HeatmapDateTime` (`notebooks/Plotting/HeatmapDateTime.ipynb`)
- Added new notebook for `HeatmapYearMonth` (`notebooks/Plotting/HeatmapYearMonth.ipynb`)

### Bugfixes

- Fixed bug in `HeatmapDateTime` where the last record of each day was not shown

## [0.71.6] - 2024-03-23

![diive](images/analysesZaggregatesInQuantileClassesOfXY_diive_v0.71.6.png)

### Notebooks

- Added new notebook for `Percentiles` (`notebooks/Analyses/Percentiles.ipynb`)
- Added new notebook for `LinearInterpolation` (`notebooks/GapFilling/LinearInterpolation.ipynb`)
- Added new notebook for calculating z-aggregates in quantiles (classes) of x and
  y  (`notebooks/Analyses/CalculateZaggregatesInQuantileClassesOfXY.ipynb`)
- Updated notebook for `DaytimeNighttimeFlag` (`notebooks/CalculateVariable/DaytimeNighttimeFlag.ipynb`)

## [0.71.5] - 2024-03-22

### Changes

- Updated notebook for `SortingBinsMethod` (`diive.pkgs.analysis.decoupling.SortingBinsMethod`)

![diive](images/analysesDecoupling_sortingBinsMethod_diive_v0.71.5.png)

*Plot showing vapor pressure deficit (y) in 10 classes of short-wave incoming radiation (x), separate for 5 classes of
air temperature (z). All values shown are medians of the respective variable. The shaded errorbars refer to the
interquartile range for the respective class. Plot was generated using the class `SortingBinsMethod`.*

## [0.71.4] - 2024-03-20

### Changes

- Refactored class `LongtermAnomaliesYear` (`diive.core.plotting.bar.LongtermAnomaliesYear`)

![diive](images/plotBarLongtermAnomaliesYear_diive_v0.71.4.png)

### Notebooks

- Added new notebook for `LongtermAnomaliesYear` (`notebooks/Plotting/LongTermAnomalies.ipynb`)

## [0.71.3] - 2024-03-19

### Changes

- Refactored class `SortingBinsMethod`: Allows to investigate binned aggregates of a variable z in binned classes of x
  and y. All bins now show medians and interquartile
  ranges. (`diive.pkgs.analysis.decoupling.SortingBinsMethod`)

### Notebooks

- Added new notebook for `SortingBinsMethod`

### Bugfixes

- Added absolute links to example notebooks in `README.md`

### Other

- From now on, `diive` is officially published on [pypi](https://pypi.org/project/diive/)

## [0.71.2] - 2024-03-18

### Notebooks

- Added new notebook for `daily_correlation` function (`notebooks/Analyses/DailyCorrelation.ipynb`)
- Added new notebook for `Histogram` class (`notebooks/Analyses/Histogram.ipynb`)

### Bugfixes & changes

- Daily correlations are now returned with daily (`1d`) timestamp
  index (`diive.pkgs.analysis.correlation.daily_correlation`)
- Updated README
- Environment: Added [ruff](https://github.com/astral-sh/ruff) to dev dependencies for linting

## [0.71.1] - 2024-03-15

### Bugfixes & changes

- Fixed: Replaced all references to old filetypes using the underscore to their respective new filetype names,
  e.g. all occurrences of `EDDYPRO_FLUXNET_30MIN` were replaced with the new name `EDDYPRO-FLUXNET-CSV-30MIN`.
- Environment: Python 3.11 is now allowed in `pyproject.toml`: `python = ">=3.9,<3.12"`
- Environment: Removed `fitter` library from dependencies, was not used.
- Docs: Testing documentation generation using [Sphinx](https://www.sphinx-doc.org/en/master/), although it looks very
  rough at the moment.

## [0.71.0] - 2024-03-14

### High-resolution update

This update focuses on the implementation of several classes that work with high-resolution (20 Hz) data.

The main motivation behind these implementations is the upcoming new version of another
script, [dyco](https://github.com/holukas/dyco), which will make direct use of these new classes. `dyco` allows
to detect and remove time lags from time series data and can also handle drifting lags, i.e., lags that
are not constant over time. This is especially useful for eddy covariance data, where the detection of
accurate time lags is of high importance for the calculation of ecosystem fluxes.

![diive](images/lagMaxCovariance_diive_v0.71.0.png)
*Plot showing the covariance between the turbulent departures of vertical wind and CO2 measurements.
Maximum (absolute) covariance was found at record -26, which means that the CO2 signal has to be shifted
by 26 records in relation to the wind data to obtain the maximum covariance between the two variables.
Since the covariance was calculated on 20 Hz data, this corresponds to a time lag of 1.3 seconds
between CO2 and wind (20 Hz = measurement every 0.05 seconds, 26 * 0.05 = 1.3), or, to put it
another way, the CO2 signal arrived 1.3 seconds later at the sensor than the wind signal. Maximum
covariance was calculated using the `MaxCovariance` class.*

### New features

- Added new class `MaxCovariance` to find the maximum covariance between two
  variables (`diive.pkgs.flux.hires.lag.MaxCovariance`)
- Added new class `FileDetector` to detect expected and unexpected files from a list of
  files (`diive.core.io.filesdetector.FileDetector`)
- Added new class `FileSplitter` to split file into multiple smaller parts and export them as multiple CSV
  files. (`diive.core.io.filesplitter.FileSplitter`)
- Added new class `FileSplitterMulti` to split multiple files into multiple smaller parts
  and save them as CSV or compressed CSV files. (`diive.core.io.filesplitter.FileSplitterMulti`)
- Added new function `create_timestamp` that calculates the timestamp for each record in a dataframe,
  based on number of records in the file and the file duration. (`diive.core.times.times.create_timestamp`)

### Additions

- Added new filetype `ETH-SONICREAD-BICO-CSVGZ-20HZ`, these files contain data that were originally logged
  by the `sonicread` script which is in use in the [ETH Grassland Sciences group](https://gl.ethz.ch/) since the early
  2000s to record eddy covariance data within the [Swiss FluxNet](https://www.swissfluxnet.ethz.ch/). Data were
  then converted to a regular format using the Python script [bico](https://github.com/holukas/bico), which
  also compressed the resulting CSV files to `gz` files (`gzipped`).
- Added new filetype `GENERIC-CSV-HEADER-1ROW-TS-MIDDLE-FULL-NS-20HZ`, which corresponds to a CSV file with
  one header row with variable names, a timestamp that describes the middle of the averaging period, whereby
  the timestamp also includes nanoseconds. Time resolution of the file is 20 Hz.

### Changes

- Renamed class `TurbFlux` to `WindRotation2D` and updated code a bit, e.g., now it is possible to get
  rotated values for all three wind components (`u'`, `v'`, `w'`) in addition to the rotated
  scalar `c'`. (`diive.pkgs.flux.hires.windrotation.WindRotation2D`)
- Renamed filetypes: all filetypes now use the dash instead of an underscore
- Renamed filetype to `ETH-RECORD-DAT-20HZ`: this filetype originates from the new eddy covariance real-time
  logging script `rECord` (currently not open source)
- Missing values are now defined for all files
  as: `NA_VALUES: [ -9999, -6999, -999, "nan", "NaN", "NAN", "NA", "inf", "-inf", "-" ]`

## [0.70.1] - 2024-03-01

- Updated (and cleaned) notebook `StepwiseMeteoScreeningFromDatabase.ipynb`

## [0.70.0] - 2024-02-28

### New features

- In `StepwiseOutlierDetection`, it is now possible to re-run an outlier detection method. The re-run(s)
  would produce flag(s) with the same name(s) as for the first (original) run. Therefore, an integer is added
  to the flag name. For example, if the test z-score daytime/nighttime is run the first time, it produces the
  flag with the name `FLAG_TA_T1_2_1_OUTLIER_ZSCOREDTNT_TEST`. When the test is run again (e.g. with different
  settings) then the name of the flag of this second run is `FLAG_TA_T1_2_1_OUTLIER_ZSCOREDTNT_2_TEST`,
  etc ... The script now checks whether a flag of the same name was already created, in which case an
  integer is added to the flag name. These re-runs are now available in addition to the `repeat=True` keyword.
  (`diive.pkgs.preprocessing.outlier_detection.stepwiseoutlierdetection.StepwiseOutlierDetection.addflag`)
  Example:
    - `METHOD` with `SETTINGS` is applied with `repeat=True` and therefore repeated until no more outliers
      were found with these settings. The name of the flag produced is `TEST_METHOD_FLAG`.
    - Next, `METHOD` is applied again with `repeat=True`, but this time with different `SETTINGS`. Like before,
      the test is repeated until no more outliers were found with the new settings. The name of the flag produced
      is `TEST_METHOD_2_FLAG`.
    - `METHOD` can be re-run any number of times, each time producing a new
      flag: `TEST_METHOD_3_FLAG`, `TEST_METHOD_4_FLAG`, ...
- Added new function to format timestamps to FLUXNET ISO
  format (`YYYYMMDDhhmm`) (`diive.core.times.times.format_timestamp_to_fluxnet_format`)

### Bugfixes

- Refactored and fixed class to reformat data for FLUXNET
  upload (`diive.pkgs.formats.fluxnet.FormatEddyProFluxnetFileForUpload`)
- Fixed `None` error when reading data files (`diive.core.io.filereader.DataFileReader._parse_file`)

### Notebooks

- Updated notebook `FormatEddyProFluxnetFileForUpload.ipynb`

## [0.69.0] - 2024-02-23

### New features

- Added new functions to extract info from a binary that was stored as
  integer. These functions convert a subrange of bits from an integer or an integer series to floats with an
  optional gain applied. See docstring of the respective functions for more
  info. (`diive.pkgs.binary.extract.get_encoded_value_from_int`) (`diive.pkgs.binary.extract.get_encoded_value_series`)
- Added new filetype `RECORD_DAT_20HZ` (`diive/configs/filetypes/RECORD_DAT_20HZ.yml`) for eddy covariance
  high-resolution (20Hz) raw data files recorded by the ETH `rECord` logging script.

## [0.68.1] - 2024-02-05

- Fixed bugs in `FluxProcessingChain`, flag creation for missing values did not work because of the missing `repeat`
  keyword (`diive.pkgs.fluxprocessingchain.fluxprocessingchain.FluxProcessingChain`)

## [0.68.0] - 2024-01-30

### Updates to stepwise outlier detection

Harmonized the way outlier flags are calculated. Outlier flags are all based on the same base
class `diive.core.base.flagbase.FlagBase` like before, but the base class now includes more code that
is shared by the different outlier detection methods. For example, `FlagBase` includes a method that
enables repeated execution of a single outlier detection method multiple times until all outliers
are removed. Results from all iterations are then combined into one single flag.

The class `StepwiseMeteoScreeningDb` that makes direct use of the stepwise outlier detection was
adjusted accordingly.

### Notebooks

- Updated notebook `StepwiseMeteoScreeningFromDatabase.ipynb`

### Removed features

- Removed outlier test based on seasonal-trend decomposition and z-score calculations (`OutlierSTLRZ`).
  The test worked in principle, but at the moment it is unclear how to set reliable parameters. In addition
  the test is slow when used with multiple years of high-resolution data. De-activated for the moment.

## [0.67.1] - 2024-01-10

- Updated: many docstrings.

## [0.67.0] - 2024-01-09

### Updates to flux processing chain

The flux processing chain was updated in an attempt to make processing more streamlined and easier to follow. One of the
biggest changes is the implementation of the `repeat` keyword for outlier tests. With this keyword set to `True`, the
respective test is repeated until no more outliers can be found. How the flux processing chain can be used is shown in
the updated `FluxProcessingChain`notebook (`notebooks/FluxProcessingChain/FluxProcessingChain.ipynb`).

### New features

- Added new class `QuickFluxProcessingChain`, which allows to quickly execute a simplified version of the flux
  processing chain. This quick version runs with a lot of default values and thus not a lot of user input is needed,
  only some basic settings. (`diive.pkgs.fluxprocessingchain.fluxprocessingchain.QuickFluxProcessingChain`)
- Added new repeater function for outlier detection: `repeater` is wrapper that allows to execute an outlier detection
  method multiple times, where each iteration gets its own outlier flag. As an example: the simple z-score test is run
  a first time and then repeated until no more outliers are found. Each iteration outputs a flag. This is now used in
  the `StepwiseOutlierDetection` and thus the flux processing chain Level-3.2 (outlier detection) and the meteoscreening
  in `StepwiseMeteoScreeningDb` (not yet checked in this update). To repeat an outlier method use the `repeat` keyword
  arg (see the `FluxProcessingChain` notebook for examples).(
  `diive.pkgs.preprocessing.outlier_detection.repeater.repeater`)
- Added new function `filter_strings_by_elements`: Returns a list of strings from list1 that contain all of the elements
  in list2.(`core.funcs.funcs.filter_strings_by_elements`)
- Added new function `flag_steadiness_horizontal_wind_eddypro_test`: Create flag for steadiness of horizontal wind u
  from the sonic anemometer. Makes direct use of the EddyPro output files and converts the flag to a standardized 0/1
  flag.(`pkgs.qaqc.eddyproflags.flag_steadiness_horizontal_wind_eddypro_test`)

### Changes

- Added automatic calculation of daytime and nighttime flags whenever the flux processing chain is started
  flags (`diive.pkgs.fluxprocessingchain.fluxprocessingchain.FluxProcessingChain._add_swinpot_dt_nt_flag`)

### Removed features

- Removed class `ThymeBoostOutlier` for outlier detection. At the moment it was not possible to get it to work properly.

### Changes

- It appears that the kwarg `fmt` is used slightly differently for `plot_date` and `plot` in `matplotlib`. It seems it
  is always defined for `plot_date`, while it is optional for `plot`. Now using `fmt` kwarg to avoid the warning:
  *UserWarning: marker is redundantly defined by the 'marker' keyword argument and the fmt string "o" (-> marker='o').
  The keyword argument will take precedence.* Therefore using 'fmt="X"' instead of 'marker="X"'. See also
  answer [here](https://stackoverflow.com/questions/69188540/userwarning-marker-is-redundantly-defined-by-the-marker-keyword-argument-when)

### Environment

- Removed `thymeboost`

## [0.66.0] - 2023-11-02

### New features

- Added new class `ScatterXY`: a simple scatter plot that supports bins (`core.plotting.scatter.ScatterXY`)

![diive](images/ScatterXY_diive_v0.66.0.png)

### Notebooks

- Added notebook `notebooks/Plotting/ScatterXY.ipynb`

## [0.64.0] - 2023-10-31

### New features

- Added new class `DaytimeNighttimeFlag` to calculate daytime flag (1=daytime, 0=nighttime),
  nighttime flag (1=nighttime, 0=daytime) and potential radiation from latitude and
  longitude (`diive.pkgs.createvar.daynightflag.DaytimeNighttimeFlag`)

### Additions

- Added support for N2O and CH4 fluxes during the calculation of the `QCF` quality flag in class `FlagQCF`
- Added first code for USTAR threshold detection for NEE

### Notebooks

- Added new notebook `notebooks/CalculateVariable/Daytime_and_nighttime_flag.ipynb`

## [0.63.1] - 2023-10-25

### Changes

- `diive` repository is now hosted on GitHub.

### Additions

- Added first code for XGBoost gap-filling, not production-ready yet
- Added check if enough columns for lagging features in class `RandomForestTS`
- Added more details in report for class `FluxStorageCorrectionSinglePointEddyPro`

### Bugfixes

- Fixed check in `RandomForestTS` for bug in `QuickFillRFTS`: number of available columns was checked too early
- Fixed `QuickFillRFTS` implementation in `OutlierSTLRZ`
- Fixed `QuickFillRFTS` implementation in `ThymeBoostOutlier`

### Environment

- Added new package [xgboost](https://xgboost.readthedocs.io/en/stable/#)
- Updated all packages

## [0.63.0] - 2023-10-05

### New features

- Implemented feature reduction (permutation importance) as separate method in `RandomForestTS`
- Added new function to set values within specified time ranges to a constant
  value(`pkgs.corrections.setto_value.setto_value`)
    - The function is now also implemented as method
      in `StepwiseMeteoScreeningDb` (`pkgs.qaqc.meteoscreening.StepwiseMeteoScreeningDb.correction_setto_value`)

### Notebooks

- Updated notebook `notebooks/GapFilling/RandomForestGapFilling.ipynb`
- Updated notebook `notebooks/GapFilling/QuickRandomForestGapFilling.ipynb`
- Updated notebook `notebooks/MeteoScreening/StepwiseMeteoScreeningFromDatabase.ipynb`

### Environment

- Added new package [SHAP](https://shap.readthedocs.io/en/latest/)
- Added new package [eli5](https://pypi.org/project/eli5/)

### Tests

- Updated testcase for gap-filling with random
  forest (`test_gapfilling.TestGapFilling.test_gapfilling_randomforest`)

## [0.62.0] - 2023-10-01

### New features

- Re-implemented gap-filling of long-term time series spanning multiple years, where the model
  to gap-fill a specific year is built from data from the respective year and its two closest
  neighboring years. (`pkgs.gapfilling.randomforest_ts.LongTermRandomForestTS`)

### Bugfixes

- Fixed bug in `StepwiseMeteoScreeningDb` where position of `return` during setup was incorrect

## [0.61.0] - 2023-09-28

### New features

- Added function to calculate the daily correlation between two time
  series (`pkgs.analyses.correlation.daily_correlation`)
- Added function to calculate potential radiation (`pkgs.createvar.potentialradiation.potrad`)

### Bugfixes

- Fixed bug in `StepwiseMeteoScreeningDb` where the subclass `StepwiseOutlierDetection`
  did not use the already sanitized timestamp from the parent class, but sanitized the timestamp
  a second time, leading to potentially erroneous and irregular timestamps.

### Changes

- `RandomForestTS` now has the following functions included as methods:
    - `steplagged_variants`: includes lagged variants of features
    - `include_timestamp_as_cols`: includes timestamp info as data columns
    - `add_continuous_record_number`: adds continuous record number as new column
    - `sanitize`: validates and prepares timestamps for further processing
- `RandomForestTS` now outputs an additional predictions column where predictions from
  the full model and predictions from the fallback model are collected
- Renamed function `steplagged_variants` to `lagged_variants` (`core.dfun.frames.lagged_variants`)
- Updated function `lagged_variants`: now accepts a list of lag times. This makes it possible
  to lag variables in both directions, i.e., the observed value can be paired with values before
  and after the actual time. For example, the variable `TA` is the observed value at the current
  timestamp, `TA-1` is the value from the preceding record, and `TA+1` is the value from the next
  record. Using values from the next record can be useful when modeling observations using data
  from a neighboring measurement location that has similar records but lagged in time due to
  distance.
- Updated README

### Tests

- Updated testcase for gap-filling with random
  forest (`test_gapfilling.TestGapFilling.test_gapfilling_randomforest`)

### Notebooks

- Updated `notebooks/MeteoScreening/StepwiseMeteoScreeningFromDatabase.ipynb`

### Additions

- Added more args for better control of `TimestampSanitizer` (`core.times.times.TimestampSanitizer`)
- Refined various docstrings

## [0.60.0] - 2023-09-17

### New features

- Added new class for optimizing random forest parameters (`pkgs.gapfilling.randomforest_ts.OptimizeParamsRFTS`)
- Added new plots for prediction error and residuals (`core.ml.common.plot_prediction_residuals_error_regr`)
- Added function that adds a continuous record number as new column in a dataframe. This
  could be useful to include as feature in gap-filling models for long-term datasets spanning multiple years.
  (`core.dfun.frames.add_continuous_record_number`)

### Changes

- When reading CSV files with pandas `.read_csv()`, the arg `mangle_dupe_cols=True`
  was removed because it is deprecated since pandas 2.0 ...
- ... therefore the check for duplicate column names in class `ColumnNamesSanitizer`
  has been refactored. In case of duplicate columns names, an integer suffix is added to
  the column name. For example: `VAR` is renamed to `VAR.1` if it already exists in the
  dataframe. In case `VAR.1` also already exists, it is renamed to `VAR.2`, and so on.
  The integer suffix is increased until the variable name is unique. (`core.io.filereader.ColumnNamesSanitizer`)
- Similarly, when reading CSV files with pandas `.read_csv()`, the arg `date_parser` was
  removed because it is deprecated since pandas 2.0. When reading a CSV, the arg `date_format`
  is now used instead. The input format remains unchanged, it is still a string giving the datetime
  format, such as `"%Y%m%d%H%M"`.
- The random feature variable is now generated using the same random state as the
  model. (`pkgs.gapfilling.randomforest_ts.RandomForestTS`)
- Similarly, `train_test_split` is now also using the same random state as the
  model. (`pkgs.gapfilling.randomforest_ts.RandomForestTS`)

### Notebooks

- Added new notebook `notebooks/GapFilling/RandomForestParamOptimization.ipynb`

### Tests

- Added testcase for loading dataframe from parquet file (`test_loaddata.TestLoadFiletypes.test_exampledata_parquet`)
- Added testcase for gap-filling with random forest (`test_gapfilling.TestGapFilling.test_gapfilling_randomforest`)

### Environment

- Updated `poetry` to latest version `1.6.1`
- Updated all packages to their latest versions
- Added new package [yellowbrick](https://www.scikit-yb.org/en/latest/)

## [0.59.0] - 2023-09-14

### MeteoScreening from database - update

The class `StepwiseMeteoScreeningDb`, which is used for quality-screening of meteo data
stored in the ETH Grassland Sciences database, has been refactored. It is now using the
previously introduced class `StepwiseOutlierDetection` for outlier
tests. (`pkgs.qaqc.meteoscreening.StepwiseMeteoScreeningDb`)

### Removed

The following classes are no longer used and were removed from step-wise outlier detection:

- Removed z-score IQR test, too unreliable (`pkgs.outlierdetection.zscore.zScoreIQR`)
- Similarly, removed seasonal trend decomposition that used z-score IQR test, too
  unreliable (`pkgs.outlierdetection.seasonaltrend.OutlierSTLRIQRZ`)

### Notebooks

- Updated notebook `notebooks/MeteoScreening/StepwiseMeteoScreeningFromDatabase.ipynb`

## [0.58.1] - 2023-09-13

### Notebooks

- Added new notebook `notebooks/GapFilling/RandomForestGapFilling.ipynb`
- Added new notebook `notebooks/GapFilling/QuickRandomForestGapFilling.ipynb`
- Added new notebook `notebooks/Workbench/Remove_unneeded_cols.ipynb`

## [0.58.0] - 2023-09-07

### Random forest update

The class `RandomForestTS` has been refactored. In essence, it still uses the same
`RandomForestRegressor` as before, but now outputs feature importances additionally
as computed by permutation. More details about permutation importance can be found
in scikit's official documentation
here: [Permutation feature importance](https://scikit-learn.org/stable/modules/permutation_importance.html).

When the model is trained using `.trainmodel()`, a random variable is included as additional
feature. Permutation importances of all features - including the random variable - are then
analyzed. Variables that yield a lower importance score than the random variables are removed
from the dataset and are not used to build the model. Typically, the permutation importance for
the random variable is very close to zero or even negative.

The built-in importance calculation in the `RandomForestRegressor` uses the Gini importance,
an impurity-based feature importance that favors high cardinality features over low cardinality
features. This is not ideal in case of time series data that is combined with categorical data.
Permutation importance is therefore a better indicator whether a variable included in the model
is an important predictor or not.

The class now splits input data into training and testing datasets (holdout set). By
default, the training set comprises 75% of the input data, the testing set 25%. After
the model was trained, it is tested on the testing set. This should give a
better indication of how well the model works on unseen data.

Once `.trainmodel()` is finished, the model is stored internally and can be used to gap-fill
the target variable by calling `.fillgaps()`.

In addition, the class now offers improved output with additional text output and plots
that give more info about model training, testing and application during gap-filling.

`RandomForestTS` has also been streamlined. The option to include timestamp info as features
(e.g., a column describing the season of the respective record) during model building is now
its own function (`.include_timestamp_as_cols()`) and was removed from the class.

### New features

- New class `QuickFillRFTS` that uses `RandomForestTS` in the background to quickly fill time series
  data (`pkgs.gapfilling.randomforest_ts.QuickFillRFTS`)
- New function to include timestamp info as features, e.g. YEAR and DOY (`core.times.times.include_timestamp_as_cols`)
- New function to calculate various model scores, e.g. mean absolute error, R2 and
  more (`core.ml.common.prediction_scores_regr`)
- New function to insert the meteorological season (Northern hemisphere) as variable (`core.times.times.insert_season`).
  For each record in the time series, the seasonal info between spring (March, April, May) and winter (December,
  January, February) is added as integer number (0=spring, summer=1, autumn=2, winter=3).

### Additions

- Added new example dataset, comprising ecosystem fluxes between 1997 and 2022 from the
  [ICOS Class 1 Ecosystem station CH-Dav](https://www.swissfluxnet.ethz.ch/index.php/sites/ch-dav-davos/site-info-ch-dav/).
  This dataset will be used for testing code on long-term time series. The dataset is stored in the `parquet`
  file format, which allows fast loading and saving of datafiles in combination with good compression.
  The simplest way to load the dataset is to use:

```python
from diive.configs.exampledata import load_exampledata_parquet

df = load_exampledata_parquet()
```

### Changes

- Updated README with installation details

### Notebooks

- Updated notebook `notebooks/CalculateVariable/Calculate_VPD_from_TA_and_RH.ipynb`

## [0.57.1] - 2023-08-23

### Changes

Updates to class `FormatEddyProFluxnetFileForUpload`, for quickly formatting the EddyPro _fluxnet_
output file to comply with [FLUXNET](https://fluxnet.org/) requirements for uploading data.

### Additions

- **Formatting EddyPro _fluxnet_ files for upload to FLUXNET**: `FormatEddyProFluxnetFileForUpload`

    - Added new method to rename variables from the EddyPro _fluxnet_ file to comply
      with [FLUXNET variable codes](http://www.europe-fluxdata.eu/home/guidelines/how-to-submit-data/variables-codes).
      `._rename_to_variable_codes()`
    - Added new method to remove errneous time periods from dataset `.remove_erroneous_data()`
    - Added new method to remove fluxes from time periods of insufficient signal strength / AGC
      `.remove_low_signal_data()`

### Bugfixes

- Fixed bug: when data points are removed manually using class `ManualRemoval` and the data to be removed
  is a single datetime (e.g., `2005-07-05 23:15:00`) then the removal now also works if the
  provided datetime is not found in the time series. Previously, the class raised the error that
  the provided datetime is not part of the index. (`pkgs.outlierdetection.manualremoval.ManualRemoval`)

### Notebooks

- Updated notebook `notebooks/Formats\FormatEddyProFluxnetFileForUpload.ipynb` to version `3`

## [0.57.0] - 2023-08-22

### Changes

- Relaxed conditions a bit when inferring time resolution of time
  series (`core.times.times.timestamp_infer_freq_progressively`, `core.times.times.timestamp_infer_freq_from_timedelta`)

### Additions

- When reading parquet files, the TimestampSanitizer is applied by default to detect e.g. the time resolution
  of the time series. Parquet files do not store info on time resolution like it is stored in pandas dataframes
  (e.g. `30T` for 30MIN time resolution), even if the dataframe containing that info was saved to a parquet file.

### Bugfixes

- Fixed bug where interactive time series plot did not show in Jupyter notebooks (`core.plotting.timeseries.TimeSeries`)
- Fixed bug where certain parts of the flux processing chain could not be used for the sensible heat flux `H`.
  The issue was that `H` is calculated from sonic temperature (`T_SONIC` in EddyPro `_fluxnet_` output files),
  which was not considered in function `pkgs.flux.common.detect_flux_basevar`.
- Fixed bug: interactive plotting in notebooks using `bokeh` did not work. The reason was that the `bokeh` plot
  tools (controls) `ZoomInTool()` and `ZoomOutTool()` do not seem to work anymore. Both tools are now deactivated.

### Notebooks

- Added new notebook for simple (interactive) time series plotting `notebooks/Plotting/TimeSeries.ipynb`
- Updated notebook `notebooks/FluxProcessingChain/FluxProcessingChain.ipynb` to version 3

## [0.55.0] - 2023-08-18

This update focuses on the flux processing chain, in particular the creation of the extended
quality flags, the flux storage correction and the creation of the overall quality flag `QCF`.

### New Features

- Added new class `StepwiseOutlierDetection` that can be used for general outlier detection in
  time series data. It is based on the `StepwiseMeteoScreeningDb` class introduced in v0.50.0,
  but aims to be more generally applicable to all sorts of time series data stored in
  files (`pkgs.outlierdetection.stepwiseoutlierdetection.StepwiseOutlierDetection`)
- Added new outlier detection class that identifies outliers based on seasonal-trend decomposition
  and z-score calculations (`pkgs.outlierdetection.seasonaltrend.OutlierSTLRZ`)
- Added new outlier detection class that flags values based on absolute limits that can be defined
  separately for daytime and nighttime (`pkgs.outlierdetection.absolutelimits.AbsoluteLimitsDaytimeNighttime`)
- Added small functions to directly save (`core.io.files.save_as_parquet`) and
  load (`core.io.files.load_parquet`) parquet files. Parquet files offer fast loading and saving in
  combination with good compression. For more information about the Parquet format
  see [here](https://parquet.apache.org/)

### Additions

- **Angle-of-attack**: The angle-of-attack test can now be used during QC flag creation
  (`pkgs.fluxprocessingchain.level2_qualityflags.FluxQualityFlagsLevel2.angle_of_attack_test`)
- Various smaller additions

### Changes

- Renamed class `FluxQualityFlagsLevel2` to `FluxQualityFlagsLevel2EddyPro` because it is directly based
  on the EddyPro output (`pkgs.fluxprocessingchain.level2_qualityflags.FluxQualityFlagsLevel2EddyPro`)
- Renamed class `FluxStorageCorrectionSinglePoint`
  to `FluxStorageCorrectionSinglePointEddyPro` (
  `pkgs.fluxprocessingchain.level31_storagecorrection.FluxStorageCorrectionSinglePointEddyPro`)
- Refactored creation of flux quality
  flags (`pkgs.fluxprocessingchain.level2_qualityflags.FluxQualityFlagsLevel2EddyPro`)
- **Missing storage correction terms** are now gap-filled using random forest before the storage terms are
  added to the flux. For some records, the calculated flux was available but the storage term was missing, resulting
  in a missing storage-corrected flux (example: 97% of fluxes had storage term available, but for 3% it was missing).
  The gap-filling makes sure that each flux values has a corresponding storage term and thus more values are
  available for further processing. The gap-filling is done solely based on timestamp information, such as DOY
  and hour. (`pkgs.fluxprocessingchain.level31_storagecorrection.FluxStorageCorrectionSinglePoint`)
- The **outlier detection using z-scores for daytime and nighttime data** uses latitude/longitude settings to
  calculate daytime/nighttime via `pkgs.createvar.daynightflag.nighttime_flag_from_latlon`. Before z-score
  calculation, the time resolution of the time series is now checked and assigned automatically.
  (`pkgs.outlierdetection.zscore.zScoreDaytimeNighttime`)
- Removed `pkgs.fluxprocessingchain.level32_outlierremoval.FluxOutlierRemovalLevel32` since flux outlier
  removal is now done in the generally applicable class `StepwiseOutlierDetection` (see new features)
- Various smaller changes and refactorings

### Environment

- Updated `poetry` to newest version `v1.5.1`. The `lock` files have a new format since `v1.3.0`.
- Created new `lock` file for `poetry`.
- Added new package `pyarrow`.
- Added new package `pymannkendall` (see [GitHub](https://pypi.org/project/pymannkendall/)) to analyze
  time series data for trends. Functions of this package are not yet implemented in `diive`.

### Notebooks

- Added new notebook for loading and saving parquet files in `notebooks/Formats/LoadSaveParquetFile.ipynb`
- **Flux processing chain**: Added new notebook for flux post-processing
  in `notebooks/FluxProcessingChain/FluxProcessingChain.ipynb`.

## [0.54.0] - 2023-07-16

### New Features

- Identify critical heat days for ecosytem flux NEE (net ecosystem exchange, based on air temperature and VPD
  (`pkgs.flux.criticalheatdays.FluxCriticalHeatDaysP95`)
- Calculate z-aggregates in classes of x and y (`pkgs.analyses.quantilexyaggz.QuantileXYAggZ`)
- Plot heatmap from pivoted dataframe, using x,y,z values (`core.plotting.heatmap_xyz.HeatmapPivotXYZ`)
- Calculate stats for time series and store results in dataframe (`core.dfun.stats.sstats`)
- New helper function to load and merge files of a specific filetype (`core.io.files.loadfiles`)

### Additions

- Added more parameters when formatting EddyPro _fluxnet_ file for FLUXNET
  (`pkgs.formats.fluxnet.FormatEddyProFluxnetFileForUpload`)

### Changes

- Removed left-over code
- Multiple smaller refactorings

### Notebooks

- Added new notebook for calculating VPD in `notebooks/CalculateVariable/Calculate_VPD_from_TA_and_RH.ipynb`
- Added new notebook for calculating time series stats `notebooks/Stats/TimeSeriesStats.ipynb`
- Added new notebook for formatting EddyPro output for upload to
  FLUXNET `notebooks/Formats/FormatEddyProFluxnetFileForUpload.ipynb`

## [0.53.3] - 2023-04-23

### Notebooks

- Added new notebooks for reading data files (ICOS BM files)
- Added additional output to other notebooks
- Added new notebook section `Workbench` for practical use cases

### Additions

- New filetype `configs/filetypes/ICOS_H1R_CSVZIP_1MIN.yml`

## [0.53.2] - 2023-04-23

### Changes

- Added more output for detecting frequency from timeseries index (`core.times.times.DetectFrequency`)
    - The associated functions have been updated accordingly: `core.times.times.timestamp_infer_freq_from_fullset`,
      `core.times.times.timestamp_infer_freq_progressively`, `core.times.times.timestamp_infer_freq_from_timedelta`
    - Added new notebook (`notebooks/TimeStamps/Detect_time_resolution.ipynb` )
    - Added new unittest (`tests/test_timestamps.py`)

## [0.53.1] - 2023-04-18

### Changes

- **GapFinder** now gives by default sorted output, i.e. the output dataframe shows start and
  end date for the largest gaps first (`pkgs.analyses.gapfinder.GapFinder`)

### Notebooks

- Added new notebook for **finding gaps in time series** in `notebooks/Analyses/GapFinder.ipynb`
- Added new notebook for **time functions** in `notebooks/TimeFunctions/times.ipynb`

### Other

- New repository branch `indev` is used as developement branch from now on
- Branch `main` will contain code from the most recent release

## [0.53.0] - 2023-04-17

This update focuses on wind direction time series and adds the first example notebooks
to `diive`. From now on, new example notebooks will be added regularly.

### New features

- **Wind direction offset correction**: Compare yearly wind direction histograms to
  reference, detect offset in comparison to reference and correct wind directions
  for offset per year (`pkgs.corrections.winddiroffset.WindDirOffset`)
- **Wind direction aggregation**: Calculate mean etc. of wind direction in
  degrees (`core.funcs.funcs.winddirection_agg_kanda`)

### Notebooks

- Added new notebook for **wind direction offset correction** in `notebooks/Corrections/WindDirectionOffset.ipynb`
- Added new notebok for **reading ICOS BM files** in `notebooks/ReadFiles/Read_data_from_ICOS_BM_files.ipynb`

### Changes

- **Histogram analysis** now accepts pandas Series as input (`pkgs.analyses.histogram.Histogram`)

### Additions

- Added unittests for reading (some) filetypes

## [0.52.7] - 2023-03-16

### Additions

- The DataFileReader can now directly read zipped files (`core.io.filereader.DataFileReader`)
- **Interactive time series plot**: (`core.plotting.timeseries.TimeSeries.plot_interactive`)
    - added x- and y-axis to the plots
    - new parameters `width` and `height` allow to control the size of the plot
    - more controls such as undo/redo and zoom in/zoom out buttons were added
- The filetypes defined in `diive/configs/filetypes` now accept the setting `COMPRESSION: "zip"`.
  In essence, this allows to read zipped files directly.
- New filetype `ICOS_H2R_CSVZIP_10S`

### Changes

- Compression in filetypes is now given as `COMPRESSION: "None"` for no compression,
  and `COMPRESSION: "zip"` for zipped CSV files.

## [0.52.6] - 2023-03-12

### Additions

- `LocalSD` in `StepwiseMeteoScreeningDb` now accepts the parameter `winsize` to
  define the size of the rolling window (default `None`, in which case the window
  size is calculated automatically as 1/20 of the number of records).
  (`pkgs.qaqc.meteoscreening.StepwiseMeteoScreeningDb.flag_outliers_localsd_test`)

### Bugfix

- Fixed bug: outlier test `LocalSD` did not consider user input `n_sd`
  (`pkgs.qaqc.meteoscreening.StepwiseMeteoScreeningDb.flag_outliers_localsd_test`)

## [0.52.4, 0.52.5] - 2023-03-10

### Bugfix

- Fixed bug: during resampling, the info for the tag `data_version` was incorrectly
  stored in tag `freq`. (`pkgs.qaqc.meteoscreening.StepwiseMeteoScreeningDb.resample`)

## [0.52.3] - 2023-03-10

### Additions

- Added plotting library `bokeh` to dependencies

### Changes

- When combining data of different time resolutions, the data are now combined using
  `.combine_first()` instead of `.concat()` to avoid duplicates during merging. This
  should work reliably because data of the highest resolution are available first, and then
  lower resolution upsampled (backfilled) data are added, filling gaps in the high
  resolution data. Because gaps are filled, overlaps between the two resolutions are avoided.
  With `.concat()`, gaps were not filled, but timestamps were simply added as new records,
  and thus duplicates in the timestamp occurred.
  (`pkgs.qaqc.meteoscreening.StepwiseMeteoScreeningDb._harmonize_timeresolution`)
- Updated dependencies to newest possible versions

## [0.52.2] - 2023-03-09

### Changes

- Removed the packages `jupyterlab` and `jupyter-bokeh` from dependencies, because
  the latter caused issues when trying to install `diive` in a `conda` environment
  on a shared machine. Both dependencies are still listed in the `pyproject.toml`
  file as `dev` dependencies. It makes sense to keep both packages separate from
  `diive` because they are specifically for `jupyter` notebooks and not strictly
  related to `diive` functionality.

## [0.52.1] - 2023-03-07

### Additions

- In `StepwiseMeteoScreeningDb` the current cleaned timeseries can now be
  plotted with `showplot_current_cleaned`.
- Timeseries can now be plotted using the `bokeh` library. This plot are interactive
  and can be directly used in jupyter notebooks. (`core.plotting.timeseries.TimeSeries`)
- Added new plotting package `jupyter_bokeh` for interactive plotting in Jupyter lab.
- Added new plotting package `seaborn`.

### Bugfixes

- `StepwiseMeteoScreeningDb` now works on a copy of the input data to avoid
  unintended data overwrite of input.

## [0.52.0] - 2023-03-06

### New Features

- **Data formats**: Added new package `diive/pkgs/formats` that assists in converting
  data outputs to formats required e.g. for data sharing with FLUXNET.
    - Convert the EddyPro `_fluxnet_` output file to the FLUXNET data format for
      data upload (data sharing). (`pkgs.formats.fluxnet.ConvertEddyProFluxnetFileForUpload`)
- **Insert timestamp column**: Insert timestamp column that shows the START, END
  or MIDDLE time of the averaging interval (`core.times.times.insert_timestamp`)
- **Manual removal of data points**: Flag manually defined data points as outliers.
  (`pkgs.outlierdetection.manualremoval.ManualRemoval`)

### Additions

Added additional outlier detection algorithms
to `StepwiseMeteoScreeningDb` (`pkgs.qaqc.meteoscreening.StepwiseMeteoScreeningDb`):

- Added local outlier factor test, across all data
  (`pkgs.qaqc.meteoscreening.StepwiseMeteoScreeningDb.flag_outliers_lof_test`)
- Added local outlier factor test, separately for daytime and nighttime
  (`pkgs.qaqc.meteoscreening.StepwiseMeteoScreeningDb.flag_outliers_lof_dtnt_test`)

## [0.51.0] - 2023-03-03

### Random uncertainty

- Implemented random flux uncertainty calculation, based on Holliner and Richardson (2005)
  and Pastorello et al. (2020). Calculations also include a first estimate of the error
  propagation when summing up flux values to annual sums. See end of CHANGELOG for links to references.
  (`pkgs.flux.uncertainty.RandomUncertaintyPAS20`)

### Additions

- Added example data in `diive/configs/exampledata`, including functions to load the data.

### Changes

- In `core.io.filereader`, the following classes now also accept `output_middle_timestamp`
  (boolean with default `True`) as parameter: `MultiDataFileReader`, `ReadFileType`,`DataFileReader`.
  This allows to keep the original timestamp of the data.
- Some minor plotting adjustments

## [0.50.0] - 2023-02-12

### StepwiseMeteoScreeningDb

**Stepwise quality-screening of meteorological data, directly from the database**

In this update, the stepwise meteoscreening directly from the database introduced in the
previous update was further refined and extended, with additional outlier tests and corrections
implemented. The stepwise meteoscreening allows to perform step-by-step quality tests on
meteorological. A preview plot after running a test is shown and the user can decide if
results are satisfactory or if the same test with different parameters should be re-run.
Once results are satisfactory, the respective test flag is added to the data. After running
the desired tests, an overall flag `QCF` is calculated from all individual tests.

In addition to the creation of quality flags, the stepwise screening allows to correct
data for common issues. For example, short-wave radiation sensors often measure negative
values during the night. These negative values are useful because they give info about
the accuracy and precision of the sensor. In this case, values during the night should
be zero. Instead of cutting off negative values, `diive` detects the nighttime offset
for each day and then calculates a correction slope between individual days. This way,
the daytime values are also corrected.

After quality-screening and corrections, data are resampled to 30MIN time resolution.

At the moment, the stepwise meteoscreening works for data downloaded from the `InfluxDB`
database. The screening respects the database format (including tags) and prepares
the screened, corrected and resampled data for direct database upload.

Due to its modular approach, the stepwise screening can be easily adjusted
to work with any type of data files. This adjustment will be done in one of the next
updates.

### Changes

- Renamed class `MetScrDbMeasurementVars`
  to `StepwiseMeteoScreeningDb` (`pkgs.qaqc.meteoscreening.StepwiseMeteoScreeningDb`)

### Additions

- **Stepwise MeteoScreening**:
  Added access to multiple methods for easy stepwise execution:
    - Added local SD outlier test (`pkgs.qaqc.meteoscreening.StepwiseMeteoScreeningDb.flag_outliers_localsd_test`)
    - Added absolute limits outlier test (`pkgs.qaqc.meteoscreening.StepwiseMeteoScreeningDb.flag_outliers_abslim_test`)
    - Added correction to remove radiation zero
      offset (`pkgs.qaqc.meteoscreening.StepwiseMeteoScreeningDb.correction_remove_radiation_zero_offset`)
    - Added correction to remove relative humidity
      offset (`pkgs.qaqc.meteoscreening.StepwiseMeteoScreeningDb.correction_remove_relativehumidity_offset`)
    - Added correction to set values above a threshold to
      threshold (`pkgs.qaqc.meteoscreening.StepwiseMeteoScreeningDb.correction_setto_max_threshold`)
    - Added correction to set values below a threshold to
      threshold (`pkgs.qaqc.meteoscreening.StepwiseMeteoScreeningDb.correction_setto_min_threshold`)
    - Added comparison plot before/after QC and
      corrections (`pkgs.qaqc.meteoscreening.StepwiseMeteoScreeningDb.showplot_resampled`)

## [0.49.0] - 2023-02-10

### New Features

- **Stepwise MeteoScreening**: (`pkgs.qaqc.meteoscreening.MetScrDbMeasurementVars`)
    - **Helper class to screen time series of meteo variables directly from the
      database**. The class is optimized to work in Jupyter notebooks. Various outlier
      detection methods can be called on-demand. Outlier results are displayed and
      the user can accept the results and proceed, or repeat the step with adjusted
      method parameters. An unlimited amount of tests can be chained together. At
      the end of the screening, an overall flag is calculated from ALL single flags.
      The overall flag is then used to filter the time series.
    - **Variables**: The class allows the simultaneous quality-screening of multiple
      variables from one single measurement, e.g., multiple air temperature variables.
    - **Resampling**:Filtered time series are resampled to 30MIN time resolution.
    - **Database tags**: Is optimized to work with the InfluxDB format of the ETH
      Grassland Sciences Group. The class can handle database tags and updates tags
      after data screening and resampling.
    - **Handling different time resolutions**: One challenging aspect of the screening
      were the different time resolutions of the raw data. In some cases, the time
      resolution changed from e.g. 10MIN for older data to 1MIN for newer date. In
      cases of different time resolution, the lower resolution is upsampled to the
      higher resolution, the emerging gaps are back-filled with available data.
      Back-filling is used because the timestamp in the database always is TIMESTAMP_END,
      i.e., it gives the *end* of the averaging interval. The advantage of upsampling
      is that all outlier detection routines can be applied to the whole dataset.
      Since data are resampled to 30MIN after screening and since the TIMESTAMP_END
      is respected, the upsampling itself has no impact on resulting aggregates.

### Changes

- Generating the plot NEP penalty vs hours above threshold now requires a
  minimum of 2 bootstrap runs to calculate prediction intervals
  (`pkgs.flux.nep_penalty.NEPpenalty.plot_critical_hours`)

### Bugfixes

- Fixed bug in `BinFitter`, the parameter to set the number of predictions is now correctly
  named `n_predictions`. Similar `n_bins_x`.
- Fixed typos in functions `insert_aggregated_in_hires`, `SortingBinsMethod`, `FindOptimumRange`
  and `pkgs.analyses.optimumrange.FindOptimumRange._values_in_optimum_range` and others.
- Other typos

## [0.48.0] - 2023-02-01

### New Features

- **USTAR threshold**: (`pkgs.flux.ustarthreshold.UstarThresholdConstantScenarios`)
    - Calculates how many records of e.g. a flux variable are still available after the application
      of different USTAR thresholds. In essence, it gives an overview of the sensitivity of the
      variable to different thresholds.
- **Outlier detection, LOF across all data**: (`pkgs.outlierdetection.lof.LocalOutlierFactorAllData`)
    - Calculation of the local outlier factor across all data, i.e., no differentiation between
      daytime and nighttime data.
- **Outlier detection, increments**: (`pkgs.outlierdetection.incremental.zScoreIncremental`)
    - Based on the absolute change of on record in comparison to the previous record. These
      differences are stored as timeseries, the z-score is calculated and outliers are removed
      based on the observed differences. Works well with data that do not have a diel cycle,
      e.g. soil water content.

![diive](images/fluxUstarthreshold_UstarThresholdConstantScenarios_diive_v0.48.0.png)

## [0.47.0] - 2023-01-28

### New Features

- **Outlier detection**: LOF, local outlier factor**: (`pkgs.outlierdetection.lof.LocalOutlierFactorDaytimeNighttime`)
    - Identify outliers based on the local outlier factor, done separately for
      daytime and nighttime data
- **Multiple z-score outlier detections**:
    - Simple outlier detection based on the z-score of observations, calculated from
      mean and std from the complete timeseries. (`pkgs.outlierdetection.zscore.zScore`)
    - z-score outlier detection separately for daytime and nighttime
      data (`pkgs.outlierdetection.zscore.zScoreDaytimeNighttime`)
    - Identify outliers based on the z-score of the interquartile range data (`pkgs.outlierdetection.zscore.zScoreIQR`)
- **Outlier detection**: (`pkgs.fluxprocessingchain.level32_outlierremoval.OutlierRemovalLevel32`):
    - Class that allows to apply multiple methods for outlier detection during as part of the flux processing chain

### Changes

- **Flux Processing Chain**:
    - Worked on making the chain more accessible to users. The purpose of the modules in
      `pkgs/fluxprocessingchain` is to expose functionality to the user, i.e., they make
      functionality needed in the chain accessible to the user. This should be as easy as possible
      and this update further simplified this access. At the moment there are three modules in
      `pkgs/fluxprocessingchain/`: `level2_qualityflags.py`, `level31_storagecorrection.py` and
      `level32_outlierremoval.py`. An example for the chain is given in `fluxprocessingchain.py`.
- **QCF flag**: (`pkgs.qaqc.qcf.FlagQCF`)
    - Refactored code: the creation of overall quality flags `QCF` is now done using the same
      code for flux and meteo data. The general logic of the `QCF` calculation is that results
      from multiple quality checks that are stored as flags in the data are combined into
      one single quality flag.
- **Outlier Removal using STL**:
    - Module was renamed to `pkgs.outlierdetection.seasonaltrend.OutlierSTLRIQRZ`. It is not the
      most convenient name, I know, but it stands for **S**easonal **T**rend decomposition using
      **L**OESS, based on **R**esidual analysis of the **I**nter**Q**uartile **R**ange using **Z**-scores
- **Search files** can now search in subfolders of multiple base folders (`core.io.filereader.search_files`)

## [0.46.0] - 2023-01-23

### New Features

- **Outlier Removal using STL**: (`pkgs.outlierdetection.seasonaltrend.OutlierSTLIQR`)
    - Implemented first code to remove outliers using seasonal-srend decomposition using LOESS.
      This method divides a time series into seasonal, trend and residual components. `diive`
      uses the residuals to detect outliers based on z-score calculations.
- **Overall quality flag for meteo data**: (`pkgs.qaqc.qcf.MeteoQCF`)
    - Combines the results from multiple flags into one single flag
    - Very similar to the calculation of the flux QCF flag

### Changes

- **MeteoScreening**: (`diive/pkgs/qaqc/meteoscreening.py`)
    - Refactored most of the code relating to the quality-screening of meteo data
    - Implemented the calculation of the overall quality flag QCF
    - Two overview figures are now created at the end on the screening
    - Flags for tests used during screening are now created using a base class (`core.base.flagbase.FlagBase`)
- **Flux Processing Chain**: All modules relating to the Swiss FluxNet flux processing
  chain are now collected in the dedicated package `fluxprocessingchain`. Relevant
  modules were moved to this package, some renamed:
    - `pkgs.fluxprocessingchain.level2_qualityflags.QualityFlagsLevel2`
    - `pkgs.fluxprocessingchain.level31_storagecorrection.StorageCorrectionSinglePoint`
    - `pkgs.fluxprocessingchain.qcf.QCF`
- **Reading YAML files**: (`core.io.filereader.ConfigFileReader`)
    - Only filetype configuration files are validated, i.e. checked if they follow the
      expected file structure. However, there can be other YAML files, such as the file
      `pipes_meteo.yaml` that defines the QA/QC steps for each meteo variable. For the
      moment, only the filetype files are validated and the validation is skipped for
      the pipes file.
- Refactored calculation of nighttime flag from sun altitude: code is now vectorized
  and runs - unsurprisingly - much faster (`pkgs.createvar.nighttime_latlon.nighttime_flag_from_latlon`)
- Some smaller changes relating to text output to the console

## [0.45.0] - 2023-01-13

### New Features

- **Flux storage correction**: (`pkgs.flux.storage.StorageCorrectionSinglePoint`)
    - Calculate storage-corrected fluxes
    - Creates Level-3.1 in the flux processing chain
- **Overall quality flag**: (`pkgs.qaqc.qcf.QCF`)
    - Calculate overall quality flag from multiple individual flags

### Changes

- **Flux quality-control**: (`pkgs.qaqc.fluxes.QualityFlagsLevel2`)
    - Flags now have the string `_L2_` in their name to identify them as
      flags created during Level-2 calculations in the Swiss FluxNet flux
      processing chain.
    - All flags can now be returned to the main data
- Renamed `pkgs.qaqc.fluxes.FluxQualityControlFlag` to `pkgs.qaqc.fluxes.QualityFlagsLevel2`

## [0.44.1] - 2023-01-11

### Changes

- **Flux quality-control**: (`pkgs.qaqc.fluxes.FluxQualityControlFlag`)
    - Added heatmap plots for before/after QC comparison
    - Improved code for calculation of overall flag `QCF`
    - Improved console output

## [0.44.0] - 2023-01-09

### New Features

- **Flux quality-control**: (`pkgs.qaqc.fluxes.FluxQualityControlFlag`)
    - First implementation of quality control of ecosystem fluxes. Generates one
      overall flag (`QCF`=quality control flag) from multiple quality test results
      in EddyPro's `fluxnet` output file. The resulting `QCF` is Level-2 in the
      Swiss FluxNet processing chain,
      described [here](https://www.swissfluxnet.ethz.ch/index.php/data/ecosystem-fluxes/flux-processing-chain/).
      `QCF` is mostly based on the ICOS methodology, described
      by [Sabbatini et al. (2018)](https://doi.org/10.1515/intag-2017-0043).
- **Histogram**: (`pkgs.analyses.histogram.Histogram`)
    - Calculates histogram from time series, identifies peak distribution
- **Percentiles**: (`pkgs.analyses.quantiles.percentiles`)
    - Calculates percentiles (0-100) for a time series
- **Scatter**: Implemented first version of `core.plotting.scatter.Scatter`, which will
  be used for scatter plots in the future

### Changes

- **Critical days**: (`pkgs.flux.criticaldays.CriticalDays`)
    - Renamed Variables, now using Dcrit (instead of CRD) and nDcrit (instead of nCRD)
- **NEP Penalty**: (`pkgs.flux.nep_penalty.NEPpenalty`)
    - Code was refactored to work with NEP (net ecosystem productivity) instead of NEE
      (net ecosystem exchange)
    - CO2 penalty was renamed to the more descriptive NEP penalty
- **Sanitize column names**: implemented in `core.io.filereader.ColumnNamesSanitizer`
  Column names are now checked for duplicates. Found duplicates are renamed by adding a
  suffix to the column name. Example: `co2_mean` and `co2_mean` are renamed to
  `co2_mean.1` and `co2_mean.2`. This check is now implemented during the reading of
  the data file in `core.io.filereader.DataFileReader`.
- **Configuration files**: When reading filetype configuration files in `core.io.filereader.ConfigFileReader`,
  the resulting dictionary that contains all configurations is now validated. The validation makes
  sure the parameters for `.read_csv()` are in the proper format.
- Updated all dependencies to their newest (possible) version

### Additions

- Added support for filetype `EDDYPRO_FLUXNET_30MIN` (`configs/filetypes/EDDYPRO_FLUXNET_30MIN.yml`)

## [0.43.0] - 2022-12-08

### New Features

- **Frequency groups detection**: Data in long-term datasets are often characterized by changing time
  resolutions at which data were recorded. `core.times.times.detect_freq_groups` detects changing
  time resolutions in datasets and adds a group identifier in a new column that gives info about the
  detected time resolution in seconds, e.g., `600` for 10MIN data records. This info allows to
  address and process the different time resolutions separately during later processing, which is
  needed e.g. during data quality-screening and resampling.
- **Outlier removal using z-score**: First version of `pkgs.outlierdetection.zscore.zscoreiqr`
  Removes outliers based on the z-score of interquartile range data. Data are divided
  into 8 groups based on quantiles. The z-score is calculated for each data point
  in the respective group and based on the mean and SD of the respective group.
  The z-score threshold to identify outlier data is calculated as the max of
  z-scores found in IQR data multiplied by *factor*. z-scores above the threshold
  are marked as outliers.
- **Outlier removal using local standard deviation**: First version of `pkgs.outlierdetection.local3sd.localsd`
  Calculates mean and SD in a rolling window and marks data points outside a specified range.

### Additions

- **MeteoScreening**: Added the new parameter `resampling_aggregation` in the meteoscreening setting
  `diive/pkgs/qaqc/pipes_meteo.yaml`. For example, `TA` needs `mean`, `PRECIP` needs `sum`.

### Changes

- **MeteoScreening**: `pkgs.qaqc.meteoscreening.MeteoScreeningFromDatabaseSingleVar`
  Refactored the merging of quality-controlled 30MIN data when more than one raw data time
  resolution is involved.
- **Resampling**: `core.times.resampling.resample_series_to_30MIN`
  The minimum required values for resampling is `1`. However, this is only relevant for
  lower resolution data e.g. 10MIN and 30MIN, because for higher resolutions the calculated value
  for minimum required values yields values > 1 anyway. In addition, if data are already in
  30MIN resolution, they are still going through the resampling processing although it would not
  be necessary, because the processing includes other steps relevant to all data resolutions, such
  as the change of the timestamp from TIMESTAMP_MIDDLE to TIMESTAMP_END.

### Bugs

- Removed display bug when showing data after high-res meteoscreening in heatmap. Plot showed
  original instead of meteoscreened data

## [0.42.0] - 2022-11-27

### New Features

- **Decoupling**: Added first version of decoupling code (`pkgs.analyses.decoupling.SortingBinsMethod`).
  This allows the investigation of binned aggregates of a variable `z` in binned classes of
  `x` and `y`. For example: show mean GPP (`y`) in 5 classes of VPD (`x`), separate for
  10 classes of air temperature (`z`).

![diive](images/analysesDecoupling_sortingBinsMethod_diive_v0.42.0.png)

- **Time series plot**: `core.plotting.timeseries.TimeSeries` plots a simple time series. This will
  be the default method to plot time series.

### Changes

- **Critical days**: Several changes in `pkgs.flux.criticaldays.CriticalDays`:

    - By default, daily aggregates are now calculated from 00:00 to 00:00 (before it was
      7:00 to 07:00).
    - Added parameters for specifying the labels for the x- and y-axis in output figure
    - Added parameter for setting dpi of output figure
    - Some smaller adjustments
    - `pkgs.flux.co2penalty.CO2Penalty.plot_critical_hours`: 95% predicion bands are now
      smoothed (rolling mean)

- **CO2 penalty**: (since v0.44.0 renamed to NEP penalty)

    - Some code refactoring in `pkgs.flux.co2penalty.CO2Penalty`, e.g. relating to plot appearances

## [0.41.0] - 2022-10-05

### BinFitterBTS

- `pkgs.fits.binfitter.BinFitterBTS` fits a quadratic or linear equation to data.
- This is a refactored version of the previous `BinFitter` to allow more options.
- Implemented `pkgs.fits.binfitter.PlotBinFitterBTS` for plotting `BinFitterBTS` results
- `PlotBinFitterBTS` now allows plotting of confidence intervals for the upper and
  lower prediction bands
- The updated `BinFitterBTS` is now implemented in `pkgs.flux.criticaldays.CriticalDays`

#### Example of updated `BinFitterBTS` as used in `CriticalDays`

It is now possible to show confidence intervals for the upper and lower prediction bands.  
![diive](images/fluxCriticalDaysWithUpdatedBinFitterBTS_diive_v0.41.0.png)

### Other

- `core.plotting.heatmap_datetime.HeatmapDateTime` now accepts `figsize`
- When reading a file using `core.io.filereader.ReadFileType`, the index column is now
  parsed to a temporarily named column. After reading the file data, the temporary column
  name is renamed to the correct name. This was implemented to avoid duplicate issues
  regarding the index column when parsing the file, because a data column with the same
  name as the index column might be in the dataset.

### Bugfixes

- Fixed bug in `pkgs.gapfilling.randomforest_ts.RandomForestTS`: fallback option for
  gap-filling was never used and some gaps would remain in the time series.

## [0.40.0] - 2022-09-23

### CO2 Penalty

- New analysis: `pkgs.flux.co2penalty.CO2Penalty` calculates the CO2 penalty as
  the difference between the observed co2 flux and the potential co2 flux modelled
  from less extreme environmental conditions.

![diive](images/fluxCO2penalty_cumulative_diive_v0.40.0.png)

![diive](images/fluxCO2penalty_penaltyPerYear_diive_v0.40.0.png)

![diive](images/fluxCO2penalty_dielCycles_diive_v0.40.0.png)

### VPD Calculation

- New calculation: `pkgs.createvar.vpd.calc_vpd_from_ta_rh` calculates vapor pressure
  deficit (VPD) from air temperature and relative humidity

### Fixes

- Fixed: `core.plotting.cumulative.CumulativeYear` now shows zero line if needed
- Fixed: `core.plotting.cumulative.CumulativeYear` now shows proper axis labels

## [0.39.0] - 2022-09-04

### Critical Days

- New analysis: `pkgs.flux.criticaldays.CriticalDays` detects days in y that are
  above a detected x threshold. At the moment, this is implemented to work with
  half-hourly flux data as input and was tested with VPD (x) and NEE (y). In the
  example below critical days are defined as the VPD daily max value where the daily
  sum of NEE (in g CO2 m-2 d-1) becomes positive (i.e., emission of CO2 from the
  ecosystem to the atmosphere).
  ![diive](images/fluxCriticalDays_diive_v0.39.0.png)

## [0.38.0] - 2022-09-03

### Optimum Range Detection

- New analysis: `pkgs.analyses.optimumrange.FindOptimumRange` finds the optimum for a
  variable in binned other variable. This is useful for e.g. detecting the VPD
  range where CO2 uptake was highest (=most negative).  
  ![diive](images/analysesOptimumRange_diive_v0.38.0.png)

## [0.37.0] - 2022-09-02

### Cumulative and Anomaly Plots

- New plot: `core.plotting.cumulative.CumulativeYear` plots cumulative sums per year  
  ![diive](images/plotCumulativeYear_diive_v0.37.0.png)
- New plot: `core.plotting.bar.LongtermAnomaliesYear` plots yearly anomalies in relation to a reference period  
  ![diive](images/plotBarLongtermAnomaliesYear_diive_v0.37.0.png)
- Refactored various code bits for plotting

## [0.36.0] - 2022-08-27

### Random Forest Update

- Refactored code for `pkgs/gapfilling/randomforest_ts.py`
    - Implemented lagged variants of variables
    - Implemented long-term gap-filling, where the model to gap-fill a specific year is built from the
      respective year and its neighboring years
    - Implemented feature reduction using sklearn's RFECV
    - Implemented TimeSeriesSplit used as the cross-validation splitting strategy during feature reduction
- Implemented `TimestampSanitizer` also when reading from file with `core.io.filereader.DataFileReader`
- Removed old code in `.core.dfun.files` and moved files logistics to `.core.io.files` instead
- Implemented saving and loading Python `pickles` in `.core.io.files`

## [0.35.0] - 2022-08-19

### Meteoscreening PA, RH

- Added function `pkgs.corrections.offsetcorrection.remove_relativehumidity_offset` to correct
  humidity measurements for values > 100%

### Other

- Added first code for outlier detection via seasonal trends in `pkgs/outlierdetection/seasonaltrend.py`
- Prepared `pkgs/analyses/optimumrange.py` for future updates

## [0.34.0] - 2022-07-29

### MeteoScreening Radiation

#### MeteoScreening

- Implemented corrections and quality screening for radiation data in `pkgs.qaqc.meteoscreening`

#### Corrections

Additions to `pkgs.corrections`:

- Added function `.offsetcorrection.remove_radiation_zero_offset` to correct radiation
  data for nighttime offsets
- Added function `.setto_threshold.setto_threshold` to set values above or below a
  specfied threshold value to the threshold.

#### Plotting

- Added function `core.plotting.plotfuncs.quickplot` for quickly plotting pandas
  Series and DataFrame data

#### Resampling

- Implemented `TimeSanitizer` in `core.times.resampling.resample_series_to_30MIN`

#### Other

- Added decorator class `core.utils.prints.ConsoleOutputDecorator`, a wrapper to
  execute functions with additional info that is output to the console.

## [0.33.0] - 2022-07-26

### MeteoScreening Preparations

- Added new class `core.times.times.TimestampSanitizer`
    - Class that handles timestamp checks and fixes, such as the creation of a continuous
      timestamp without date gaps.
- Added `pkgs.createvar.nighttime_latlon.nighttime_flag_from_latlon`
    - Function for the calculation of a nighttime flag (1=nighttime) from latitude and
      longitude coordinates of a specific location.
- Added `core.plotting.heatmap_datetime.HeatmapDateTime`
    - Class to generate a heatmap plot from timeseries data.

## [0.32.0] - 2022-07-22

### MeteoScreening Air Temperature

MeteoScreening uses a general settings file `pipes_meteo.yaml` that contains info how
specific `measurements` should be screened. Such `measurements` group similar variables
together, e.g. different air temperatures are measurement `TA`.   
Additions to module `pkgs.qaqc.meteoscreening`:

- Added class `ScreenVar`
    - Performs quality screening of air temperature `TA`.
    - As first check, I implemented outlier detection via the newly added package `ThymeBoost`,
      along with checks for absolute limits.
    - Screening applies the checks defined in the file `pipes_meteo.yaml` for the respective
      `measurement`, e.g. `TA` for air temperature.
    - The screening outputs a separate dataframe that contains `QCF` flags for each check.
    - The checks do not change the original time series. Instead, only the flags are generated.
    - Screening routines for more variables will be added over the next updates.
- Added class `MeteoScreeningFromDatabaseSingleVar`
    - Performs quality screening *and* resampling to 30MIN of variables downloaded from the database.
    - It uses the `detailed` data when downloading data from the database using `dbc-influxdb`.
    - The `detailed` data contains the measurement of the variable, along with multiple tags that
      describe the data. The tags are needed for storage in the database.
    - After quality screening of the original high-resolution data, flagged values are removed and
      then data are resampled.
    - It also handles the issue that data downloaded for a specific variable can have different time
      resolution over the years, although I still need to test this.
    - After screening and resampling, data are in a format that can be directly uploaded to the
      database using `dbc-influxdb`.
- Added class `MeteoScreeningFromDatabaseMultipleVars`
    - Wrapper where multiple variables can be screened in one run.
    - This should also work in combination of different `measurements`. For example, screening
      radiation and temperature data in one run.

### Outlier Detection

Additions to `pkgs.outlierdetection`:

- Added module `thymeboost`
- Added module `absolute_limits`

[//]: # (- optimum range)

[//]: # (- `diive.core.times` `DetectFrequency` )

[//]: # (- `diive.core.times`: `resampling` module )

[//]: # (- New package in env: `ThymeBoost` [GitHub]&#40;https://github.com/tblume1992/ThymeBoost/tree/main/ThymeBoost&#41; )

## [0.31.0] - 2022-04-04

### Carbon cost

#### **GENERAL**

- This version introduces the code for calculating carbon cost and critical heat days.

#### **NEW PACKAGES**

- Added new package for flux-specific calculations: `diive.pkgs.flux`

#### **NEW MODULES**

- Added new module for calculating carbon cost: `diive.pkgs.flux.carboncost`
- Added new module for calculating critical heat days: `diive.pkgs.flux.criticalheatdays`

#### **CHANGES & ADDITIONS**

- None

#### **BUGFIXES**

- None

## [0.30.0] - 2022-02-15

### Starting diive library

#### **GENERAL**

The `diive` library contains packages and modules that aim to facilitate working
with time series data, in particular ecosystem data.

Previous versions of `diive` included a GUI. The GUI component will from now on
be developed separately as `diive-gui`, which makes use of the `diive` library.

Previous versions of `diive` (up to v0.22.0) can be found in the separate repo
[diive-legacy](https://gitlab.ethz.ch/diive/diive-legacy).

This initial version of the `diive` library contains several first versions of
packages that will be extended with the next versions.

Notable introduction in this version is the package `echires` for working with
high-resolution eddy covariance data. This package contains the module `fluxdetectionlimit`,
which allows the calculation of the flux detection limit following Langford et al. (2015).

#### **NEW PACKAGES**

- Added `common`: Common functionality, e.g. reading data files
- Added `pkgs > analyses`: General analyses
- Added `pkgs > corrections`: Calculate corrections for existing variables
- Added `pkgs > createflag`: Create flag variables, e.g. for quality checks
- Added `pkgs > createvar`: Calculate new variables, e.g. potential radiation
- Added `pkgs > echires`: Calculations for eddy covariance high-resolution data, e.g. 20Hz data
- Added `pkgs > gapfilling`: Gap-filling routines
- Added `pkgs > outlierdetection`: Outlier detection
- Added `pkgs > qaqc`: Quality screening for timeseries variables

#### **NEW MODULES**

- Added `optimumrange` in `pkgs > analyses`
- Added `gapfinder` in `pkgs > analyses`
- Added `offsetcorrection` in `pkgs > corrections`
- Added `setto_threshold` in `pkgs > corrections`
- Added `outsiderange` in `pkgs > createflag`
- Added `potentialradiation` in `pkgs > createvar`
- Added `fluxdetectionlimit` in `pkgs > echires`
- Added `interpolate` in `pkgs > gapfilling`
- Added `hampel` in `pkgs > outlierdetection`
- Added `meteoscreening` in `pkgs > qaqc`

#### **CHANGES & ADDITIONS**

- None

#### **BUGFIXES**

- None

## **REFERENCES**

- Hollinger, D. Y., & Richardson, A. D. (2005). Uncertainty in eddy covariance measurements
  and its application to physiological models. Tree Physiology, 25(7),
  873–885. https://doi.org/10.1093/treephys/25.7.873
- Langford, B., Acton, W., Ammann, C., Valach, A., & Nemitz, E. (2015). Eddy-covariance data with low signal-to-noise
  ratio: Time-lag determination, uncertainties and limit of detection. Atmospheric Measurement Techniques, 8(10),
  4197–4213. https://doi.org/10.5194/amt-8-4197-2015
- Papale, D., Reichstein, M., Aubinet, M., Canfora, E., Bernhofer, C., Kutsch, W., Longdoz, B., Rambal, S., Valentini,
  R., Vesala, T., & Yakir, D. (2006). Towards a standardized processing of Net Ecosystem Exchange measured with eddy
  covariance technique: Algorithms and uncertainty estimation. Biogeosciences, 3(4),
  571–583. https://doi.org/10.5194/bg-3-571-2006
- Pastorello, G. et al. (2020). The FLUXNET2015 dataset and the ONEFlux processing pipeline
  for eddy covariance data. 27. https://doi.org/10.1038/s41597-020-0534-3
- Reichstein, M., Falge, E., Baldocchi, D., Papale, D., Aubinet, M., Berbigier, P., Bernhofer, C., Buchmann, N.,
  Gilmanov, T., Granier, A., Grunwald, T., Havrankova, K., Ilvesniemi, H., Janous, D., Knohl, A., Laurila, T., Lohila,
  A., Loustau, D., Matteucci, G., … Valentini, R. (2005). On the separation of net ecosystem exchange into assimilation
  and ecosystem respiration: Review and improved algorithm. Global Change Biology, 11(9),
  1424–1439. https://doi.org/10.1111/j.1365-2486.2005.001002.x
- Vekuri, H., Tuovinen, J.-P., Kulmala, L., Papale, D., Kolari, P., Aurela, M., Laurila, T., Liski, J., & Lohila, A. (
  2023). A widely-used eddy covariance gap-filling method creates systematic bias in carbon balance estimates.
  Scientific Reports, 13(1), 1720. https://doi.org/10.1038/s41598-023-28827-2
