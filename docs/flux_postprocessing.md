# Flux post-processing chain: methods

This page explains the methods of the flux post-processing chain (`diive.flux.postprocessingchain`)
in more detail than the docstrings: what each step does, why, and what to check. The functions and
their arguments are in the {doc}`API reference <api_reference>`.

The chain follows the levels of the Swiss FluxNet flux processing chain:

| Level | What it does | Function |
|---|---|---|
| L2 | Quality flags from the EddyPro output | `run_level2` |
| L3.1 | Adds the storage term | `run_level31` |
| L3.2 | Removes outliers | `make_level32_detector`, `run_level32` |
| L3.3 | Removes records with weak turbulence (USTAR filter), with detected or given thresholds | `run_level33_ustar_detection`, `run_level33_constant_ustar`, `run_level33_variable_ustar` |
| L4.1 | Fills the gaps, and selects the REF USTAR scenario of NEE | `run_level41_xgb`, `run_level41_xgb_wetnight`, `run_level41_rf`, `run_level41_mds`, `run_level41_ustar_reference` |
| L4.2 | Partitions NEE into GPP and RECO, and selects the REF of GPP and RECO | `run_level42_partitioning`, `run_level42_ustar_reference` |
| | Random, USTAR and joint uncertainty | `RandomUncertaintyPAS20`, `JointUncertaintyPAS20` |

Each step takes the chain container and returns a new one, so a step can be repeated without
running the earlier ones again.

(day-and-night)=
## Day and night

`init_flux_data` calculates the potential radiation `SW_IN_POT` from the site coordinates and adds
the day/night flag `NIGHTTIME`: 1 where `SW_IN_POT` is below `nighttime_threshold` (20 W m-2), 0
elsewhere (`DAYTIME` is the opposite). `SW_IN_POT` is never missing, so every record is day or
night. All diive steps of the chain use this one flag:

- the QCF of every level, with `daytime_accept_qcf_below` and `nighttime_accept_qcf_below`;
- the Level-3.2 tests for day and night, and the tests for negative values at night;
- the wet-night gap-filling (`run_level41_xgb_wetnight`);
- the reports that split day and night.

`NIGHTTIME` is part of the output (`merged_df()`). The `NIGHT` column of the EddyPro FLUXNET output
uses another rule; the chain does not use or change it.

The published methods keep their own night, with the measured `SW_IN`, so that their results stay
the same as in ONEFlux and REddyProc: the USTAR detection, the MDS gap-filling and the
partitioning. Their thresholds are in their docstrings.

(storage-term)=
## Level 3.1: storage term

The storage term is added to the measured flux (`FC + SC_SINGLE` gives `NEE`). A single-point
storage term is the change in the concentration at the measurement height between two consecutive
records, times the height of the air column below. It is only as good as the concentration, so
`run_level31` can screen it in two steps before it is added. The values both steps remove are
filled with a rolling median, as missing values are, so every measured flux keeps a storage term.
The flag column `FLAG_..._ISFILLED` records what happened to each value: 0 measured, 1 filled
because missing, 2 replaced by a spike block mean, 3 discarded next to a gap or at an invalid
concentration reading and filled.

(storage-restarts)=
### Next to gaps in the concentration

Option `concentration_col`, e.g. `'CO2_MOLAR_DENSITY'`.

After a signal loss an analyser can restart with readings far from the real concentration and
return to it over several hours. Before a signal loss it can drift away in the same way. The
storage term needs the concentration of two consecutive records, so the jump across the gap is
never counted, while the return or the drift is: it enters the storage term as a large flux of one
sign. Over years these one-sided changes add up to a storage term that no longer sums to about
zero, and they shift the annual sums of the flux.

For each record next to a gap, the screening asks whether the concentration is normal: within
`n_sigma` (3) robust standard deviations (1.4826 times the median absolute deviation) of the median
concentration at the same time of day, over `window_days` (7) days on either side. After a gap, the
storage values up to and including the first normal record are discarded: the first normal record
still uses the concentration before it. Before a gap (`before_gaps`, on by default), the records
outside the band are discarded. At most `max_records` (48) records are discarded per gap. Settings
go into `restart_screening`.

Some readings are known to be wrong before any test. An open-path analyser with a wet or blocked
optical path can read tens of ppm too high. The episode usually ends in a gap, and after the gap the
reading returns to the real concentration over a few records. That decay is slow enough to stay
inside the band, so the screening above accepts it, and it enters the storage term as a one-sided
flux. Two options handle this:

- `concentration_valid`: a boolean column of the input (True = valid). Readings marked False count
  as missing. The storage values that use them, their own and that of the next record, are
  discarded (flag 3), and the screening above treats them as part of a gap. Where a run of such
  values lies between two valid readings, it is replaced by its mean: the measured values of the
  run sum to the change between the two valid readings, so the invalid readings cancel out and the
  sum is kept, as with a linear interpolation of the concentration. A run next to a gap is filled
  with the rolling median; filling all of them that way would add the positive median of the night
  to the sum. Build the
  mask from what marks the problem at the site, e.g. the AGC of an LI-7500, rain in the previous
  hours, or saturated air.
- `restart_screening={'skip_after_gaps': n}`: the first n readings after each gap count as missing
  too.

`storage_invalid_` lists the readings set aside. Check the cumulative storage term again with
`plot_screening`.

Check the result with `plot_screening`: the cumulative storage term at measured fluxes should
stay near zero over a year. What remains of a drift usually lies in periods where the analyser was
failing for weeks; the fluxes of such periods are removed by the quality flags anyway, so their
storage term does not enter the flux.

(storage-spikes)=
### Spikes

Option `screen_storage_term=True`.

A spike in the storage term would turn a good flux record into an outlier that Level 3.2 removes,
so the flux record would be lost. The spikes are found with a Hampel filter on the double
differences of the storage term (13 days, 5.5 sigma, one pass). Only isolated spikes are replaced:
a run of more than `max_run` (3) spikes in a row is a noisy period, not a spike, and stays as
measured. The double difference also flags the record next to a spike on either side, so the two
end records of a flagged run of three or more count as neighbours, not as spikes. Each run, together with one record on either side, is replaced by the mean of its
measured values. The storage term is the change in concentration, so the sum over such a block is
the real concentration change across it; keeping the sum keeps the storage term balanced, and a
single spike is spread over three records and a concentration spike (+X, then -X) over four.

In `plot_screening`, the mean daily cycle should stay positive at night and dip in the morning,
when the CO2 that built up overnight is released. The spikes should spread over the day with both
signs; a cluster of negative spikes in the morning would mean that real release was replaced.

(outlier-tests)=
## Level 3.2: outlier tests

`make_level32_detector` returns a `StepwiseOutlierDetection` for the flux. Each test draws its
plot first and removes nothing until it is accepted with `addflag()`. A record counts for the
first accepted test that removed it, and each test runs on what the earlier ones kept.
`showplot_overview` shows all removals by test, month and hour.

(abslim)=
### Absolute limits

`flag_outliers_abslim_test` removes values outside fixed limits. It catches extreme values in
periods that the Hampel filters cannot judge, because the bad values fill their window.

(hampel-double-differences)=
### Hampel filter on double differences

`flag_outliers_hampel_test(use_differencing=True)` compares each record with its neighbours: the
double difference of a record is large when the record differs from both. A record is removed
when its double difference lies more than `n_sigma` robust standard deviations from the median of
the window, similar to the despiking of Papale et al. (2006). It finds single spikes. A record whose neighbours are missing has no double difference
and is not tested, so runs of two values between gaps pass.

(hampel-time-of-day)=
### Hampel filter per time of day

`flag_outliers_hampel_test(by_time_of_day=True)` compares each value with the values of the same
half-hour, and of `time_of_day_slots` half-hours before and after it, over the window. It finds
values that are wrong for their time of day, such as noon-like uptake at sunrise, and runs of high
values that the double differences do not catch. A record with fewer than `min_records` values in
its pool is not tested.

(negative-nighttime)=
### Negative values at night

At night there is no photosynthesis, so the flux is respiration and its true value is zero or
above. Random noise around a small respiration still pushes some records below zero, so a negative
value is plausible if it lies within a few times the noise of zero. Removing every negative value
would cut off one side of the noise and raise the nighttime flux. `flag_outliers_negative_night_test`
therefore removes only nighttime values below `-z` times an uncertainty. Daytime values are not
tested, because by day both signs are real, and high nighttime values are real respiration. Night is
the chain's `NIGHTTIME` flag, as for the QCF.

`nighttime_uncertainty` gives four uncertainties to choose from:

- `FS`: the uncertainty EddyPro reports for each half-hour. It covers only the sampling error of
  that half-hour's covariance (Finkelstein and Sims 2001), so it is small.
- `PAS20`: the random uncertainty of FLUXNET2015 and ONEFlux (Pastorello et al. 2020), the spread
  of measured fluxes under similar conditions within days of each record. It also holds real
  differences between the fluxes, so it is a generous estimate of the random error.
- `MAX`: the larger of the two for each record.
- `POOLED`: the robust spread (1.4826 times the median absolute deviation) of all nighttime values
  within `pooled_days` (15) days on either side.

The per-record uncertainties fail where they are needed most. PAS20 is the spread of similar
fluxes, so in a short noisy stretch, for example while an analyser fails, the bad values widen
their own uncertainty and pass the test. The pooled spread does not depend on the records next to
a value: a few bad values hardly move the median of a month of nights. It holds the real
night-to-night variation of respiration besides the random error, so it is larger than the noise,
and a value below about four times it cannot come from noise. The plot reports how many removals
noise alone would explain.

Compute the uncertainties after the other tests are accepted, so that outliers do not widen them.

(negative-nights)=
### Nights shifted below zero

The per-record test lets through a night that is shifted below zero as a whole, by a few units:
each record lies within a few uncertainties of zero, but the night cannot. An open-path analyser in
fog or rime does this for hours. `flag_outliers_negative_nights_test` therefore tests whole nights:
it removes every record of a night whose median lies below `-z` standard errors of that median,
`-z * sqrt(pi / 2) * sigma / sqrt(n)`, where `sigma` is the median uncertainty of the night's
records and `n` their number. With a true value of zero or more, noise alone puts a night median
there with a probability of at most Phi(-z). A night runs from noon to noon and is labelled with the
date of its evening; nights with fewer than `min_records` (6) values are not tested. Use the same
uncertainty as for the per-record test, for example the pooled spread.

An error shared by all records of a night does not average out, for example the error of a bias
correction applied to the flux of an open-path analyser. `systematic` adds it in quadrature to the
standard error, `sqrt((sqrt(pi / 2) * sigma / sqrt(n)) ** 2 + systematic ** 2)`; the default of 0
leaves the random part alone. If the records of a night are autocorrelated, widen `sigma` by
`sqrt((1 + r) / (1 - r))` for a lag-1 autocorrelation `r`: the standard error is then that of
`n (1 - r) / (1 + r)` independent records.

(ustar-filter)=
## Level 3.3: USTAR filter

`run_level33_constant_ustar` removes records with weak turbulence, where the friction velocity
(USTAR) is below a threshold, by day and by night, as ONEFlux does. Records without USTAR are
removed too. Unlike ONEFlux, the first record above the threshold after a period below it is kept.
Each threshold is one scenario, usually the 16th, 50th and 84th percentile of a threshold detection.
From here on each scenario has its own series, so `data.filteredseries` is empty.

(gapfilling-input)=
### Records for gap-filling and highest-quality records

After Level 3.3 every measured record that failed a test or the USTAR filter is removed. The
records left depend on the USTAR scenario and on the quality flags accepted by day and by night
(`daytime_accept_qcf_below`, `nighttime_accept_qcf_below`; with 2, QCF 0 and 1 are kept). They are
what the gap-filling starts from: columns ending in `_L3.3_<scenario>_QCF`. The highest-quality
records, QCF 0, passed every test without a warning; use them for analyses that need measured
values only: columns ending in `_L3.3_<scenario>_QCF0`. `report_gapfilling_input`,
`plot_gapfilling_input` (heatmaps) and `plot_gapfilling_input_timeseries` show both,
`report_gaps` the gaps left.

In `run_chain` one method is the main gap-filling method, `FluxConfig.gapfill_main`: XGBoost
by default, MDS in the presets `'oneflux-1.3.7'` and `'reddyproc-1.3.4'`. The partitioning, the
annual budget and its random error use the main method. MDS, random forest and XGBoost can run as
extra methods (`gapfill_mds`, `gapfill_rf`, `gapfill_xgb`, `gapfill_xgb_wetnight`). Their
gap-filled series and annual sums are there for comparison. `data.main_gapfill_method()` gives
the main method of a result.

(xgboost-gapfilling)=
## Level 4.1: gap-filling with XGBoost

`run_level41_xgb` (and `run_level41_rf` for a random forest) gives each year its own model for each
USTAR scenario, trained on that year and its two neighbouring years. The features are the meteo
drivers and features engineered from them (lags, rolling statistics, timestamp terms).

- **Feature selection.** SHAP values select the features: a feature is kept if it is clearly more
  important than a random variable. With `shared_features=True` every scenario then uses the
  features that any scenario selected, so the scenarios differ in their records, not in their
  features.
- **Training and test.** 75 % of the complete records train the model, the other 25 % test it
  (`test_size`). The test records are artificial gaps with the lengths of the real gaps
  (`test_split='gaps'`, default, see [Test records from artificial gaps](test-gaps)) or a random
  share of the complete records (`test_split='random'`). The number of trees is either chosen once for
  all models by blocked cross-validation (`n_estimators_cv`, see below) or by early stopping for
  each model on 10 % of its training records, up to `n_estimators`.
- **Final fit.** The gaps are filled by a model refitted on all complete records with the number of
  trees early stopping chose. Its scores on all measured records are therefore in-sample; the
  held-out test scores describe the fit.
- **Fallback.** Where a driver is missing, a second model on timestamp features fills the record.

`report_model_overview` lists for each year the years it was trained on, the features, the
training and test records, the trees, the test scores and the fallback records.

(test-gaps)=
### Test records from artificial gaps

Option `test_split` of `run_level41_xgb` and `run_level41_rf`, default `'gaps'`.

In a random split of single records (`test_split='random'`), the measured neighbours of most test
records are in the training data. The test score is then better than the score for real gaps,
which are hours or days long. At 8 sites from subarctic to tropical (3 years each, XGBoost with
the feature set of the composable chain example), the RMSE of the random split was 1 % to 23 %
lower than with artificial gaps, median 10 %.

With `test_split='gaps'` the test records are artificial gaps, as in Irvin et al. (2021):

1. The gap lengths are drawn from the real gaps of the middle USTAR scenario, up to 14 days.
2. Each artificial gap goes to a random position. It does not overlap another artificial gap,
   but it can touch or overlap real gaps.
3. The measured records inside the artificial gaps are the test records, 25 % of the measured
   records (`test_size`).

All yearly models of all USTAR scenarios hold out the same test records. A model sees an
artificial gap and the real gaps next to it as one gap, and the scores per gap length use the
length of this merged gap. `report_traintest_scores_by_gap_length` shows the RMSE, MAE and bias
for gaps of 1 record, up to 6 h, 6 h to 1 d and longer than 1 d, by day and night (`NIGHTTIME`).

Artificial gaps fall at random times, but real gaps are more frequent at night. Report the day
and night scores separately for this reason. The final model trains on all complete records, so
the gap-filled values change only through the steps that use the training records: the feature
selection, early stopping and the blocked cross-validation of the trees.

(tree-selection)=
### Number of trees from blocked cross-validation

Option `n_estimators_cv=True` of `run_level41_xgb`.

After the feature selection, XGBoost is cross-validated on the training records of each yearly
pool of one USTAR scenario (the middle one by default). The folds hold out whole blocks of days
(`block_days`, 14) instead of single records, and the error on the held-out blocks is recorded
after every tree. The error first falls as trees are added, reaches a minimum, and then rises
again slowly: the extra trees fit patterns that help with single missing records but not with
gaps of days. The number of trees is the minimum of the median error curve of all pools,
rounded to ten (with `tolerance` above zero, the smallest number within that fraction of the
minimum). Every year and scenario is then trained with that fixed number and no early stopping. `n_estimators` sets the largest
number tested. The test records are not used, so the test scores stay out-of-sample.

Compared with early stopping for each model, this has five advantages:

1. **No random undersized models.** With early stopping, each model picks its own number of
   trees on a small random validation set, and a few unusual records in that set can stop the
   training far too early. Such a model fits worse than its neighbours, and its annual sum can
   fall out of line with the other years and scenarios. With one fixed number this cannot
   happen.
2. **Cleaner scenario differences.** All years and USTAR scenarios get the same model size. The
   scenarios then differ only in the records the USTAR filter keeps, not in the size of their
   models, so the USTAR uncertainty reflects the threshold and the scenarios keep their order.
3. **Tuned for real gaps.** Half-hourly fluxes are autocorrelated. In a random split of single
   records, the neighbours of almost every held-out record are in the training data, so the
   number of trees is tuned for short, easy gaps. Held-out blocks of days look like real gaps.
4. **A score for long gaps.** The error on the held-out blocks is reported next to the test
   score of the models (`report_tree_selection`). It shows how much worse the model fills gaps of days to
   weeks, which decide the annual sums.
5. **One documented choice.** One number with its error curve (`plot_tree_selection`) replaces a
   separate, unreported choice for every model, which makes the setting easier to report and to
   reproduce.

It costs the run time of the cross-validation, a few minutes for a record of ten years. Each
year still has a single model, so some model variance remains in the sums.
`report_gapfilling_feature_importances` and `plot_feature_ranks_per_year` show which features
carry the models.

(wetnight-gapfilling)=
### Wet nights of an open-path analyser

`run_level41_xgb_wetnight`, class `LongTermGapFillingXGBoostWetNightTS`.

An open-path analyser cannot measure in rain and fog. XGBoost learns these nights only from the few
humid nights the analyser did measure, and from drivers such as a VPD near zero that they share
with calm foggy nights of low flux. It then fills the wet night gaps too low. At night, NEE is
respiration, which a temperature response fitted to the dry nights describes without these drivers.

- **XGBoost first.** All gaps are filled as by `run_level41_xgb`, with the same features, training
  records and yearly models.
- **Then the wet night gaps.** The night gaps marked as wet are filled from a Lloyd-Taylor model
  (Lloyd and Taylor 1994) fitted to the measured dry nights of the same year: E0 per year, the
  reference respiration at 15 °C per month, or per year where a month has fewer than `min_records`
  dry nights. A year with fewer dry nights than that keeps the XGBoost fill.
- **Wet is the caller's choice.** `wet` (and optionally `dry`) are boolean series or columns, for
  example rain in the previous hours, a wet-window signal of the analyser or an overcast sky. Night
  is the night flag of the chain, `NIGHTTIME` (see "Day and night" above).
- **Output.** The columns end in `_gfXGWN`, so the method can run next to `run_level41_xgb`
  (`_gfXG`) and the two fills can be compared. The flag is 0 measured, 1 XGBoost, 2 fallback and 3 a
  wet night gap filled from the Lloyd-Taylor model. `wetnight_params_` holds E0, the yearly
  reference respiration and the number of dry nights of each year.
- **In `run_chain`.** Set `FluxConfig(gapfill_xgb_wetnight=True, wetnight_wet='WET')`, with
  `wetnight_ta` (default `mds_ta`) and optionally `wetnight_dry` and `wetnight_min_records`. It uses
  the same features and settings as `gapfill_xgb`. `partition_gapfill_method='xgbwn'` partitions
  this fill.
- **Example.** `examples/gapfilling/gapfill_xgboost_wetnight.py` compares the fill with plain
  long-term XGBoost.

(mds-gapfilling)=
## Level 4.1: gap-filling with MDS

`run_level41_mds` uses marginal distribution sampling (Reichstein et al. 2005): each gap is filled
with the mean of measured fluxes under similar conditions (incoming radiation, air temperature and
VPD within set tolerances), in a time window that widens until enough similar records are found.
`mode='diive'` uses the windows of ONEFlux and takes the symmetric mean of Vekuri et al. (2023) by
day; `mode='oneflux'` reproduces ONEFlux. `fill_long_gaps=True` fills every gap, also long ones,
for products that need complete years. With the QC flags of the drivers (`swin_qc`, `ta_qc`,
`vpd_qc`) only measured driver values count as similar. MDS predicts each measured record without
using it, so its scores are out-of-sample.

MDS accepts a mean of as few as two similar records (`avg_min_n_vals`, as in ONEFlux). In a long
gap the window can hold only a few records from the gap's edges, and a few bad values among them
set the fill for days. The fill flag encodes the method and the window, `method * 1000 + days`, so
a long run of the same value with a high window shows where this happened.

(method-comparison)=
### Comparing gap-filling methods

`report_gapfilling_comparison` and `plot_gapfilling_comparison` compare two methods that filled
the same gaps. The difference between their sums comes from the filled values alone; the table
splits it into daytime and nighttime gaps and by gap length, and scores both methods on the same
held-out records, the test records of the ML model. These are random single half-hours, so the
scores describe short gaps, while the sums depend more on the long ones.

(partitioning)=
## Level 4.2: partitioning

`run_level42_partitioning` splits NEE into GPP and RECO for each USTAR scenario, with the nighttime
method (Reichstein et al. 2005), which fits the temperature response of the nighttime flux, and
the daytime method (Lasslop et al. 2010), which fits a light response curve to the daytime flux.
Both fit the measured flux and use the gap-filled flux to compute GPP. `mode='oneflux'` follows
the ONEFlux code (output columns `_NT_OF`, `_DT_OF`), `mode='reddyproc'` REddyProc, and
`mode='diive'` ONEFlux with diive's fixes (`_NT_DV`, `_DT_DV`): the daytime GPP is 0 instead of
missing on night records where ONEFlux divides 0 by 0, all other values equal ONEFlux. The
agreement with ONEFlux and the run times are on the page {doc}`validation`. ONEFlux itself
partitions a flux filled with MDS, so a partitioning of an ML-filled flux is not identical to
ONEFlux output.

(uncertainty)=
## Uncertainty

The uncertainty of the gap-filled flux follows Pastorello et al. (2020) and has two parts.

- **Random uncertainty** (`RandomUncertaintyPAS20`, after Hollinger and Richardson 2005). For a
  measured record it is the standard deviation of the measured fluxes within ±7 days and ±1 hour
  under similar conditions (TA, VPD and SW_IN, with the MDS tolerances), if there are more than five
  such records (method 1). Otherwise, and for every gap-filled record, it is the median of these
  standard deviations for similar flux values within ±14 days (method 2, as in the ONEFlux code).
  diive adds two steps so that every record gets a value: the same median over the whole record
  (method 3), then the median for the closest flux values (method 4). The gap-filled records depend
  on the filled values, so the random uncertainty is computed for each gap-filling method.
- **USTAR uncertainty** (`JointUncertaintyPAS20`): half the difference between the series filtered
  at the 84th and at the 16th percentile USTAR threshold. FLUXNET2015 filters the flux at 40
  thresholds and takes the 16th and 84th percentile of the 40 results; with three fixed thresholds
  the outer two scenarios stand in for these percentiles.

The joint uncertainty combines both for each record: √(random² + USTAR²). All three are 1-sigma
values in the flux units.

For sums over a day or a year the two parts add up differently. Random errors are independent
between records, so they add in quadrature. The USTAR threshold applies to every record at once,
so its part is half the difference between the sums of the two outer scenarios. The difference
between gap-filling methods is not part of the joint uncertainty, as in FLUXNET2015; report it
beside it.

## References

- Finkelstein, P. L. and Sims, P. F. (2001): Sampling error in eddy correlation flux measurements.
  J. Geophys. Res. 106, 3503-3509.
- Hollinger, D. Y. and Richardson, A. D. (2005): Uncertainty in eddy covariance measurements and
  its application to physiological models. Tree Physiology 25, 873-885.
- Lasslop, G. et al. (2010): Separation of net ecosystem exchange into assimilation and respiration
  using a light response curve approach. Global Change Biology 16, 187-208.
- Papale, D. et al. (2006): Towards a standardized processing of Net Ecosystem Exchange measured
  with eddy covariance technique. Biogeosciences 3, 571-583.
- Pastorello, G. et al. (2020): The FLUXNET2015 dataset and the ONEFlux processing pipeline for
  eddy covariance data. Scientific Data 7, 225.
- Reichstein, M. et al. (2005): On the separation of net ecosystem exchange into assimilation and
  ecosystem respiration. Global Change Biology 11, 1424-1439.
- Vekuri, H. et al. (2023): A widely-used eddy covariance gap-filling method creates systematic
  bias in carbon balance estimates. Scientific Reports 13, 1720.
