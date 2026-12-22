# Flux post-processing chain: methods

This page explains the methods of the flux post-processing chain
(`diive.flux.postprocessingchain`) in more detail than the docstrings. It tells what each step
does, why, and what to check. The {doc}`API reference <api_reference>` gives the functions and
their arguments. To run the full chain from a site file with the `diive` command, without Python
code, see {doc}`command_line`.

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

`run_chain` runs all levels with the settings of a `FluxConfig`. The command `diive fluxchain run` runs
`run_chain` from a site file ({doc}`command_line`). Each step takes the chain container and gives
a new one. Thus you can run a step again without the earlier steps.

(day-and-night)=
## Day and night

`init_flux_data` calculates the potential radiation `SW_IN_POT` from the site coordinates. It also
adds the day/night flag `NIGHTTIME`: 1 where `SW_IN_POT` is below `nighttime_threshold`
(20 W m-2), 0 at other times. `DAYTIME` is the opposite. `SW_IN_POT` is never missing, so each
record is day or night. All diive steps of the chain use this one flag:

- the QCF of each level, with `daytime_accept_qcf_below` and `nighttime_accept_qcf_below`
- the Level-3.2 tests for day and night, and the tests for negative values at night
- the wet-night gap-filling (`run_level41_xgb_wetnight`)
- the reports that show day and night separately

`NIGHTTIME` is part of the output (`merged_df()`). The `NIGHT` column of the EddyPro FLUXNET
output uses a different rule. The chain does not use or change it.

The published methods keep their own definition of night, with the measured `SW_IN`. Thus their
results stay the same as in ONEFlux and REddyProc. These methods are the USTAR detection, the
MDS gap-filling and the partitioning. Their docstrings give their thresholds.

(storage-term)=
## Level 3.1: storage term

The chain adds the storage term to the measured flux (`FC + SC_SINGLE` gives `NEE`). A
single-point storage term is the change of the concentration at the measurement height between
two consecutive records, times the height of the air column below. Its quality is that of the
concentration. Thus `run_level31` can screen it before it adds it. A rolling median fills the values
that the screening removes, as it fills missing values. Thus each measured flux
keeps a storage term. The flag column `FLAG_..._ISFILLED` tells what happened to each value:

- 0: measured
- 1: filled, because the value was missing
- 2: replaced by the mean of a spike block
- 3: removed next to a gap or at a concentration value that is not valid, then filled
- 4: removed by the outlier screen, then interpolated
- 5: removed by the outlier screen, then filled

(storage-outliers)=
### Outlier screen

Option `screen_storage_outliers`. By default, it runs only for the storage term of the CO2 flux
(`FC`), as in FluxIT and RFlux. It removes values outside -100 to 70 umol m-2 s-1. It also removes
values more than 3 interquartile ranges from the box of all values at the same time of day. A
removed value is interpolated if the valid values before and after it are at most 2 hours apart
(`storage_interpolation_limit`).

`screen_storage_outliers=True` also screens the storage terms of `LE` and `H` (range -100 to 100
W m-2). There the screen can remove many real values, mostly in summer. A second humidity sensor
confirmed at least 94 % of the removed values of `LE` at CH-LAE and CH-DAV. For `H` at CH-DAV, a
second temperature sensor confirmed about 65 % of them, so the screen also finds wrong values there.

(storage-restarts)=
### Next to gaps in the concentration

Option `concentration_col`, for example `'CO2_MOLAR_DENSITY'`.

After a signal loss, an analyser can start again with values far from the real concentration. It
then goes back to the real concentration over some hours. Before a signal loss, it can move away
from the real value in the same way. The storage term needs the concentration of two consecutive
records. Thus the jump across the gap does not count, but the return or the drift does. It goes
into the storage term as a large flux with one sign. Over years, these changes with one sign add
up. The storage term then does not sum to about zero, and the annual sums of the flux change.

For each record next to a gap, the screening tests if the concentration is normal. The normal
range is `n_sigma` (3) robust standard deviations around the median concentration at the same
time of day, over `window_days` (7) days on each side. The robust standard deviation is 1.4826
times the median absolute deviation.

- After a gap, the screening removes the storage values up to and including the first normal
  record. The first normal record still uses the concentration before it.
- Before a gap (`before_gaps`, on by default), it removes the records outside the range.
- It removes a maximum of `max_records` (48) records per gap.

The settings go into `restart_screening`.

Some values are known to be wrong before a test. An open-path analyser with a wet or blocked
optical path can show tens of ppm too much. Usually, a gap follows. After the gap, the value goes
back to the real concentration over some records. This decrease is slow, so it stays inside the
range, and the screening above accepts it. It then goes into the storage term as a flux with one
sign. Two options are for this problem:

- `concentration_valid`: a boolean column of the input (True = valid). Values marked False count
  as missing. The chain removes the storage values that use them, their own and that of the next
  record (flag 3). The screening above handles them as part of a gap. A run of such values
  between two valid values gets the mean of the run. The measured values of the run sum to the
  change between the two valid values. Thus the values that are not valid cancel out, and the
  sum stays the same, as with a linear interpolation of the concentration. A run next to a gap
  gets the rolling median. If all runs got the rolling median, the positive median of the night
  would go into the sum. Make the mask from a signal that shows the problem at the site.
  Examples are the AGC of an LI-7500, rain in the hours before, or saturated air.
- `restart_screening={'skip_after_gaps': n}`: the first n values after each gap also count as
  missing.

`storage_invalid_` lists the values that the chain did not use. Look at the cumulative storage
term again with `plot_screening`.

Check the result with `plot_screening`. Over a year, the cumulative storage term at the measured
fluxes must stay near zero. A remaining drift is usually in periods where the analyser did not
work correctly for weeks. The quality flags remove the fluxes of such periods, so their storage
term does not go into the flux.

(storage-spikes)=
### Spikes

Option `screen_storage_term=True`.

A spike in the storage term can change a good flux record into an outlier, and Level 3.2 then
removes the flux record. A Hampel filter on the double differences of the storage term finds the
spikes (13 days, 5.5 sigma, one pass). The chain replaces only isolated spikes. A run of more
than `max_run` (3) spikes is a noisy period, not a spike, and stays as measured. The double
difference also flags the record next to a spike on each side. Thus in a flagged run of three or
more records, the two records at the ends count as neighbours, not as spikes.

The chain replaces each run, together with one record on each side, by the mean of its measured
values. The storage term is a change of concentration. Thus the sum over such a block is the real
change of concentration across the block. The sum stays the same, so the storage term stays
balanced. A single spike goes to three records, and a concentration spike (+X, then -X) goes to
four records.

In `plot_screening`, the mean daily cycle must stay positive at night and go down in the morning,
when the CO2 of the night goes out. The spikes must be spread over the day, with both signs. Many
negative spikes in the morning tell that the chain replaced real release of CO2.

(outlier-tests)=
## Level 3.2: outlier tests

`make_level32_detector` gives a `StepwiseOutlierDetection` for the flux. Each test first shows
its plot. It removes nothing until you accept it with `addflag()`. A removed record counts for the
first accepted test that removed it. Each test runs on the records that the earlier tests kept.
`showplot_overview` shows all removals by test, month and hour.

(abslim)=
### Absolute limits

`flag_outliers_abslim_test` removes values outside fixed limits. It finds extreme values in
periods where the Hampel filter cannot find them, because the bad values fill the window.

(hampel-double-differences)=
### Hampel filter on double differences

`flag_outliers_hampel_test(use_differencing=True)` compares each record with its neighbours. The
double difference of a record is large when the record is different from both neighbours. The
test removes a record when its double difference is more than `n_sigma` robust standard
deviations from the median of the window. This is similar to the despiking of Papale et al.
(2006). The test finds single spikes. A record without neighbours has no double difference, and
the test does not test it. Thus runs of two values between gaps stay.

(negative-nighttime)=
### Negative values at night

At night there is no photosynthesis. The flux is respiration, and its true value is zero or more.
Random noise around a small respiration still makes some records negative. Thus a negative value
is possible if it is within a few times the noise of zero. If the test removed all negative
values, it would remove one side of the noise, and the nighttime flux would increase. Thus
`flag_outliers_negative_night_test` removes only nighttime values below `-z` times an
uncertainty. It does not test daytime values, because by day both signs are real. It also does
not remove high nighttime values, because they are real respiration. Night is the `NIGHTTIME`
flag of the chain, as for the QCF.

`nighttime_uncertainty` selects one of four uncertainties:

- `FS`: the uncertainty that EddyPro gives for each half-hour. It is only the sampling error of
  the covariance of that half-hour (Finkelstein and Sims 2001), so it is small.
- `PAS20`: the random uncertainty of FLUXNET2015 and ONEFlux (Pastorello et al. 2020). It is the
  spread of the measured fluxes under similar conditions in the days around each record. It also
  contains real differences between the fluxes, so it is a large estimate of the random error.
- `MAX`: the larger of the two for each record.
- `POOLED`: the robust spread (1.4826 times the median absolute deviation) of all nighttime
  values within `pooled_days` (15) days on each side.

The uncertainties per record fail where they are most necessary. PAS20 is the spread of similar
fluxes. In a short noisy period, for example when an analyser fails, the bad values increase
their own uncertainty and pass the test. The pooled spread does not change with the records next
to a value: a few bad values do not move the median of a month of nights much. It contains the
real changes of respiration from night to night, and the random error. Thus it is larger than the
noise, and noise cannot make a value below about four times this spread. The plot tells how many
removals noise alone can explain.

Calculate the uncertainties after you accept the other tests. Then outliers do not increase them.

(negative-nights)=
### Nights shifted below zero

The test per record does not find a night that is shifted below zero as a whole, by a few units.
Each record is within a few uncertainties of zero, but the full night cannot be. An open-path
analyser in fog or rime can do this for hours. Thus `flag_outliers_negative_nights_test` tests
full nights. It removes all records of a night if the median of the night is below `-z` standard
errors of that median. This limit is `-z * sqrt(pi / 2) * sigma / sqrt(n)`. Here `sigma` is the median
uncertainty of the records of the night, and `n` is their number. If the true value is zero or
more, the probability that noise alone puts the median of a night there is Phi(-z) or less.

A night goes from noon to noon and has the date of its evening. Nights with fewer than
`min_records` (6) values are not tested. Use the same uncertainty as for the test per record, for
example the pooled spread.

Some errors are the same for all records of a night, and they do not average out. An example is
the error of a bias correction of the flux of an open-path analyser. `systematic` adds this error
in quadrature to the standard error, `sqrt((sqrt(pi / 2) * sigma / sqrt(n)) ** 2 + systematic **
2)`. The default of 0 keeps only the random part. If the records of a night are autocorrelated,
make `sigma` larger by `sqrt((1 + r) / (1 - r))` for a lag-1 autocorrelation `r`. The standard
error is then that of `n (1 - r) / (1 + r)` independent records.

(ustar-filter)=
## Level 3.3: USTAR filter

`run_level33_constant_ustar` removes records with weak turbulence, where the friction velocity
(USTAR) is below a threshold. It removes them by day and by night, as ONEFlux does. It also
removes records without USTAR. Different from ONEFlux, it keeps the first record above the
threshold after a period below it. Each threshold is one scenario, usually the 16th, 50th and
84th percentile of a threshold detection (`run_level33_ustar_detection`). From this level on,
each scenario has its own series, so `data.filteredseries` is empty.

(gapfilling-input)=
### Records for gap-filling and highest-quality records

After Level 3.3, the chain has removed all measured records that failed a test or the USTAR
filter. The records that stay depend on the USTAR scenario and on the quality flags that the
chain accepts by day and by night (`daytime_accept_qcf_below`, `nighttime_accept_qcf_below`). With
2, the chain keeps QCF 0 and 1. The gap-filling starts from these records, in the columns that
end in `_L3.3_<scenario>_QCF`.

The highest-quality records (QCF 0) passed all tests without a warning. Use them for analyses
that need only measured values, in the columns that end in `_L3.3_<scenario>_QCF0`.
`report_gapfilling_input`, `plot_gapfilling_input` (heatmaps) and
`plot_gapfilling_input_timeseries` show both. `report_gaps` shows the gaps that are left.

In `run_chain`, one method is the main gap-filling method, `FluxConfig.gapfill_main`. It is
XGBoost by default and MDS in the presets `'oneflux-1.3.7'` and `'reddyproc-1.3.4'`. The
partitioning, the annual budget and its random error use the main method. MDS, random forest and
XGBoost can also run as extra methods (`gapfill_mds`, `gapfill_rf`, `gapfill_xgb`,
`gapfill_xgb_wetnight`). Their gap-filled series and annual sums are for comparison.
`data.main_gapfill_method()` gives the main method of a result.

(xgboost-gapfilling)=
## Level 4.1: gap-filling with XGBoost

`run_level41_xgb` gives each year its own model for each USTAR scenario. `run_level41_rf` does the
same with a random forest. In `run_chain`, the random forest has trees of at most 15 levels and
calculates its SHAP values from at most 500 records, to limit the run time. The model of a year
trains on that year and its two neighbouring years. The features are the meteorological drivers and
features made from them (lags, rolling statistics, timestamp terms).

- **Feature selection.** SHAP values select the features. The model keeps a feature if it is
  clearly more important than a random variable. With `shared_features=True`, each scenario then
  uses all features that one or more scenarios selected. Thus the scenarios have different
  records, but the same features.
- **Training and test.** 75 % of the complete records train the model, and the other 25 % test
  it (`test_size`). The test records are artificial gaps with the lengths of the real gaps
  (`test_split='gaps'`, default, see [Test records from artificial gaps](test-gaps)), or a random
  part of the complete records (`test_split='random'`). The number of trees comes from one of
  two methods. Blocked cross-validation selects one number for all models (`n_estimators_cv`,
  see below). Or early stopping selects a number for each model, on 10 % of its training
  records, up to `n_estimators`.
- **Final fit.** A model refitted on all complete records fills the gaps, with the selected
  number of trees. Thus its scores on all measured records are in-sample. The test scores
  on the held-out records describe the fit.
- **Fallback.** Where a driver is missing, a second model with timestamp features fills the
  record.

`report_model_overview` gives for each year: the training years, the features, the training and
test records, the trees, the test scores and the fallback records.

(test-gaps)=
### Test records from artificial gaps

Option `test_split` of `run_level41_xgb` and `run_level41_rf`, default `'gaps'`.

In a random split of single records (`test_split='random'`), the measured neighbours of most test
records are in the training data. The test score is then better than the score for real gaps,
which are hours or days long. A comparison of the two splits at 8 sites from subarctic to
tropical used 3 years per site and XGBoost with the features of the composable chain example. The
RMSE of the random split was 1 % to 23 % lower than with artificial gaps, median 10 %.

With `test_split='gaps'`, the test records are artificial gaps, as in Irvin et al. (2021):

1. The gap lengths come from the real gaps of the middle USTAR scenario, up to 14 days.
2. Each artificial gap goes to a random position. It does not overlap another artificial gap,
   but it can touch or overlap real gaps.
3. The measured records in the artificial gaps are the test records, 25 % of the measured
   records (`test_size`).

All yearly models of all USTAR scenarios use the same test records. A model sees an artificial gap
and the real gaps next to it as one gap. The scores per gap length use the length of this merged
gap. `report_traintest_scores_by_gap_length` shows the RMSE, MAE and bias for four classes: gaps
of 1 record, up to 6 h, 6 h to 1 d and longer than 1 d. It shows day and night (`NIGHTTIME`)
separately.

Artificial gaps are at random times, but real gaps occur more frequently at night. For this
reason, report the scores for day and night separately. The final model trains on all complete
records. Thus the test records change the gap-filled values only through the steps that use the
training records: the feature selection, the early stopping and the blocked cross-validation of
the trees.

(tree-selection)=
### Number of trees from blocked cross-validation

Option `n_estimators_cv=True` of `run_level41_xgb`.

After the feature selection, XGBoost is cross-validated on the training records of each yearly
pool of one USTAR scenario (by default the middle scenario). The folds hold out full blocks of
days (`block_days`, 14), not single records. The error on the held-out blocks is recorded after
each tree. As trees are added, the error first decreases, then gets to a minimum, and then
increases slowly again. The extra trees fit patterns that help with single missing records, but
not with gaps of days.

The number of trees is the minimum of the median error curve of all pools, rounded to ten. With a
`tolerance` above zero, it is the smallest number within that fraction of the minimum. All years
and scenarios then train with that fixed number and without early stopping. `n_estimators` sets
the largest number that is tested. The cross-validation does not use the test records, so the
test scores stay out-of-sample.

Compared with early stopping for each model, this method has five advantages:

1. **No random small models.** With early stopping, each model selects its own number of trees on
   a small random validation set. A few unusual records in that set can stop the training much too
   early. Such a model fits less well than its neighbours, and its annual sum can be different
   from the other years and scenarios. With one fixed number, this cannot occur.
2. **Clearer differences between the scenarios.** All years and USTAR scenarios get the same model
   size. The scenarios are then different only in the records that the USTAR filter keeps, not in
   the size of their models. Thus the USTAR uncertainty shows the effect of the threshold, and the
   scenarios keep their order.
3. **Tuned for real gaps.** Half-hourly fluxes are autocorrelated. In a random split of single
   records, the neighbours of almost all held-out records are in the training data. Thus the
   number of trees is tuned for short, easy gaps. Held-out blocks of days are similar to real
   gaps.
4. **A score for long gaps.** `report_tree_selection` gives the error on the held-out blocks next
   to the test score of the models. It shows how much less well the model fills gaps of days to
   weeks. These gaps have the largest effect on the annual sums.
5. **One documented choice.** One number with its error curve (`plot_tree_selection`) replaces a
   separate choice for each model that nobody reports. Thus the setting is easier to report and
   to reproduce.

The cost is the run time of the cross-validation, a few minutes for ten years of data. Each year
still has a single model, so some model variance stays in the sums.
`report_gapfilling_feature_importances` and `plot_feature_ranks_per_year` show which features the
models use most.

(wetnight-gapfilling)=
### Wet nights of an open-path analyser

`run_level41_xgb_wetnight`, class `LongTermGapFillingXGBoostWetNightTS`.

An open-path analyser cannot measure in rain and fog. XGBoost learns these nights only from the
few humid nights that the analyser measured. It also learns from drivers that these nights share
with calm foggy nights of low flux, for example a VPD near zero. Thus it fills the gaps of wet
nights with values that are too low. At night, NEE is respiration. A temperature response fitted
to the dry nights describes it without these drivers.

- **XGBoost first.** The method fills all gaps as `run_level41_xgb` does, with the same features,
  training records and yearly models.
- **Then the gaps of wet nights.** A Lloyd-Taylor model (Lloyd and Taylor 1994) fills the night
  gaps that are marked as wet. The model is fitted to the measured dry nights of the same year:
  E0 per year, and the reference respiration at 15 °C per month. Where a month has fewer than
  `min_records` dry nights, the reference respiration is per year. A year with fewer dry nights
  than that keeps the XGBoost fill.
- **You define wet.** `wet` (and optionally `dry`) are boolean series or columns. Examples are
  rain in the hours before, a signal of a wet analyser window or an overcast sky. Night is the
  night flag of the chain, `NIGHTTIME` (see [Day and night](day-and-night)).
- **Output.** The columns end in `_gfXGWN`. Thus the method can run next to `run_level41_xgb`
  (`_gfXG`), and you can compare the two fills. The flag is 0 measured, 1 XGBoost, 2 fallback and
  3 a gap of a wet night filled from the Lloyd-Taylor model. `wetnight_params_` holds E0, the
  yearly reference respiration and the number of dry nights of each year.
- **In `run_chain`.** Set `FluxConfig(gapfill_xgb_wetnight=True, wetnight_wet='WET')`, with
  `wetnight_ta` (default `mds_ta`) and optionally `wetnight_dry` and `wetnight_min_records`. It
  uses the same features and settings as `gapfill_xgb`. `partition_gapfill_method='xgbwn'`
  partitions this fill. `gapfill_main='xgbwn'` makes it the main method.
- **Example.** `examples/gapfilling/gapfill_xgboost_wetnight.py` compares the fill with
  long-term XGBoost without the wet-night step.

(mds-gapfilling)=
## Level 4.1: gap-filling with MDS

`run_level41_mds` uses marginal distribution sampling (Reichstein et al. 2005). MDS fills each gap
with the mean of the measured fluxes under similar conditions: incoming radiation, air
temperature and VPD within set tolerances. The time window increases until it contains sufficient
similar records.

- `mode='diive'` (default) uses the windows of ONEFlux and, by day, the symmetric mean of Vekuri
  et al. (2023).
- `mode='oneflux'` reproduces ONEFlux.
- `mode='reddyproc'` uses the rules of REddyProc.

`fill_long_gaps=True` fills all gaps, also long gaps, for products that need complete years. With
the QC flags of the drivers (`swin_qc`, `ta_qc`, `vpd_qc`), only measured driver values count as
similar. In `mode='diive'`, MDS predicts each measured record without that record, so its scores
are out-of-sample.

MDS accepts a mean of only two similar records (`avg_min_n_vals`, as in ONEFlux). In a long gap,
the window can contain only a few records from the edges of the gap. A few bad values among them
then set the fill for days. The fill flag gives the method and the window, `method * 1000 + days`.
A long run of the same value with a large window shows where this occurred.

(method-comparison)=
### Comparing gap-filling methods

`report_gapfilling_comparison` and `plot_gapfilling_comparison` compare two methods that filled
the same gaps. The difference between their sums comes only from the filled values. The table
divides the difference into daytime and nighttime gaps, and into gap lengths. It also scores both
methods on the same held-out records, the test records of the ML model. By default
(`test_split='gaps'`), these records are artificial gaps with the lengths of the real gaps. With
`test_split='random'`, they are random single half-hours. The scores then describe short gaps,
but the sums depend more on the long gaps. MDS in `mode='oneflux'` or `mode='reddyproc'` uses
each measured record in its own prediction. The table does not give scores for these modes,
because they are in-sample.

(partitioning)=
## Level 4.2: partitioning

`run_level42_partitioning` divides NEE into GPP and RECO for each USTAR scenario. It accepts only a
CO2 flux. `method` selects
the method:

- `method='nighttime'` (Reichstein et al. 2005) fits the temperature response of the nighttime
  flux.
- `method='daytime'` (Lasslop et al. 2010) fits a light response curve to the daytime flux.

Both fit the measured flux and use the gap-filled flux to calculate GPP. `mode` selects the
implementation:

- `mode='oneflux'` follows the ONEFlux code (output columns `_NT_OF`, `_DT_OF`).
- `mode='reddyproc'` follows REddyProc (`_NT_RP`, `_DT_RP`).
- `mode='diive'` (default) is ONEFlux with the fixes of diive (`_NT_DV`, `_DT_DV`). The daytime
  GPP is 0, not missing, on night records where ONEFlux divides 0 by 0. All other values are the
  same as in ONEFlux.

The page {doc}`validation` gives the agreement with ONEFlux and the run times. ONEFlux partitions
a flux filled with MDS. Thus the partitioning of a flux filled with an ML model is not the same as
the ONEFlux output.

(uncertainty)=
## Uncertainty

The uncertainty of the gap-filled flux follows Pastorello et al. (2020). It has two parts.

- **Random uncertainty** (`RandomUncertaintyPAS20`, after Hollinger and Richardson 2005). Method 1
  applies to a measured record with more than five measured fluxes under similar conditions
  within ±7 days and ±1 hour (TA, VPD and SW_IN, with the MDS tolerances). The uncertainty is
  then the standard deviation of these fluxes. Method 2 applies to the other measured records and
  to all gap-filled records. It is the median of these standard deviations for similar flux
  values within ±14 days, as in the ONEFlux code.
  diive adds two steps, so that each record gets a value. Method 3 is the same median over the
  full data. Method 4 is the median for the nearest flux values. The values of the gap-filled
  records depend on the gap-filling method. Thus the random uncertainty is calculated for each
  gap-filling method.
- **USTAR uncertainty** (`JointUncertaintyPAS20`): half the difference between the series filtered
  at the 84th and at the 16th percentile USTAR threshold. FLUXNET2015 filters the flux at 40
  thresholds and takes the 16th and 84th percentile of the 40 results. With three fixed
  thresholds, the two outer scenarios are used for these percentiles.

The joint uncertainty combines the two parts for each record: √(random² + USTAR²). All three are
1-sigma values in the units of the flux.

For sums over a day or a year, the two parts add up differently. Random errors are independent
between records, so they add in quadrature. The USTAR threshold applies to all records at the
same time. Thus its part is half the difference between the sums of the two outer scenarios. The
difference between gap-filling methods is not part of the joint uncertainty, as in FLUXNET2015.
Report it separately.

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
