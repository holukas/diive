# To do: planned features

Features diive does not support yet, collected for future releases. Bugs go in
`CODE_REVIEW_FINDINGS.md`. When an item here is done, remove it and add a line to
`CHANGELOG.md`.

## Focus

Decided by the user on 2026-12-23. diive has three main parts for now:

- **Library:** correct methods, stable function names, good examples. Notebooks use the library directly.
- **Command line** (`diive fluxchain`): runs the flux chain from a site file.
- **GUI for the command line:** the run viewer, the site setup and the review queue. It shows a result,
  edits the site file and the decisions, and runs the chain again.

Order of the next steps:

1. Done 2026-12-23: the reviewer points in 11.11 that can mislead a user about the results (L513 to L518).
2. Done 2026-12-24: manual decisions in the run viewer (11.12).
3. Done 2026-12-24: meteo files in another format next to EddyPro files (`[[input.source]]`, D1 in 11.11).

Paused: new GUI tabs and extensions of the other tabs, also the ideas in bundle 2, and new functions of the
MCP server. The existing tabs and the MCP server stay, and their bugs are fixed.

## Bundles

Items are grouped into bundles that can be worked on together. Bundles are numbered 1, 2, ...
and items 1.1, 1.2, ... When an item is done, remove it and keep the other numbers as they are,
so references to them stay valid. New items get the next free number in their bundle.

Overview:

1. Footprint and wind sectors: 1.1 footprint tab from loaded data, 1.2 target-area flag,
   1.3 wind-direction sector flags, 1.4 footprint in complex terrain
2. GUI: 2.1 wet-night XGBoost in the flux chain tab, 2.2 command palette, 2.3 linked view for
   QC, 2.4 app-wide job list, 2.5 static matplotlib views in a worker process
3. Gap-filling: 3.1 artificial gap scenarios, 3.2 parallel MDS scenarios
4. Ecosystem analyses: 4.1 energy balance closure, 4.2 water flux partitioning, 4.3 GHG budget,
   4.4 phenology metrics
5. Parked: 5.1 monthly, weekly or yearly records
6. NEE partitioning: 6.1 Keenan daytime, 6.2 neural networks
7. Derived meteo variables: 7.1 dewpoint, 7.2 wilting point, 7.3 PET and aridity index
8. Plotting: 8.1 overview plots, 8.2 endless colour wheel, 8.3 warming stripes, 8.4 borderless
   heatmap, 8.5 LakesideSunset colormap
9. QC options: 9.1 negative daytime SW_IN, 9.2 meteo screening from file, 9.3 upper-only or
   lower-only filtering
10. Analysis tools: 10.1 aggregator, 10.2 volatility, 10.3 points of interest, 10.4 xAI,
    10.5 optimum range, 10.6 causal discovery
11. Flux chain CLI, next steps: 11.5 findings of the full-year trial, 11.6 parity runs (done),
    11.7 small CLI and GUI follow-ups, 11.9 docs build, 11.10 keep despite flag (parked),
    11.11 easier command line (next, start here), 11.12 manual decisions in the run viewer

Bundles 6 to 10 are one line per GitHub issue. The detail is in the issue.

## 1. Footprint and wind sectors

**Bundle status:** model done (2026-11-04, [#444](https://github.com/holukas/diive/issues/444)).
`ffp_footprint` and `ffp_climatology` (`flux/lowres/footprint.py`) reproduce the FFP of Kljun et
al. (2015) bitwise, harness `diive-data/references/footprint_parity/`. The GUI tab Flux ▸ Flux
footprint (2026-11-14) draws the footprint of typed-in values. 1.2 and 1.3 both take input per
wind sector, so they could share one input format.

### 1.1 Footprint tab from loaded data

**Status:** open ([#447](https://github.com/holukas/diive/issues/447)). The tab still lacks the
footprint of a selected record and the climatology of a period from the loaded data. The 3-D view
is undecided. The GUI part of 1.2 also goes into this tab.

### 1.2 Target-area flag

**Status:** planned (2026-11-11, [#448](https://github.com/holukas/diive/issues/448)). Only the site team knows the target area, so diive never
defines or guesses it. The input is optional: without it the footprint runs as now and no flag
is made; with it, each record gets the share of its footprint inside the target area and a flag.

- **Input**, one of, from simple to detailed:
  1. Fetch per wind sector: distance to the edge of the target area per direction, e.g.
     `{0: 300, 30: 250, ...}` in m. Needs no maps; every site team can give it.
  2. A polygon around the target area, in m relative to the tower or in coordinates with the
     tower position (e.g. read from a GeoJSON the researchers draw).
  3. A raster mask (target or not) on the footprint grid, e.g. from a land-cover map.
- **Output:** the footprint share inside the target area per record, and a QC flag where the
  share is below a threshold (configurable, e.g. 80 %), usable in the QCF like the other tests.
- **No input given:** no flag and no warning beyond saying that no target area is defined.
- **GUI** (#447, with 1.1): optional fields for the fetch per sector or a GeoJSON file, with the
  footprint climatology drawn over the target area so researchers can check their definition.

### 1.3 Wind-direction sector flags

**Status:** idea (2026-10-30, [#121](https://github.com/holukas/diive/issues/121)). Flag records from excluded wind sectors, e.g. tower shading or
land outside the target area (Hammerle et al. 2007).

### 1.4 Footprint in complex terrain (CH-DAV)

**Status:** idea (2026-11-06). A footprint that accounts for topography and, later, individual
trees, using swisstopo data. FFP cannot be adjusted for this: it parameterises backward
Lagrangian simulations over flat, homogeneous terrain, and none of its inputs carries slope,
streamline curvature or flow separation. Over a forested hill, LES-based footprints grow on the
upwind slope and can extend downwind on the lee slope (Fu et al. 2025, JGR Atmos.,
10.1029/2025jd043591). Three stages, each usable on its own:

1. **FFP with terrain and canopy maps (weeks, in diive).** swissALTI3D (DTM 0.5 m) and
   swissSURFACE3D (LiDAR, DSM) give canopy height, d and z0 per wind sector, the effective
   measurement height along the upwind path and slope-corrected area weights. Compute the
   footprint in the planar-fit frame of the fluxes. Still FFP, but with site maps instead of one
   site value: for representativeness, sector filtering and remote-sensing comparison.
2. **3D footprint from a flow model (months, separate repository).** LES or RANS over the
   swisstopo terrain with a canopy layer, plus backward Lagrangian particles from the sonic
   (PALM has topography, LiDAR canopy and a particle model). A case matrix, e.g. 12 wind
   sectors x 3-4 stability classes plus drainage flow, gives a look-up table for the
   climatology. Needs HPC (CSCS). diive would only read the resulting footprint tables.
3. **Single trees and an "FFP for slopes" (research).** Plant area density per voxel from the
   point cloud (Beer-Lambert, Boudreault et al. 2015) in the LES. Tree-scale structure acts up
   to 2-5 canopy heights, so it matters for a tower over a 25-30 m canopy. An LES/LS database
   over idealised slopes could give correction functions for FFP's scaled footprint.

**Validation needed:** a tracer release upwind (Arriga et al. 2017); above- and below-canopy
fluxes at CH-DAV (Krebs et al. 2026); LES flow statistics (u*, sigma_w, wind direction) against
the tower. **Limit:** at night, drainage flow and advection make the tower flux non-local; no
footprint model fixes that (Etzold et al. 2010 for CH-LAE). Best done with a boundary-layer
or LES group.

## 2. GUI

**Bundle status:** paused since 2026-12-23, see Focus. 2.1 closes a gap between library and GUI. 2.2 to 2.5 come from a review of
GUI layout studies (2026-11-14) and change no results. 2.4 and 2.5 both build on the runners in
`gui/widgets/worker.py`.

### 2.1 Wet-night XGBoost in the flux chain tab

**Status:** open (2026-11-10). `run_level41_xgb_wetnight` and `run_chain` (`FluxConfig.gapfill_xgb_wetnight`, `wetnight_wet`, ...) fill the wet night gaps of open-path
analysers (#445), and the code generator renders it, but the GUI flux chain tab does not offer
it. Needs a checkbox at Level 4.1, a picker for the wet column (and the optional dry column and
temperature), and `xgbwn` as a choice for the gap-filled NEE of Level 4.2.

### 2.2 Command palette

**Status:** idea (2026-11-14). The GUI has more than 60 tabs and no way to find one by name. A
search field (Ctrl K) over the tab registry (`MENU_TABS` in `gui/registry.py`) would open any tab
from a few typed letters. Later it could also search actions inside tabs.

### 2.3 Linked view for QC

**Status:** idea (2026-11-14). Show a flux (e.g. NEE) and its drivers (SW_IN, TA, VPD) in stacked
panels with one shared time axis. A crosshair reads every panel at the same timestamp, and zoom
and pan move all panels together. No tab does this yet: the existing `sharex` plots show one
variable before and after a step. Start with matplotlib (`sharex`, `widgets/hover.py`).

### 2.4 App-wide job list

**Status:** idea (2026-11-14). Runners belong to their tab, so nothing shows which tab is running
what. A small panel or popup over `WorkerRunner`, `LatestRunner` and `ProcessLatestRunner` would
list running and finished jobs and link back to the tab with the result. Most useful for long
Flux chain runs.

### 2.5 Static matplotlib views in a worker process

**Status:** idea (2026-11-14), measure first. Render a bare `Figure` with the Agg canvas in a
worker process and show it as an image, with a placeholder while it renders. This would remove
the remaining freezes on tab opens and Overview clicks (0.3 to 1.7 s, see
`GUI_PERFORMANCE.md`). Check against P18 first, which names the current costs. Views drawn as
images lose hover and zoom, so this fits only views without them, and it changes the
synchronous `canvas.draw()` rule for those views.

## 3. Gap-filling

### 3.1 Artificial gap scenarios

**Status:** idea (2026-10-30, [#440](https://github.com/holukas/diive/issues/440)). Insert realistic gaps (lengths, day and night) into measured data
and score the gap-filling methods on them.

### 3.2 Parallel MDS scenarios

**Status:** idea (2026-10-31), for later. `run_level41_mds` fills each u* scenario one after the
other (43 with the REF). The scenarios are independent, so running them in parallel processes
would cut Level 4.1 by roughly the number of cores, with bitwise identical results. Adds to the
compiled MDS loop (#443).

## 4. Ecosystem analyses

New analyses on processed fluxes. Each item stands on its own.

### 4.1 Energy balance closure

**Status:** idea (2026-10-30). Energy balance ratio and residual per period.

### 4.2 Water flux partitioning

**Status:** idea (2026-10-30, [#439](https://github.com/holukas/diive/issues/439)). Partition ET into transpiration and evaporation, e.g. TEA
(Nelson et al. 2020).

### 4.3 GHG budget

**Status:** idea (2026-10-30, [#441](https://github.com/holukas/diive/issues/441)). Combine CO2, CH4 and N2O into one budget, with GWP100 and GWP*
(Allen et al. 2016).

### 4.4 Phenology metrics from GPP and RECO

**Status:** idea (2026-10-30, [#272](https://github.com/holukas/diive/issues/272)). Start, end, length and peak of the growing and respiratory
seasons from smoothed (Savitzky-Golay) daily GPP and RECO (Liu et al. 2020).

## 5. Parked

### 5.1 Time series with monthly, weekly or yearly records

**Status:** not supported (decided 2026-10-20, before v0.92.0), parked for much later (2026-10-24). Records must be
daily or finer.

**What happens now:** loading such data fails (L320).
- `DetectFrequency` reads `'MS'` (month start) as milliseconds and regularizes to a
  1 ms grid, which runs out of memory.
- `'ME'`, `'W'` and `'YS'`/`'YE'` raise ValueError.
- This affects `load_parquet`, `TimestampSanitizer`, the file readers and GUI
  File > Open.
- `resample_series_to_freq` to `'MS'` or `'ME'` also raises
  (`core/times/resampling.py`).

**What support needs:**
- Keep calendar offsets as pandas returns them in `DetectFrequency`. Convert only
  fixed steps (Tick offsets) through `pd.Timedelta`.
- Regularization (`_regularize`, `continuous_timestamp_freq`) already starts a
  calendar grid at the first record. Check the rest of the time handling:
  `TimestampSanitizer`, `common_time_grid`, the timestamp conversions between
  START, MIDDLE and END, and `describe_time_resolution`.
- Decide which tools make sense for such data. Many do not: day/night split,
  diel cycle, half-hourly heatmaps, u* filtering, gap-filling windows.
- Tests with monthly, weekly and yearly data for loading, saving and the GUI open
  dialog.

## 6. NEE partitioning

- 6.1 Daytime partitioning after Keenan et al. (2019) ([#436](https://github.com/holukas/diive/issues/436))
- 6.2 Partitioning with neural networks after Tramontana et al. (2020) ([#442](https://github.com/holukas/diive/issues/442))

## 7. Derived meteo variables

- 7.1 Dewpoint ([#130](https://github.com/holukas/diive/issues/130))
- 7.2 Wilting point ([#224](https://github.com/holukas/diive/issues/224))
- 7.3 Potential evapotranspiration and aridity index ([#399](https://github.com/holukas/diive/issues/399))

## 8. Plotting

- 8.1 Overview plots ([#44](https://github.com/holukas/diive/issues/44))
- 8.2 Endless colour wheel ([#277](https://github.com/holukas/diive/issues/277))
- 8.3 Warming stripes ([#289](https://github.com/holukas/diive/issues/289))
- 8.4 Borderless heatmap, bug ([#323](https://github.com/holukas/diive/issues/323))
- 8.5 LakesideSunset colormap ([#334](https://github.com/holukas/diive/issues/334))

## 9. QC options

- 9.1 Negative daytime values, e.g. SW_IN ([#32](https://github.com/holukas/diive/issues/32))
- 9.2 Meteo screening from a file ([#262](https://github.com/holukas/diive/issues/262))
- 9.3 Quality flags with upper-only or lower-only filtering ([#336](https://github.com/holukas/diive/issues/336))

## 10. Analysis tools

- 10.1 Aggregator ([#55](https://github.com/holukas/diive/issues/55))
- 10.2 Volatility indicator ([#287](https://github.com/holukas/diive/issues/287))
- 10.3 Find points of interest ([#335](https://github.com/holukas/diive/issues/335))
- 10.4 Expand xAI ([#403](https://github.com/holukas/diive/issues/403))
- 10.5 Refine the optimum range ([#404](https://github.com/holukas/diive/issues/404))
- 10.6 Optional causal-discovery layer in DriverAnalysis ([#424](https://github.com/holukas/diive/issues/424))

## 11. Flux chain CLI: next steps

**Bundle status:** collected on 2026-12-22 after the work on the site file, `diive fluxchain`,
the level store, the run viewer, the review queue tab and the FluxIT limits.

### 11.5 Findings of the full-year trial
The trial ran on 2026-12-22 with CH-LAE 2024 (17568 records, 349 input columns, FC and LE). Setup,
check, run (one go, `--level`, `--step`), summary, diff, export and the run viewer work. One go and
level by level give identical data. FC and LE together take 16 s with XGBoost. The result folder had
111 MB, of which 83 MB were three copies of the input columns (one per flux, one in `data.parquet`).
The random forest models add about 65 MB per flux and year (3 scenarios).
- Later: think about more outlier tests for the flux from published methods: the STL test of Vitale
  et al. (2020), as in FluxIT and RFlux. It finds runs of wrong values that the Hampel filter on
  double differences leaves in the data (L495). No custom test.
- Done: partitioning only for CO2 (L493), random forest limits (L494).
- Done: the result folder stores the input data once (`share_start` and `keep_start` in
  `levelstore.py`). CH-LAE 2024, FC and LE, MDS only: 96 MB before, 45 MB after. All levels and
  `data.parquet` are the same as before.

### 11.6 Parity runs
Done on 2026-12-22 for the presets `oneflux-1.3.7` and `reddyproc-1.3.4` (diive 0.93.0, commit
`13f39a9f`). All harnesses in `diive-data/references/` give the same agreement as before: ONEFlux MDS,
nighttime and daytime partitioning (36 runs), u* moving point (21 cases) and change point (1900 of
1900 values), REF of NEE and of GPP and RECO. REddyProc MDS, u* and partitioning. The runs used the
saved ONEFlux and REddyProc outputs of partitioning and MDS, and new reference runs for the rest
(change point: saved). At CH-LAE 2024, `run_chain` with each preset gives the same MDS and
partitioning values as the direct calls that the harnesses check.
The ONEFlux `sparse_nights` case of CH-DAV 2016 (run on 2026-12-22) also matches: nighttime
RECO and GPP identical, daytime at most 2.9e-6, 146 of 146 daytime windows.

### 11.7 Small CLI and GUI follow-ups
- MCP tool for `diive fluxchain export` (paused, see Focus).
- Menu entry for the site setup in the main GUI window.
- Field for `[init]` settings (for example `nighttime_threshold`) in the site setup form.
- `set_flux_settings` (`site.py`) and `_field_docs` (`mcpserver.py`) could use `siteedit`.
- Run viewer signal when a re-run ends, so the review queue tab reloads by itself (check if done).
- Check the font of the grey default values in the run viewer settings table in the real app.
- Harmonize the day/night thresholds of the diive mode
  ([#477](https://github.com/holukas/diive/issues/477)).

### 11.9 Full docs build
Run the docs build with the gallery before the release.

### 11.11 Easier command line
**Start here.** Five reviewers used the commands as different users on 2026-12-23: first-time user
(CH-AWS, one month), raw EddyPro files (CH-HON 2024-2025), step-by-step expert (CH-LAE 2024), wrong
input and scripts, and a user of the results. The calculations were correct, except for the bugs. The ten
bugs are fixed (L500 to L509, commits `dbe57afd` to `88846c63`, tests in `tests/test_chain_safety.py`).
A new user needed 7 commands and 9 edited lines for the first FC result. The goal is 2 commands and
almost no edited lines. All paths below are in `diive/flux/postprocessingchain/`, except `diive/cli.py`.
The order is a recommendation. Each step can be one session.

**Step A: small changes: done 2026-12-23**

- [x] A1 results at the end of `run` (`format_results`, `next_command`), A2 missing settings as lines
  for the site file (`site_message`), A3 TOML errors and byte order mark (`core/io/tomlfile.py`), A4
  "Did you mean ...?" (`core/utils/names.py`), A5 records and gaps per file, all problems at once, A6
  looser input and no u* filter for LE and H without u* lines, A7 `settings`.
- [ ] After `q` in `--step`, the command to continue is above the results. Better below them.
- [ ] `check` still stops at the first kind of problem per flux: wrong values, then missing settings,
  then missing columns.

**Step B: the two largest gains**

- [x] B1. `setup --data "data/*.csv"` fills in the site file (`write_site_from_data`), done 2026-12-23.
  CH-AWS: ready to run without an edited line. CH-HON 2024-2026: only the measured radiation is
  missing.
- [x] B1 rest: **New site** in the run viewer uses it, done 2026-12-25. The MCP tool `setup_site` does
  not (paused, see Focus).
- [x] B2. `run` finds the levels that must run again, per flux, and uses the other saved levels
  (`first_level_to_run`, `stepwise.py`), done 2026-12-23. `--fresh` runs all levels. Tests:
  `tests/test_run_changed_levels.py`. A change of the diive code without a new version is not found: use
  `--fresh` during development.

**Step C: output**

- [x] CH4 and N2O use the u* thresholds of the CO2 flux (user, 2026-12-23). The chain refuses a detection
  for them. A site file with `[flux.FC]` takes the thresholds of FC from the same run (`ustarshare.py`,
  `FluxSpec.ustar_from`), done 2026-12-23. Tests: `tests/test_ustar_of_co2.py`.
- [x] C1. `results.csv` with short names, `CUT_50` first, and `results_columns.csv` with the units
  (`results_table`, `write_results`), done 2026-12-23. The unit of FCH4, FN2O, FH2O and ET is empty.
- [x] C2. Quiet output: one line per level and flux (`quiet_console`, `core/utils/console.py`,
  `level_line`, `summary.py`), done 2026-12-23. All text goes to `run.log`, and `--verbose` shows it.
  Tests: `tests/test_run_output.py`.
- [x] C3. Report: sums per year, record counts and the cumulative figure first (`results_blocks`), then
  the details, done 2026-12-23.
- [ ] The MCP server (`diive-mcp`) uses stdout for its messages, and the console text of diive goes to
  stdout too. Check if this disturbs a client.
- [x] C4. `diff`: changed settings first, then the annual sums. `--all` for the rest. Done 2026-12-23.

**Step D: larger**

- [x] D1. Meteo files in another format next to EddyPro files: one `[[input.source]]` table per format
  (`inputsource.py`), done 2026-12-24. Tests: `tests/test_input_source.py`.
- [x] D1 rest: `setup --data` sorts flux and meteo files (`setupsources.py`), and the site setup of the
  viewer shows the `[[input.source]]` tables, done 2026-12-25. Tests: `tests/test_setup_sources.py`.
- [ ] Not possible yet: add a meteo file to an existing site file in the site setup, and meteo data in
  another time resolution (for example 10 min).
- [ ] D2. Variants of a run: `run SITE --variant NAME --set FC.outlier_sigma_daytime=4`.

**Decide first (user)**

- The commands keep `plan` as a second name of `check`. Drop it?

**Reported by a reviewer, not checked yet.** Reproduce first, then add a finding:

- [x] Methods text for one year and the share of the test records: confirmed and fixed (L511, L512).
- [x] Number of records that the spike test removes: confirmed and fixed (L510).
- [x] A decision on FC makes L2 of LE out of date: confirmed and fixed (L516).
- [x] An old `data.csv` next to a newer `data.parquet`, `export --level`: confirmed and fixed (L515).
- [ ] Traceback for a console that cannot show a character of a path.
- [x] The report, `record.json` and `project.json` hold full local paths, with the user name of the
  computer: fixed 2026-12-24 (`core/utils/paths.py`, `tests/test_shared_paths.py`).
- [x] The false extra year: confirmed and fixed (L513).
- [x] `changes.txt` after a partial run: confirmed and fixed (L514).
- [x] The figure titles "Cumulative NEE_L3.1": confirmed and fixed (L517).

**Full test with CH-OE2 2021-2023** (2026-12-25, EddyPro parquet file and a meteo CSV file, FC, LE and H,
preset `diive`). `setup` and `check` needed no edit, the run took 6 min, a second run after two decisions
3 min. FC, storage term and u\* are the same as in the earlier notebook. Points, all fixed
2026-12-25 (tests: `tests/test_main_sums.py`, `tests/test_level_summary.py`):

- [x] The sums show the median of the u\* scenarios per variable, but `results.csv` has `CUT_50` first. NEE 2021:
  -224 in the table (this is `CUT_84`), -215 for `CUT_50`. NEE, GPP and RECO of one row can come from different
  scenarios, so RECO - GPP is not NEE. Now `CUT_50` (or the
  REF) with the range of the scenarios (`AnnualBudget.main_member`).
- [x] No warning about a bad period. The sonic signal is noisy in October and November 2023, and H of 2023 was
  847 MJ m-2 (467 without the period, 200 and 299 in 2021 and 2022). The outlier test cannot find it. Now
  `check`, `run` and the report name months with more than 5 % of the values outside the absolute limits
  (`months_outside_limits`). It removes nothing. CH-LAE 2016-2026: 4 of 381 flux-months, CH-CHA 2005-2024:
  mainly 2008/2009.
- [x] The warnings of the nighttime partitioning for 2020 and 2024 (10 and 2 records) show 12 lines, 4 per u\* scenario.
- [x] "Measured records: 59.2%" on the console means after L3.3. The report has "Measured 97.5%".
- [x] The test scores show n per year (5033, 7779, 5288) and n of all years (7779). A user expects the sum.
- [x] The cumulative figure of a flux with one scenario leaves the right half empty (`plot_gapfilled_cumulative`).
- [x] The budget figure has no information if the u\* threshold is the only source (100%).
- [x] "2.999-4 SD" in the spike test summary: write "3-4 SD".
- [x] `setup --data` does not mention a signal strength column (`CUSTOM_SIGNAL_STRENGTH_IRGA72_MEAN`).

**Loose ends**

- [ ] "A full run takes minutes to hours" in `docs/command_line.md`, `docs/ai_assistants.md` and
  `diive/mcpserver.py`. One year of CH-LAE (FC and LE, XGBoost) takes about half a minute, FC with random
  forest about 6 minutes.
- [ ] The flowchart `diive-data/reports/cli_fluxchain_flowchart.html` is from 2026-12-22. It does not
  show the changes of L500 to L509: `WARNING` lines of `check`, folder protection, `unfinished.json`.
- [ ] `tests/test_gui.py` ran only in part after L500 to L509 (98 tests for chain, site, files and
  projects).

**Test data:** the example CSV of CH-AWS in `diive/configs/exampledata` (needs
`ustar_thresholds = [0.1]`, one month is too short for the u* detection). CH-HON: the EddyPro files in
`dataset_ch-hon_flux_product-data/data/OPENLAG-IRGA-Level-0_fluxnet_2024-2026.03`. CH-LAE: the year 2024
of `00_FPPC_IRGA72_INPUT_2016-2026.09.parquet` in
`dataset_ch-lae_flux_product-data/workflow/30_FLUX_POST-PROCESSING_CHAIN/IRGA72`. Use copies in a
temporary folder.

### 11.12 Manual decisions in the run viewer

**Status:** done 2026-12-24 (`gui/widgets/decision_panel.py`, `RunViewer.run_changed`). Shared with the
review queue tab: the fields and the table of the decisions. Test:
`test_gui.py::test_run_viewer_decisions`. Open: the review queue itself is only in the main window, and its re-run starts
from L2 for each decision (`run_changed` would run less). The goal was: for a scientist this is one task: see a bad period,
remove it, run again. Today it needs two places. The run viewer (`gui/runviewer.py`) edits the settings of
the site file, and only the review queue tab of the main window (`gui/tabs/review.py`) writes the decision
file. Goal: select a period in the plot of a level, give the reason, save the decision, and run again from
the level that needs it. Use the library for the decision file (`preprocessing/decisions.py`,
`set_decision_file` in `site.py`) and share the code with the review queue tab.

### 11.13 Second review of the command line
Five reviewers read the code and used the commands on 2026-12-25: new user, many sites with scripts, flux
scientist, developer, author of a paper. "(checked)": reproduced again by a second test. The others were
reproduced by the reviewer only. Paths are in `diive/flux/postprocessingchain/`, except where another is given.

**A. Wrong results**

Fixed on 2026-12-25 (not committed yet), tests in `tests/test_interrupted_run.py`, `tests/test_main_sums.py` and
`tests/test_partitioning_daytime_oneflux.py`:

- [x] A1 Daytime partitioning, modes `diive` and `oneflux`: wrong for a year whose data do not start on 1 January, or
  with missing rows. Each year now goes on its full grid (`daytime_oneflux.py` `_full_year`). Full years are bitwise
  the same. Parity checked again for CH-DAV 2016, US-Ha1 2024 (hourly) and FI-Hyy 2023.
- [x] A2 Main u\* scenario of given thresholds: the percentile comes from the label (`levels/_shared.py`
  `label_percentiles`). Two labels that are equally far from 50 give the first one.
- [x] A3 After an interrupted run: `steps.json` has `in_report: false` until the report is written. Such a flux gets a
  new record, or is left out with a warning (`site.py` `_finished_fluxes`). A kept flux has only the levels of its record.
- [x] A4 Lock file `run.lock` (`stepwise.py` `folder_lock`). It does not see a run on another computer in a folder
  that a sync program copies.
- [x] A5 `steps.json` is written before the level is saved. If it cannot be written, the run stops.
- [x] A6 All rows are checked for decimal commas (`inputsource.py` `_decimal_comma`). The file reader warns about text
  in columns with numbers (`filereader.py` `_text_values_message`).
- [ ] A7 (found with A1) Nighttime partitioning, modes `diive` and `oneflux`: the 5-day windows start at the first day
  of the data, so a year that starts later has other windows than ONEFlux with a full year. CH-DAV 2016 from 1 May:
  RECO 1105 instead of 1100 gC m-2. Not a wrong result, but a small difference to ONEFlux. Decide if it is changed.

**B. Misleading, or no warning**

Fixed on 2026-12-25 (not committed yet), tests in `tests/test_input_warnings.py`, `tests/test_setup_sources.py`
and `tests/test_ustar_reference.py`:

- [x] B1 `inputwarnings.py`: `check` and `run` warn about drivers with more than 5 % missing records and about
  impossible values (`DRIVER_LIMITS`). A wrong unit within the limits, for example degF, is not found.
  Level 4.1 in the summary gives the records of the fallback model.
- [x] B2 `setupsources.py`: `_OTHER` has more names (`OUT`, `SOIL`, ...), a usual name comes first
  (`usual_name`), and a NOTE names the columns to check.
- [x] B3 The same column can be in two `[[input.source]]` tables if the values are for other records
  (`DoubleColumnError`). `setup` writes one table per format, and the reason for an unused file is correct.
- [x] B4 `filereader.py` `duplicates_message`. Also found: the sort of the timestamps was not stable, so the last
  record was not always the one that diive kept (`times.py` `sort_timestamp_ascending`). Parquet files have no
  message.
- [x] B5 `filereader.py` `no_records_message`, also for parquet files. Not found: a file that is cut after some rows.
- [x] B6 `check` warns, and the summary and the methods text say that there is no storage term
  (`n_set_to_zero` in the record).
- [x] B7 `input` in the record (`site.py` `_input_format`). Parts that an older record does not have are not
  compared (`record.py` `_LATER`).
- [x] B8 The methods text says that the thresholds were given.
- [x] B9 `reference_sums` in the record, and a line below the sums in the report and on the console.
- [x] B10 A run deletes the figures of a flux when it writes new results (`_delete_figures`).
- [x] B11 Warning on the console and in the report (`_kept_with_other_input`).
- [x] B12 Guide corrected, and a line below the sums when NEE is not RECO minus GPP (`summary.py` `_sum_notes`).
- [x] B13 `inputwarnings.py` `radiation_advice`.
- [x] B14 Storage text by column name, `(ONEFlux)`, `(REddyProc)` or `(diive)` in `results_columns.csv`.

**C. Crashes and messages**

- [ ] C1 Windows encoding (cp1252, `degC` sign in the units), unsorted rows, Excel files and TOA5 files give messages
  that do not help. A space after the comma in the header finds no column.
- [ ] C2 Hourly data: Python text in the message, wrong limit of 4000 night records (2400), default Hampel window
  26 days.
- [ ] C3 A failed run before L2 leaves no trace in the result folder. Errors go to stdout and break at 80 characters.
- [ ] C4 Copied `site.toml` names the original decision file. `decisions.toml` stays after the line is removed.
- [ ] C5 `siteedit`/`set_flux_settings`: comments lost, lists on several lines, quoted keys. One editor for all.
- [ ] C6 `hide_home` with a similar folder name, `~` in `--out`, `[ ]` in file names, decision file on another drive.
- [ ] C7 Two `run_site` calls in one Python process share the log (`console.py` `_quiet`).
- [ ] C8 An energy site without `USTAR` cannot run. Records of an older version give false changes in `diff`.

**D. Suggestions**

- [ ] D1 Find a time shift of the meteo data (radiation against `SW_IN_POT`, temperature against `TA_EP`).
- [ ] D2 Lock file, and one rule for kept fluxes: use saved levels only if they fit the record.
- [ ] D3 Exit code for "finished with warnings", a `status.json`, and go on with the other fluxes after an error.
- [ ] D4 Report: time stamp (middle) and UTC offset, drivers in the methods text, "Repeat this run", git commit.
- [ ] D5 More column names (`GlobalRad`, `SW_DOWN`, `TA [degC]`) and TOA5 files in `setup`.
- [ ] D6 Sums for FCH4, FN2O and ET if the site file gives the unit.
- [ ] D7 Python: `load_result(folder, flux)`, picklable `SiteFile`, documented exceptions, a Linux test job.

### 11.14 Third review of the command line
Five reviewers used the commands and read the code on 2026-12-26 (commit 7322c4d8): station PI, command design,
data manager, flux scientist, developer. "(checked)": confirmed again by a second test or in the code. The others
were reproduced by the reviewer only. Paths are in `diive/flux/postprocessingchain/`, except where another is given.

**Wrong results, or results lost**

Fixed on 2026-12-26 (R1 to R8), tests in `tests/test_settings_take_effect.py` and `tests/test_main_sums.py`. The
text of each point is the finding before the fix. Saved L3.3 levels from a detection run again, because their
settings have the new entry `ustar_detection_input`. The state of a kept flux is `out_of_date` in the record.

- [x] R1 (checked, library) The u\* detection gets `NEE_L3.1`, with the records that L2 and L3.2 rejected
  (`levels/level33.py` `_detect`). The docstring says "after L3.2". CH-OE2 2021-2023: CUT_16/50/84 are
  0.084/0.103/0.114, with the L3.2 series 0.092/0.110/0.151. In every run that detects thresholds, also in
  `run_chain`. No test checks the input that a level gives to a method. Saved L3.3 levels must become out of date.
- [x] R2 (checked) A2 of 11.13 is only partly fixed: one label with one digit (`CUT_50, CUT_5, CUT_95`) switches off
  all percentiles, and the main scenario is `CUT_5` (`levels/_shared.py` `label_percentiles`).
- [x] R3 (checked) A quality test without `apply` is in the list of `check`, but does not run (`site.py` `_steps`
  against `levels/level2.py`). Wrong names inside a test are not found.
- [x] R4 (checked) `gapfill_xgb = false` has no effect with the preset `diive`, because `gapfill_main` switches it on
  (`run_chain.py`). `settings` shows false.
- [x] R5 (checked) A second partitioning variant can replace the main GPP and RECO, because the order of the variants
  is fixed (`budget.py`, `container.py` `level42_variants`). `partition_method` must define the main one.
- [x] R6 (checked) `run --flux FC` keeps the other fluxes with old settings, without a warning, after a change of
  `[site]`, `[init]`, `[roles]`, a shared decision or the diive version (`site.py` `_kept_with_other_input` compares
  only the input). The copy of `site.toml` is new, so the viewer says "up to date" (`resultview.py` `check_site`).
- [x] R7 (checked) A decision for a variable that is not in the data (`NEE` in place of `FC`), or with 0 records, does
  nothing. `check` says "Ready to run", and the methods text says that data were changed by hand.
- [x] R8 (checked) `run --step` without a terminal stops after the first level with exit code 0. The later saved levels
  are gone (`cli.py` `_ask`: end of input counts as "q").

**`check` or the report says something wrong**

- [ ] R9 (checked for `mds_mode`) `check` says "Ready to run", but the run stops later: wrong `mds_mode`, double labels,
  thresholds without a year of the data or with nan, `storage_col = ""`, empty percentiles, unknown quality test,
  `--flux FCH4` without a saved L3.3 of FC. `[init]` has no type check.
- [ ] R10 The methods text says that the change point method was used, also if it gave no threshold in any year.
  `failures_` is not in the record or the report (`record.py`).
- [ ] R11 (checked in the code, new with B12) "because a driver is missing" is also written if the method did not
  partition a year (`summary.py` `_sum_notes`).
- [ ] R12 The warnings about the input are only on the console of the first run, not in the report.
- [ ] R13 `diff` does not show a changed default of diive, because the record has only the settings that differ from
  the default (`record.py` `_config_fields`).
- [ ] R14 `summary`, `diff` and `export` with a site file ignore a newer run with `--out`.
- [ ] R15 Record: package versions of the last run for all levels, old name of a renamed input file. A `SiteFile`
  changed in memory gives a wrong `site.toml` copy. MDS `_QC` columns are classes 0 to 3, the named column has codes.
- [ ] R16 The table of kept records does not have the scenario of the main sums with the preset `oneflux`.

**Crashes and interrupted runs**

- [ ] R17 (checked) A cut `state.json` stops each later run with a message without a file name. A cut `record.json` and
  `--flux FC` remove LE from the results. JSON files and results are not written to a temporary file first.
- [ ] R18 A run that calculates no level sets no `unfinished.json`. The message after a stop during the writing says
  that `data.parquet` is old, but it can be new. `data.parquet.*.tmp` files stay.
- [ ] R19 (checked for thresholds) Python tracebacks for thresholds with nan or text, labels with numbers, `files = ["."]`,
  a wrong type in `[init]`, `ssitc = true`. Ctrl+C also gives one. `KeyError` in `run --flux` after a flux table was removed.
- [ ] R20 Meteo files: a text column with "1,2" is refused as decimal comma (new with A6), a file with one record stops
  the run. `files = ["**/*.csv"]` finds the results of diive in the second run.
- [ ] R21 Messages: double key, wrong `filetype` ("PROBLEM: date"), `summary` with a folder, `setup` with a file name,
  `run data.csv`, `failures_` in a message for command line users.

**Who can use it**

- [ ] R22 A flux table that is not from EddyPro: `[input]` does not have `timestamp` and `timestamp_is`, no `filetype`
  fits, and the guide does not list the filetypes.
- [ ] R23 A table without the EddyPro quality columns needs `level2_test_settings = {}`. No text says that. `setup`
  can switch on only the tests that have their columns.
- [ ] R24 `setup` writes the preset only for FC. After a change of the preset, LE and H stay on XGBoost.
- [ ] R25 Results: no random error and no sentence that the range is not a confidence interval, no sums per
  gap-filling method beside the main sums, no sign convention.
- [ ] R26 `setup` or `check`: list the defaults that need a decision for the site (CUT or VUT, main gap-filling method,
  partitioning method, storage term of a tall canopy).
- [ ] R27 Scripts: `--json`, errors on stderr, documented exit codes, `diive --version`, no short forms of options.
- [ ] R28 Notes about one record have the same weight as real warnings.

**Structure (three or more reviewers)**

- [ ] R29 One check of all settings from one schema (type, choices, range, nested keys), used by `check` and `run`.
  This closes R3, R7, R9 and most of R19.
- [ ] R30 One function that gives the state of each flux and level against the site file, used by `run`, `check`,
  `summary`, the report and the viewer. This closes R6. `check` can then show what is out of date.
- [ ] R31 `schema = 1` in the site file, before other people have site files.
- [ ] R32 Write all result files to temporary names and replace them together (R17, R18).

### 11.10 Keep despite flag (parked)
A decision type that keeps records a quality test would reject. Parked on 2026-12-22.
