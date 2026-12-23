# Site file and command line

The `diive fluxchain` commands run the flux post-processing chain from a site file. You do not
write Python code. The site file is a TOML text file. It gives the site, the input files and the
settings of each flux. diive keeps a record of each run, so you can compare two runs later.
{doc}`flux_postprocessing` explains the methods of the levels.

The commands are grouped by workflow, so each command says what runs. `diive fluxchain` is the
group of the flux post-processing chain. `diive --help` lists the groups, and
`diive fluxchain run --help` lists the options of one command.

## Install

Install the `diive` command with [uv](https://docs.astral.sh/uv/). uv installs Python programs,
and it gets Python itself if the computer has no Python.

1. Install uv.

   Windows (PowerShell):

   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

   macOS and Linux:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Open a new terminal.
3. Install diive:

   ```bash
   uv tool install "diive[gui]"
   ```

   The `gui` extra adds the run viewer (`diive fluxchain view`). Without the run viewer, use
   `uv tool install diive`.

4. Check the installation:

   ```bash
   diive --help
   ```

The `diive` command now works in each folder. If the terminal does not find it, run
`uv tool update-shell` and open a new terminal. To update diive, run `uv tool upgrade diive`.

You can also install diive into a Python environment with `python -m pip install diive` (see
{doc}`installation`). Then `python -m diive` is the same as `diive`.

## Workflow

1. Make the templates for a new site with `diive fluxchain setup`.
2. Fill in the site file.
3. Check the site file and the input with `diive fluxchain check`.
4. Run the chain with `diive fluxchain run`.
5. Look at the results with `diive fluxchain summary` and in the report.
6. After a change, run again, and compare the two runs with `diive fluxchain diff`.
7. To use the data in other tools, write them to CSV files with `diive fluxchain export`.

The run viewer can also do steps 1 to 4 in a window. See "Set up a site in the run viewer"
below.

### 1. Make the templates

```bash
diive fluxchain setup CH-LAE --site-id CH-LAE
```

This command writes three files into the folder `CH-LAE`. diive makes the folder if necessary.

- `CH-LAE.toml`: the site file. Without `--site-id`, its name is `site.toml`.
- `decisions.toml`: the decision file for manual decisions, for example to remove a period of a
  variable. It contains only comments.
- `README.md`: the next steps.

Without a folder, `diive fluxchain setup` writes into the current folder. If one of the three files is
already there, the command writes nothing. `--force` replaces the site file and `README.md`. It never
replaces `decisions.toml`, because this file can hold your decisions. Use one folder per site.

### 2. Fill in the site file

The template is valid TOML. Its comments tell the values that you must fill in: the site ID, the
latitude, the longitude, the UTC offset of the timestamps and the input files. This is a minimal
site file:

```toml
workflow = "fluxchain"

[site]
id = "CH-LAE"
lat = 47.478333        # decimal degrees, -90 to 90, north is positive
lon = 8.364389         # decimal degrees, -180 to 180, east is positive
utc_offset = 1         # whole hours, one offset for all data (no summer time)

[input]
files = ["data/eddypro_*_fluxnet_*.csv"]   # glob patterns, relative to the site file
filetype = "EDDYPRO-FLUXNET-CSV-30MIN"     # a diive filetype, or "PARQUET"
decisions = "decisions.toml"               # optional

[roles]
convention = "fluxnet"
ta = "TA_1_1_1"
ta_f = "TA_1_1_1"
sw_in = "SW_IN_1_1_1"
sw_in_f = "SW_IN_1_1_1"
vpd_f = { column = "VPD_EP", unit = "hPa" }

[flux.FC]
preset = "diive"
```

The tables of the site file:

- `workflow`: the workflow of the file. The `diive fluxchain` commands refuse a file with another
  workflow. Without this line, the file is a fluxchain file.
- `[site]`: the site ID, the coordinates and the UTC offset. All four values are necessary.
- `[input]`: the input files and their file type. `files` and `filetype` are necessary.
  `decisions` gives the decision file.
- `[input.derived]` (optional): new columns from other columns, with
  `new = from * factor + offset`. Example: `VPD_kPa = { from = "VPD_EP", factor = 0.1 }`.
- `[init]` (optional): settings of the start of the chain, the optional arguments of
  `init_flux_data`. Example: `nighttime_threshold = 20`.
- `[roles]` (optional): the columns of the drivers and their units. The chain needs u*
  (`ustar`), air temperature (`ta`, `ta_f`), incoming shortwave radiation (`sw_in`, `sw_in_f`)
  and VPD (`vpd_f`). The roles that end in `_f` are the gap-filled drivers. With
  `convention = "fluxnet"`, diive finds the FLUXNET names without a line: `USTAR`, `TA`,
  `TA_F`, `SW_IN`, `SW_IN_F`, `VPD`, `VPD_F` (VPD in hPa), also with a position qualifier such as
  `TA_1_1_1`. A line `ta_f = "TA_1_1_1"` gives a column in the unit of the convention. A line
  `vpd_f = { column = "VPD_EP", unit = "hPa" }` gives a column and its unit, and the chain
  converts the unit.
- `[flux.<column>]`: one table per flux, with the name of the flux column, for example
  `[flux.FC]` or `[flux.LE]`. The keys are `preset` and the fields of `FluxConfig`.
- `[output]` (optional): what the result folder keeps. `save_models = false` does not save the
  trained random forest and XGBoost models of Level 4.1 in `chain/<flux>/`. Random forest models
  are large (about 27 MB per model and year). The results do not change. Code that needs a
  model after a load then says to run L4.1 again. Default: `true`.

diive changes units only where `[roles]` or `[input.derived]` tell it to.

For an energy flux, switch off the u* filter. The chain adds the storage term to LE and H, as it
does for FC. If the input has no storage term for the flux, add `set_storage_to_zero = true`.
Level 4.2 (partitioning into GPP and RECO) runs only for a CO2 flux. A preset does not switch it
on for another flux.

```toml
[flux.LE]
ustar_thresholds = [0]
ustar_labels = ["CUT_NONE"]
```

### 3. Check the site file

```bash
diive fluxchain check CH-LAE/CH-LAE.toml
```

`diive fluxchain check` reads the site file and the input files, but it does not run the chain. It lists
each problem that would stop the run, for example an empty value in `[site]`, a column that is
not in the input, or a setting that is missing. If there is no problem, it shows the input, the
roles and one line per level for each flux, and ends with `Ready to run.`:

```text
Flux FC (preset diive):
  L2: quality tests ssitc, gas_completeness, spectral_correction_factor, raw_data_screening_vm97
  L3.1: storage term detected from the flux name, outliers removed (-100 to 70, 3 interquartile ranges), gaps filled
  L3.2: absolute limits (-100 to 70), Hampel filter
  L3.3: u* detection oneflux, CUT, percentiles 16, 50, 84
  L4.1: gap-filling XGBoost (main)
  L4.2: partitioning nighttime diive
Ready to run.
```

The list of the roles shows the lowest and the highest value of each driver, in the unit that the
chain uses, and the number of missing values. diive does not check the units. Look at the values: an
air temperature of -269 to -251 degC shows that the unit in the site file is wrong.

A line `WARNING:` does not stop the run, but the results can be wrong. Read these lines first:

- records without a readable timestamp, which diive removes
- records that are in two input files with other values. diive uses the values of the earlier file.
- other coordinates in the site file than in the EddyPro files
- measured radiation in many night records, a sign of wrong coordinates or a wrong UTC offset

A line `NOTE:` does not stop the run. It tells you, for example, which keys of the site file
are not the same as in the preset, or that a year has few nighttime records for the u*
detection. With too few records the detection can fail. Then give the thresholds with
`ustar_thresholds` and `ustar_labels`.

The exit code is 0 when the site file is ready, and 1 when there are problems. `diive fluxchain plan` is
the same command.

Options:

- `--flux NAME`: check only the table `[flux.NAME]`. To check more fluxes, use the option more
  than one time.
- `--until LEVEL`: check a run that stops after this level (`L2`, `L3.1`, `L3.2`, `L3.3`, `L4.1`
  or `L4.2`).

### 4. Run the chain

```bash
diive fluxchain run CH-LAE/CH-LAE.toml
```

`diive fluxchain run` reads the input files, runs the chain for each `[flux.*]` table in the sequence of
the file, and writes the result folder. At the end, it shows the summary per level.

Options:

- `--flux NAME`: run only the table `[flux.NAME]`. To run more fluxes, use the option more than
  one time. The other fluxes in the result folder stay as they are: their saved levels, their
  columns in `data.parquet` and their record.
- `--out FOLDER`: the result folder. The default is `<site file name>_fluxchain.diive` next to
  the site file, for example `CH-LAE_fluxchain.diive` for `CH-LAE.toml`. Give a new folder, an empty
  folder or a result folder of the same site. In a folder with other files, diive writes nothing and
  stops.
- `--until LEVEL`: stop after this level. Use it for a first check of the data, for example
  `--until L3.3`. In a result folder with later levels, the run removes these levels and warns
  about them.
- `--no-figures`: write the report without figures.
- `--level LEVEL`: run only this level. The run uses the saved results of the levels before it.
  With `--until`, the run goes from this level to the `--until` level. A flux without this level,
  for example LE with `--level L4.2`, stays as it is.
- `--step`: run level by level. After each level, diive shows the summary of the level and asks
  what to do next: continue, run the level again after a change of the site file, or quit. With
  `--level`, the run starts at that level.

A run with `--level` replaces the saved result of that level and deletes the saved results of all
later levels. To run the later levels again too, add `--until L4.2`. The run stops with an error
if the saved results do not agree with the current state:

- the level before is not saved,
- the saved results come from a different diive version,
- the input data changed,
- the settings of an earlier level changed. The message gives the first level that changed.

If a run stops with an error, the saved levels before the error stay. The message gives the command
to continue. The report and `data.parquet` stay as they were before the run. Until a run is
finished, `summary`, `diff`, `export` and the run viewer say that the last run did not finish.

A full run takes minutes to hours. The time depends on the data and the settings.

### 5. Look at the results

```bash
diive fluxchain summary CH-LAE/CH-LAE_fluxchain.diive
```

`diive fluxchain summary` shows the short summary per level again, from the run record. Example of a run
with `--until L2`:

```text
Summary per level: FC (NEE)
  L2    Quality tests: MISSING, SSITC, COMPLETENESS, SCF, VM97_SPIKE_HF, VM97_DROPOUT_HF. Kept QCF below 2. Kept 778 of 1488 records (52.3%).
```

The argument is the result folder or its `record.json`. `--flux NAME` shows only this flux.

Open `report.html` in a browser for the full report. The diive desktop app (`diive-gui`) opens
the result folder as a project.

To look at the levels in plots, open the result folder in the run viewer:

```bash
diive fluxchain view CH-LAE/CH-LAE_fluxchain.diive
```

The run viewer shows one card per level, with the state of the level (saved or not saved). Click
a card to show the level:

- the summary of the level, from the run record
- the settings that the run used for this level
- the series of the level as a time series and a date/time heatmap. A red point is a record
  that the level removed. For Level 4.1 the gap-filled records are blue.

Levels 3.3, 4.1 and 4.2 have one series per u* scenario, gap-filling method or partitioning
variant. Select the series in **Show**. **Open report** opens `report.html`. The run viewer needs
the `gui` extra. In the desktop app, use **File > Open run result**.

The settings table shows the settings of the site file as it is now:

- A setting with an amber background changed in the site file since the run. Its tooltip shows the
  value that the run used.
- A level card that shows **out of date** gives other results in a new run: the first level with
  a changed setting and all saved levels after it.
- Grey settings come from `[site]`, `[init]`, `[roles]` or the decision file. Change them in the
  site file.

To change a setting of the `[flux.*]` table and run again:

1. Double-click the value and type the new value as in the site file, for example `[0.15]`,
   `"mds"` or `true`. Text needs quotes. An empty value removes the key, so the setting gets its
   default.
2. Click **Save to site file**. The viewer writes only the changed lines, so the comments in the
   site file stay. A value that the site file cannot take is not saved.
3. Click **Re-run from** to run the selected level and the later levels again. This is the same as
   `diive fluxchain run SITE_FILE --level LEVEL --until LAST --out RESULT`, for all fluxes of the result. The
   output of the run shows below the plot. After the run, the viewer reads the result folder
   again.

You cannot run a level again while an earlier level is out of date. Run from the earlier level
first.

To use the other tools of diive on the data of a level, select the level and click **Open L3.2 in
the GUI** (the button names the selected level). The main window of diive opens the input data
with the columns of the levels up to the selected level. For example, L3.2 gives the flags of
Level 2 and the outlier tests, but not the u* scenarios of Level 3.3. The site details of the
run replace the site details in the main window. The data open as new data, not as a project:
**Save** asks for a new project folder, so the result folder does not change. With `diive fluxchain view`,
the button opens a main window when you first use it.

### 6. Compare two runs

```bash
diive fluxchain diff CH-LAE_old.diive CH-LAE/CH-LAE_fluxchain.diive
```

`diive fluxchain diff` compares the run records of two runs. The arguments are two result folders or two
`record.json` files. It lists each value that changed: the software versions, the input files,
the site settings, the preset, the `FluxConfig` fields, the record counts, the quality tests, the
u* thresholds, the random seeds, and the gap-filling and partitioning results. With no change, it
shows `No changes.`

A run into the result folder of an earlier run also compares the two runs. See
[Result folder](cli-result-folder).

To compare the data of two runs in plots, open one run in the run viewer and compare it with
the other:

```bash
diive fluxchain view CH-LAE/CH-LAE_fluxchain.diive --compare CH-LAE_old.diive
```

You can also click **Compare with** in the run viewer and select the other result folder. After
**Re-run from**, the viewer compares with the levels from before the run. The run viewer then
shows:

- a bar with the other run and the number of changes in the run record. **Show changes** lists
  them, as `diive fluxchain diff` does.
- the summary of the level in both runs
- a third column **Other run** in the settings table. A violet background marks a value that is
  not the same as in this run.
- for each series, both runs (this run blue, the other run grey), the difference of this run
  minus the other run, and the difference as a date/time heatmap. A green point is a record that
  only this run has, a red point a record that only the other run has. The line above the plot
  counts these records.

Click **Stop comparing** to show this run alone. The viewer keeps only the levels that it had
loaded before a re-run. For a flux that you did not open before the re-run, it compares only the
run record.

### 7. Write the data to CSV

```bash
diive fluxchain export CH-LAE/CH-LAE_fluxchain.diive
```

`diive fluxchain export` writes `data.parquet` of the result folder to `data.csv`: the input
columns and the results of all fluxes and all levels in one table. This includes the flags, the
u* scenarios, the gap-filled fluxes, the partitioning results and the REF. The command shows the
path and the size of each file that it writes.

- The first column is the timestamp of the data, with its name, as `YYYY-MM-DD hh:mm:ss`. For
  data from EddyPro files, the timestamp is the middle of the averaging period
  (`TIMESTAMP_MIDDLE`).
- The values keep their full precision. In pandas, read the file with
  `float_precision='round_trip'` to get the same numbers. The default parser of pandas can
  change the last digit.
- A missing value is an empty field. `--na -9999` writes `-9999`, as in FLUXNET files.
- The files go into the result folder. `--out FOLDER` writes them into a different folder.
- If one of the files is already there, the command writes nothing. `--force` replaces the
  files.

The saved levels in `chain/<flux>/` also hold values that are not in `data.parquet`: the other
values of the level objects on the timestamps of the data. Examples are the predictions, the
method, the time window and the quality of each record of the MDS gap-filling, the long-gap
mask, the features of the machine-learning gap-filling and the inputs of the partitioning.
`--levels` also writes one file per flux and saved level, `chain_<flux>_<level>.csv`, for
example `chain_FC_L4.1.csv`. Such a file has the columns that the level added to the data,
then the values of the level objects. The name of such a value is its place in the level
object, for example `level41_mds/CUT_50/_gapfilling_df/.PREDICTIONS_QUALITY`.

```bash
diive fluxchain export CH-LAE/CH-LAE_fluxchain.diive --levels
diive fluxchain export CH-LAE/CH-LAE_fluxchain.diive --flux FC --level L4.1
```

`--flux NAME` and `--level LEVEL` write only the level files of this flux or level, and set
`--levels`. `data.csv` is always written. The command does not write the tables of the levels
that are not on the timestamps of the data (for example the scores) and the trained models.

(cli-settings-order)=
## Set up a site in the run viewer

The site setup of the run viewer makes, fills in, checks and runs a site file in a window:

```bash
diive fluxchain view
```

`diive fluxchain view` opens the site setup when you give no argument, a site file, or a folder
that is not a result folder. With a folder that has one site file, the site setup opens this
file. With a folder that has no site file, **New site** starts in this folder.

1. Click **New site**. Select a folder and type the site ID. The site setup writes the same three
   files as `diive fluxchain setup`. To change a site file that you have, click **Open site file**.
2. In **Site**, type the latitude, the longitude and the UTC offset.
3. In **Input**, click **Add files** and select the input files, or click **Add pattern** and
   type a glob pattern. Select the filetype. The site setup reads the files and shows the number
   of records, the period and the number of columns.
4. In **Roles**, select the column of each driver and its unit. With **Find the FLUXNET names**,
   a role without a column uses the FLUXNET name. **Found in the input** shows the column of each
   role.
5. In **Fluxes**, select a flux or click **Add flux**, and select the preset. The settings table
   shows the settings of the flux by level: the value in the site file, the value of the preset
   and the default value. Double-click a value to change it. Type a TOML value, for example
   `[0.1]` or `["CUT_50"]`. An empty value removes the setting from the site file.
6. Click **Check**. The site setup checks the site file and its input as `diive fluxchain check`
   does, also before you save. Each problem shows in red next to its value. **Check output** shows
   the full text of the check.
7. Click **Save** to write the site file. Only the lines of the changed values change. The
   comments and the order of the other lines stay.
8. Select the last level in **Run until** and click **Save and run**. The run viewer runs
   `diive fluxchain run` and shows its output. After the run, it shows the result folder.

On the result page, **Site setup** opens the site file of the run in the site setup.

## Where the settings come from

The chain gets the settings of a flux from four sources. A source that is higher in the list
wins:

1. **The values in `[flux.*]`.** Each key that you write is your setting, also when its value
   is the `FluxConfig` default.
2. **The preset.** `preset = "diive"`, `"oneflux-1.3.7"` or `"reddyproc-1.3.4"` sets all method
   modes of the chain at one time. It sets the fields that you did not write.
3. **`[roles]`.** The roles fill the column fields that are still empty, for example `mds_ta` or
   `gapfilling_features`. They fill only the fields of the methods that run.
4. **The `FluxConfig` defaults.** All other fields keep their default.

Example: `preset = "oneflux-1.3.7"` sets `ustar_threshold_type = "vut"`. With
`ustar_threshold_type = "cut"` in the same table, the run uses CUT and the other ONEFlux modes.
`diive fluxchain check` lists the keys that are not the same as in the preset. In Python, give the fields
to keep to `apply_preset(config, preset, keep=[...])`.

Given u* thresholds (`ustar_thresholds`) also count as your setting. The preset then does not
switch on the u* detection, but it still sets the other u* fields. Thus the thresholds must fit
the preset:

- `"diive"` uses one threshold per percentile (CUT). A list of thresholds with `ustar_labels` is
  correct.
- `"reddyproc-1.3.4"` uses one threshold per year (VUT). It needs thresholds per year,
  `{year: {percentile: threshold}}`.
- `"oneflux-1.3.7"` uses VUT and selects the REF. It needs thresholds per year that include the
  40 REF percentiles of ONEFlux.

The three presets:

| Preset | u* thresholds | Main gap-filling | Partitioning | REF selection |
|---|---|---|---|---|
| `diive` | detected as in ONEFlux, CUT, percentiles 16, 50, 84 | XGBoost | nighttime, diive mode | no |
| `oneflux-1.3.7` | detected as in ONEFlux, VUT, percentiles 16, 50, 84 | MDS, ONEFlux mode, long gaps removed | nighttime, ONEFlux mode | NEE, GPP and RECO |
| `reddyproc-1.3.4` | detected as in REddyProc, VUT, percentiles 5, 50, 95, nighttime records only | MDS, REddyProc mode | nighttime, REddyProc mode | no |

A preset does not set column names or the extra gap-filling methods (`gapfill_mds`,
`gapfill_rf`, `gapfill_xgb`, `gapfill_xgb_wetnight`). Without a preset, the `FluxConfig`
defaults apply. Then you must give the u* thresholds, because the default
`ustar_detection_mode = "constant"` does not detect them.

`diive fluxchain check` shows the fields that the roles filled. The report and `record.json` give the
settings of the run after the preset and the roles.

(cli-result-folder)=
## Result folder

`diive fluxchain run` writes the result folder `<site file name>_fluxchain.diive` next to the site file,
for example `CH-LAE_fluxchain.diive` for `CH-LAE.toml`, or into the folder of
`--out`:

| File | Content |
|---|---|
| `data.parquet` | The input columns and the results of all fluxes, in one table |
| `project.json`, `__diive__` | The project files of diive. The desktop app opens the folder as a project. |
| `site.toml` | A copy of the site file |
| `decisions.toml` | A copy of the decision file, if the site file gives one |
| `record.json` | The run record of each flux: software versions, hashes of the input files, site settings, the `FluxConfig` and the preset, record counts per level, thresholds, random seeds and annual sums |
| `report.md`, `report.html` | The report: a summary per level, a methods paragraph with references, and the annual sums with their range |
| `figures/` | The figures of the report (annual budget and cumulative sums of each flux), as PNG files. `report.md` links them, `report.html` contains them. Not written with `--no-figures`. |
| `changes.txt` | Only after a run into an existing result folder: the changes since the earlier run |
| `history/` | Only after a run into an existing result folder: the `record.json` and the report (`.md`, `.html`) of the earlier runs |
| `chain/<flux>/` | The saved result of each level, for `--level` and `--step`. The input data of the levels are in `data.parquet`. |
| `unfinished.json` | Only while a run is not finished, or after it stopped with an error: the level, the error and the command to continue |
| `data.csv`, `chain_<flux>_<level>.csv` | Only after `diive fluxchain export`: the data as CSV files |

The file `report.html` contains its figures, so you can send this file alone.

A run into the result folder of an earlier run compares the new records with the old records.
The changes go into `changes.txt` and to the top of the report. The old `record.json` and the
old report go into `history/`. The run writes `data.parquet` and the figures again, so copy the
folder or use `--out` to keep the data of the earlier run.

The saved levels read their input columns from `data.parquet`, so the folder stores them once. Copy
or move the result folder as a whole. You can open the folder in the desktop app, add columns and
save it. If you change or delete an input column, or delete `data.parquet`, the run viewer cannot
load the levels. A run with `--level` still works if the input files are the same.

## Decision file

The decision file holds manual decisions about the data. Each decision removes a period of a
variable, or sets the variable to a value. diive applies all decisions again in each run. The
times are in the time zone of the data. Write a date as `2024-07-03`, or with a time as
`2024-07-03 14:30`. diive refuses other forms such as `03.07.2024`. A date without a time covers the
full day. A decision on a
column also changes the columns that diive calculates from it: a column with a converted unit
(`VPD_F_kPa` from `VPD_F`) and the columns in `[input.derived]`.

```toml
[[decision]]
variable = "FC"
action = "remove"                    # or "set_value" with value = ...
start = "2024-07-03"
end = "2024-07-09"
reason = "analyser window dirty, logbook 2024-07-08"
author = "LH"
decided = 2024-07-10
```

## Python

The commands use functions of `diive.flux.postprocessingchain` that you can also call in Python:

| Command | Function |
|---|---|
| `diive fluxchain setup` | `sitetemplate.write_site_template` |
| `diive fluxchain check` | `site.plan_site` |
| `diive fluxchain run` | `site.run_site` |
| `diive fluxchain summary` | `summary.format_summary` with `record.read_records` |
| `diive fluxchain diff` | `record.compare_records` with `record.format_changes` |
| `diive fluxchain view` | `resultview.read_result`, `resultview.level_views`, `resultview.check_site`, `site.set_flux_settings`, `resultview.compare_views`, `resultview.pair_stats` and `resultview.level_frame` |
| `diive fluxchain export` | `export.export_csv` and `export.level_data` |
| `diive fluxchain view` (site setup) | `siteedit.set_values`, `siteedit.read_input`, `siteedit.role_rows`, `siteedit.flux_rows` and `siteedit.check_setup` |

`site.read_site_file` reads and checks a site file. `presets.apply_preset` gives the `FluxConfig`
after a preset.

An AI assistant can also write, check and run site files with the MCP server `diive-mcp`. See
{doc}`ai_assistants`.
