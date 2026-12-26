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

1. Make the files for a new site with `diive fluxchain setup`. With `--data`, diive fills in the
   site file from the input files.
2. Fill in the values of the site file that are still missing.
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

#### Fill in the site file from the data

```bash
diive fluxchain setup CH-LAE --data "CH-LAE/data/*.csv"
```

With `--data`, diive reads the input files and fills in the site file. This works best with the
FLUXNET files of EddyPro (`*_fluxnet_*.csv`). Each value has a comment with its source:

| Value | Source |
|---|---|
| Site ID | `--site-id`, else the site ID in the file names (form `CH-LAE`) |
| Latitude, longitude | `BADM_LOCATION_LAT` and `BADM_LOCATION_LONG` |
| UTC offset | `SW_IN_POT` of the files. diive calculates the potential radiation for each whole hour and takes the best match. |
| File type | The header and the first timestamps |
| Roles | The measured columns, for example `TA_1_1_1` and `SW_IN_1_1_1`. Without them, `TA_EP` and `VPD_EP` of EddyPro. diive checks the unit of the VPD with the temperature and the humidity of EddyPro. |
| Fluxes | One table for `FC`, `LE` and `H`, if the column has values. One table for `FCH4` and `FN2O`, which use the u* thresholds of `FC`. Without `FC` in the files, this table is in comments. |
| Storage term | `set_storage_to_zero = true` for a flux without values of the storage term |

The command shows the values and lists what is missing. A missing value or column has the word
`MISSING` in the site file. The most frequent case is incoming shortwave radiation, because many
EddyPro files do not have it. The u* detection, the gap-filling and the partitioning need it. Give the
files with the measured radiation together with the EddyPro files:

```bash
diive fluxchain setup CH-LAE --data "CH-LAE/data/*_fluxnet_*.csv" "CH-LAE/meteo/*.csv"
```

diive finds the files with the fluxes and writes one `[[input.source]]` table for each other format
(see [Add files in another format](#add-files-in-another-format)):

- diive finds the columns for radiation, air temperature and VPD by their names, for example `SW_IN`,
  `SWin_1_1_1`, `Rg_1_1_1`, `TA_LAE_MS` or `VPD_1_1_1`. If the name is not a FLUXNET name, the console
  and the comment in the site file tell you to check the column.
- For the `_f` roles, diive prefers gap-filled columns, for example `SW_IN_F` or `SW_IN_gfXG`.
- The end of the name of the time column (`_START`, `_MIDDLE` or `_END`) gives `timestamp_is`. diive
  also finds `"middle"` from the times. In other cases, `timestamp_is` is empty and has the word
  `MISSING`. Write `"start"` or `"end"`.
- A file that diive cannot use has a line that starts with `Not used` and gives the reason. Examples
  are a file without a column for the drivers and a file with another time resolution.

If the input has the radiation under a name that diive does not know, name the column in `[roles]`.
Without radiation, the chain runs only with `--until L3.2`.

- Give a pattern in quotes, or more than one file. The paths are relative to the current folder.
  The site file has them relative to its own folder. With a pattern, the site file also finds the
  files that you add later.
- Write the folder of the site before `--data`.
- If the file names contain one site ID and you do not use `--site-id`, the site file has the name
  of this ID, for example `CH-LAE.toml`.
- diive leaves the UTC offset empty if two offsets fit almost equally, for example with few records
  or with an offset such as +5:30.
- All files with fluxes must have the same file type. diive does not use the full output of EddyPro
  (`*_full_output_*`), because the chain needs the columns of the FLUXNET output.

### 2. Fill in the site file

If you used `--data`, look at the values and their comments, and fill in what has the word
`MISSING`. Then continue with step 3.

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
- `[[input.source]]` (optional): files in another format, for example meteo data. See
  [Add files in another format](#add-files-in-another-format).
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
  The name must be one of `FC`, `FH2O`, `LE`, `ET`, `H`, `FN2O` and `FCH4`.
- `[output]` (optional): what the result folder keeps. `save_models = false` does not save the
  trained random forest and XGBoost models of Level 4.1 in `chain/<flux>/`. Random forest models
  are large (about 27 MB per model and year). The results do not change. Code that needs a
  model after a load then says to run L4.1 again. Default: `true`.

diive changes units only where `[roles]` or `[input.derived]` tell it to.

Three rules of TOML:

- Write text in quotes: `id = "CH-LAE"`.
- Write decimal numbers with a point: `lat = 47.478333`.
- Write paths with `/`, also on Windows: `"C:/data/*.csv"`. In quotes, `\` has a special meaning.

The u* filter is only for CO2, CH4 and N2O fluxes. For another flux, for example LE or H, a
`[flux.*]` table without `ustar_` lines means no u* filter, also with a preset. The chain adds the
storage term to LE and H, as it does for FC. If the input has no storage term for the flux, add `set_storage_to_zero = true`.
Level 4.2 (partitioning into GPP and RECO) runs only for a CO2 flux. A preset does not switch it
on for another flux.

```toml
[flux.LE]
preset = "diive"
```

These two lines in the table give the same settings: `ustar_thresholds = [0]` and
`ustar_labels = ["CUT_NONE"]`. `CUT_NONE` is the name of the result without u* filter.

CH4 and N2O fluxes use the u* thresholds of the CO2 flux. diive does not detect thresholds for
them. If the site file has a `[flux.FC]` table, write no `ustar_` thresholds for them:

```toml
[flux.FC]
preset = "diive"

[flux.FCH4]
preset = "diive"
```

The run detects the thresholds of FC first and then uses them for FCH4, with the same names of the
u* scenarios. If the thresholds of FC change, Level 3.3 and the later levels of FCH4 also run again.
`--flux FCH4` uses the saved thresholds of FC. If they are missing or out of date, diive tells you to
run both fluxes.

Without a `[flux.FC]` table, or to use other thresholds, give them:

```toml
[flux.FCH4]
ustar_thresholds = [0.08, 0.12, 0.17]
ustar_labels = ["CUT_16", "CUT_50", "CUT_84"]
```

#### Add files in another format

All files in `[input]` have the same file type. For files in another format, for example meteo data
next to EddyPro files, add an `[[input.source]]` table with two brackets on each side. Use one table
per format:

```toml
[[input.source]]
files = ["meteo/meteo_*.csv"]    # glob patterns, relative to the site file
timestamp = "TIMESTAMP"          # the time column
timestamp_is = "end"             # start, middle or end of the averaging period

[roles]
convention = "fluxnet"
sw_in = "SW_IN"                  # a column of the meteo files
```

| Key | Content |
|---|---|
| `files` | The files, as in `[input]`. |
| `timestamp` | Name of the time column of a CSV file. Date and time in two columns: `["DATE", "TIME"]`. |
| `timestamp_is` | The part of the averaging period that the timestamp gives: `"start"`, `"middle"` or `"end"`. |
| `timestamp_format` | Necessary only if diive cannot read the timestamp. Example: `"%d.%m.%Y %H:%M"`. diive reads `2024-07-01 00:30`, `2024-07-01T00:30`, `2024-07-01 0030` and `202407010030`, also with seconds. |
| `filetype` | A diive filetype or `"PARQUET"`, in place of the three `timestamp` keys. |
| `columns` | The columns to use, for example `["SW_IN", "TA"]`. Without this key, diive uses all columns. |

A CSV file has one row with the column names. A second row with the units is possible. The columns
are separated by a comma, a semicolon or a tab. Numbers have a decimal point. diive refuses a file
with decimal commas.

Rules for the data:

- The timestamps have the UTC offset of `[site]`. diive cannot find a wrong UTC offset or a wrong
  `timestamp_is` in all cases.
- The time resolution is the same as in `[input]`. diive does not calculate means.
- The period stays the period of `[input]`. diive does not use records before or after it.
- Two inputs can have the same column, for example the files of two loggers, if they do not have
  values at the same timestamps. diive then joins them. If they have values at the same timestamps,
  diive stops and shows the name of the column. Select the columns with `columns`.

`diive fluxchain check` shows how many records of `[input]` have values from each table.

#### List the settings

`diive fluxchain settings` lists all settings of the `[flux.*]` tables by level, with their value,
default and meaning. With a site file, it shows the values of the site file and of the preset. The
site file can be incomplete. A level or a setting name after it limits the list:

```bash
diive fluxchain settings
diive fluxchain settings CH-LAE/CH-LAE.toml L3.3 --flux FC
diive fluxchain settings CH-LAE/CH-LAE.toml outlier_sigma_daytime
```

### 3. Check the site file

```bash
diive fluxchain check CH-LAE/CH-LAE.toml
```

`diive fluxchain check` reads the site file and the input files, but it does not run the chain. It lists
each problem that would stop the run, for example an empty value in `[site]`, a column that is
not in the input, or a setting that is missing. For a missing setting, it shows the lines to add
to the site file. For a name that it does not know, it suggests a similar name. If the site file
itself has problems, the check lists the problems of all tables at once and does not read the input
files. If the file is not valid TOML, the message shows the first wrong line with its number. If there
is no problem, it shows the input, the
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

For each input file, the check shows the number of records, the first and the last timestamp and the
gaps. A record is a timestamp with at least one value. A gap is one or more missing records between
the first and the last record of the file:

```text
    2024_eddypro_fluxnet.csv: 17520 records, 2024-01-01 00:15:00 to 2024-12-31 23:45:00, 2 gap(s) with 48 missing record(s), the longest 15 h
```

With more than 30 files for one pattern, the check shows only the files with gaps or without records.

The list of the roles shows the lowest and the highest value of each driver, in the unit that the
chain uses, and the number of missing values. diive does not check the units. Look at the values: an
air temperature of -269 to -251 degC shows that the unit in the site file is wrong.

A line `WARNING:` does not stop the run, but the results can be wrong. Read these lines first:

- records without a readable timestamp, which diive removes
- records that are in two input files with other values. diive uses the values of the earlier file.
- records with the same timestamp and other values in one file. diive uses the last one.
- an input file without records, for example because the copy of the file was not complete
- a driver with many missing records (more than 5 %). There, the gap-filling is less accurate, and GPP
  and RECO have no values.
- a driver with values that are not possible, for example a code such as -7999 for missing values. The
  limits are -90 to 60 degC, -50 to 1800 W m-2 and -1 to 15 kPa.
- a storage term without values, or without values for more than half of the records of the flux
- other coordinates in the site file than in the EddyPro files
- measured radiation in many night records, a sign of wrong timestamps in the file with the
  radiation, wrong coordinates or a wrong UTC offset
- months in which more than 5 % of the measured values of a flux are outside the absolute limits of
  Level 3.2 (FC -100 to 70 umol m-2 s-1, LE and H -300 to 1000 W m-2), a sign of a problem of the
  instrument. The outlier tests compare a record with its neighbours, so they do not find all bad
  values in such a period. Look at the data, and remove a bad period with a decision. diive removes
  nothing because of this warning.

A line `NOTE:` does not stop the run. It tells you, for example, which keys of the site file
are not the same as in the preset, or that a year has few nighttime records for the u*
detection. With too few records the detection can fail. Then give the thresholds with
`ustar_thresholds` and `ustar_labels`.

The exit code is 0 when the site file is ready, and 1 when there are problems. `diive fluxchain plan` is
the same command.

Options:

- `--flux NAME`: check only the table `[flux.NAME]`. For more fluxes, write `--flux FC,LE` or use
  the option more than one time. Lower case is also correct: `--flux fc`.
- `--until LEVEL`: check a run that stops after this level (`L2`, `L3.1`, `L3.2`, `L3.3`, `L4.1`
  or `L4.2`). `l3.3` and `3.3` are the same as `L3.3`.
- `--verbose`: show all text on the console, also the messages from the preparation of the data.

### 4. Run the chain

```bash
diive fluxchain run CH-LAE/CH-LAE.toml
```

`diive fluxchain run` reads the input files, runs the chain for each `[flux.*]` table in the sequence of
the file, and writes the result folder. It shows one line per flux and level, and then the results:

```text
diive fluxchain run: CH-AWS
Input: 1 file(s), 1488 records, 2021-07-01 to 2021-07-31
FC  L2    quality tests  778 of 811 records kept                     0 s
FC  L3.1  storage term   778 kept                                    0 s
FC  L3.2  outliers       777 kept                                    0 s
FC  L3.3  u* filter      CUT_16 746, CUT_50 706, CUT_84 650 kept     0 s
FC  L4.1  gap-filling    XGBoost                                     4 s
FC  L4.2  partitioning   nighttime diive                             0 s

Results
  FC
    NEE, GPP, RECO: u* scenario CUT_50 (range of 3 u* scenarios)
    Year    NEE (gC m-2)           GPP (gC m-2)               RECO (gC m-2)
    2021 *  14.10 (8.91 to 26.89)  390.55 (377.76 to 424.41)  404.53 (386.55 to 451.18)
    Records kept after L3.3: 47.4% (43.7% to 50.1%) of 1488 records.
  * Incomplete year or missing records. This is not an annual sum.
Open first: C:\data\CH-AWS\CH-AWS_fluxchain.diive\report.html
Results as a table: C:\data\CH-AWS\CH-AWS_fluxchain.diive\results.csv
Log of the run: C:\data\CH-AWS\CH-AWS_fluxchain.diive\run.log
Next: diive fluxchain view CH-AWS\CH-AWS_fluxchain.diive
```

- The line of a level gives the records of the flux that the level kept, or the method, and the time.
  After the u* filter, there is one number per u* scenario. While a level runs, a terminal shows the
  time so far, and in Level 4.1 the scenario.
- The console always shows warnings and errors. All other text is in `run.log` in the result folder.
- The sum per year is from the main u* scenario, as in the report: the REF if the run selects one,
  else the 50th percentile (`CUT_50`). NEE, GPP and RECO are from the same scenario. The range over
  all u* scenarios is in parentheses. For GPP and RECO, the range also includes the partitioning
  variants, and the sum is from the variant
  of `partition_method` and `partition_mode`.
- With the nighttime method, NEE is RECO minus GPP. This is not true for the daytime method, for
  records without a driver, or if GPP and RECO are from another gap-filling method than NEE. A line
  below the sums tells you if this is the case.
- If the run selects the REF of GPP and RECO, a line below the sums gives the sums of these columns.
  As in ONEFlux, GPP and RECO have their own selection, so these sums are not the same as in the table.
- A year with `*` is not complete, so its sum is not an annual sum.
- **Records kept after L3.3** is the share of all records that have a measured flux after the quality
  tests, the outlier tests and the u* filter.
- A line with `WARNING` names the months in which many values are outside the absolute limits. See
  [Check the site file](#3-check-the-site-file).
- **Open first** gives the report. **Next** gives the next command. If the settings have more levels
  than the run, this command continues the run.

A run that stops before Level 4.1 has no sums per year. It shows the records that the last level kept.

After a change of the site file, the decision file or the input, use the same command again. diive
saves the result of each level. It finds the levels that must run again, per flux, and uses the
other saved levels. The results are the same as with a run of all levels. At the start, the run
shows what it does and why:

```text
FC: L2 to L3.2 are up to date, runs L3.3 to L4.2, because settings of L3.3 changed: ustar_thresholds
LE: L2 to L4.1 are up to date
```

If nothing changed, diive runs no level and shows the results of the last run. After an update of
diive to another version, all levels run again.

Options:

- `--flux NAME`: run only the table `[flux.NAME]`. For more fluxes, write `--flux FC,LE`. The other fluxes in the result folder stay as they are: their saved levels, their
  columns in `data.parquet` and their record. A warning names each of them with results that are out of
  date, for example after a change of `[site]`, `[init]`, `[roles]`, a decision or the input data.
- `--out FOLDER`: the result folder. The default is `<site file name>_fluxchain.diive` next to
  the site file, for example `CH-LAE_fluxchain.diive` for `CH-LAE.toml`. Give a new folder, an empty
  folder or a result folder of the same site. In a folder with other files, diive writes nothing and
  stops.
- `--until LEVEL`: stop after this level. Use it for a first check of the data, for example
  `--until L3.3`. If an earlier level runs again, the saved levels after `--until` do not fit any
  more. The run removes them and warns about them.
- `--fresh`: run all levels again, also those that are up to date.
- `--no-figures`: write the report without figures. The run deletes the figures of an earlier run,
  because they do not show the new results.
- `--verbose`: show all text on the console, not only in `run.log`.
- `--level LEVEL`: run only this level, also if it is up to date. You do not need this option after a
  change of the settings. The run uses the saved results of the levels before it.
  With `--until`, the run goes from this level to the `--until` level. A flux without this level,
  for example LE with `--level L4.2`, stays as it is.
- `--step`: run level by level. After each level, diive shows the summary of the level and asks
  what to do next: continue, run the level again after a change of the site file, or quit. With
  `--level`, the run starts at that level. This option needs a terminal. In a script, use `--until`.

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

`diive fluxchain summary` shows a short summary per level, from the run record. Example of a run
with `--until L2`:

```text
Summary per level: FC (NEE)
  L2    Quality tests: MISSING, SSITC, COMPLETENESS, SCF, VM97_SPIKE_HF, VM97_DROPOUT_HF. Kept QCF below 2. Kept 778 of 1488 records (52.3%).
```

The argument is the result folder, its `record.json` or the site file. For a site file, `summary`,
`diff`, `export` and `view --compare` use its default result folder
(`<site file name>_fluxchain.diive`). `--flux NAME` shows only this flux.

Open `report.html` in a browser for the full report. It starts with the results of each flux: the
sums per year, the records that each level kept and the figure of the cumulative sums. The details
come after that. The diive desktop app (`diive-gui`) opens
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

To remove a bad period, click **Decisions** above the plot:

1. Drag with the mouse over the period in the time series plot. For a driver, first select it in
   **Variable**.
2. Type the reason and click **Save decision**. The viewer writes the decision into the decision
   file of the site.
3. Click **Run again**. diive runs only the levels that need the decision, and the viewer compares
   the new result with the result before.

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

`diive fluxchain diff` compares the run records of two runs. The arguments are result folders,
`record.json` files or site files. It shows the changed settings, input files and software versions
first. Then it shows the sums per year that changed, and the number of other changes:

```text
Changed settings, input files and versions
  FC  config.ustar_thresholds: [0.08, 0.1, 0.12] -> [0.08, 0.12, 0.14]

Changed sums per year (main u* scenario)
  Flux  Variable  Year    Unit    Old     New     Difference  Percent
  FC    NEE       2021 *  gC m-2  14.10   30.19   +16.09      +114.1%
  FC    GPP       2021 *  gC m-2  390.55  421.10  +30.55      +7.8%
  FC    RECO      2021 *  gC m-2  404.53  451.18  +46.65      +11.5%
  * Incomplete year or missing records. This is not an annual sum.

41 other changes. Use --all to show them.
```

With no change, it shows `No changes.`

`--all` lists each value that changed: the software versions, the input files, the site settings,
the preset, the `FluxConfig` fields, the record counts, the quality tests, the u* thresholds, the
random seeds, and the gap-filling and partitioning results.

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
  them, as `diive fluxchain diff --all` does.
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
`--levels`. With `--level`, the command does not write `data.csv`. The command does not write the tables of the levels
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

1. Click **New site**. Select a folder, type the site ID and select the input files: the fluxes and,
   if you have them, the meteo files. The site setup writes the same three files as
   `diive fluxchain setup --data` and shows what is missing. Without input files (**Cancel**), the
   site file is empty. To change a site file that you have, click **Open site file**.
2. In **Site**, type the latitude, the longitude and the UTC offset.
3. In **Input**, click **Add files** and select the input files, or click **Add pattern** and
   type a glob pattern. Select the filetype. A table shows the files in another format
   (`[[input.source]]`). Double-click a value to change it, for example **Timestamp is**. To add such
   files later, use a text editor. The site setup reads the files and shows the number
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

The presets set no u* field for a flux without u* filter, for example LE.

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
`gapfill_rf`, `gapfill_xgb`, `gapfill_xgb_wetnight`). To change the main method, set `gapfill_main`
or `partition_method`. The value `false` for the main method, for example `gapfill_xgb = false`
with the preset `"diive"`, is an error. Without a preset, the `FluxConfig`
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
| `results.csv` | The main results of all fluxes with short names: the measured flux, the gap-filled flux and its origin flag, GPP and RECO. For each flux, the u* scenario of the 50th percentile is first, for example `NEE_F_CUT_50`. |
| `results_columns.csv` | The unit, the content and the name in `data.parquet` for each column of `results.csv` |
| `project.json`, `__diive__` | The project files of diive. The desktop app opens the folder as a project. |
| `site.toml` | A copy of the site file |
| `decisions.toml` | A copy of the decision file, if the site file gives one |
| `record.json` | The run record of each flux: software versions, hashes of the input files, site settings, the `FluxConfig` and the preset, record counts per level, thresholds, random seeds and annual sums |
| `report.md`, `report.html` | The report: first the sums per year, the records per level and the cumulative sums of each flux. Then the changes since the earlier run, the input, a summary per level, the settings, a methods paragraph with references, and the annual sums with their range |
| `run.log` | All text of the last run, also the text that the console does not show. After an error, it has the full Python error message. |
| `figures/` | The figures of the report, as PNG files: the cumulative sums of each flux, and the annual budget if the range has more than one source. `report.md` links them, `report.html` contains them. Not written with `--no-figures`. |
| `changes.txt` | Only after a run into an existing result folder: the changes since the last run with the same levels |
| `history/` | Only after a run into an existing result folder: the `record.json` and the report (`.md`, `.html`) of the earlier runs |
| `chain/<flux>/` | The saved result of each level, for `--level` and `--step`. The input data of the levels are in `data.parquet`. |
| `unfinished.json` | Only while a run is not finished, or after it stopped with an error: the level, the error and the command to continue |
| `run.lock` | Only while a run uses the folder. A second run into the same folder stops with a message. |
| `data.csv`, `chain_<flux>_<level>.csv` | Only after `diive fluxchain export`: the data as CSV files. The next run that changes the results renames them to `*_old.csv`, because they have the data of the earlier run. |

The file `report.html` contains its figures, so you can send this file alone.

The result folder does not show the user name of your computer. The report and
`record.json` give an input file relative to the folder of the site file, or only its name if it is
in another folder. In `run.log`, `project.json` and the copies of the site file and the decision
file, `~` replaces your home folder. These files can contain other folders, for example
`D:/data`. You can also write `~/` in the paths of a site file. A result folder from an earlier
version gets the new paths with the next run, but the files in `history/` do not change.

A run into the result folder of an earlier run compares the new records with the old records.
The changes go into `changes.txt` and into the report, after the results. The old `record.json` and the
old report go into `history/`. The run writes `data.parquet` and the figures again, so copy the
folder or use `--out` to keep the data of the earlier run.

The saved levels read their input columns from `data.parquet`, so the folder stores them once. Copy
or move the result folder as a whole. You can open the folder in the desktop app, add columns and
save it. If you change or delete an input column, or delete `data.parquet`, the run viewer cannot
load the levels. A run still works if the input files are the same.

## Decision file

The decision file holds manual decisions about the data. Each decision removes a period of a
variable, or sets the variable to a value. diive applies all decisions again in each run. The
times are in the time zone of the data. Write a date as `2024-07-03`, or with a time as
`2024-07-03 14:30`. diive refuses other forms such as `03.07.2024`. A date without a time covers the
full day. A decision on a
column also changes the columns that diive calculates from it: a column with a converted unit
(`VPD_F_kPa` from `VPD_F`) and the columns in `[input.derived]`. A decision on a flux with its own
`[flux.*]` table applies only to that flux. It applies to another flux only if that flux uses the
column, for example as a driver of the gap-filling. The variable is a column of the input: write `FC`,
not `NEE`. diive stops if the column is not in the data, and warns if the period has no records with
data. For a flux with its own table, the only action is `remove`.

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
| `diive fluxchain setup` | `sitetemplate.write_site_template`, with `--data` `sitetemplate.write_site_from_data` |
| `diive fluxchain settings` | `siteedit.settings_text` |
| `diive fluxchain check` | `site.plan_site` |
| `diive fluxchain run` | `site.run_site` |
| `diive fluxchain summary` | `summary.format_summary` with `record.read_records` |
| `diive fluxchain diff` | `summary.format_diff`, and with `--all` `record.compare_records` with `record.format_changes` |
| `diive fluxchain view` | `resultview.read_result`, `resultview.level_views`, `resultview.check_site`, `site.set_flux_settings`, `resultview.compare_views`, `resultview.pair_stats` and `resultview.level_frame` |
| `diive fluxchain export` | `export.export_csv` and `export.level_data` |
| `diive fluxchain view` (site setup) | `siteedit.set_values`, `siteedit.read_input`, `siteedit.role_rows`, `siteedit.flux_rows` and `siteedit.check_setup` |

`site.read_site_file` reads and checks a site file. `presets.apply_preset` gives the `FluxConfig`
after a preset.

An AI assistant can also write, check and run site files with the MCP server `diive-mcp`. See
{doc}`ai_assistants`.
