# diive GUI: User Manual

> ⚠️ **Work in progress.** The diive desktop GUI is under active development, so
> features and layout may change and you may hit rough edges. Feedback welcome.

A point-and-click desktop app for exploring time series data with diive.

---

## Starting the app

A splash screen with a loading spinner appears while the app starts. diive then
**reopens the project you had open last**. If you haven't saved one yet, the
bundled example dataset (CH-DAV, 37 variables) loads automatically so you can try
everything right away. The data loads in the background; the open, save and export
entries in the **File** menu stay disabled until it is shown. You can see the splash
again any time via **Help ▸ About**.

---

## The basics

### Loading your own data

**File ▸ Open data file…**

1. **Browse…** and pick one *or more* files.
2. Choose the **file type**. EddyPro FLUXNET 30-min is starred ★ at the top;
   Parquet is auto-selected for `.parquet`.
3. Check the **preview** of the first parsed rows, then **Load**.

Selecting several files of the same type **merges** them into one dataset. The
filetype you used is remembered for next time.

When data are already loaded, **Load mode** offers **Add to current data**. It adds
the new timestamps and variables to the current dataset and never overwrites
existing values. All records of a dataset have one time resolution, so the added
data must have the same resolution and the same time steps as the current data
(for example 30 minutes at :00 and :30). Otherwise nothing is added and a message
names both resolutions. Resample the data to the resolution of the current data
first. Data from a later period are added on the same time grid, and the time
between the two periods becomes empty records.

Projects saved by earlier versions can mix two time resolutions. When you open such
a project, the Log says so once. Stepwise screening, Feature engineering and the
heatmaps then leave out the records that are not on the time grid of the most
common resolution.

### Focusing on a date range

**Data ▸ Select date range…** (Ctrl+R) narrows the dataset to a *from / to*
window. Pick the two dates (the pickers start at the full span and can't go
outside it) and click **OK**. Every tab, plot, and processing step then works on
just that window, and saving writes only that window.

This is **non-destructive**: the full record is kept in the background, so
**Data ▸ Reset to full range** brings everything back at any time. Features you
engineer while a range is active are kept too, and reappear when you reset.

### Saving your work as a project

A **project** keeps everything together so you can pick up exactly where you left
off. **File ▸ Save project as…** (Ctrl+Shift+S) asks for a name and a location and
writes a `<name>.diive` folder containing:

- the dataset (including features you engineered) as parquet;
- all your **metadata**: variable tags, notes, and the full origin and processing
  history;
- the **project settings** (author, description, site details, and your sticky
  notes), the active **date range** and any **variable subset** (see
  [Select variables](#selectvariables));
- the **open tabs**, meaning the same tabs reopen in order, with pins, each
  restored to its selected variable(s) and settings, and the tab you had active
  regains focus;
- the **Overview** state (its selected variable);
- a `__diive__` marker that identifies the folder as a diive project.

**File ▸ Open project…** (Ctrl+Shift+O) loads a `.diive` folder and restores all of
the above. Once a project is open, **Ctrl+S (File ▸ Save project)** updates it in
place, and the window title shows the project name. diive reopens your most recent
project automatically the next time you launch it.

While there are unsaved changes, the window title starts with `*`. A change is an
edit to the data, the date range, the variable subset, tags or notes, events or
project settings, or opening, closing, renaming, moving or pinning a tab. Changes
to the settings inside a tab are not tracked. Before you close diive, open another
project, open a data file in place of the current data or load the example data,
diive asks whether to save the changes:

- **Save** saves the project and then goes on. Without an open project, diive first
  asks for a name and a location, as **Save project as…** does. If you cancel that
  dialog or the save fails, diive stops and keeps the current data.
- **Don't save** goes on without saving.
- **Cancel** keeps everything as it is.

**Add to current data** keeps the current work, so it does not ask.

Opening, saving, and exporting run in the background, so the window stays usable.
While one runs, the header says what is happening and the open, save, and export
entries are disabled until it finishes. A save writes the data as it was when you
chose **Save**.

A saved setting can only come back if what it points at still exists. On the
partitioning and uncertainty tabs, a saved column pick whose column is no longer in
the data leaves that dropdown on its current value and says so in the tab's status
line, so check those controls before running.

### Saving just the data

**File ▸ Export data as…** writes only the current dataset, including any features
you engineered, as either **parquet** or **CSV** — choose the format in the save
dialog. Either way it gets a single header row and a properly named timestamp index
(`TIMESTAMP_MIDDLE`, `TIMESTAMP_END`, or `TIMESTAMP_START`; you're asked which if it
isn't already set). The **diive-format parquet** loads straight back into diive, GUI
or library.

### The variable list (left side, every tab)

- **Filter box.** Type to narrow the list. Matching is fuzzy and ignores
  underscores and case: `gpp16` finds `GPP_CUT_16_f`.
- **Tag pills.** Variables are colour-tagged by kind: NEE/FC (green), GPP (blue),
  Reco (red), LE/ET (purple), radiation Rg/SW_IN/PPFD/PAR/LW (orange), air
  temperature TA (deep orange), VPD (cyan), soil water content SWC (brown).
  Features you create get a pink **✦ NEW** pill.
- **Metadata indicators.** A gold **★** marks a favorite, and a small **●N** shows
  how many extra tags a variable has. **Favorites sort to the top** of the list.
  **Hover** any variable for a tooltip with its origin, where it came from, its
  tags, any note, and its full processing history.
- **Right-click a variable** for **Edit metadata…** (jumps to the Metadata
  explorer focused on that variable), **Rename…**, **Delete…**, **★ Mark
  favorite**, and **Add tag… / Remove tag**. **Rename** and **Delete** work in
  **every** tab's list. Rename asks for a new name, and the variable keeps all its
  tags, notes, and history under the new name; delete drops it from the loaded
  dataset. Both are **non-destructive** to the source file, so reload or reopen to
  restore. Full metadata editing lives in **Variables ▸ Metadata explorer**.
- The list looks and behaves the same in every tab.

---

## Working with tabs

The window opens with **Overview** and **Log**. These two stay open: they have no
close button. Other tabs open from the menus and can be closed (×). Most can be
opened **multiple times**, so you'll get *Heatmap date/time 1*, *Heatmap date/time 2*, and so on. You
can **drag tabs to reorder** them, and **double-click a tab (left button) to
rename** it.

**Pin a tab to freeze its data:** right-click a tab → **Pin tab (freeze data)**.
A pinned tab keeps the dataset it currently shows and ignores later changes (a new
file, a date-range change, added features), which is handy for comparing while you
change the data elsewhere. A pin marker appears on the tab; right-click → **Unpin**
to let it follow the data again. Overview and Log are always live.

**Add to dataset** in any tab adds the results as new variables. If the dataset
already has a variable with one of their names, diive lists those names and asks
before it replaces them. This also happens when you add the results of the same tab
a second time. **Cancel** adds nothing.

The menu bar runs across the top of the window: **File**, **Data**, **Variables**,
**Plot**, **Cleaning**, **Flux**, **Gap-filling**, **Analyze**, **Settings**, and
**Help**. On a narrow window the menus that don't fit fold into a **More ⌄** dropdown
(their labels are never shortened), and the centre title gives way first, so the menu
buttons always stay readable.

The sections below are grouped by feature area, and each says which menu it lives
under. A few menus gather more than one area: **File ▸ Database** holds the InfluxDB
tools (only in installations with database support, see [Database](#database)), the
**Data** menu holds the event markers, and **Cleaning** holds the outlier filters and
the corrections together.

---

## Overview

The first tab, focused on every load. Click a variable to see, for that variable:

- a **band of statistics** above the figure: the variable name with its origin and
  tags, then the count, mean, SD, min/max, percentiles, and more. **Hover** any one
  for a short description of what it is.
- a **figure** with several panels (the variable name is the figure title): a tall
  **time series** across the top, a full-height **date/time heatmap** down the right,
  and a bottom strip of smaller panels — a **cumulative** sum, a per-month **diel
  cycle**, the **daily mean ± SD**, a **distribution** (histogram with a KDE curve and
  mean/median markers), and a **cumulative waterfall**. The cumulative and waterfall
  panels show their running total inside the axes.

A column that is not numeric (text, dates or true/false values) has no figure.
Selecting it shows a short note instead of the panels, and adding it does not change
the selected variable.

The datetime panels (time series, cumulative, daily mean, waterfall) share an x-axis,
so panning or zooming one zooms them all to the same period. The heatmap follows the
zoomed dates right away; the diel cycle and the distribution are recomputed for the
visible period once you stop panning. In a narrow window the smaller panels shorten
their legends (coloured month names, or no legend) and tick labels so the figure
stays readable.

---

## Plot

Each plot method opens as its own tab (the menu shows a small icon for each).
Selecting variables works the same way across the per-variable types:

- **Click** a variable to plot it.
- **Ctrl + click** more variables to compare them in extra panels (up to 5):
  - *Heatmaps* line up **side by side** (shared axes).
  - *Time series*, *diel cycles*, and the *cumulative* **stack** top-to-bottom
    (shared x-axis), each panel with its own settings sub-tab.
  - The ridgeline, histogram, shifted distribution, tree ring, waterfall, and 3D
    surface show a single variable, so Ctrl+click just switches it.
- **Ctrl + click** a shown variable again to remove its panel.
- The **role-based** types — *Scatter XY*, *Wind rose*, *Hexbin*, and *Heatmap
  x/y/z* — instead assign variables to **roles** (X / Y / Z, etc.) via the dropdowns
  in their settings, picking from the full variable list or by **dragging** a
  variable from the list onto a field. Clicking the list does nothing for these
  types; see their sections below.
- Use the small toolbar (bottom-right of the plot) to pan, zoom, and save the
  figure. Zooming one panel zooms them all; the **Home** button resets to the full
  view. Set **Save DPI** (next to the toolbar) before saving for a
  higher-resolution image than the screen.
- While you drag the window edge or a divider, a plot stretches its last picture and
  redraws properly a moment after you stop.

**Settings (middle column).** Between the variable list and the plot is a panel of
controls. Adjust as many as you like, then click **Update plot** (just below the tab
header) to apply them all at once: the plot does not change while you are still
editing. The button is greyed out until something changes, and applying the changes
**keeps your current pan/zoom** (it does not snap back to the full view). For the
comparison types, clicking a *variable* in the list updates the plot immediately and
shows it in full; for the role-based types (Scatter XY, Wind rose, Hexbin, Heatmap
x/y/z), changing a role dropdown waits for **Update plot** like any other setting.

**Copy Python.** Every plot tab has a **Copy Python** button (top-right) that copies
a runnable script reproducing the current plot with its settings. For tabs that
compare several stacked or side-by-side panels, the script reproduces the active
panel (the one whose settings are showing).

**Per-subplot settings.** When you compare several variables in stacked/side-by-side
panels, a row of **panel pills** appears above the settings (one per panel). Click a
pill to edit *that* panel's settings on their own — line width, colour, title, axes,
everything is independent per subplot. A newly added panel inherits the active
panel's look but is given a distinct line colour automatically.

**Axes** (time series, scatter, cumulative, cumulative year, waterfall, and Y only for the diel cycle): set
**X/Y min/max** (blank means automatic), **log** scaling, and **invert Y**. An
explicit limit you set here always wins over the kept pan/zoom. (The grid is toggled
once, in the **Format** group's *Show grid*.)

### Heatmap date/time

A date × time-of-day grid. Settings: colormap (with a **Reverse colormap** toggle),
min/max colour values, missing-value colour, orientation (vertical or horizontal),
date-axis ticks, grid, colorbar (show, label, decimals, extend arrows), and
optionally overlaying the numeric values on the cells.

### Heatmap year/month

One cell per year × month. Pick the aggregation (mean, sum, and so on) and
optionally show *ranks*. Same colormap, colour-range, and colorbar settings as the
date/time heatmap.

### Heatmap x/y/z

A heatmap of a **Z** value over a grid of two driver variables. Assign the **X**
driver, **Y** driver, and **Z** value in the three dropdowns at the top of the
settings (or **drag** a variable from the list onto a field); all three are
required. The raw data is binned into an X/Y grid and each cell is coloured by the
aggregated Z. Settings:

- **Binning** — *quantiles* (equal counts per bin) or *equal-width* bins, and the
  **number of bins** along each axis.
- **Aggregation** — how to combine the Z values in each cell (mean, median, min,
  max, sum, count).
- **Minimum values per bin** — cells with fewer points are left empty.

Plus the usual colormap, colour-range, colorbar, and cell-value settings. Unlike
**Hexbin**, which tiles the raw points into hexagons, this bins the two drivers into
a rectangular grid.

### Time series

The variable as a line over time. Ctrl+click more variables to stack them in extra
panels (shared time axis), each its own colour. Settings: title, line width,
opacity, point markers (and marker size), whether to connect across gaps, and the
axis labels and units, plus the shared **Axes** controls.

**Line colour.** Pick a colour for the line (and its markers): type a hex code or
matplotlib colour name, click one of the preset swatches, or use **Pick…** for a
colour dialog. `auto` (the default) uses the theme palette colour. With per-subplot
settings, each panel keeps its own colour.

**Colour by another variable.** Instead of a single colour, colour the line by a
second variable's value via a colormap — e.g. a flux line coloured by air
temperature. Choose the variable in the **Color by** dropdown (or **drag** it from
the variable list onto the field) and pick the **Color-by map** colormap; a colorbar
is added. `(none)` returns to the single colour above.

### Diel cycle

The daily cycle (value by time of day), optionally one curve per month. Settings:

- **Aggregation** — the central curve: mean, median, min, max, or the 25th/75th
  percentile.
- **Uncertainty band** — the shaded band around the curve: ±SD, ±SE, IQR
  (25–75 %), Min–Max, or None.
- **Curves** — *one curve per month* (each month its own colour, the seasonal
  pattern) or *one curve overall* (a single curve over all data).
- **Color scheme** — for the per-month curves: the default month palette or a
  colormap (Viridis, Spectral, Turbo, …).
- **Show markers** (and marker size), plus labels and legend position.

Ctrl+click more variables to stack them as extra panels, each with its own settings
sub-tab. Because all panels share the same months, the **legend is drawn once** and
its column count is set automatically (more columns for more months). The fixed 0 to
24 h x-axis is left alone; only the **Axes** Y controls apply.

### Cumulative

The running cumulative total across the whole record, drawn as one continuous
curve. Unlike **Cumulative year**, the sum is not reset at each calendar year, so
the curve keeps climbing (or falling) over the full period. Settings: units, the
number of decimals on the label, whether to show the title, and **shade to zero**
(fill between the curve and the zero line). Ctrl+click more variables to stack them
in extra panels.

### Cumulative year

One cumulative-sum curve per year, overlaid by day of year. The sum restarts each
calendar year (the difference from **Cumulative**, which runs straight through).
Optionally **highlight a year** (chosen from a dropdown of the years present in the
data) and show a mean reference. The shared **Axes** controls apply.

### Scatter XY

Assign **X**, **Y**, and an optional **Colour** variable in the dropdowns at the top
of the settings (or **drag** a variable from the list onto a field) — the same
variable may fill more than one role (e.g. colour the points by X). One panel.
Optionally bin the x-axis and show a trend. Settings: marker size and opacity, the
colour-variable colormap (with **Reverse** and a min/max), an optional title, and bin
aggregation, plus the shared **Axes** controls. Hovering a point shows its X, Y
(and colour) value.

### Hexbin

Like Scatter XY but for very dense data: the plane is tiled with hexagons coloured
by how many points fall in each. Assign the **X**, **Y**, and **Z** variables in the
three dropdowns at the top of the settings (or **drag** a variable from the list onto
a field); all three are required and Z drives the colour. A **Reverse colormap**
toggle is available.

### Ridgeline

One stacked density curve per period (group by month, week, or year). Set the
overlap, shading, and KDE bandwidth. One variable at a time.

### Histogram

The distribution of one variable: bars of counts, with the peak bin highlighted and
a z-score scale along the top. Set the number of bins and toggle the counts, info
box, z-score axis, title, and grid. One variable at a time.

### Shifted distribution

Compares one variable's distribution in a **reference period** against a
**comparison period** — for example an early span of years against a later one, to
see whether the distribution has shifted. The two periods are seeded from the years
present in the data and can be edited. One variable at a time. Settings: the zone
labels and the usual display toggles (legend, title, axes).

### 3D surface

The variable's date × time-of-day grid rendered as a rotatable, GPU-accelerated 3-D
relief, the three-dimensional analogue of the date/time heatmap. **Style** picks the
look: *Extruded heatmap* (the default) draws one flat bar per cell, like the 2-D heatmap
raised into 3-D, so the grid reads as stepped bars — each bar (top and its step-risers)
is one uniform heatmap colour; *Smooth surface* interpolates the grid into continuous
hills and valleys you can orbit.

**Relief controls:** **Colormap**; **Vertical exaggeration** (relief height; 0 is flat);
**Opacity**; **Y stretch** (widens the date axis so the plot reads as a landscape rather
than a thin ridge; up to 100); **Y cell (days)** with **Cell aggregator**. The
aggregator has two families: the *block* options (mean, median, max, min) collapse every
N days into one wider cell to tame single-day spikes, while *rolling mean* / *rolling
median* keep full daily resolution and instead smooth each day over a centred window of N
days (gaps are preserved either way). Also **Smooth terrain** (round the surface into
rolling hills by subdividing the mesh; surface style only); **Shadows** with **Shadow
length** (cast short shadows from an overhead spotlight for depth; off by default);
**Smooth shading**; and **Show mesh** (overlay the grid lines).

**View buttons** snap the camera to fixed angles and maximise the plot in the viewport:
**Isometric** (the default lower-left 45° framing, also used on load), **Top**, **Front**,
**Back**, **Left**, **Right**, plus two gently-tilted presentation views — **Front 20°**
(straight-on from the front, 20° above horizontal) and **Side 20°**. **Orbit** slowly
turns the scene with a gentle rise-and-fall sweep; **Flyover** glides over the relief
along the date axis from the first record to the last and back; **Speed** sets the pace of
both. Any animation stops as soon as you touch the camera or pick a view. Drag to rotate,
Shift+drag to pan, Ctrl+drag to roll, scroll to zoom. Changing a setting re-renders in
place and keeps your current view; picking a new variable re-frames to Isometric.

**Export** (needs no internet): **VR (.glb)** writes the styled surface as a self-contained
binary glTF with the colours baked into a texture (imports directly into PowerPoint via
*Insert ▸ 3D Models*, Blender, and Meta Quest / WebXR viewers); **3D print (.stl)** writes
a watertight solid with a base plate, ready to slice and print.

This needs PyVista/VTK, which the `gui` extra installs; if they are missing, the tab shows install
instructions instead of failing. **Copy Python** (top-right) copies a script that builds
the same surface as a Matplotlib 3-D plot (so it runs without the extra).

### 3D surface (X/Y/Z)

The coordinate-surface sibling of the 3D surface: instead of a variable's date ×
time-of-day grid, it renders an arbitrary **Z over X and Y**. Pick three variables by
**dragging** each from the list onto the **X**, **Y**, or **Z (height / colour)** field
(clicking the list does nothing here — drag is how roles are assigned). The scattered
points are gridded onto a regular X-Y mesh and shown as the same rotatable relief.

Two extra controls set the gridding: **Bins (X/Y)** (how many equal-width bins to split
each axis into) and **Z aggregator** (how the Z values falling in each cell are combined —
mean, median, max, min, or sum). **Empty cells stay empty** — a bin with no data is a
genuine hole in the surface, not a floor tile.

Everything else matches the 3D surface tab: the same relief controls (style, colormap,
exaggeration, opacity, Y stretch, smooth terrain, shadows, smooth shading, mesh), the same
view presets and orbit/flyover animations, and the same **VR (.glb)** / **3D print (.stl)**
exports. **Copy Python** copies a script that grids the data with
`dv.analysis.GridAggregator` and draws the surface in Matplotlib (no PyVista needed).

### Wind rose

A variable aggregated into **wind-direction sectors** and drawn as a polar rose — for
example mean flux, temperature, or concentration by the direction the wind came from.
Assign the **Value**, the **Wind direction** column, and an optional **Colour
variable** in the dropdowns (or **drag** a variable from the list onto a field).
Settings:

- **Aggregation.** How to combine the values in each sector (mean, median, min, max,
  sum, std, count).
- **Sectors.** How many direction bins to split the compass into (default 8).
- **Colour aggregation / colormap / colour range.** When a colour variable is given,
  how to aggregate it per sector and how to map it to colour, plus the colorbar.
- **Max sector labels.** How many compass labels to draw around the rim.

To the right of the plot, a **per-sector results table** lists the aggregated value
(and count) for each direction; **Copy** puts it on the clipboard, and the same
breakdown is echoed to the **Log** tab.

### Tree ring

One variable drawn as concentric **annual rings** on a circular (polar) plot, one
ring per year, with the earliest year innermost. Two styles:

- **Filled** — a colour mesh, each ring coloured by the variable's value.
- **Line** — a radial trace per year that wiggles in and out with the value.

Settings: the **resample frequency** (how the data is aggregated around each ring),
month labels and month lines, and year labels and year separators. One variable at
a time.

### Waterfall

A variable's cumulative budget shown as a **waterfall**: each bar is one period's
net contribution, stacked onto the running total so the bars walk up and down to the
final sum. One variable at a time. Settings:

- **Resample period** and **aggregation** — the period each bar covers and how its
  values are combined.
- **Uptake is negative (NEE)**: the sign convention for the bar colours. On (the
  default), negative values count as uptake (uptake colour) and positive values as
  release (release colour). Untick it for sign-flipped data where positive means
  uptake.
- **Bar colours and width**, **connector lines** between bars, and the **units**.

---

## Events

*Found under the **Data** menu (Events section): the Events tab, an **Add
event…** shortcut, and the **Show events on plots** toggle.*

Mark **when something happened** at the site (fertilization, harvest, grazing, a
management step, a sensor swap) and overlay those markers on the plots. Each event
is stored as a `0/1` column (`EVENT_<name>`, where 1 means the event took place),
so it travels with the data and can be used like any other flag. Events with the
same name share one column, which marks the records of all of them (for example a
"Harvest" event for each year). When events are
visible, they are drawn on the time-series, cumulative, and daily panels (labels on
the time series) and along the y-axis of the date/time heatmap. Events are saved
with the project and between sessions, and are rebuilt on the current index when you
load new data.

### Add event…

Opens a dialog: a **name**, a **category** (the combo lists your existing
categories), one of three timing modes (a single date/time, a from/to period, or a
start plus a duration) with calendar pickers, and a **colour**.

### Show events on plots

The master visibility toggle (the same switch as the checkbox on the Events tab).

### Events

Opens the full manager: a reflowing board of event **cards** on a soft-grey board,
one per event, sorted by start date and accented by category colour. Each card shows
a category pill, the title, the date settings, a relative-time hint ("in 3 mo", "5 d
ago", "ongoing"), a mini bar showing where the event sits in the loaded record, and
a description preview. On each card:

- **double-click** to edit;
- the **trashcan** deletes it;
- the **⋯ menu** offers *Show on Overview* (zooms the Overview's linked panels onto
  the event), *Edit*, *Duplicate*, and *Shift 1 day later / earlier*.

Above the board: a **filter** field, a **Group** combo (None / Category / Year), a
**Density** combo (Comfortable / Compact), **Manage categories…**, and **Add
event…**. A dashed **＋ Add event** ghost card sits at the end of the board.

**Manage categories…** edits the category palette (add, rename, recolour, remove).
A category colour overrides the default on the cards and on the plot overlays.

---

## Analyze

### Data profile

A whole-dataset overview that answers "what did I just load?". A strip across the
top shows dataset-level facts: record count, number of variables, overall missing
%, duplicate timestamps and rows, inferred frequency, time span, and memory use.
Below it, a **sortable table** profiles every variable at once: type, valid count,
missing count and %, number of gaps, unique values, zeros, whether the column is
constant, and the numeric summaries (mean, SD, min, median, max). Gappy variables
are tinted red in proportion to their missing %, and constant columns are flagged
(a common "this variable is useless" signal). A **filter** box narrows the table by
substring. All profiling is the library's `dv.analysis.profile_dataframe` /
`dataframe_overview`.

### Gaps & coverage

A dashboard for finding and inspecting **missing data**. Pick a variable on the
left (it opens on the one with the most gaps); the right side shows:

- **Stat cards:** overall missing %, number of gap periods, long gaps, the longest
  gap and its duration, and the worst month.
- A **gap map:** a daily-availability heatmap (green is data, red is missing) over
  a timeline where each gap is a spike (taller means longer).
- A **table of the longest gaps** (start, end, length, duration).

The map is **clickable**: click a row in the table to highlight that gap on the
timeline, or click anywhere on the timeline to jump to the nearest gap (it gets
highlighted and its table row is selected). Use **Long gap ≥ (records)** to set
what counts as a "long" gap (48 records is one day for half-hourly data).
**Copy Python** (top-right) copies a runnable script that reproduces the gap
statistics and plots.

### Driver explorer

Find **what relates to a variable**, useful before gap-filling or when interpreting
a flux. Pick a **target** on the left; the table ranks every other variable by how
strongly it correlates with it (the **r** value is tinted green for positive, red
for negative, more saturated for stronger). **Click a driver** to see the
target-vs-driver scatter.

- **Method.** *Pearson* (straight-line relationships) or *Spearman* (any
  consistently increasing or decreasing relationship).
- **Max lag (records).** Scan a lead/lag window and report each driver's
  *strongest* lag (0 means same time only). A positive **Lag** means the driver
  leads the target (radiation now → flux a bit later). The scatter is shown at that
  lag.
- Changing the method or max lag takes effect on **Rank drivers**; picking a new
  target updates immediately.
- The ranking runs in the background, so the window stays usable during a long lag
  scan. If you click through targets quickly, only the last one is shown.
- **Copy Python** (top-right) copies a script that reproduces the ranking and the
  top-driver scatter.

### Compound extremes

Find **dry-hot extremes** by combining two drivers. Each month or day is turned into
a **z-score** (how far from normal it was) for both variables, and classified into
four types, shown as a quadrant scatter (after Wang et al.):

- **None** — neither variable was extreme (black dots).
- **Air** — high VPD only, atmospheric dryness (orange triangles).
- **Soil** — low soil water content only, soil dryness (dark-red squares).
- **Compound** — both at once (red diamonds), the most stressful case.

Pick **Variable 1** (e.g. VPD) and **Variable 2** (e.g. soil water content) on the
left; sensible columns are auto-selected with a ✓/✗ availability marker. The status
line and the scatter update on **Run**.

- **Variable 1 / 2 extreme.** Which tail counts as extreme — *high* (e.g. high VPD)
  or *low* (e.g. low soil water). Defaults: variable 1 high, variable 2 low.
- **Threshold (sigma).** How far from normal a z-score must be to count as extreme
  (default 2). The dashed lines on the plot mark this threshold.
- **Resolution.** Classify **monthly** or **daily** periods.
- **Standardize by.** *Deseasonalized* (recommended) compares each month/day against
  the same time of year across all years, so the normal seasonal cycle does not count
  as "extreme". It therefore needs **at least two years** of data — with a single
  year every period is compared against itself, no z-score can be computed, and the
  run stops with a message saying so. *Whole-record* uses one average over everything
  (simpler, works on one year, but summer months tend to flag).
- **Category labels.** Rename the single-variable categories (default *Air* / *Soil*)
  to match your drivers; they appear in the legend and point labels.
- **Copy Python** copies a runnable script that reproduces the classification and plot.

### Seasonal trend & anomalies

See whether a variable is **changing over the years** and which years stood out.
Pick a variable; it is split into:

- **Trend:** the slow, long-term direction.
- **Seasonal:** the repeating yearly cycle.
- **Residual:** what's left (noise, events).

Switch **View** to **Yearly anomalies** to see each year compared to a **reference
period** (red bars are above the reference mean, blue are below), handy for
spotting warming or unusually wet or dry years. Set the reference years with the
two boxes.

Each yearly value is the mean of the twelve monthly means, so a few missing days do
not shift it. A year is shown only if each of its months reaches **Min. month
coverage** (default 50 % of the records of the fullest month). A year with missing
months, such as a first year that starts in July, would look too warm or too cold, so
it is left out. The plot title names the years left out, with the coverage of their
sparsest month in brackets.

- **Method.** *STL* (robust, recommended), *Classical*, or *Harmonic*.
- **Robust** (STL) down-weights outliers; more faithful but slower.
- Method and Robust changes apply on **Update**; variable, view, reference
  years and minimum coverage update immediately.
- The decomposition needs at least about 2 years of data (the anomaly view works
  with fewer).
- The decomposition runs in a separate background process, so the window stays
  usable even with **Robust** on. The first one after launch takes about 2 s longer
  while that process starts.
- **Copy Python** (top-right) copies a script for the current **View**
  (decomposition or yearly anomalies).

### Spectrogram

See **when** a variable's cycles are strong. A spectrogram shows time along the
bottom, frequency (cycles per day) up the side, and colour for power. A bright
horizontal band at **1 cycle/day** is the daily rhythm, and it usually strengthens
in the growing season. An explanation is shown above the plot.

- **Window (records)**, **Overlap %**, and **Window** set how the series is split
  for the analysis. A wider window gives finer frequency detail but blurs timing.
  These apply on **Update**.
- **Max cycles/day** sets how far up the frequency axis to look, and **Colormap**
  changes the colours. Both update immediately.
- The spectrogram is computed in the background; only the last variable you pick
  is drawn.
- **Copy Python** (top-right) copies a script that reproduces the spectrogram.

---

## Cleaning

The **Cleaning** menu gathers the two per-variable data-cleaning families in two
sections: **Outliers** (spike and outlier detection, below) and **Corrections**
(physical corrections, further down). Every one of these tabs works on a single
variable, previews the result before you keep it, and never changes your original
column — the cleaned or corrected values are added as a new column.

**Outliers.** Each outlier tab flags suspect values with one detector and shows the
result in a two-panel preview (the variable with detected outliers marked on top, the
cleaned copy below). **Add cleaned + flag to dataset** keeps the result, and **Copy
Python** copies the equivalent diive script.

### Hampel filter

Detect spikes with the **Hampel filter**, a robust median-based test. Pick a
variable; the top panel shows it with detected outliers marked, the bottom panel
shows the cleaned copy (outliers removed). Your original variable is never changed.

- **Window (records).** How many neighbouring points define "local" (624 is about
  13 days at half-hourly sampling).
- **n sigma (global).** How far from the local median counts as an outlier (lower
  is stricter, flags more).
- **Use double-differencing.** Removes trends first (Papale 2006); leave it on for
  most flux and meteo data.
- **Repeat until no more outliers.** Re-runs until clean; a **progress bar** fills
  as each pass removes fewer points.

The **Preview** section holds two display options that don't change the result:

- **Live preview** *(on by default).* Both panels update after every iteration: the
  top panel grows its outlier markers pass by pass (red/blue when day/night is on),
  and the bottom panel shows the cleaned series with the points removed *this pass*
  flagged by a red **X**. Detection runs faster with this **off**, where it renders
  once at the end.
- **Show limit lines** *(off by default).* Overlay the upper and lower limits that
  decide what's an outlier, as faint lines (upper dashed, lower dotted; red is
  daytime, blue is nighttime, slate when not separating), with matching legend
  entries. Every iteration's band accumulates in the top panel (a tightening
  envelope); the bottom panel shows just the current pass's band. Shown in data
  units even with double-differencing on. Toggling it re-renders the last result.
- **Separate daytime / nighttime** *(optional).* Daytime points are judged against
  the median and spread of the daytime points in the window, nighttime points against
  those of the nighttime points, as in ONEFlux. This matters for variables with a
  quiet night, such as radiation or fluxes, even with the same threshold for both.
  Set **Daytime n sigma** and **Nighttime n sigma** (they start from the global
  value, then edit each). Latitude and
  longitude default from **Settings ▸ Project settings**; the UTC offset is shown
  read-only from there. Day and night outliers are then
  drawn in red and blue, and the status line reports how many of each were found.

**Detect outliers** runs the filter; the status line reports the total and the
number of iterations. **Add cleaned + flag to dataset** adds two new columns
(`{var}_HAMPEL` and its flag) to the variable list. **Copy Python** (the quiet link
at the bottom) puts the equivalent diive script on the clipboard.

### Local SD filter

Flags points that deviate from a **rolling-window median** by more than a number of
standard deviations. It shares the Hampel tab's two-panel preview, live preview,
limit lines, day/night colouring, **Add to dataset**, and **Copy Python**. Only the
parameters differ:

- **Window (records).** The rolling window for the median and SD (seeded to about
  5% of the series length when data loads).
- **n SD (global).** How many standard deviations from the median count as an
  outlier (lower is stricter).
- **Constant SD (whole series).** Use the SD of the entire series instead of a
  rolling SD within the window.
- **Separate daytime / nighttime.** Set a window and n SD per period (they start
  from the global values).

Adds `{var}_LOCALSD` and its flag to the variable list.

### Z-score filter

Flags points whose absolute **z-score** (deviation from the mean in units of
standard deviation) exceeds a threshold. Shares the Hampel tab's two-panel preview,
live preview, limit lines, day/night colouring, **Add to dataset**, and **Copy
Python**. Only the parameters differ:

- **Threshold (global).** Flag a point when its absolute z-score exceeds this value
  (lower is stricter).
- **Separate daytime / nighttime.** The z-score is then computed separately for
  daytime and nighttime records (each with its own mean and SD), with a **threshold
  per period** (seeded from the global value).

Adds `{var}_ZSCORE` and its flag to the variable list.

### Z-score (rolling) filter

Like the z-score filter, but the mean and standard deviation are computed in a
**rolling window** centred on each point, so the band adapts to local variability.
Useful for non-stationary series. There is no day/night mode (the rolling window
already adapts). Parameters:

- **Threshold.** Flag a point when its absolute rolling z-score exceeds this value
  (lower is stricter).
- **Window (records).** The rolling window for the mean and SD (seeded to about 5%
  of the series length when data loads).

With **Show limit lines** on, the band's centre (the **rolling mean** the band is
built around) is drawn as a solid line between the upper and lower limits.

Adds `{var}_ZSCOREROLLING` and its flag to the variable list.

### Z-score (increments) filter

Targets **abrupt changes**: a point is flagged only when the z-scores of its
forward, backward, *and* combined increments all exceed the threshold. This
isolates spikes while tolerating gradual change. There is no day/night mode, and
**no detection-limit band** (the **Show limit lines** option has no effect here):
the test is on increment z-scores rather than the values, and because a point is
flagged only when all three increments are extreme, the accepted region is a union
of intervals rather than a single upper/lower envelope, so there is no data-unit
band to draw. Parameter:

- **Threshold.** The z-score threshold applied to each increment series; a point is
  flagged only when all three exceed it (lower is stricter).

Adds `{var}_ZSCOREINCREMENTS` and its flag to the variable list (the flag column
keeps the library's `FLAG_{var}_OUTLIER_INCRZ_TEST` name).

### Trim-low filter

Removes low outliers with a **symmetric trim**: it rejects the values below a
**lower limit**, then rejects an equal number of the **highest** values, keeping
the distribution balanced (the trimmed-mean rationale). Because some rejected points
sit *above* the limit, use a one-sided method (Absolute limits) instead if you only
want to drop the low extremes. There is **no detection-limit band** (the **Show
limit lines** option has no effect): the high tail is removed by position, so the
kept set is not a single upper/lower envelope. Parameters:

- **Lower limit.** Values below this are rejected (plus the matching count of
  highest values). Seeded from the selected variable's minimum, so nothing is
  trimmed until you raise it.
- **Trim daytime only / Trim nighttime only** *(optional).* Leave both off (the
  default) to trim the **whole series** against one distribution. Tick one or both
  to restrict the trim to those periods, each screened against its own distribution.
- **Latitude / Longitude / UTC offset.** Used (and enabled) only when a day/night
  box is ticked; latitude and longitude are seeded from **Settings ▸ Project
  settings**, the UTC offset is shown read-only from there (see
  [Project settings](#projectsettings)).

Adds `{var}_TRIMLOW` and its flag (`FLAG_{var}_OUTLIER_TRIMLOW_TEST`) to the
variable list.

### Absolute limits filter

The simplest, one-sided test: flag everything **outside a fixed range**. Set a
**Minimum** and **Maximum**. Any value below the minimum or above the maximum is rejected, and the
limits are drawn on the preview as the detection band. Use it for hard physical
constraints (relative humidity must be 0 to 100 %, for example). Optionally split
by day and night to enforce different ranges per period. Same preview, day/night
colouring, **Add to dataset**, and **Copy Python** as the other tabs.

Adds `{var}_ABSLIM` and its flag to the variable list.

### Local Outlier Factor filter

A density-based test (`LocalOutlierFactor`): a point is an outlier when its local
density is substantially lower than that of its nearest neighbours. Parameters:

- **Neighbors** (`n_neighbors`). How many nearest neighbours define the local
  density (default 20).
- **Contamination.** The expected fraction of outliers (default 0.01), or tick
  **Auto** to use the threshold from the LOF paper.
- **Repeat until no more outliers** *(off by default).* With a fixed
  contamination, every pass flags that fraction of the remaining points again,
  so repeated passes remove most of the data. One pass is usually what you want.

Adds `{var}_LOF` and its flag to the variable list.

### Manual removal

Remove **known** bad records by hand, with no statistics. List the timestamps
and/or periods to drop (a calibration window, a sensor failure you already know
about), then click **Flag listed dates**. There is no detection band and no
day/night mode; the selection is just the records you named.

Adds `{var}_MANUAL` and its flag to the variable list.

### Stepwise screening

Chain several outlier tests on one variable and see what each step removes. Unlike
the single-method tabs (one detector, one pass), each step runs on the data the
previous steps already cleaned, so spikes are peeled off progressively. Check the
overall **quality flag (QCF)**, computed separately from the accumulated per-test
flags.

The middle panel is a **segmented inspector** with three pages; only the active one
is shown so the plots stay large:

- **Outliers.** The chain as a vertical list of **method cards** (each shows all its
  settings and how many points it removed; reorder with ▲▼, edit, or delete).
  **＋ Add step** opens the method picker (Hampel, Local SD, the z-score family,
  Local outlier factor, Absolute limits, Missing values). The **Run outliers** button below the
  list applies the chain. Editing a step does *not* update the preview until you
  run (a `•` on the button marks unapplied edits). A new **Hampel** step has
  **Separate daytime / nighttime** on when the site coordinates are set in
  **Settings ▸ Project settings**, off without them. With the split each period
  gets its own median, MAD and threshold, and the night includes the records with
  up to 20 W m-2 potential radiation. The daytime and nighttime n sigma follow the
  global n sigma until you edit them. Saved steps keep their own setting. The same default applies to Hampel steps in the
  Meteo screening tab and the flux chain's Level 3.2.
- **Corrections.** High-resolution corrections applied to the QCF-filtered series
  (nighttime zero-offset, relative-humidity offset, set-to-min/max, set-to-value,
  set-exact-to-missing). The **Measurement** dropdown (auto-detected from the
  variable name, e.g. *SW - shortwave radiation*) decides which corrections are
  physically meaningful and shows only those. The **Run corrections** button applies
  them. (The same corrections are also available one-per-tab in the **Corrections**
  section of the Cleaning menu, described below.)
- **Report.** The per-step screening statistics (retained / rejected, day/night),
  with **Copy report**.

**Add cleaned + flags + QCF to dataset** appends every step's flag, the overall QCF
flag, the QCF-filtered series, and (if any corrections ran) the corrected series.
**Copy Python** copies a reproducible script for the whole chain.

Latitude, longitude and the UTC offset (used for the day/night split and some
corrections) come from **Settings ▸ Project settings**. When you change them there,
results computed with the old values are cleared; click **Run outliers** /
**Run corrections** again. If the UTC offset is not set, the status line says so
after a run (0 is used). Without site coordinates, **Run outliers** refuses a chain
with an enabled step that separates daytime and nighttime, and the status line says
why. Steps without the split run without a site.

**Corrections.** The **Corrections** section of the **Cleaning** menu has one tab per
correction; they all share the same layout. **Click a variable** in the **Target**
list on the left, set the options in the middle, and the right side previews the
**original** against the **corrected** series. **Run correction** applies it, **Add
corrected to dataset** keeps the result (a new `{var}_…` column; your original is
never changed), and **Copy Python** (top bar) copies a reproducible script. Each
correction is its own tab, so any correction is available for any variable; the
suggested use is just a hint.

### Remove nighttime zero offset

For variables that should read **zero at night** (shortwave radiation, PPFD). For
each day it works out the average of that day's nighttime values (the **offset**),
subtracts it from all of the day's records, then forces the nighttime to zero. It
needs the **site coordinates** (from **Settings ▸ Project settings**) to tell day
from night; the latitude and longitude are shown and pre-filled, the UTC offset is
shown read-only from Project settings.

- **Clamp negative values to zero** *(on by default).* After the offset is removed
  and the night zeroed, set any remaining negative values (daytime included) to zero
  as well, enforcing the variable's physical floor of zero. **Uncheck** it to keep
  those negatives, for example to inspect them.

The preview shows the **four stages** stacked: the original series, the daily
offset, the series after subtracting the offset, and the final corrected series
(each with a zero line so dips below zero stand out). The stats band at the top
reports how many records were **below zero before** the correction (overall and at
night) and **after** it. The after counts show a green **0 ✓** once nothing remains
below zero. Adds `{var}_NIGHTOFFSET`.

### Remove relative humidity offset

For **relative humidity** that drifts above 100%. For each day with values above
100%, the offset is the mean of these values minus 100. Days without such values get
an offset interpolated from the nearest earlier and later days with them (before the
first and after the last such day, that day's offset is carried). The offset is
subtracted from every record, and anything still over 100% is set to 100. A single
foggy day above 100% therefore lowers the whole series. Same layout as above (no site
coordinates needed). Adds `{var}_RHOFFSET`.

### Set to max threshold / Set to min threshold

Cap or floor a variable at a known physical limit: every value **above** (max) or
**below** (min) the **Threshold** you set is replaced with the threshold. This works
on any variable. Adds `{var}_SETMAX` or `{var}_SETMIN`.

### Set to value

Overwrite every record inside one or more **date ranges** with a fixed **value**,
for example to blank out a period of known instrument trouble. Enter ranges separated
by `;`, using `..` for a range (`2022-04-01..2022-04-05`) or a single timestamp on
its own. Adds `{var}_SETVAL`.

### Set exact values to missing

Set records that **exactly equal** any of the values you list (comma-separated, e.g.
`0, -9999`) to missing (NaN). Useful for dropping a stuck sentinel value. Adds
`{var}_SETMISSING`.

---

## Data

The **Data** menu scopes the working dataset. It also holds **Select date range…**
and **Reset to full range** (see [Focusing on a date range](#focusingonadaterange))
and the **Events** section (see [Events](#events)).

### Select variables

Pick a subset of variables to work with. Click a variable on the left
(*Available*) to move it to the right (*Selected*). Click one on the right to remove
it. **Add all →** (under the Available list) moves everything across, and **Clear**
(under the Selected list) empties the selection. **Confirm → update Overview**
narrows the working dataset to your selection: every tab then lists only these
variables, except pinned tabs, which keep their data. The window title shows how
many variables are in use. This tab always lists every variable, so you can add
dropped ones back. Your data is not changed: **Data ▸ Reset to all variables**
brings the full variable list back. A saved project reopens with the variables that
were in use when you saved it. The picks in this tab are restored too, but only
**Confirm** applies them.

### Select records by condition

Build a filtered copy of one variable (the **target**) using the value of another
variable (the **condition**). Click a target on the left, then build an
**operation** in the settings: pick a condition variable (only numeric variables
are listed, not datetime or true/false columns), a **lower** / **upper**
range (untick a side for an open bound), the boundary inclusivity, and an
**action** — *Keep selected records* (drop everything except the in-range ones) or
*Remove selected records* (drop the in-range ones, keep the rest). **Select
records** applies the operation to a working selection.

Operations **stack**: change the condition, range, or action and apply again to
narrow further — for example *keep where Tair in [15, 20]* then *remove where VPD
in [10, 100]*. The preview updates after each step (the condition's band and the
last operation's selected points on top, the surviving records on the target
below). **Undo last** / **Reset** walk the chain back, and the condition may be the
target itself (filter a variable by its own value). **Add selection to dataset**
appends the result as a new `{target}_SEL` column (out-of-range records set to
missing; the time index is preserved). **Copy Python** yields a runnable script.

---

## Variables

The **Variables** menu creates and manages individual columns: build features, combine
two variables, rename, inspect metadata, and calculate derived variables. It also holds
**Add timestamp column…** (adds a plain timestamp column from the time index).

### Rename variables

Add a common **prefix and/or suffix** to **all** variables at once, for example to
tag every column with a site code (`CH-DAV_…`) or a year (`…_2024`). Type a prefix
and/or suffix; the table **previews** the old → new names (changed ones in bold)
before anything happens. **Apply rename** commits it to the loaded dataset. A rename
that would give two variables the same name is refused with a warning and nothing
changes — one of the two would otherwise lose its values and its history.

To rename just **one** variable, **double-click its name** in the table (the same
as the right-click **Rename…** on any variable list). Renaming is non-destructive to
the source file, and each variable keeps its tags, notes, and history under the new
name.

### Metadata explorer

See and edit the metadata that travels with each variable, useful once a variable
has been through several steps (load → outlier filter → gap-fill → …) and you want
to know *where the current version came from*. Pick a variable on the left; the
right panel shows:

- **Origin.** *original* (straight from the file), *modified* (a transformed copy,
  e.g. outliers removed), or *derived* (computed from a parent, e.g. a flag), plus
  the **parent** variable it came from.
- **Tags.** Toggle **★ Favorite**, and add or remove your own tags (each user tag
  gets its own colour automatically). Operations also add tags themselves (e.g.
  `hampel`, `flag`). **Clear this variable's tags & note** removes just this
  variable's custom tags and note.
- **Note.** Free text describing the variable, up to **50 words** (a live counter
  shows the count; **Save note** greys out once saved and re-enables when you edit
  again).
- **History.** The ordered list of operations that produced the variable, each with
  its settings and time; for a loaded variable the first entry is its import.

**Right-click a variable** in this tab's list for **Remove all tags & note** to
clear just that one. **Clear all tags & notes** (bottom of the tab) does the same
for every variable in the current dataset at once, after a confirmation. Either way,
auto-assigned tags, origin, and history are kept.

The bundled **example data always opens clean** (no tags or notes); tags and notes
are kept only for data you load yourself.

**Your tags and notes are saved between sessions, per dataset**, so the same column
name in two different files keeps separate tags. Origin and history are recomputed
each session as you work.

### Feature engineering

Build new features (lags, rolling stats, differences, EMA, polynomials, STL,
timestamp parts, and more) with diive's feature engineer:

1. **Click** variables to move them into *Selected features*.
2. Tick the stages you want and set their options. *Timestamp features* and
   *Continuous record number* work on the time index alone, so they need **no**
   selected variable.
3. **Run feature engineering.** The new columns are listed under *Newly created
   features*.
4. **Add features to variable list.** The new columns appear everywhere with a
   **✦ NEW** pill and can be plotted like any other variable.

**Copy Python** (top-right) copies a runnable script that reproduces the feature
engineering for the selected variables and stages.

When you add new columns (here or from an Outliers tab), the **Overview jumps
straight to the new variable**: it clears any active filter, scrolls the new row
into view, and plots it, so you can see the result right away.

### Combine variables

Build a new variable by combining two existing ones, with all three shown as
date/time heatmaps side by side.

1. **Drag** a variable from the list onto **Heatmap 1**, and another onto
   **Heatmap 2** (only these two are drop targets). Each plots as you drop it.
2. Pick how to **Combine** them:
   - **Multiply / Add / Subtract / Divide** — element-wise arithmetic of
     heatmap 1 (a) and heatmap 2 (b).
   - **Fill gaps of a with b** — keep heatmap 1 and fill only its gaps with the
     matching values from heatmap 2.
3. The arithmetic methods keep a result **only where both variables have a
   value** — combining two variables is defined only where both were measured, so
   a record present in just one of them is dropped. The status line reports what
   that costs, split by which variable was missing, e.g. *"250 record(s) dropped
   where only one variable was available (100 only NEE, 150 only RECO)"*. A large
   one-sided count usually means the two variables cover different periods rather
   than that the data are bad. If you want "take b where a is missing", that is
   what **Fill gaps of a with b** does — and it says so.
4. **Heatmap 3** previews the combined result and updates live as you change the
   method.
5. Edit the **Name** (a default is suggested) and click **Add … to dataset** to
   append the new column. **Copy Python** yields a runnable script.

### VPD (TA + RH)

Calculate **vapour pressure deficit** (VPD, in kPa) from **air temperature** (°C) and
**relative humidity** (%), found under the Variables menu's **Calculate** section. Set
the two input columns in the **Air temperature (°C)** and **Relative humidity (%)**
fields (auto-seeded by name; **drag** a variable from the list onto a field or pick it
from the dropdown), then click **Calculate**. The input heatmaps refresh as you change
a field; the result heatmap and the **Add** button wait for **Calculate**.

Edit the **Name** (default `VPD_kPa`) and **Add … to dataset** to append the new
column; **Copy Python** copies a runnable `dv.variables.calc_vpd_from_ta_rh` script.
Inputs must be in the stated units (°C and %); diive does not check them.

### Potential radiation

Calculate **potential shortwave-incoming radiation** (`SW_IN_POT`, in W m⁻²), also
under the Variables menu's **Calculate** section. This one takes **no input columns** —
potential radiation follows from the timestamps and the site's position alone — so
there is no variable list to drag from. Check the **Site coordinates** box, then click
**Calculate**.

**Latitude**, **Longitude** and **UTC offset** are shown read-only: they mirror
**Settings ▸ Project settings** and update as you edit them there. To change them, go
to Project settings — the coordinates have one home, so an edited copy here could
silently produce a curve for a different site than the rest of the project runs on.
With no site configured the tab refuses to calculate and says so. Every
value it returns is a function of the coordinates, so an unconfigured site would hand
back the curve for latitude 0, longitude 0 at UTC — which looks perfectly reasonable
and is wrong for your site. Set the project's location first.

The preview gives three views of the result: the **diel cycle per month** above the
**full time series** on the left, and the date/time **heatmap** on the right.

Edit the **Name** (default `SW_IN_POT`) and **Add … to dataset** to append the new
column. If the data already have a `SW_IN_POT` column, diive asks before it replaces
it. **Copy Python** copies a runnable `dv.variables.potrad` script. Values are the
mean over each averaging period, matching the `SW_IN_POT` column of FLUXNET/AmeriFlux/
ICOS products. All timestamps use the UTC offset from Project settings.

---

## Flux

### Flux post-processing chain

A guided workspace for the flux post-processing chain, covering **Input + Level 2 +
Level 3.1 + Level 3.2 + Level 3.3 + Level 4.1** (gap-filling) **+ Level 4.2** (NEE
partitioning). Pick the flux column,
choose which Level-2 quality tests to run, set the Level-3.1 storage
correction, optionally build a Level-3.2 outlier-detection chain, apply Level-3.3
USTAR filtering, run gap-filling, optionally partition NEE into GPP and RECO, then
run the chain. The accepted (QCF-filtered)
flux of the deepest level shows as a heatmap. **Copy Python** puts the exact,
reproducible diive script for what you did on the clipboard, so a point-and-click
run stays scriptable.

The **site coordinates** and the **UTC offset** come from **Settings ▸ Project
settings**. The Input page shows them read-only. To change them, go to Project
settings. The chain computes potential radiation and the day/night split from these
values, so without a configured site the tab does not run and **Copy Python** copies
nothing. A run at latitude 0, longitude 0 on UTC would look plausible and be wrong
for your site. After you change Project settings, levels computed with the old
values can no longer be added to the dataset. Run the chain again from **Input**.

Each level has its own **Add to dataset** button (next to that level's run button),
enabled once the level has run. It appends that level's output columns (its flags,
QCF flag, gap-filled series, and the QCF-filtered flux — level-qualified names like
`FC_L3.1_QCF` so they don't collide) to the main variable list, so you can pull
intermediate results out of the chain without waiting for the whole pipeline.

**Level 3.1: storage correction** adds the storage term to the flux. **Screen storage
term for outliers** removes storage values outside a fixed range, and values more than
3 interquartile ranges from the others at their time of day. The removed values are then
interpolated or gap-filled. The screen is on by default for FC and off for LE and H, as in
`diive fluxchain run`. For LE and H it can remove many real values, mostly in summer. The
tab keeps your choice for each flux column. Other fluxes have no screen.

**Level 3.2: outlier detection** runs the tests that you add with **Add step**. **Absolute
flux limits first (FluxIT)** (on by default) adds one test before them: it removes records
with a flux, without its storage term, outside the limits of FluxIT (FC -100 to 70
µmol m⁻² s⁻¹, LE and H -300 to 1000 W m⁻², TAU -7 to 0.1 kg m⁻¹ s⁻²). Other fluxes have no
limits. The limits test runs only if you add at least one step. Projects saved before this
option load with it off.

**Level 3.3: USTAR filtering** has two modes (a *Mode* dropdown):

- **Given thresholds.** Enter known u\* thresholds (m s⁻¹), one per percentile:
  pick the **Percentile** and the **Threshold** and click **Add**. Each becomes a
  filtering scenario with the label a detected threshold gets (`CUT_16`, `CUT_50`,
  `CUT_84`), so the flags and the column names match a detection run. Adding a
  percentile again replaces its value. For H and LE use one threshold of 0.
- **Detect from the data.** Estimate the threshold with a bootstrap over the years.
  Pick the **Method**, the TA and SW_IN columns, the bootstrap iterations and the
  percentiles, and choose the **Thresholds**:
  - **CUT (one for all years)**: one threshold per percentile applied to the whole
    record (`CUT_16/50/84`).
  - **VUT (one per year)**: each year filtered by its own threshold (`VUT_16/50/84`).

  CUT and VUT are alternative strategies, so pick one. The percentiles (16/50/84)
  are the uncertainty scenarios within it. Each scenario is gap-filled separately at
  Level 4.1. The methods are the same as in the **USTAR detection** tab (see there).
  **Iterations** at *Default* uses the reference value of the method (100 for
  ONEFlux, 200 for REddyProc). The TA classes, USTAR classes and forward-mode order
  apply to the moving point method only, so they are off for *ONEFlux: change point
  only* and *REddyProc*.

**Filter nighttime only** (both modes, off by default) flags low-USTAR records only
at night: SW_IN below 10 W m⁻², or SW_IN missing. This is the REddyProc default.
Off, day and night records are flagged, as in ONEFlux. Pick the SW_IN column for it
under the checkbox. Projects saved before the method choice load with *ONEFlux: moving
point only*, the method they ran. Projects saved with constant thresholds labelled by
percentile (`CUT_50`) load as given thresholds. Thresholds with other labels (such as
`CUT_NONE`, or no label) still run as constant thresholds with these labels, and the
page says so.

**Add REF (ONEFlux)** (both modes, off by default) prepares the REF threshold as
ONEFlux selects it. It adds the 40 ONEFlux percentiles (1.25 to 98.75) as extra
scenarios (`CUT_0125`, `CUT_0375`, ...). With given thresholds, the list must also
hold these 40 percentiles. Level 4.1 then gap-fills every scenario with MDS and
selects the REF: the version most similar to all others, by model efficiency. The
REF is added as its own series, `CUT_REF` (or `VUT_REF`). MDS is required. Random
Forest and XGBoost run after the REF selection, on the main scenarios (`CUT_16`,
`CUT_50`, `CUT_84`) and the scenario the REF maps to, not on the other REF versions.
Run MDS with
mode **ONEFlux** for the REF ONEFlux would select. The u\* filter of diive keeps the
first record after a low-u\* period and ONEFlux removes it, so the REF can differ
from ONEFlux's at some time resolutions.

After Level 4.1 with REF, the status line shows the REF: the scenario it maps to,
its percentile and threshold, and the REF per time resolution (half-hourly, daily,
weekly, monthly, yearly). The report panel shows the full selection. **Add to
dataset** of Level 4.1 adds the `CUT_REF` series and its flag with the other
gap-filled series.

**Level 4.1: gap-filling** runs any of Random Forest, XGBoost and MDS on each USTAR
scenario. For MDS, pick the SW_IN, TA and VPD driver columns and the tolerances.
Each driver also has an optional **QC flag** column (default **(none)**), as in the
**MDS gap-filling** tab: with a flag, only records with a measured driver value count
as similar conditions, as in ONEFlux's NEE gap-filling. The flag column must be in the
loaded dataset. **Mode** chooses how the fill is averaged, as in the **MDS
gap-filling** tab (default **diive**). Projects saved before this option load as
**ONEFlux**, the plain mean they were filled with. **Fill long gaps** follows the
mode until you change it: off for **ONEFlux**, on for the other modes. Off, runs of
poorest-quality fills longer than 15 days are set missing again, except for 15 days
next to measured data, as in the ONEFlux FLUXNET product. The REF selection and
Level 4.2 still work on the filled gaps, as in ONEFlux.

**Level 4.2: NEE partitioning** (optional) splits the NEE of each USTAR scenario
into GPP and RECO. Tick **Partition NEE into GPP and RECO**, then pick the
**Method** (nighttime or daytime) and the **Mode** (ONEFlux, REddyProc or diive), as in the
**NEE partitioning** tab. The page shows only the driver columns the chosen variant
needs (measured and gap-filled TA, SW_IN and VPD, VPD in kPa). The nighttime method
and daytime ONEFlux and diive also read the gap-filled NEE of a Level 4.1 method (**Gap-filled
NEE from**, default MDS), which must have run. Level 4.2 needs Level 4.1. With REF
on, it partitions the main scenarios and the REF scenario. A second run with another
method or mode adds its columns (`GPP_NT_OF_CUT_50`, `RECO_DT_RP_CUT_50`, ...) to the
earlier ones. Running Level 4.1 again discards the Level 4.2 results. The plot shows
daily means and cumulative sums of GPP and RECO for one scenario (the REF scenario
when there is one).

**Add GPP / RECO REF (ONEFlux)** selects the REF of GPP and RECO as ONEFlux does. It
is available when the NEE REF is on: **Add REF (ONEFlux)** at Level 3.3 and MDS at
Level 4.1. The run partitions the 40 REF versions and the scenario at percentile 50
again with the same method, mode and drivers, so it takes about 41 times longer
(daytime ONEFlux: minutes per year). It adds `GPP_<variant>_CUT_REF` and
`RECO_<variant>_CUT_REF` (or `VUT_REF`). The status line shows the REF u\* percentile
of each product per time resolution, the report panel the full selection.
**Add to dataset** of Level 4.2 adds the partitioning and REF columns.

> Needs eddy-covariance input with the raw EddyPro columns (FC, USTAR, the `*_TEST`
> flags). The bundled CH-DAV example is a processed product and won't run the chain,
> so load a level-1 EC dataset.

### Review queue

Work through the periods and results of a `diive fluxchain run` result that need a
decision, and write each decision into the decision file of the site. Open it from
**Flux ▸ Review queue**, then click **Open result folder…** and select the result
folder (for example `CH-LAE_fluxchain.diive`).

The list shows the review items of the selected flux. The items with the most
affected records come first. There are four types of items:

- **QCF rejection**: a period in which the quality flag rejects a large share of the
  measured daytime or nighttime records.
- **Long gap**: a long gap in the flux before gap-filling.
- **Budget spread**: a year in which the annual sums of the u\* scenarios and
  gap-filling methods are far apart.
- **No u\* threshold**: a year in which the u\* detection found no threshold.

The thresholds above the list control which items the queue lists. Change them and
click **Find items** to make the queue again. Select an item to see its period in
the plot (shaded) and the suggestion of the queue below the list.

To decide an item:

1. Select **remove** (set the records of the period to missing) or **set_value**
   (set them to the value in **Value**).
2. Change **Start** and **End** if the decision must cover another period. A bare
   date includes the whole day.
3. Type a **Reason**. The reason is required. Type your initials in **Author**.
4. Click **Accept decision**. The decision goes to the end of the decision file,
   and the item shows **decided**.

Click **Skip** to keep an item as it is. The tab does not save skipped items. The
table at the bottom shows the decisions in the file. To remove one, select it and
click **Remove decision**. The tab keeps the comments and the other lines of the
file.

The decision file is the file that the site file names (`decisions` in the
`[input]` table). If the site file names no decision file, click **Choose decision
file…** to select or make one, next to the site file by default. Then click **Name in
site file**: the tab writes `decisions = "..."` into the `[input]` table of the site
file and keeps the other lines. Else the run does not apply the decisions.
The tab does not write the copy of the decision file in the result folder.

The decisions apply on the next run. Click **Re-run from L2** to open the run
viewer and run the chain again. When the run is done, the tab reads the result
folder again and shows the new review items. **Reload** does the same by hand, for
example after a run from the command line.

### Manual decisions (run viewer)

Remove a bad period of the flux or of a driver, and run the chain again, in one window. Open a
result folder with `diive fluxchain view RESULT` or **File ▸ Open run result**.

1. Select a level and click **Decisions** above the plot.
2. Drag with the mouse over the bad period in the time series plot. You can also type the start
   and the end. The panel shows how many records of the input have a value in the period. To
   zoom, use the toolbar below the plot, then switch the zoom tool off again to select a period.
3. For a driver, select it in **Variable**. The plot then shows its input series. For a driver you
   can also use the action `set_value`. For the flux, only `remove` is possible.
4. Type the reason and click **Save decision**. The viewer adds the decision to the decision file
   of the site. If the site file names no decision file, the viewer asks first, then makes
   `decisions.toml` next to the site file.
5. Click **Run again**. Only the levels that need the decision run. After the run, the plot
   compares the new result with the result before.

The plot shades the periods of the saved decisions in amber. To take a decision back, select it in
the table and click **Remove decision**, then **Run again**.

### Site setup (run viewer)

Make a new site, fill in its site file, check it and run it, without a text editor.
The site setup is a page of the run viewer. Open it with `diive fluxchain view` (no
argument, a site file, or a folder without a result). On the result page of the run
viewer, **Site setup** opens the site file of the run.

1. Click **New site**, select a folder, type the site ID and select the input files: the
   fluxes and, if you have them, the meteo files. The site setup writes the site file,
   `decisions.toml` and `README.md`, as `diive fluxchain setup --data` does, and shows
   what is missing. Without input files (**Cancel**), the site file is empty. To change
   a site file that you have, click **Open site file**.
2. **Site**: type the latitude, the longitude and the UTC offset.
3. **Input**: click **Add files** (or **Add pattern** for a glob pattern) and select
   the filetype. The site setup reads the files and shows the records, the period and
   the number of columns. The columns then fill the boxes of the roles. A table shows
   the files in another format, for example meteo data. Double-click a value to change
   it, for example **Timestamp is** (`start`, `middle` or `end`).
4. **Roles**: select the column and the unit of each driver. With **Find the FLUXNET
   names**, a role without a column uses its FLUXNET name (for example `TA_F` or
   `TA_F_1_1_1`). **Found in the input** shows the column that the role uses.
5. **Fluxes**: select a flux or click **Add flux**, then select the preset. The table
   lists the settings by level, with the value in the site file (blue), the value of
   the preset and the default value. Hold the pointer on a row to see what the setting
   does and the value that the run uses. Double-click a value and type a TOML value,
   for example `[0.1]`. An empty value removes the setting. Type in **Filter** to find
   a setting.
6. Click **Check**. The check is the same as `diive fluxchain check` and also works
   before you save. Each problem shows in red next to its value. A problem of a setting
   shows on its row. **Check output** shows the full text of the check.
7. Click **Save**. Only the lines of the changed values change. The comments of the
   site file stay.
8. Select **Run until** and click **Save and run**. The run viewer runs the chain,
   shows its output and then shows the result folder.

### USTAR detection

Detect the friction-velocity (u\*) threshold on its own, without running the whole
chain, useful for exploring thresholds or getting a number for elsewhere. Pick the
**NEE, air-temperature, USTAR and SW_IN** columns (auto-filled from the data) and
a **Method**:

- **ONEFlux: moving point + change point** (default), as used for FLUXNET2015 and
  ICOS. For each calendar year, the moving point method (Papale et al. 2006) and
  the change point method (Barr et al. 2013) each give 100 bootstrap thresholds.
  Both sets are pooled.
- **ONEFlux: moving point only** or **ONEFlux: change point only**: the same with
  one of the two methods.
- **REddyProc**: the moving point variant of REddyProc 1.3.4 (Wutzler et al. 2018).
  Its seasons can cross the year boundary. It draws 200 bootstrap thresholds per
  year.

**Bootstrap over years** (ticked by default) reports, at the chosen percentiles:

- **VUT**: one threshold per year. The ONEFlux methods pool the thresholds of the
  year and of the years before and after it, as ONEFlux does. REddyProc uses the
  thresholds of the year only.
- **CUT**: one constant threshold from the thresholds of all years. ONEFlux itself
  reports a CUT only for 3 or more years, and the tab says so for shorter records.

Leave **Iterations** at *Default* for the reference value of the method (100 for
ONEFlux, 200 for REddyProc). Leave **Percentiles** empty for the default of the
method (16, 50, 84 for ONEFlux, 5, 50, 95 for REddyProc). The last table column lists, per year, how
many bootstrap thresholds each method gave. A method that gave none for a year is
marked *none*, and the status line and the row tooltip say why (for example, the
change point method needs enough valid nighttime records).

Untick **Bootstrap over years** for a quick **single detection** with the ONEFlux
moving point method, giving a threshold per season plus the annual value (the
maximum across seasons). It exists for the moving point methods only. With *change
point only* or *REddyProc* the bootstrap stays on. The **Stratification** box (TA and
USTAR classes, forward-mode order) applies to the moving point method only.

Results appear as a table on the left and a plot on the right. Projects saved before
the method choice load with *ONEFlux: moving point only*, the method they ran.

### Time lag analysis

Find the **optimal time lag for each gas** in raw eddy-covariance data. The gas
analyser sits downstream of the sonic anemometer, so each gas signal arrives a
fraction of a second after the wind. This tab builds a histogram of the measured
lags for a gas, detects the **peak** lag and the
**range** around it (where the smoothed histogram stands above its background), and
formats an
**EddyPro-ready search window** to use as the covariance-maximisation window for
that gas. An explanation is shown above the plot, and a four-panel figure is drawn
on the right with a results readout below it.

- Pick the **time lag** column: the lag in seconds that covariance maximisation
  found in each averaging period, for example from a first EddyPro run with a wide
  search window. Any numeric column can be picked. Lag columns of the EddyPro
  FLUXNET output (`*_TLAG_ACTUAL`, e.g. `CO2_TLAG_ACTUAL`) are listed first and
  preselected. Without one, nothing is preselected.
- **Parameters:** fringe bins to ignore (edge bins accumulate non-physical lags),
  the reference acceptable lag **window min/max** (s), histogram start and end bins,
  the **peak range share** (the range ends where the smoothed histogram falls to this
  share of the peak height above the background; lower gives a wider range), the
  **smoothing** width in seconds, and a zoom margin around the peak.
- **Analyze & plot** runs it. The figure marks the peak (black), the detected range
  (teal), the EddyPro window expanded by one 0.05 s step (orange), and your
  reference window (purple).

> Needs one time lag per averaging period, in seconds. If the active dataset has no
> lag column, click **Load example TLAG data** to load a bundled dataset locally so
> you can try the feature.

### Flux footprint

The footprint of one set of conditions after Kljun et al. (2015): where the measured
flux comes from. In the default mode, *Single record*, the tab needs no loaded data. Type
in the values and the map and the profile update as soon as a value changes. For the
footprint climatology of the loaded data, see [Climatology from data](#climatologyfromdata).

- **Measurement and surface:** the measurement height **zm** above the displacement
  height (z - d), and the roughness, either as the **roughness length z0** or as the
  **mean wind speed** at zm (pick one under *Roughness from*). **Allow roughness
  sublayer** also calculates the footprint when zm lies in the roughness sublayer
  (zm below 12.5 z0), where the model gives only a rough estimate.
- **Atmosphere:** the **boundary-layer height h**, the **Obukhov length L** (negative
  unstable, positive stable, a large value near-neutral), **sigma_v** (standard
  deviation of the lateral wind) and **u\***. **Estimate h from u\*, L and latitude**
  fills in h under stable conditions (L > 0) with the formula of Nieuwstadt (1981),
  Eq. B1 of Kljun et al. (2015), and locks the h box. The latitude starts at the site
  of **Settings ▸ Project settings**. Under unstable conditions (L < 0) h stays as you
  enter it: the convective boundary layer grows during the day with the heat flux, so
  one record cannot give its height. A note below the box says which case applies.
  Untick the box, or change to L < 0, and your own h comes back. For time series,
  `dv.flux.boundary_layer_height` estimates h in both cases.
- **Wind direction:** with *Rotate into the wind direction* the map shows east and
  north of the tower. Without it, the map shows the distance upwind and across the wind.
- **Source areas and grid:** the contour lines in % (at most 90), the source area
  that is **highlighted** and reported, the **grid size** (finer is slower) and
  whether the grid is **cropped** to the largest contour.
- **Display:** the profile and cumulative panels, the range rings and the contour
  labels.

The band above the plot shows the distance of the footprint **peak**, how far the
highlighted contour reaches, the upwind distance within which the crosswind-integrated
footprint reaches that share, and **zm / L**. Values outside the model's range (for
example zm / L at -15.5 or below, or u\* at 0.1 m s⁻¹ or below) show a message
instead of a map. **Copy Python** copies the matching `dv.flux.ffp_footprint` call
and its plot. Please cite Kljun et al. (2015) when you use the footprint.

#### Climatology from data

Set **Mode** to *Climatology from data* for the mean footprint of many records of the
loaded dataset (`dv.flux.ffp_climatology_from_data`, which runs
`dv.flux.ffp_climatology`). A variable list appears on the left, and the typed-in
atmosphere and wind direction give way to these groups:

- **Data columns:** u\*, the Obukhov length L, sigma_v, the wind direction and, with
  *Roughness from* set to the mean wind speed, the wind speed column. With the roughness
  length, z0 is one value for all records. The tab picks the columns of EddyPro and
  FLUXNET output by name (`USTAR`, `MO_LENGTH`, `V_SIGMA`, `WD`, `WS` or `u*`, `L`,
  `v_var`, `wind_dir`, `wind_speed`). Pick or drag another variable onto a field to
  change it. If the column holds the variance of the lateral wind (EddyPro's `v_var`),
  tick **sigma_v is the variance**, and the tab takes its square root.
- **Boundary-layer height:** a **constant** for all records, a **column** of measured or
  modelled heights, or **estimated from data** with `dv.flux.boundary_layer_height`
  (Appendix B of Kljun et al. 2015). The estimate needs the sensible heat flux and the
  air temperature in °C, optionally the air pressure in kPa (otherwise 101.325 kPa),
  and **gamma**, the gradient of potential temperature above the boundary layer. A
  smaller gamma gives a higher convective boundary layer. After a run, **Add BLH to
  dataset** adds the estimated heights of the date range as the column `BLH`.
- **Records:** the first and the last day, and which records to use: all, daytime or
  nighttime (potential radiation above 0 or not), unstable (L < 0) or stable (L > 0).
  The estimate of h and the daytime and nighttime records need the site latitude,
  longitude and UTC offset from **Settings ▸ Project settings**. The group shows them.
  Data without timestamps have no date range: the days are greyed out and all records
  are used.
- **Domain:** a square around the tower. By default its half-width is 100 times zm.
  Untick the box to enter it. **Cells per side** sets the resolution (the run time grows
  with its square), **Processes** the number of worker processes.

Press **Calculate climatology** to run it. The calculation runs in the background, and
a new click replaces a running calculation. For one month of half-hourly data it took
about 2.5 s on all cores with 400 cells per side. The band above the map shows how many
records went into the climatology, how many were **skipped** (missing input or input
outside the model's range, for example u\* at 0.1 m s⁻¹ or below), the distance of the
peak and how far the highlighted contour reaches. When no record is valid, the message
names the most common reason. A contour that reaches the edge of the domain, or is too
small for its cells, is not drawn and the status line names it: make the domain larger,
or the cells smaller. The display options and **Highlight** redraw the map without a new
run. Other changes wait for the next **Calculate**, and the status line says so, also
for changes made while the calculation ran. After loading other data (another file or
date range), **Add BLH to dataset** stays off until the next **Calculate**. **Copy
Python** copies the whole calculation as a script: one call of
`dv.flux.ffp_climatology_from_data` with the date range, the h estimate and the record
filter, and the plot.

### NEE partitioning

Split measured net ecosystem exchange (NEE) into its two component fluxes, **gross
primary production (GPP)** and **ecosystem respiration (RECO)**. Open it from
**Flux ▸ NEE partitioning**. One tab covers four faithful method ports, chosen with
two switches at the top of the settings column:

- **Method** picks the algorithm. **Nighttime** (Reichstein et al. 2005) reads
  respiration straight from nighttime NEE, when photosynthesis is switched off, fits
  its temperature response, extends that response into the daytime and recovers GPP
  as the rest. **Daytime** (Lasslop et al. 2010) fits a light-response curve to
  daytime NEE and gets GPP and RECO from the same fit, so it also uses VPD and
  radiation.
- **Mode** picks the implementation. **diive (ONEFlux + fixes, default)** is ONEFlux
  with diive's fixes of ONEFlux behaviour. **ONEFlux (ICOS)** is the processing used by
  ICOS and FLUXNET2015, bit for bit. **REddyProc** is the R package of the same name.
  Projects saved before the diive mode reopen with ONEFlux.
  So far there is one: the daytime method gives a GPP of 0 instead of a missing value
  on night records where ONEFlux divides 0 by 0. All other values equal ONEFlux, and
  the nighttime method gives the ONEFlux numbers.

Each combination writes its own column suffix:

| Method | Mode | Columns end in |
|---|---|---|
| Nighttime | ONEFlux | `_NT_OF` (per calendar year) |
| Nighttime | REddyProc | `_NT_RP` (`sMRFluxPartition`, one temperature sensitivity for the whole record) |
| Daytime | ONEFlux | `_DT_OF` (`flux_part_gl2010`) |
| Daytime | REddyProc | `_DT_RP` (`partitionNEEGL`) |
| Nighttime | diive | `_NT_DV` (the ONEFlux numbers) |
| Daytime | diive | `_DT_DV` (ONEFlux, GPP 0 instead of missing where ONEFlux divides 0 by 0) |

Running more than one and comparing is a common sanity check. Because each writes
its own columns, all of them can sit in the dataset side by side.

A note on signs: NEE is negative when the ecosystem takes up carbon. GPP and RECO come
back as positive fluxes, related by NEE = RECO - GPP.

Pick the **input columns** (auto-filled from the data, with a green ✓ / red ✗ marker
showing whether the chosen column exists). The tab shows only the inputs the chosen
method and mode need. A column you picked stays picked when you switch away and back.

| Method / Mode | Inputs besides measured NEE | Site location |
|---|---|---|
| Nighttime / ONEFlux | measured TA and SW_IN, gap-filled NEE and TA | latitude |
| Nighttime / REddyProc | measured TA and SW_IN, gap-filled NEE and TA | latitude, longitude, UTC offset |
| Daytime / ONEFlux | measured TA and SW_IN, gap-filled TA, SW_IN and VPD, optional gap-filled NEE | none |
| Daytime / REddyProc | gap-filled TA, SW_IN and VPD, optional NEE SD | latitude, longitude, UTC offset |

Daytime / ONEFlux splits day and night on the measured radiation, so it needs no site
location. Its optional **NEE (gap-filled)** matters only for windows without any
measured nighttime NEE (for example under the midnight sun): ONEFlux then starts from the
gap-filled NEE of the year's first record, and with this input diive does the same.
Left as *(none)*, those windows are not fitted and a console warning lists them. For Daytime /
REddyProc, leave **NEE SD** as *(none)* to use the method's default uncertainty.

The **site coordinates** (latitude, and for the variants that need it, longitude)
default from **Settings ▸ Project settings**. The UTC offset is always the project's,
shown read-only. The site has to be filled in there first: a variant that needs the
site location **refuses to run** while Project settings is empty, and says why in the
status line. Left to their defaults, latitude and longitude read 0 / 0 and the UTC
offset shows **not set**, so the run would partition at latitude 0, longitude 0 on UTC
and return plausible-looking GPP and RECO for the wrong place. For the daytime method,
the **VPD is in kPa** toggle says whether your VPD column is in kPa (the diive
convention, default) or hPa.

Click **Run partitioning**. It runs in the background, and the daytime method can take
a while, roughly tens of seconds per year. The preview shows daily-mean NEE, GPP, and
RECO over time plus their cumulative sums. **Add results to dataset** appends all of
the variant's output columns (GPP, RECO, and the fitted parameters) to your variables.
**Copy Python** copies a `dv.flux.partition_nee(...)` call with the same `method=`
and `mode=`.

Projects saved with the earlier per-variant tabs (for example **Daytime partitioning
(REddyProc)**) open in this tab, with Method, Mode and the saved column picks set to
match. The old **Daytime partitioning (ONEFlux)** tab had no gap-filled NEE input, so
it opens with **NEE (gap-filled, optional)** set to *(none)* and gives the same results
as before.

> The bundled CH-DAV example already has measured and gap-filled NEE, air
> temperature, VPD, and radiation columns, so you can try this tab on it right away.

### Random uncertainty (PAS20)

Estimate the **random measurement uncertainty** of a flux — the ±1σ scatter you'd
expect from repeating the same half-hour under the same conditions. This is the
hierarchical 4-method approach of Pastorello et al. (2020), a faithful port of the
ONEFlux `randunc` reference. It is separate from the gap-filling (model) uncertainty.

Pick the **input columns** (auto-filled, with a green ✓ / red ✗ availability marker):
the *measured* flux, the *gap-filled* flux (used for the cumulative propagation), and
the three meteorological similarity drivers — **air temperature (TA)**, **VPD** and
**shortwave-in radiation (SW_IN)**. The **VPD is in kPa** toggle says whether your VPD
column is in kPa (the diive convention, default) or hPa.

Every record is assigned an uncertainty by the first of four methods that succeeds
(each is more permissive than the last, so no record is left without an estimate):

1. **Method 1 — direct standard deviation (ONEFlux).** For a record with a *measured*
   flux, look at all other measured fluxes in a sliding **±7-day, ±1-hour** window
   (same time of day) that occurred under *similar meteorological conditions* — the
   same similarity test as MDS gap-filling: TA within ±2.5 °C, VPD within ±5 hPa, and
   SW_IN within a radiation-dependent band (±20–50 W m⁻²). If **more than 5** such
   fluxes exist, the uncertainty is their standard deviation. This is the only method
   that measures uncertainty directly; methods 2–4 reuse these values.
2. **Method 2 — median of similar fluxes (ONEFlux).** For records method 1 couldn't
   do (gap-filled half-hours, or measured ones with too few similar fluxes), take the
   **median of the method-1 uncertainties** of fluxes of *similar magnitude* (within
   ±20 %, but at least ±2 µmol CO₂ m⁻² s⁻¹) in a **±14-day** window.
3. **Method 3 — median over the whole record (diive extension).** Like method 2 but
   with **no time window** — the median of method-1 uncertainties of all
   similar-magnitude fluxes across the entire record. Fills the few records method 2
   still couldn't.
4. **Method 4 — nearest fluxes (diive extension).** A last resort with no similarity
   restriction: sort all records by flux magnitude and take the **median uncertainty
   of the ~10 closest** in magnitude. Methods 3 and 4 are diive additions (ONEFlux
   leaves these records undefined) so that every record gets an estimate.

Click **Run uncertainty** (it runs in the background, with a progress bar over the
four methods). The hero band reports the **mean / median** per-record uncertainty,
the number of records covered, and the final **cumulative ±σ**. The preview shows
three panels:

- **top** — the flux with its ±σ band (daily means);
- **bottom left** — the cumulative flux with its propagated uncertainty bounds.
  Random errors are assumed independent, so the cumulative uncertainty is their
  quadrature sum (√Σσ²) — it grows much more slowly than the flux itself;
- **bottom right** — uncertainty vs. flux magnitude, the classic Hollinger &
  Richardson (2005) scaling (uncertainty rises with |flux|). This panel shows
  **method-1 records only** (the directly-measured uncertainties); the method 2–4
  fallbacks are medians of repeated values and would otherwise paint as misleading
  horizontal streaks.

**Add result to dataset** appends a single `{flux}_RANDUNC` column (the per-record
±σ). The status line and the **Method 1/2/3/4 records** counts tell you how much of
the record each method covered — a high method-1 share means most uncertainties are
directly measured rather than inferred.

> Tolerances and window sizes follow the ONEFlux reference and are not adjustable.
> The cumulative panel and the `{flux}_RANDUNC` column are also available from the
> library via `dv.flux.RandomUncertaintyPAS20`.

### Joint uncertainty (PAS20)

Combine the **random measurement uncertainty** (above) with the **filtering
uncertainty** — the spread you get from the different USTAR-threshold scenarios — into
one *joint* uncertainty per record. This is the ONEFlux `compute_join` calculation
(Pastorello et al. 2020): the two error sources are added in quadrature,

```
JOINTUNC = √( RANDUNC² + ((scenario_upper − scenario_lower) / divisor)² )
```

so the joint uncertainty is always at least as large as the random part alone. Run the
**Random uncertainty (PAS20)** tab first to produce the `{flux}_RANDUNC` column this
tab needs.

Set the **Scenario percentiles** — this picks both the divisor and which scenario
columns are auto-selected:

- **NEE — USTAR scenarios (16th / 84th ÷ 2).** For NEE, the lower/upper scenarios are
  the 16th and 84th USTAR-threshold percentile fluxes (e.g. `NEE_CUT_16` / `NEE_CUT_84`).
  These bracket ±1σ, so their range is divided by **2**.
- **Energy flux LE/H (25th / 75th ÷ IQR 1.349).** For the energy fluxes, the scenarios
  are the 25th/75th energy-balance-correction percentiles — the interquartile range,
  which is **1.349** standard deviations wide.

Then pick the **input columns** (auto-filled, with ✓ / ✗ availability markers): the
random-uncertainty column, the lower and upper scenario fluxes (biased to match the
random-uncertainty column's flux), and the gap-filled flux (the central line the band
brackets). Click **Run joint uncertainty**. The hero band reports the **mean joint**
uncertainty alongside its **random** and **scenario** components and the final
**cumulative ±σ**. The preview shows three panels:

- **top** — the flux with its ±σ joint band (daily means);
- **bottom left** — the **component decomposition**: the random, scenario and joint
  uncertainties side by side, so you can see which source dominates;
- **bottom right** — the cumulative flux with its propagated joint bounds. The random
  part is independent (quadrature, √Σσ²) while the scenario (threshold) choice is
  *fully correlated* across the record — the same threshold applies to every half-hour
  — so its cumulative term is the running spread of the cumulative scenario sums; the
  two are then combined in quadrature.

**Add result to dataset** appends a single `{flux}_JOINTUNC` column.

> The same calculation is available from the library via
> `dv.flux.JointUncertaintyPAS20`.

---

## Gap-filling

### XGBoost gap-filling

Fill the gaps in one variable with an **XGBoost** model (gradient-boosted trees),
trained on other variables you pick as predictors. This tab does gap-filling only:
it has **no feature-engineering options**. If you want engineered predictors (lags,
rolling means, and so on), build them first in **Variables ▸ Feature engineering**, then
select them here.

The tab has two sub-tabs: **Model** (set up and run the gap-filling, see the
performance band, heatmaps and SHAP table) and **Results** (a fuller dashboard of
tables and plots, filled in after a run). The **Copy Python** button sits in the
title bar; **Run gap-filling** and **Add results to dataset** sit next to the
sub-tab pills.

Set up the run on the **Model** sub-tab, with **three variable lists** on the left:

1. **Target** (far left). **Click** a variable to make it the **target** (the one
   whose gaps get filled). The chosen target is highlighted and shown as *Target:* at
   the bottom.
2. **Available features** (middle). **Click** a variable to use it as a model
   predictor (it moves to the right). The target is automatically excluded here.
3. **Selected features** (right). Your chosen predictors; **click** one to drop it
   back.

The **settings** column holds the model controls (hover any field for a tooltip):

- **n_estimators / max_depth / learning_rate.** Model size and learning speed.
- **early_stopping.** Stop adding trees once the validation score stalls (0 is off).
- **test_size.** Fraction of complete records held out to score the model honestly.
- **random_state.** The reproducibility seed; spin it down to **none** to let
  XGBoost reseed every run (results then drift), or leave a fixed number (default 42)
  for repeatable results.
- **Negatives.** Keep predicted negative values (fluxes like NEE can be negative) or
  clip / NaN them for variables that can't be negative (VPD, SW_IN).
- **Reduce features (SHAP importance).** Optionally drop weak predictors before the
  final model; the **threshold factor** sets how strict that is.

Click **Run gap-filling** (it runs in the background). When it finishes:

- A **performance band** across the top shows the model's **held-out test** scores
  (R², RMSE, MAE, MAPE, MAXE) plus how many gaps were filled, how many of those used
  the **fallback** model, and how many features were used. The green **HELD-OUT
  TEST** chip is a reminder that these scores are measured on data the model didn't
  train on. **Fallback** fills happen when a predictor is missing at a gap, so the
  model falls back to time-of-year/-day only; a high fallback count means those fills
  are weak.
- Two **heatmaps** compare the **observed** series (with its gaps) against the
  **gap-filled** result, on a shared colour scale.
- On the right, a **SHAP feature importance** table ranks how much each predictor
  drove the model (over all complete observations). Each row shows the variable, its
  mean |SHAP| value, and a small bar for its relative magnitude.

Open the **Results** sub-tab for a fuller report of the same run:

- A top row of tables: **Model performance** (held-out-test vs in-sample scores
  across R²/RMSE/MAE/MedAE/MAPE/MAXE/MSE), **Configuration** (the exact settings, for
  reproducibility), **Feature reduction** (only if you enabled it; each feature's
  importance vs. the random-baseline threshold, with kept features in green, dropped
  in grey, and an ⓘ button explaining the threshold equation), and **Gap-fill
  quality** (the observed / model-filled / fallback-filled breakdown + coverage).
- A row of plots: **predicted vs. observed** (with a 1:1 line), the **SHAP
  importance** bar chart, the gap-filled **diel cycle** by month, and the **cumulative
  sum**. Hover any table value for an explanation.

**Copy Python** (top bar) puts a runnable diive script for the current
target/features/settings on the clipboard, so a point-and-click run stays
scriptable. **Add results to dataset** appends the gap-filled series (`{target}_gfXG`)
and its fill flag to your variables, where they can be plotted or saved like any
other column.

> The bundled CH-DAV example has continuous flux and meteo columns, so you can try
> this right away, for example target `NEE_CUT_REF_orig` with `Tair_f`, `VPD_f`,
> `Rg_f` as features.

**How the held-out test score is computed (and why the split is random).** The model
is scored on a **held-out test set**. By default, a random **25%** of the *complete*
records (rows where the target is observed and every feature is present) is set aside
and not used for training; the reported scores measure how well the model predicts
those withheld values. The split is **random**, so the test records are distributed
across the whole record rather than taken from one contiguous period.

This is an intentional choice and is appropriate for gap-filling. Each gap is filled
from the **predictor values at its own timestamp**, and gaps are interspersed with
observed data, so the training set spans the same period and conditions as the gaps.
A random hold-out approximates this situation (predicting individual missing records
from their drivers, with training data covering the same period), so the resulting
scores give a representative estimate of gap-filling performance.

A **block or temporal split** (withholding a contiguous month or year) addresses a
different question: how well the model transfers to a period it has not seen. That is
relevant for forecasting, or for assessing **drift** between years, but it is not the
gap-filling task, in which training always covers the same conditions as the
interspersed gaps. It would also conflate fill accuracy with changes in the
driver-target relationship between periods.

### Random Forest gap-filling

Fill the gaps in one variable with a **Random Forest** model, trained on the
predictors you pick. The tab works **exactly like the XGBoost gap-filling tab**
above (the same Model/Results sub-tabs, target/feature lists, performance band,
heatmaps, SHAP table, and Results dashboard); only the model controls differ:
n_estimators, max_depth (**none** = grow trees fully), min_samples_split,
min_samples_leaf, max_features (`all` / `sqrt` / `log2`), test size, random seed,
n_jobs and negative-value handling. **Add results to dataset** appends the
gap-filled series (`{target}_gfRF`) and its fill flag. Use this when you want a
less tuning-sensitive alternative to XGBoost.

### MDS gap-filling

Fill the gaps in one variable with **marginal distribution sampling (MDS)**, the
FLUXNET look-up-table method. Unlike XGBoost and Random Forest, MDS is **not a
trained regressor**: it has no SHAP importances, no held-out test split, and no
feature reduction. Instead it fills each gap from records with **similar
meteorological conditions** using three fixed drivers: shortwave-in radiation, air
temperature, and VPD. **Mode** sets the fill rules and how a fill is averaged.
**diive (Vekuri 2023 mean)**, the default, follows the rules of ONEFlux's `gf_mds` tool
and fills daytime gaps in the SWIN look-ups with the symmetric mean of Vekuri et al.
(2023): the mean of the similar records with less SWIN and the mean of those with more
SWIN are averaged, which removes a bias when they are spread unevenly.
**ONEFlux (bit for bit)** uses the plain mean and gives the same values as `gf_mds`.
**REddyProc** uses the plain mean with REddyProc's windows, as its `sMDSGapFill` does,
and leaves gaps longer than 60 days unfilled. Projects saved with the old
**Symmetric mean** box load as diive if it was ticked and as ONEFlux if not.

Pick a **target** (flux) on the left and the **three driver columns** (SWIN / TA /
VPD combos, auto-seeded by name with ✓ / ✗ markers; gap-filled `_f` versions are
preferred). Set the **similarity tolerances** (SWIN low/high, TA in °C, VPD in kPa)
and the minimum number of similar records to average. Driver units matter: TA must be
in °C and VPD in kPa. For VPD in hPa, untick **VPD driver is in kPa**; the VPD
tolerance is then converted to hPa. diive does not check the units. The tab only warns
when the VPD column name contains `hPa` or `kPa` and does not match the box. In all
other cases a column in the wrong unit produces a wrong fill with no warning.

**Driver QC flags (optional)** gives each driver a flag column: 0 = measured, above 0 =
gap-filled, for example `FLAG_TA_gfXG_ISFILLED` from a diive gap-filling tab or FLUXNET
`TA_F_QC`. Use it with the gap-filled driver. The record being filled then still uses
its own driver value, gap-filled or not, but only records with a measured driver value
(flag 0, or no flag) count as similar conditions. This is how ONEFlux gap-fills NEE.
It changes the SWIN/TA/VPD look-up, not the mean diurnal cycle. Each combo lists the
chosen driver's flag columns first; the default **(none)** gives the same fill as
before. For a separate measured column, first make a flag column that is 1 where the
measured value is missing.

A **progress bar** tracks the quality levels as the fill runs (higher level = looser
meteorological match). The **Results** sub-tab shows the configuration, the scores
(in **diive** mode each record is left out of its own prediction, in the other modes
it stays in its own sample), a **per-quality-level breakdown** table and bar plot, a
predicted-vs-observed scatter, the cumulative sum, and a colour-by-quality time series. The fill flag
(`FLAG_{var}_gfMDS_ISFILLED`) is 0 for observed; for a filled gap it is the method
times 1000 plus the window in days (method 1 = all three drivers, 2 = SWIN only,
3 = diurnal cycle), so `1014` means "all drivers, 14-day window". **Add results to dataset** appends the gap-filled series and its
flag; **Copy Python** copies a reproducible script.

---

## Database

*Found under **File ▸ Database**.* Read measurement data straight from an
**InfluxDB** time-series database, screen high-resolution meteo, resample it, and
merge it into your dataset. The database tabs are for internal use: the menu only
appears in an installation with the optional `db` extra or in an internal build of
the Windows app. The header shows a
green **Connected** pill once a connection is live.

> **Timezone — important.** The database always stores timestamps in **UTC**, but
> you normally work in your station's local time (e.g. **UTC+1**, CET). The
> download converts UTC to the **UTC offset from Project settings**, the same offset
> every other tab uses, so downloaded data line up with your dataset. If no offset is
> set there, the field shows **not set** with a red **!** and the download uses
> UTC+00:00: set the offset in **Settings ▸ Project settings** first.

### Database connection

Point diive at an InfluxDB and test the connection.

- **Config directory.** Pick the configuration folder (the connection's
  `url` / `org` / `token` live in its `<dir>_secret` sibling). A saved project
  keeps the **directory path, never the token**. Without a project, the field starts empty.
- **Connect** verifies the server is reachable and fills in the resolved
  URL / org. Once connected, the explorer and the screening tab can use it.

### Database explorer

Browse what's in the database and pull data out.

- **Drill down** through the columns: **bucket → data version → measurements →
  fields**. Selecting a field shows a **field overview** — every database tag it
  carries (units, gain, offset, …) plus the **first and last record** timestamps.
- **Download & plot.** Pick a **start / end** range (in the project's UTC offset,
  see the timezone note above; a line under the controls always tells you the
  active timezone), then **Download & plot**. **Match dataset time range** sets the range
  so the result lines up with your working dataset (accounting for the
  end-of-period ↔ middle-of-period convention). High-resolution downloads run in
  chunks with a **progress bar and a plot that fills in** as data arrive, and the
  status reports **how long it took**.
- **Send to Meteo screening →** hands the downloaded field (with its tags) to the
  Meteo screening tab. A download is reused, not repeated, if you do both.

### Meteo screening (database)

The **full screening experience of the Stepwise screening tab** (outlier-test
cards, corrections, QCF, the live preview — see
[Stepwise screening](#stepwisescreening)) applied to a high-resolution field from
the database, **plus a Resample step**. Here **Copy Python** copies a
`StepwiseMeteoScreeningDb` script that downloads the field, screens it, applies
the corrections and resamples it.

- Receive a field from the explorer, screen it exactly as you would any variable
  (chain outlier tests, apply corrections, check the QCF). Downloads that mix time
  resolutions (e.g. 10-minute and 1-minute records in one field) are supported:
  all records are kept.
- **Window sizes are record counts.** The Hampel default of 624 records is 13 days
  only at 30-minute resolution. On 10-minute data 13 days are 1872 records, on
  1-minute data 18720. Day/night separation is on by default for a new Hampel
  step when the site coordinates are set, and off for the other tests.
- **Set to value takes END timestamps**, in the timezone of the download. The
  plot shows each record at its middle: the 10-minute record ending 10:10 is
  drawn at 10:05, so type 10:10. A date that matches no record changes nothing,
  and the status line says so after **Run corrections**.
- **Status warnings.** Latitude and longitude come from **Settings ▸ Project
  settings** and apply to the next run; results computed with old values are
  cleared. The run uses the UTC offset the field was downloaded in, because its
  timestamps are in that offset. The status line warns when the UTC offset is
  **not set** (UTC+00:00 is used), and when the offset was **changed after the
  download**: send the field again from the Database explorer to use the new
  offset. The warning goes once the offset is set back.
- **Resample** (extra inspector page). The target resolution **defaults to your
  working dataset's resolution**, detected automatically (30 minutes if it cannot
  be detected); the info line shows the
  source vs. target resolution and whether resampling is needed. **If the data are
  already at the target resolution, no resampling is done** (so already-30MIN data
  merge straight through). **Min. records (frac)** (default 0.9) is the fraction
  of each target period the kept records must cover, else the value is missing.
  For a mean the minimum is rounded down to whole records, and if that leaves
  fewer than three, one record is enough: 10-minute data resampled to 30 minutes
  need one record per half-hour. A typed resolution applies once you stop typing.
- **Add resampled to dataset** appends the screened, resampled column. It is
  enabled after a run, also after **Run outliers** without an active step: a
  variable that looks fine and needs no outlier removal is screened too. Its
  timestamps are converted to your dataset's **middle-of-period** convention so it
  aligns on merge, it is **renamed with a suffix** if the name already exists, and
  it is **refused with an explanation** if its time range doesn't overlap your
  dataset, if it is finer than your dataset (e.g. 10 minutes on 30-minute data)
  or if its timestamps miss your dataset's grid (e.g. 1 hour on 30-minute data).
  Resample to your dataset's resolution then. A coarser result on the grid
  (e.g. 30 minutes on 10-minute data) is added, and the status line says that
  only one record in three holds a value. It also says how many records lie
  outside your dataset's range. The new column's history records the database origin and **all its
  tags** (and the timezone it was downloaded in). Its data-version tag is the
  processed version (`meteoscreening_diive`), not the download's.
- **Copy Python** also works with corrections alone. The script uses the same
  coordinates and UTC offset as the run: the offset the field was downloaded in,
  which is also the offset of its start and stop dates.

---

## Settings

### Project settings

Settings for the current project:

- **Your name.** The project author.
- **Description.** Free-text notes about the project: purpose, data source,
  processing decisions, and anything else worth recording.
- **Site details.** The measurement site's name, latitude, longitude, elevation, and
  UTC offset.

All timestamps of the dataset must be in this UTC offset. Which offset you use does
not matter, for example UTC+01:00 or UTC+02:00, but it must not change within the
dataset. Convert data whose clock switches between winter and summer time to one
offset before you load them.

Fill in and click **Save project settings**. The site coordinates and UTC offset are reused wherever diive
needs them (the Hampel tab's daytime/nighttime split, the flux chain, and so on), so
you don't retype them per tool. The **UTC offset is set only here**: every tab and
the database download show it read-only. Where it is needed but not set, the tab
shows **not set** with a red **!**, and its tooltip says to set it here first. Everything here is **remembered between sessions**
and **saved with the project**, so it travels inside a `.diive` folder.

**Notes wall.** The right side of the tab is a pinboard of **sticky notes** for
free-form reminders. **+ Add note** drops a card you can type a **bold title** and
body into; **drag** it by its top bar to arrange it, drag the bottom-right corner to
**resize** it, click **●** to **recolour** it (sticky-note palette or a custom
colour), and **✕** to remove it. The notes save automatically with the project (and
between sessions), so they travel inside the `.diive` folder.

### Appearance

Customise the **Studio** look (the GUI's single design: near-white surfaces,
pill-shaped tabs, a slim header with drop-down menus) with a **live preview**, so
colours update across the whole app as you change them:

- pill colours, interface colours (hover, accent, list background, input fields,
  border, selection) and time-series line colours.
- the **colormap of the preview heatmaps** (combine variables, derived variables,
  flux chain, gap-filling, screening). The Plot-menu heatmaps keep their own
  colormap setting, and a heatmap already drawn changes at its next redraw.
- the variable-list **width** (applies to every tab).
- **Reset to defaults** to undo.

---

## Log

Mirrors diive's console output (file loading, feature engineering progress, and so
on) in colour. **Save…** writes the log to a text file; **Clear** empties it.

---

## Tips

- **Editable fields are tinted** (light grey) so you can see at a glance what you can
  change; **hover over a setting** for a tooltip describing what it does.
- **Hover over any plot** to see the value under the cursor in a small box. On line
  plots it snaps to the nearest data point (with a marker); on heatmaps it shows the
  cell's date, time, and value. Untick **Hover values** (bottom-right, next to the
  plot toolbar) to switch it off.
- Your appearance settings, site details, window size and position, last-used
  filetype, variable tags and notes, and most-recent project are **remembered**
  between sessions.
- The window opens **filling your screen's work area** to make the most of it (the
  taskbar stays visible). On a narrow window, menus that don't fit fold into a
  **More ⌄** dropdown so their labels stay readable.
- A short loading cue appears on a variable while its plot is being drawn.
- Stuck, or something looks off? Check the **Log** tab for messages.

---

*Part of the diive library: https://github.com/holukas/diive*
