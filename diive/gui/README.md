# diive desktop GUI

> Using the app? See the **[user manual](MANUAL.md)**. This file is the developer
> map (architecture, gotchas).
>
> **User manual:** `MANUAL.md` is the source of truth. `build_manual.py` renders it
> to the styled `MANUAL.html` that **Help ▸ User manual** opens (and the packaged
> exe bundles). `MANUAL.html` is git-ignored (`*.html`) — a generated artifact, never
> hand-edited. **Help ▸ User manual** auto-rebuilds it from `MANUAL.md` on demand when
> it's missing or stale (so running from source always opens fresh HTML, not the
> GitHub Markdown fallback). For a manual/CI rebuild: `uv run python -m diive.gui.build_manual`.
> (`build_gui.ps1` runs it so the packaged exe bundles a current HTML.)

PySide6 desktop application for diive. Optional dependency — install and launch with:

```bash
uv sync --extra gui      # or: pip install 'diive[gui]'
diive-gui                # or: uv run diive-gui
```

To ship the GUI as a **standalone Windows app** (no Python/uv for end users), see
[`packaging/README.md`](../../packaging/README.md) — a PyInstaller one-folder build.

## Architecture

| File | Role |
|---|---|
| `theme.py` | **Central appearance config** — `ThemeManager` (`manager`): editable colour tokens, pill colours/labels, time-series palette, stylesheet; emits `changed`; `as_dict`/`load_dict` for persistence |
| `config.py` | Persist preferences (theme, site, window geometry, last filetype, **variable user-tags**, last project dir) as JSON in the user config dir |
| `widgets/save_project_dialog.py` | `SaveProjectDialog` — project name + location for **File ▸ Save project as…** (writes a `<name>.diive` folder via the library's `save_project`) |
| `metadata_store.py` | **App-wide variable metadata** — `MetadataManager` (`manager`): wraps the library `MetadataStore` (tags + provenance), emits `changed`; edited via `add_user_tag`/`toggle_user_tag`. Also relays variable-list right-click actions app-wide: `editRequested` / `renameRequested` / `deleteRequested` (+ `request_*`) |
| `site.py` | **Project settings store** — `SiteManager` (`manager`): author, description, site coords/UTC offset, and the **notes wall** cards (`notes`); `as_dict`/`load_dict` so it travels with the project + GUI prefs |
| `widgets/project_offset.py` | `ProjectUtcOffset` — the one UTC offset in the GUI: an inactive field showing the Project settings offset, or `not set` with a red `!` (tooltip: set it in Project settings first); `value()` is 0 when unset. Every tab that needs an offset and the database download use it instead of their own field; `project_utc_offset()` / `NOT_SET_WARNING` for status lines and workers |
| `events.py` | **App-wide event store** — `EventManager` (`manager`): live `list[diive.events.Event]` + a `visible` toggle; `add`/`replace`/`remove`/`set_visible` emit `changed`; `as_dict`/`load_dict` so events travel with the project + GUI prefs |
| `db.py` | **Database connection store** — `DbConnectionManager` (`manager`): holds the active `InfluxDBBackend` (`diive.core.io.db`) + the config-directory path (path saved with the project, never the token); `connect`/`disconnect`, `changed` (header pill + explorer refresh), and `screeningRequested` (the explorer → Meteo screening hand-off). The `db` extra is optional and internal for now; `influxdb_available()` reports if it's installed, and without it MainWindow hides **File ▸ Database** and skips Database tabs when restoring a project |
| `tabs/events.py` | **Events** tab — reflowing board of category-accented event **cards** (`FlowLayout`) on a soft-grey board; per-card header has a **locate** button (`icons.locate_icon` → show on Overview), a **⋯ menu** (`icons.dots_icon` → edit / duplicate / shift), and a **trashcan** delete (`icons.trash_icon`); double-click also edits; **filter** field, **Group** (None/Category/Year) + **Density** (Comfortable/Compact) combos, **Add event…**, **Manage categories…**, master **Show events on plots** checkbox; edits `events.manager` (no domain logic) |
| `widgets/combo.py` | `install_combo_popup_fix(app)` — one app-wide event filter that strips the native frame/shadow from **every** `QComboBox` popup (the black bars on the frameless translucent window) |
| `widgets/menu.py` | `studio_menu(parent)` — a `QMenu` factory styled as a rounded white Studio card (frameless + no-shadow + translucent + `#studiomenu`); used for every context menu so none renders black |
| `widgets/flow_layout.py` | `FlowLayout` — left-to-right wrapping `QLayout` (height-for-width aware) for the event-card grid |
| `widgets/category_dialog.py` | `CategoryDialog` — add / rename / recolour / remove event categories (edits `events.manager.categories`; seeded with `category1/2/3`, the last one can't be deleted) |
| `widgets/add_event_dialog.py` | `AddEventDialog` — name/category, three timing modes (single date/time, from/to, start + duration) with calendar pickers + colour; `make_event()` returns a `diive.events.Event` |
| `tabs/settings.py` | Appearance settings tab — live colour editing with a pill/highlight preview, plus the shared variable-list width and the app-wide **preview-heatmap colormap** (`theme.manager.heatmap_cmap`) |
| `widgets/colormaps.py` | The curated `COLORMAPS` list + `colormap_combo()` behind most colormap dropdowns in the GUI (Scatter XY, Spectrogram and the 3D surfaces keep their own lists) |
| `app.py` | `QApplication` bootstrap, `MainWindow` (menu bar + `QTabWidget`); window opens filling the screen work area via `show_filling_workarea()` — **not** `showMaximized()`, which on a frameless window covers the taskbar and clips the active tab |
| `splash.py` | Startup splash + **Help ▸ About** dialog (`QPainter`-drawn waves + wordmark/version/tagline/credits); `AUTHOR` + `SUPPORTERS` |
| `build_manual.py` | Renders `MANUAL.md` → `MANUAL.html` (the styled manual **Help ▸ User manual** opens). Dependency-free; run `python -m diive.gui.build_manual` after editing the Markdown. `MANUAL.html` is generated — don't hand-edit |
| `registry.py` | `TAB_CLASSES` (always-on), `MENU_TABS` (menu-opened `LazyTab` factories: the tab module is imported on first open), `SINGLE_INSTANCE_TABS` |
| `_cli.py` | Backs the `diive-gui` console script declared in `pyproject.toml` |
| `tabs/base.py` | `DiiveTab` ABC: `title` + `build()` + `on_data_loaded(df, created)` — the extension point |
| `tabs/_explorer_base.py` | `SingleVariableExplorerTab` — template for the "pick one variable left, compute a view right" tabs (Driver explorer, Gaps & coverage, Seasonal trend, Spectrogram, 3D surface). Owns the split skeleton, `select → run_with_loading → _compute`, default-variable picking, opt-in stats strip / list header / draggable list. Subclasses override `_build_right()` + `_compute()`, or opt into the worker path: `_compute_request()` (GUI thread) → pure staticmethod `_compute_payload(*request)` on a `LatestRunner` → `_render_payload(payload)` (GUI thread); `use_process = True` runs the payload in the shared worker process (`ProcessLatestRunner`) for computes that hold the GIL |
| `widgets/worker.py` | `WorkerRunner` — the shared background-thread runner (`done(object)` / `failed(str)` + an `is_running` guard). Takes the hand-rolled "spawn a daemon thread, marshal the result back" idiom out of every result-producing tab; the tab supplies a **pure** `_compute_payload` function. `LatestRunner` wraps it for per-selection views (newest request wins, stale results dropped, `cancel()`, `settled`); `ProcessLatestRunner` sends each job to one reused `spawn` worker process (`process_pool()` / `shutdown_process_pool()`, stopped on `aboutToQuit`) |
| `widgets/tab_chrome.py` | `build_titlebar(title, *trailing)` and `list_header(title, hint)` — the tab chrome that was copy-pasted across the correction / ML gap-filling / partitioning templates. Presentation only |
| `tabs/overview.py` | Overview tab (first/default): 3×6 panel figure (tall time series top, full-height date/time heatmap right, bottom strip of cumulative/diel/daily/histogram/waterfall; varname in the figure suptitle; datetime panels share an x-axis) below `_HeroBand` (identity line + all summary stats from `dv.sstats`); panels via `_PANELS`. Exposes `_StatCard` for the Gaps/Drivers/Seasonal tabs, and `HeroBand` (slim method-chip + on-demand `(name, value, tooltip)` metric strip) — the shared hero used by the correction/outlier/uncertainty/select-records/partitioning/ustar/compound tabs (`set_metrics`/`clear`, `set_chip` for a tab that switches methods) |
| `tabs/variable_selector.py` | **Select variables** tab — dual-list picker (available ↔ selected); `subsetSelected` → `MainWindow._apply_var_subset` (app-wide narrowing via `dv.keep_vars`). Opts into `_full_data` (`wants_full_data`) so it can always pick from every column |
| `tabs/rename_variables.py` | **Rename variables** tab — add a prefix/suffix to all variables with a live old→new preview; double-click a row to rename one; `variablesRenamed` → `MainWindow._rename_variables` |
| `tabs/select_records.py` | **Select records by condition** tab — build a filtered copy of a *target* variable by stacking keep/remove operations driven by a *condition* variable's `[lower, upper]` range (Undo/Reset). All range logic is `dv.keep_records_where`; emits `{target}_SEL` (DERIVED), **Copy Python** → `select_records_to_code` |
| `widgets/dual_variable_picker.py` | `DualVariablePicker` — two side-by-side `VariablePanel`s; click a name to move it available↔selected (pick order kept). Used by **Select variables** and the XGBoost feature picker |
| `widgets/feature_picker.py` | Searchable multi-select column picker — filter field + checkable list with a live selected-count and All / None buttons that act on the *filtered* set. Replaces ctrl-click multi-select |
| `widgets/add_timestamp_dialog.py` | Dialog behind **Variables ▸ Add timestamp column…** — appends a timestamp **data column** derived from the index; the index itself is never touched |
| `tabs/combine_variables.py` | **Combine variables** tab — drag a variable onto **heatmap 1** and another onto **heatmap 2** (`_HeatmapSlot` drop targets), pick a method (multiply/add/subtract/divide, or fill a's gaps with b), and **heatmap 3** previews the result. The arithmetic methods are always overlap-only (the `keep_overlap_only` option was removed in v0.91.0) — the status line reports how many records that costs, split by which variable was missing; **Add to dataset** emits `{name}` (DERIVED), **Copy Python** emits the `dv.variables.combine_variables_to_code` snippet. All maths is the library's `dv.variables.combine_variables`; the tab only collects operands/method, previews the three date/time heatmaps, and emits the column. A **Colormap** dropdown (`widgets/colormaps.py`, seeded from `theme.manager.heatmap_cmap`) drives all three heatmaps together. **Mark zeros** — shown only for *subtract*, where zero means the two variables hold the identical value — paints the exactly-zero cells of heatmap 3 in a pickable colour, by overlaying a second `HeatmapDateTime` of `series.where(series == 0)` with a one-entry `ListedColormap` and `color_bad='none'` (same index → same grid, so the cells line up). The comparison is exact float equality, so the status line always states the count and says outright when nothing matched |
| `tabs/_derived_variable_base.py` | `BaseDerivedVariableTab` — shared machinery for single-formula **derived-variable** tabs (the thermodynamic/radiation family). Three-column layout like the other result tabs: a draggable `VariablePanel` list (left), a **Settings** column (input fields as drop-target `ColumnPicker` combos with ✓/✗ markers — drag a variable from the list onto a field or pick it — an output name, and a **Calculate** button + **Add** button below the settings), and a preview column (right) that stacks one date/time heatmap per input plus one for the result. Input heatmaps refresh as soon as a field is set; the result is computed **only on Calculate** (nothing auto-runs). Subclasses set `inputs`/`default_name`/`out_unit`/`method_tags` and implement `_compute(df, picks)` (calls the library function) + `_code(picks, name)` (codegen); `_add_extra_controls(layout)` adds any method-specific settings widgets. `inputs` may be **empty** for a formula needing no columns (only the timestamps + site coordinates) — the variable list (`self.varpanel is None`) and the input box are then hidden. `_plot_result(series)` renders the result (default: the single heatmap); a subclass with no input panels can override it to draw a richer figure on `_result_panel.canvas` (`TITLE_FONTSIZE`/`FONT_SIZE` are public so it matches the panel look). No worker — these calculations are instant |
| `tabs/derived_vpd.py` | **VPD (TA + RH)** tab (Variables ▸ **Calculate** section) — VPD (kPa) from air temperature + relative humidity via `dv.variables.calc_vpd_from_ta_rh`; a thin `BaseDerivedVariableTab` subclass (declares the two inputs + wires the library fn and `calc_vpd_from_ta_rh_to_code`). Previews TA / RH / VPD heatmaps; emits `VPD_kPa` (DERIVED) |
| `tabs/derived_potrad.py` | **Potential radiation** tab (Variables ▸ **Calculate** section) — `SW_IN_POT` (W m-2) from the record's timestamps + the site location via `dv.variables.potrad` (the ONEFlux `get_rpot` port behind FLUXNET's `SW_IN_POT`). A `BaseDerivedVariableTab` subclass with **no input columns** (`inputs = []`): the variable list and input box give way to a **Site coordinates** box that is a read-only mirror of Project settings (`site.manager`, UTC offset via `ProjectUtcOffset`). `_compute` refuses to run while `site.manager.configured` is False — every value is a function of the coordinates, so an unset site would silently return the plausible-looking (0, 0)-at-UTC curve. Overrides `_plot_result` to fill the space the missing input panels free up with a 2×2 gridspec: per-month **diel cycles** over the **full time series** on the left, the date/time **heatmap** on the right spanning both rows. Emits `SW_IN_POT` (DERIVED, no parent), **Copy Python** → `potrad_to_code` |
| `tabs/site.py` | **Project settings** tab — author/description + site details form (→ `site.manager`) plus the **notes wall** (`widgets/notes_wall.py`) filling the empty space |
| `tabs/plotting.py` | `PlottingTab(plot_type)` — one closable tab per plot method (opened from the Plot menu); var list + live settings panel + canvas |
| `icons.py` | `menu_icon(label)` — tiny `QPainter`-drawn glyphs for **all** menu entries (folder/disk/calendar/gear/palette/… + plot shapes), keyword-matched |
| `widgets/plot_settings.py` | `PlotSettingsPanel(plot_type)` — plot-parameter controls (between list and canvas); `changed` enables the tab's **Update plot** button; defines `HEATMAP`/`TIMESERIES` |
| `tabs/features.py` | Feature engineering tab (FeatureEngineer; created features get a "NEW" pill) |
| `tabs/fluxchain.py` | Flux post-processing chain tab — Input + L2 + L3.1 + L3.2 + L3.3 + L4.1 + L4.2 via the composable callables (`init_flux_data`/`run_level2`/`run_level31`/`make_level32_detector`+`run_level32`/`run_level33_constant_ustar`/`run_level33_ustar_detection`/`run_level41_*`/`run_level41_ustar_reference`/`run_level42_partitioning`/`run_level42_ustar_reference`); L3.3 supports thresholds given by percentile **or** detection (`detection_mode`: ONEFlux MP + CP / MP / CP / REddyProc; Thresholds: CUT / VUT), both optionally night-only (`nighttime_only` + `swin_col`) and with the ONEFlux REF (`reference=True`, L4.1 then MDS only + `run_level41_ustar_reference`); shows the deepest level's QCF-filtered flux as a heatmap, **Copy Python** emits a reproducible script. Per-level **Add to dataset** buttons (`_add_level`, gated on the level having run) emit that level's columns + QCF-filtered flux via `featuresCreated` (DERIVED provenance) |
| `runviewer.py` | `RunViewer`: a separate window (not a tab) that shows one result folder of `diive fluxchain run`. `PipelineRail` of the levels (saved / out of date / not saved), the summary and settings of the selected level, and `draw_view` (time series with the removed or filled records, date/time heatmap) for each `LevelView`. For L3.2 the first view is a `_DecisionView`: `levels.level32.level32_decision` runs the Hampel test again with the settings of the run, and `HampelDecision.plot` draws the series, the double differences with the band of each period and the score histograms (canvas `auto_layout` off, a month combo for the period). An empty setting cell shows its default in grey (`settingdefaults.setting_defaults`, painted by `_DefaultValueDelegate` from the item's `UserRole`, so the cell text stays empty). The library reads the folder and checks the site file (`resultview.read_result`, `load_flux` + `check_site` on a `LatestRunner`, `level_views`). The settings table shows the site file now (amber: changed since the run); `[flux.*]` values are typed as TOML and saved with `site.set_flux_settings`. **Re-run from** starts `python -m diive` with `resultview.rerun_args` in a `QProcess` (not a thread: the report figures use pyplot), shows its output and reads the folder again, then emits `runFinished(ok)`; disabled in the frozen app. **Decisions** opens the `DecisionPanel` (`widgets/decision_panel.py`): a matplotlib `SpanSelector` on the time series (attached again in `_draw` after each plot), `decisions.selected_period` for the period, `site.ensure_decision_file` for a site file without a decision file, and shading of the saved decisions. A selected driver is drawn with `resultview.driver_view`. After a change only the check runs again (`_on_loaded` keeps the plot and its zoom), and **Run again** (`run_changed`, `resultview.update_args`) leaves the first level to `diive fluxchain run`. **Compare with** keeps a `_Other` (another result folder, or the levels loaded before a re-run) and loads its levels on a second `LatestRunner`; it adds an **Other run** settings column, the run record changes (`record.compare_records`) and `draw_compare` (both series, this minus other, difference heatmap) for each `resultview.ViewPair` from `compare_views`. **Open L3.2 in the GUI** loads `resultview.level_frame` on a third `LatestRunner` and emits `openInGui(frame, source, site)`: `MainWindow.open_run_level` takes it (as new data, not a project, with the site details of the run); `diive fluxchain view` connects it to `_MainWindowHost`, which makes a main window with `app.new_main_window` on first use. Opened by `diive fluxchain view [RESULT] [--compare OTHER]` (`run_viewer`, the site setup without a result folder, see `sitesetup.py`) or **File ▸ Open run result** (`MainWindow._run_viewer`: one window, closed with the main window) |
| `sitesetup.py` | `SiteSetup`: the site setup page of `RunViewer` (a `QStackedWidget` with the setup page first and the result page second). It edits the text of the site file in memory with `siteedit.set_values`/`add_flux`/`remove_flux` (only the changed keys change, comments stay) and writes it with `siteedit.save_site_text`. Cards: **Site**, **Input** (`siteedit.read_input` on a `LatestRunner` gives the columns), **Roles** (`siteedit.role_rows`, written with `siteedit.role_value`), **Fluxes** (`siteedit.flux_rows`: value, preset and default per field, grouped by level). **Check** runs `siteedit.check_setup` on the unsaved text on a second `LatestRunner` and shows each `SetupProblem` next to the control of its key (`_errors`, `_editors`, rows of the settings table). **Save and run** saves and emits `runRequested(site_file, until)`: `RunViewer.run_site_file` starts `diive fluxchain run` (`resultview.run_args`) with the same `_start_run` as **Re-run from** and opens `site.result_folder` when the run ends. New sites come from `sitetemplate.write_site_from_data` (input files selected, on a third `LatestRunner`) or `sitetemplate.write_site_template`. The table of the `[[input.source]]` tables writes with `siteedit.set_source` |
| `tabs/review.py` | Review queue tab (**Flux ▸ Review queue**, one instance): the review queue of a result folder of `diive fluxchain run` and the decision file of its site. The library reads the folder (`resultview.read_result`), loads the levels and makes the queue (`resultview.load_flux` + `review.review_queue` on a `LatestRunner`), gives the series of an item (`review.item_view`, drawn with `runviewer.draw_view` and a shaded period) and the decisions that cover it (`review.covering_decisions`). The decision file is `site.read_site_file(...).decisions`. If the site file names none, **Choose decision file** makes one from `sitetemplate.DECISIONS_TEMPLATE` (not in the result folder, not in the diive package), and **Name in site file** writes its name into the site file (`site.set_decision_file`). **Accept decision** and **Remove decision** call `decisions.add_decision` and `decisions.remove_decision`, which keep the other lines of the file. **Skip** is kept for the session only. **Re-run from L2** opens a `RunViewer` on the folder and calls its `rerun()`. Its `runFinished(ok)` signal calls `_on_run_finished`, which reloads the tab after a run that ended with code 0 |
| `tabs/ustar_detection.py` | **USTAR detection** tab — standalone u\* threshold detection: **Method** combo (`UstarThresholdDetection` modes `oneflux`/`oneflux_mp`/`oneflux_cp`/`reddyproc`) bootstrapped over the years for VUT (per-year) + CUT (all years), with per-year `failures_` in the table; or a single seasonal detection (`UstarMovingPointDetection`, MP methods only); table + diagnostic plot, worker thread. Also holds the method combo helpers (`make_ustar_method_combo`, `USTAR_MP_MODES`) shared with the chain's L3.3 |
| `tabs/footprint.py` | **Flux footprint** tab (Flux) — the footprint of one set of typed-in conditions (`dv.flux.ffp_footprint`, Kljun et al. 2015), no data needed: zm, z0 **or** mean wind speed (`Roughness from` combo hides the other row), h (optionally estimated from u*, L and latitude for L > 0 via `blh_stable`, Eq. B1; for L < 0 a note says one record cannot give it), L, sigma_v, u*, optional wind direction, contour percentages, highlighted source area, grid size, crop. Every control triggers a debounced recompute on a `LatestRunner`; the pure `_compute_payload` returns the `FootprintPlot` (or the model's `ValueError` message, shown instead of a plot). The canvas lays out the map (`FootprintPlot.plot(ax=)`) and, optionally, the profile and cumulative panels (`plot_profile`); the hero shows peak, contour and along-wind distances and zm/L. **Copy Python** → `ffp_footprint_to_code`. **Mode** *Climatology from data* (#447) shows a draggable `VariablePanel` and swaps the typed-in atmosphere/wind groups for two `ColumnPicker`s (turbulence columns, h columns; auto-picked by the library's `ffp_input_columns`, exact EddyPro/FLUXNET names), h source (constant / column / `boundary_layer_height` with gamma, site from `site.manager`), date range, record filter and domain (half-width 100 x zm by default, cells, `n_jobs`). It runs only on **Calculate climatology**, on its own `LatestRunner` (a new click supersedes a running one; a switch to climatology cancels a pending single run, a running climatology finishes during single mode and shows on the way back), via the pure `_compute_clim_payload`, which calls the library's `ffp_climatology_from_data` (the same call as the `ffp_climatology_to_code` snippet, and the domain default is the library's `FFP_DOMAIN_PER_ZM`). Display toggles and Highlight redraw as in single mode (`_render` hands a climatology to `_render_climatology`). `climatology` returns the last `FFPClimatology` (for a later 3-D view); **Add BLH to dataset** emits the estimated h via `featuresCreated` |
| `tabs/timelag.py` | Time-lag analysis tab — pick any time lag column in seconds (EddyPro FLUXNET `*_TLAG_ACTUAL` listed first and preselected), analyse its lag distribution (`dv.flux.TimeLagAnalysis`), embed the 4-panel peak/range/EddyPro figure; **Load example TLAG data** loads the bundled level-0 lag dataset locally |
| `tabs/_partitioning_base.py` | `BasePartitioningTab` — shared machinery for the NEE partitioning tab (declarative input-column combos + ✓/✗ markers, site coords from `site.manager`, optional VPD-in-kPa toggle, worker thread, GPP/RECO daily-mean + cumulative preview, Add results). Every control is built once. `_apply_variant` shows only the inputs (`_active_inputs`), coordinate rows (`needs_*`) and options (`has_vpd_unit`) the current variant needs. The subclass implements `_build_partitioner` and `_python_code_for`, and `_variant()` hands the worker the method/mode as plain data so `_compute_payload` stays pure |
| `tabs/partitioning.py` | **NEE partitioning** tab (`PartitioningNEETab`), the one tab for the partitioning ports. **Method** combo (Nighttime / Daytime) and **Mode** combo (diive (ONEFlux + fixes, default) / ONEFlux (ICOS) / REddyProc) feed `dv.flux.PartitioningNEE(method=, mode=)` → `*_NT_OF` / `*_NT_RP` / `*_DT_OF` / `*_DT_RP` / `*_NT_DV` / `*_DT_DV`. The pickers shown come from `partitioning_inputs(method, mode)`, plus the optional inputs from `partitioning_optional_inputs` (gap-filled NEE for daytime/ONEFlux, NEE SD for daytime/REddyProc), which get a *(none)* entry via `ColumnPicker.set_optional_keys`. Input keys are the library's input names. Projects store `method`/`mode` values. **Copy Python** → `partition_nee_to_code`. Replaces the four per-variant tabs: projects saved with those reopen here via `app._MERGED_MENU_TABS` (old label → new label + method/mode preset + control-key renames; the old daytime REddyProc tab's `ta`/`sw_in` become `ta_f`/`sw_in_f`) |
| `widgets/partitioning_mode.py` | Method and Mode combos of the NEE partitioning tab; items carry the `PartitioningNEE` value as item data (`combo_value` / `set_combo_value`) |
| `tabs/_ml_gapfilling_base.py` | `MlGapFillingTab` — **template** for the ML gap-filling tabs (Model/Results sub-tabs, three-list target/feature picker, performance hero, observed-vs-gap-filled heatmaps + SHAP table, Results dashboard, SHAP feature reduction, worker/emit flow). Subclasses set `title`/`method_name`/`method_chip_*` and implement `_model_class`/`_build_model_box`/`_method_kwargs`/`_method_controls`/`_codegen` |
| `tabs/gapfilling.py` | XGBoost gap-filling tab (`dv.gapfilling.XGBoostTS` → `*_gfXG`) — `MlGapFillingTab` subclass; `Gap-filling ▸ XGBoost gap-filling`, own top-level **Gap-filling** menu |
| `tabs/gapfilling_randomforest.py` | Random Forest gap-filling tab (`dv.gapfilling.RandomForestTS` → `*_gfRF`) — `MlGapFillingTab` subclass; `Gap-filling ▸ Random Forest gap-filling` |
| `tabs/gapfilling_mds.py` | **MDS gap-filling** tab (`dv.gapfilling.FluxMDS`, Reichstein et al. 2005) — **not** an `MlGapFillingTab` subclass: MDS is not a trained regressor, so there is no held-out split, no SHAP and no feature reduction. Fixed three-driver picker (SWIN/TA/VPD), each with an optional QC flag combo (`widgets/driver_qc.py`, default "(none)" = no driver QC), and the mode combo (`widgets/mds_mode.py`); progress bar via `FluxMDS.run(progress_callback=)`; **Copy Python** → `mds_gapfill_to_code` |
| `widgets/driver_qc.py` | Optional per-driver QC flag combo shared by the MDS tab and the flux chain's L4.1 (`FluxMDS` / `run_level41_mds` `swin_qc`/`ta_qc`/`vpd_qc`): "(none)" first, then the driver's flag columns (from the library's `dv.variables.driver_flag_columns`), then every column; never preselected |
| `widgets/mds_mode.py` | MDS mode combo shared by the MDS tab and the flux chain's L4.1 (`FluxMDS` / `run_level41_mds` `mode=`): "diive (Vekuri 2023 mean)" (default), "ONEFlux (bit for bit)" or "REddyProc"; items carry the mode as item data, projects store the value. Old projects without a mode restore to 'oneflux' (MDS tab: unless the old `sym_mean` box was ticked) |
| `widgets/mds_results.py` | `MdsResultsPanel` — the MDS tab's **Results** page; a slimmed card dashboard tailored to `FluxMDS` (no held-out/SHAP/reduction cards). Quality breakdown comes from the library (`FluxMDS.quality_breakdown()` / `mds_quality_description()`) |
| `tabs/uncertainty_randunc.py` | **Random uncertainty (PAS20)** tab (Flux) — hierarchical 4-method random measurement uncertainty (`dv.flux.RandomUncertaintyPAS20`, Pastorello et al. 2020 / ONEFlux port). Standalone `DiiveTab` (single output); the measured-vs-uncertainty scatter shows method-1 records only so fallbacks don't streak. Emits `{flux}_RANDUNC`; **Copy Python** → `randunc_to_code` |
| `tabs/uncertainty_jointunc.py` | **Joint uncertainty (PAS20)** tab (Flux) — combines a `{flux}_RANDUNC` (run the Random uncertainty tab first) with the scenario-ensemble spread in quadrature (`dv.flux.JointUncertaintyPAS20`). Scenario combo picks the divisor. Emits `{base}_JOINTUNC`; **Copy Python** → `jointunc_to_code` |
| `widgets/flux_pipeline_rail.py` | `PipelineRail` / `StageCard` — the flux chain's horizontal rail of selectable stage cards joined by chevrons (Input → L2 → L3.1 → L3.2 → L3.3 → L4.1 → L4.2). A navigation + status surface; GUI-only, no domain logic |
| `widgets/gapfill_results.py` | `GapFillResultsPanel` — the ML gap-filler **Results** dashboard: card layout of the console-report tables (performance / configuration / feature-reduction with info-button equation + dashed-red threshold line + coloured verdicts / gap-fill quality) over a row of plots (predicted-vs-observed, SHAP, diel cycle, cumulative). Reads only library model attributes |
| `tabs/profile.py` | **Data profile** tab (Analyze) — the "what did I just load?" overview: a strip of dataset-level facts (rows, variables, overall missing %, duplicate timestamps/rows, inferred frequency, time span, memory) over a sortable per-variable table |
| `tabs/compound_extremes.py` | **Compound extremes** tab (Analyze) — classify months/days into compound-extreme categories from two drivers' z-scores (`dv.analysis.CompoundExtremes`) and render the quadrant scatter (`dv.plotting.CompoundExtremesPlot`). Synchronous; emits no columns; **Copy Python** → `compound_extremes_to_code` |
| `tabs/gaps.py` | Gap & coverage dashboard — stat cards + clickable gap map (`GapStats` availability heatmap + gap timeline) + long-gap table |
| `tabs/drivers.py` | Driver explorer — rank variables by correlation with a target (`rank_drivers`, optional lag scan); click a driver for its scatter |
| `tabs/seasonaltrend.py` | Seasonal-trend & anomaly explorer — STL/classical/harmonic decomposition + yearly anomalies vs a reference period |
| `tabs/spectrogram.py` | Spectrogram explorer — time-frequency map (`dv.analysis.spectrogram`) on calendar/cycles-per-day axes + an explanation |
| `tabs/surface3d.py` | 3-D surface explorer — date×time-of-day relief rendered with PyVista (`dv.plotting.datetime_surface_grid` for the grid); extruded-heatmap (stepped bars, uniform per-cell colour, default) or smooth-surface style, Y-stretch (≤100) + day-binning/rolling smooth, view presets, cinematic orbit/flyover, glTF/STL export, optional cast shadows (off by default); needs PyVista (in the `gui` extra), shows install notice if absent |
| `tabs/surfacexyz.py` | 3-D **X/Y/Z** coordinate surface — subclasses `Surface3DTab`, reusing its controls/camera/animation/export; renders Z over two chosen X/Y variables (drag onto X/Y/Z fields) gridded by `dv.analysis.GridAggregator`; adds Bins/Z-aggregator controls; empty bins render as holes (`_drop_gap_risers`) |
| `widgets/pyvista_canvas.py` | `Pyvista3DCanvas` — embedded `pyvistaqt.QtInteractor` (GPU/VTK render window); lazy-imports VTK, `pyvista_available()` gate + `Missing3DDependency`. `frame_default` = orthographic lower-left 45° framing; `apply_shadows` = flat headlight or overhead spotlight + shadow mapping |
| `tabs/_outlier_base.py` | `BaseOutlierTab` — shared machinery for the Outliers tabs (var list, two-panel preview, worker thread, iteration progress, live preview, limit lines, day/night colouring, Add/Copy Python). `supports_daynight` toggles the day/night box |
| `tabs/outliers.py` / `tabs/outliers_localsd.py` | Hampel / Local SD outlier tabs (`dv.outliers.Hampel` / `LocalSD`) — `BaseOutlierTab` subclasses |
| `tabs/outliers_absolutelimits.py` | Absolute limits outlier tab (`dv.outliers.AbsoluteLimits`) — flag values outside a fixed min/max range (min/max drawn as the limit-line band); `BaseOutlierTab` subclass |
| `tabs/outliers_zscore.py` / `tabs/outliers_zscorerolling.py` / `tabs/outliers_zscoreincrements.py` | Z-score outlier tabs (`dv.outliers.zScore` / `zScoreRolling` / `zScoreIncrements`) — `BaseOutlierTab` subclasses; rolling & increments set `supports_daynight = False` |
| `tabs/outliers_lof.py` | Local Outlier Factor tab (`dv.outliers.LocalOutlierFactor`) — density-based detection; `BaseOutlierTab` subclass |
| `tabs/outliers_trim.py` | Trim-low tab (`dv.outliers.TrimLow`) — symmetric positional trim; `supports_daynight = False`, opt-in `trim_daytime`/`trim_nighttime` rows, no detection band |
| `tabs/outliers_manualremoval.py` | Manual removal tab (`dv.outliers.ManualRemoval`) — flag known timestamps/periods; `supports_daynight = False`, `supports_repeat = False`, no detection band |
| `tabs/_screening_base.py` | **`ScreeningTabBase`** — the full stepwise-screening machinery shared by the Stepwise and Meteo-database screening tabs: variable list + segmented inspector (Outliers / Corrections / Report, one `QStackedWidget` page at a time) + always-visible plot grid; the `StepwiseOutlierDetection` chain → `FlagQCF` worker + `dv.corrections.apply_corrections`; per-section Run buttons; preview; save/restore. Variants override these seams: the data source (it is `self._df`/`self._var`-centric, so a variant can feed its own frame), `_inspector_pages` (extra page), `_emit_frame` (emitted columns), `_chain_input` + `_run_chain` (the worker's outlier chain and QCF), `_compute_corrected` (corrections), `_raw_series` / `_display_lines` / `_display_heatmap` (what the preview plots), and `_code_provider` (Copy Python; `stepwise_to_code` in the base). The database variant overrides them to run `StepwiseMeteoScreeningDb` |
| `tabs/stepwise.py` | **Stepwise screening** tab — thin `ScreeningTabBase` subclass: screens a working-dataset column; Add emits per-test flags + QCF + filtered + corrected series. Coordinates and UTC offset come from Project settings; when they change, results computed with the old ones are cleared (`_on_site_changed`). The status line warns after a run when the UTC offset is not set |
| `tabs/meteo_screening.py` | **Meteo screening (database)** tab — `ScreeningTabBase` subclass that screens a high-res field handed over from the Database explorer, **plus resampling**, through the library's `StepwiseMeteoScreeningDb`. The staged `data_detailed` builds the class on a worker (`LatestRunner`); `self._df` holds the field on the library's screening grid (TIMESTAMP_MIDDLE). Downloads with mixed time resolutions are supported (all records kept; the preview uses the class's `display_lines` / `display_heatmap`). The chain, QCF and corrections seams run on a copy of the loaded instance. Adds a **Resample** inspector page (target defaults to the working dataset's detected resolution, 30min as fallback); `_emit_frame` calls `mscr.resample()` and converts END→MIDDLE so it aligns on merge, with a collision rename, overlap guard, and DB-origin + all-tags provenance. **Copy Python** → `meteoscreening_to_code`. Latitude, longitude and UTC offset come from Project settings at run time; results are cleared when they change. The status line warns when the UTC offset is not set, and when it was changed after the download (send the field again) |
| `tabs/database.py` / `tabs/database_explorer.py` | **Database connection** + **Database explorer** tabs (over `diive.core.io.db`, `InfluxDBBackend`). Connection: pick a config directory (path saved with the project, never the token), **Connect** to test it (green header pill via `db.manager`). Explorer: drill bucket → data version → measurement → field → field overview (all tags + first/last record); download a field for a date range (in the project's UTC offset, shown read-only via `ProjectUtcOffset`, **Match dataset time range**, progressive chunked download with a live-updating plot + `ProgressBar`, request caching) and plot it, or **Send to Meteo screening** via `db.manager.screeningRequested`. All queries on worker threads |
| `tabs/_correction_base.py` | `BaseCorrectionTab` — **template** for the standalone Corrections tabs (XGBoost-style title bar + Copy Python, "Target (click to set target)" var list, "Settings" panel, method hero chip with a stats strip, original/corrected two-panel preview, worker thread, Add). Routes through the library `apply_corrections` / `corrections_to_code`; subclasses set `corr_key`/`method_suffix`/`method_chip_*`/`needs_coords` and implement `_add_method_rows`/`_current_kwargs`/`_validate`/`_method_controls`, and may override `_apply` (return `(corrected, extra)`), `_hero_metrics`, `_render_result`, `_status_text` for richer output. One tab per correction, so all corrections are independently available (measurement is a hint, not a lock) |
| `tabs/corrections_nighttime_offset.py` / `tabs/corrections_relativehumidity_offset.py` | Offset-removal correction tabs (`dv.corrections.remove_nighttime_zero_offset` / `remove_relativehumidity_offset`) — `BaseCorrectionTab` subclasses. **Remove nighttime zero offset** (`NighttimeZeroOffsetTab`) is for variables that read zero at night (SW/PPFD); needs site coords, has a **Clamp negative values to zero** checkbox (`clamp_negatives`, default on), and overrides the hooks to show a **4-panel diagnostic preview** (original → daily offset → series−offset → final corrected) + a **below-zero stats hero** (records < 0 before/after, overall + nighttime, confirming the night no longer dips below zero), driven by the library's `nighttime_zero_offset_diagnostics`. The same `clamp_negatives` option is mirrored on the stepwise panel (`widgets/corrections_panel.py`) |
| `tabs/corrections_setto_threshold.py` / `tabs/corrections_setto_value.py` / `tabs/corrections_set_missing.py` | Generic correction tabs (`dv.corrections.setto_threshold` max/min, `setto_value`, `set_exact_values_to_missing`) — `BaseCorrectionTab` subclasses; under the **Cleaning** menu's Corrections section |
| `tabs/metadata_explorer.py` | Metadata explorer — per-variable origin badge, editable tag chips (favorite/add/remove, auto-coloured), a 50-word note, provenance timeline; reads `metadata_store.manager` with `peek`, so a rebuild never re-creates the record of a deleted variable (a note creates its record on the first keystroke) |
| `tabs/log.py` | Log tab wrapping `ConsolePanel` (live coloured library output) |
| `widgets/mpl_canvas.py` | `MplCanvas` — embedded matplotlib figure + bottom-right toolbar (with a Save-DPI spinbox); attaches a `HoverAnnotator`; `show_message(text)` paints the shared centered empty/error state (use instead of hand-rolled `ax.text(0.5,0.5,…)` for whole-canvas messages); its figure canvas is a `_ResizeDeferringCanvas`, which paints the last frame scaled during a resize drag and renders once the size settles |
| `widgets/hover.py` | `HoverAnnotator` — value-under-cursor tooltip (line snap + heatmap cell) via blitting |
| `widgets/variable_panel.py` | **`VariablePanel`** — the shared variable list (filter + pills) used by every tab; right-click menu (rename/delete/favorite/tags) routed via `metadata_store.manager`; `scroll_to(name)` / `clear_filter()` helpers |
| `widgets/notes_wall.py` | `NotesWall` — sticky-note pinboard (draggable/resizable/recolourable cards, bold header + body); `state()`/`set_state()` serialise to plain dicts (stored in `site.manager.notes`) |
| `widgets/variable_list.py` | `VariableList` — list emitting `selected(name, ctrl_held)` |
| `widgets/variable_delegate.py` | `VariableDelegate` — paints row highlight + NEE/GPP/Reco pills |
| `widgets/open_data_dialog.py` | `OpenDataDialog` — file + filetype picker with a parsed live preview |
| `widgets/daterange_dialog.py` | `DateRangeDialog` — from/to picker (clamped to the data span) for date-range subselection |
| `widgets/header_bar.py` | `StudioHeaderBar` — frameless Studio chrome header: wordmark + inline File/Data/… hover-dropdown menus + centred title. `_reflow` folds menus that don't fit into a "More ⌄" overflow (labels never elide) and hides the title first on narrow windows |
| `widgets/frameless.py` | `FramelessResizeHelper` — edge/corner resize for the frameless Studio window |
| `widgets/console_panel.py` | `ConsolePanel` — mirrors diive's Rich output in colour (used by the Log tab) |
| `widgets/progress_bar.py` | `ProgressBar` — the shared progress-bar design (16 px, text on top, hidden until active) with `start_busy` (indeterminate) / `set_progress` (determinate 0–1000) / `finish`; colours from the app-wide `QProgressBar` stylesheet |
| `widgets/stepwise_method_params.py` | One param widget per `StepwiseOutlierDetection.flag_*` method; produces a `{"method", "kwargs"}` step for the L3.2, Stepwise screening and Meteo screening chains (the shape `level32_to_code` consumes; the meteo tab calls the steps on `StepwiseMeteoScreeningDb`, with coordinates applied at run time) |
| `widgets/stepwise_cards.py` | The stepwise chain's editable **method cards** (`StepCard` shows every setting + removed count + reorder ▲▼ / edit / delete; `AddStepCard`; `StepEditorDialog`) — display widgets around the `stepwise_method_params` registry |
| `widgets/corrections_panel.py` | `CorrectionsPanel` — checkable correction rows filtered to the selected measurement (`dv.qaqc.corrections_for_measurement`), with inline descriptions; parses date-range / value text into the `{"key","kwargs"}` corrections `apply_corrections` consumes |
| `widgets/decision_panel.py` | Manual decisions: `DecisionFields` and `DecisionTable` (shared by the review queue tab and the run viewer) and `DecisionPanel` (run viewer: period from the plot, save, remove). The library writes the file (`preprocessing.decisions`) |
| `widgets/copy_button.py` | Reusable **Copy Python** button — copies library-generated code to the clipboard (GUI never builds the script, only copies it) |
| `widgets/column_picker.py` | `ColumnPicker` — spec-driven group of variable combos (each a `DropComboBox`, so a variable can be dragged from a list straight onto the field) with green ✓/red ✗ availability markers, auto-seeded by name (`dv.variables.auto_pick_column`); `seed(columns)`/`picks()`/`combos()`/`refresh_availability()`/`set_visible_keys(keys)` (hides rows, keeps their picks), `changed` signal. Shared by the partitioning, random-uncertainty and derived-variable input pickers (tabs with convention-driven dynamic seeding keep their own) |
| `widgets/drop_combo.py` | `DropComboBox` — a non-editable `QComboBox` that also accepts a variable name **dropped** onto it as plain text (selects the matching item). Shared by the plot role pickers (`plot_settings.py`) and `ColumnPicker` |
| `widgets/sub_tabs.py` | `SubTabs` — standardized in-tab sub-navigation (segmented pills over a `QStackedWidget`) for output-heavy tabs; `add_page`/`set_page`/`changed`, `add_corner_widget` (action buttons by the pills) + `add_corner_separator` (faded `_CornerSeparator` divider) |
| `widgets/state_utils.py` | `save_controls`/`restore_controls` — serialize a tab's standard Qt controls by stable key for `save_state`/`restore_state` |
| `widgets/weak_slot.py` | `weak_slot(method, *args)` — a connectable slot that binds extra arguments a signal does not carry while holding the method's object only weakly. Use it instead of `lambda: self._run_level(idx)`: PySide6 keeps a plain bound method weakly, but a lambda is owned by the C++ connection and pins the whole tab (L106) |
| `widgets/debounce.py` | `Debouncer(parent, slot, ms=250)` — runs a slow slot once a control's value has settled. Connect the control's change signal to `trigger` (arguments ignored); `flush()` runs a pending slot now, `cancel()` drops it. Used by the Overview pan/zoom summaries, the Appearance width/colormap, the 3D surface spin/combo controls, the Select-records bounds, the Gaps threshold, the Combine-variables colormap and the Meteo-screening resample frequency. |

**Adding a tab:** always-on tabs (Overview, Log) go in `TAB_CLASSES`. Menu-opened tabs go in `registry.MENU_TABS`
(grouped by menu; values are factories) — they open as **new numbered instances** each time (Heatmap date/time 1, 2, 3 ...), all
closable, unless listed in `SINGLE_INSTANCE_TABS`, which re-selecting focuses instead of duplicating. Nine tabs of two
kinds are listed there: those editing one app-wide singleton, where a second copy would show conflicting state
(Appearance, Project settings, Metadata explorer, and the three Database tabs), and the single-variable explorers
(Driver explorer, Gaps & coverage, Spectrogram), where a duplicate would just re-run the same heavy compute. The main
window is agnostic to concrete tabs.

**Menu icons:** every menu entry (File/Data/Variables/Plot/Cleaning/Flux/Gap-filling/Analyze/Settings/Help) gets a small `QPainter`-drawn glyph via
`gui/icons.py::menu_icon(label)`, matched to the label by keyword (`&` mnemonics stripped first). `_build_menus` wraps
each action with it. Add a menu entry → add a keyword rule in `icons._LINE_RULES` (the thin-line monochrome glyph table;
unknown labels fall back to a chart glyph).

**Studio look:** the GUI has one design — Studio (a clean, minimal VIBECAD-style look: near-white surfaces, soft
borderless panels, monochrome line icons, uppercase tracked labels, and a frameless rounded window with a custom
`StudioHeaderBar`). `gui/theme.py::manager` holds `STUDIO_TOKENS` (edited live in **Settings ▸ Appearance**) and
`STUDIO_TYPOGRAPHY`; `MainWindow` always builds the frameless shell (`_build_studio_chrome`).

**Plot menu:** each method is its own closable tab, with a small drawn icon. The **Plot** menu lists methods (Heatmap
date/time, Heatmap year/month, Heatmap x/y/z, Time series, Diel cycle, Cumulative year, Cumulative, Ridgeline, Scatter XY, Hexbin, Histogram, Shifted distribution, Wind rose, Tree ring, Waterfall, 3D surface, 3D surface (X/Y/Z) — 17 in all); selecting one
opens a new `PlottingTab(plot_type, title)` instance. Add a method via a factory in `registry.MENU_TABS["Plot"]` + a
branch in `plotting._draw_one` (and matching controls in `plot_settings`). Ctrl+click adds comparison panels: heatmaps
(both kinds, in `_HEATMAP_TYPES`) go side by side (shared x/y); time series and diel cycle stack top-to-bottom (shared
x-axis — time, resp. hour-of-day).
The **ridgeline** is single-variable and whole-figure: `RidgeLinePlot` builds its own stacked-density gridspec, so the
tab passes `canvas.fig` to the class's `fig=` param and sets `canvas.auto_layout=False` (so the constrained-layout
freeze/resize machinery doesn't reflow its overlapping ridges) — see `_render_ridgeline`.
The **histogram** is also single-variable (it's information-dense: bar counts + a z-score twiny axis + peak/info box),
but a normal per-`ax` plot — `HistogramPlot(series, n_bins=...).plot(ax=...)` with toggles for the peak highlight,
z-score axis, counts, info box, title and grid.
The **shifted distribution** is single-variable too: it compares one variable's KDE between a reference and a comparison
period (`ShiftedDistributionPlot(series, ref_period, comp_period).plot(ax=...)`), colouring the comparison curve by the
reference period's ±1σ/±3σ zones. The two periods are partial date strings (a year, or `YYYY-MM-DD`), seeded by
`set_periods` from the data's year range (earlier half vs later half). Like the ridgeline it sets `canvas.auto_layout=False`
and places its single axes with an explicit rect (`add_axes`) so the zone labels above the top spine aren't clipped — see
`_render_shifted_distribution`.
The **heatmap x/y/z** is role-picked (X/Y/Z by click order, in `_XYZ_TYPES` like Hexbin) but `HeatmapXYZ` needs one Z per
(x,y) bin, so the tab **pre-aggregates** the raw data via `dv.analysis.GridAggregator` and feeds the binned grid through
`HeatmapXYZ.from_gridaggregator(...)` rather than passing raw columns — see `_render_heatmap_xyz`.
The **tree ring** is single-variable and whole-figure/polar: like the ridgeline/wind rose it sets `canvas.auto_layout=False`
(polar axes, no constrained-layout reflow). Its **line** style dispatches to `TreeRingPlot.plot_line` instead of `.plot`
(the codegen `_script` gained a `plot_method` arg to emit the matching call) — see `_render_treering`.
The **cumulative** is single-variable but flows through the standard panel machinery (a branch in `_draw_one`, so it's
Ctrl+click multi-panel capable) like Cumulative year; it calls `Cumulative(df=series.to_frame(), ...)`. **Distinct from
Cumulative year** (`CUMULATIVE` whole-record running total vs `CUMULATIVE_YEAR` per-year reset).

**Plot settings:** between the variable list and the canvas sits a `PlotSettingsPanel(plot_type)` — a scrollable
strip of controls, one per `plot()` parameter of the underlying diive plot class (heatmap: colormap, vmin/vmax,
orientation, colorbar, cell-value overlay, ticks, grid, …; time series: line width, opacity, markers, drop-gaps,
labels/units). **Editing a control does NOT re-render** — the tab's **Update plot** button (`PlottingTab.update_btn`,
a left-aligned row just below the tab header) reads `settings.values()` and calls `_render()` on click, so the apply
trigger is identical for every control type (no `editingFinished`-vs-`valueChanged` inconsistency). The button is
**dirty-gated**: disabled until `settings.changed` (or `xyz_changed`) fires, re-disabled at each render. For the
comparison types, variable selection in the list *does* still render live (`_on_selected` → `run_with_loading`); for the
role-dropdown types (`_ROLE_DROPDOWN_TYPES` = Scatter, Wind rose, Hexbin, Heatmap x/y/z) the roles are assigned via
X/Y/Z `_DropComboBox` dropdowns (pick from the complete list or drag a variable onto a field) and apply on Update like
any other setting (`_build_role_combos(labels, none_ok=)` / `set_xyz` / `xyz_values`); list-click is a no-op. Scatter and
Wind rose make the colour role optional; Hexbin and Heatmap x/y/z require all three. **Every** plot tab has a title-bar **Copy Python** button
(`_python_code` dispatches per plot type to the library codegen: `scatter_to_code` in `scatter.py`, the rest in
`core/plotting/codegen.py`); it is a no-op while role picks are incomplete. Multi-panel tabs emit the active panel's variable.
`_draw_one` reads `settings.values()` into the library plot call. The panel is GUI-only (it just collects parameters); the
`HEATMAP`/`TIMESERIES` constants live in `plot_settings.py` and `plotting.py` re-exports them (so no import cycle). Line
*colours* stay theme-driven (`theme.manager.ts_colors`, Appearance tab), not duplicated here. Add a parameter = add a
control in `plot_settings._build_*` + a key in `values()` + pass it through in `_draw_one`.

**GUI-only post-render passes:** a couple of settings have no library `plot()` parameter and are applied *after* the
diive plot renders, analogous to the Overview's uniform-font pass:
- **Axes group** (`_build_axes_group`) — X/Y limits (blank = auto), log X/Y, invert Y. Present on the
  line/scatter/bar types only (`TIMESERIES`, `CUMULATIVE`, `CUMULATIVE_YEAR`, `SCATTER`, `WATERFALL`, and Y-only for `DIELCYCLE`); `values()` carries
  them under the `_axes` key and `plotting._apply_axes(axes)` applies them to the data axes. It is **plot-type-aware**:
  heatmaps and the ridgeline have no `_axes` (no-op), and the diel cycle's fixed 0–24 h x-axis is left alone (Y-only
  group). For shared multi-panel stacks the limits apply to every panel. The grid is **not** here — it has a single
  source in the Format group's `show_grid` (a duplicate Axes grid could only add, never remove, so it appeared broken).
  `_apply_axes` also re-applies the preserved pan/zoom only when the kept range still **overlaps** the new data
  (`_ranges_overlap`), so e.g. flipping a heatmap's orientation can't scroll the view off the data.
- **Reverse colormap** — a checkbox in the Colors group (heatmap date/time, heatmap year/month, heatmap x/y/z, hexbin, scatter, wind rose, tree ring) that appends/strips
  the matplotlib `_r` suffix on the chosen cmap in `values()` (`_reverse_cmap`); no library change.

**Colormaps:** the curated list behind most colormap dropdowns is `widgets/colormaps.py::COLORMAPS` (with
`colormap_combo()` building an editable combo over it) — one list, so the plot settings, the Appearance tab and the
tabs that preview a heatmap offer the same choices. The Scatter XY colour map, the Spectrogram and the 3D surface
tabs keep their own short lists. The **preview** heatmaps (combine variables, derived variables,
flux chain, gap-filling, screening) have no per-plot Colors group; they follow the app-wide
`theme.manager.heatmap_cmap`, editable in **Appearance ▸ Heatmap colours** and persisted with the theme. It applies at
the next render — an already-drawn heatmap is not repainted, since re-pivoting every open tab's heatmap on a colour
pick would be far more expensive than the change is worth. The Plot-menu heatmap tabs keep their own per-plot setting
and ignore it, as does the screening tab's QCF flag heatmap (a fixed 3-colour 0/1/2 scale, `_QCF_CMAP`) and the
Overview panel (a stable reference dashboard).

**Figure export DPI:** `MplCanvas`'s bottom bar has a *Save DPI* spinbox (default 150); its `_SaveDpiToolbar`
overrides the toolbar's Save to export `savefig` at that DPI, so saved images aren't capped at screen DPI.

**Data flow:** **File ▸ Open data file…** shows `OpenDataDialog` — pick one or more files, choose the filetype, and
preview the first parsed rows before loading (parquet via `dv.load_parquet`, other formats via `dv.ReadFileType`).
Selecting multiple files merges them (`MultiDataFileReader`, or `combine_first` for parquet). "Add to current data" (`_add_dataset`) refuses data of another time resolution or off the current time grid, and puts the merged record on one regular grid (`continuous_timestamp_freq`), so one dataset has one resolution (L331). Opening a project that mixes resolutions logs a warning once (`_warn_mixed_resolution`). All reading is library
work, the dialog only orchestrates it. `MainWindow` holds the current DataFrame and pushes it to the visible tab via
`DiiveTab.on_data_loaded(df, created)` (hidden tabs are marked stale and catch up when shown); tabs that present data override that hook to refresh. On startup the app reopens the
last project, else it loads the example data (`_initial_load`). **File ▸ Export data as…** (`_save_file`) writes parquet **or** CSV — the save-dialog filter picks the format,
though an explicit `.csv`/`.parquet` extension the user types wins. The file is written on the worker thread
(`_run_io` → `_export_data`). Parquet goes through `dv.save_parquet(..., enforce_diive_format=True)` (single-level
columns + valid `TIMESTAMP_*` index name); CSV is a plain `to_csv` with the same timestamp-name guarantee.

**Unsaved changes (L324):** `MainWindow._mark_modified` sets `_modified` and puts a `*` in front of the title. It runs
from `_apply_range` (every change to the data, range or variable subset ends there), on `metadata_store.manager.changed`,
`site.manager.changed` and the event signals, and when a menu tab is opened, closed, renamed, moved or pinned. Tab
controls are not tracked. `_mark_clean` clears it at the end of `_set_data` and `_apply_project` and after a successful
save. A note saved in the Metadata explorer emits no signal, so `_has_unsaved_changes` also compares the store's
`user_data()` with its state at the last open or save. A save started before an edit leaves the window modified
(`_edit_count` is compared). `closeEvent`, `_open_project`, `_open_file` (replace only) and `_load_example` call
`_confirm_discard`, which asks through the module-level `ask_save_changes` (Save / Don't save / Cancel). Save runs the
project save (Save as without a project folder) and waits for it, and a cancelled dialog or a failed write stops the
action. Tests that close a `MainWindow` patch `diive.gui.app.ask_save_changes` to return `"discard"`, or the dialog
blocks the run.

**Date-range subselection (`Data` menu):** non-destructive. `MainWindow` keeps the whole loaded record in `_full_data`;
`_data` (pushed to the tabs) is `_full_data` optionally narrowed to `_range=(start,end)` via `dv.times.keep_daterange`.
**Data ▸ Select date range…** opens `DateRangeDialog` (from/to pickers seeded and clamped to the data span); **Data ▸
Reset to full range** clears the window. `_apply_range()` re-derives `_data`, retitles the window with the active
window, enables/disables the reset action, and re-pushes. Engineered features merge into `_full_data`, so they survive a
reset (out-of-range rows align to NaN). All plots and processing then run on the narrowed `_data`; saving writes it too.

**Flux post-processing chain (`tabs/fluxchain.py`):** opened from **Flux ▸ Flux post-processing chain**. A
guided tab for the Swiss-FluxNet chain, covering **Input + L2 + L3.1 + L3.2 + L3.3 + L4.1 + L4.2**. It
collects the flux column + which L2 quality tests to run, the L3.1 storage-correction options (with the storage outlier screen: `screens_storage_by_default` per flux, a user choice kept per flux in `_l31_screen_user`), an optional L3.2
outlier-detection chain (`_level32_steps`: the FluxIT limits test `flag_flux_limits` first when on, then the user's steps), optional L3.3 USTAR filtering, L4.1 gap-filling (MDS drivers with optional QC flag columns, the MDS mode and **Fill long gaps**), and optional L4.2 NEE partitioning, then on a worker thread calls the composable library
callables (`init_flux_data` → `run_level2` → `run_level31` → `make_level32_detector`/`run_level32` →
`run_level33_constant_ustar` / `run_level33_ustar_detection` → `run_level41_*` → `run_level42_partitioning`), shows the deepest level's QCF-filtered
flux as a date/time heatmap (plus the L3.2 QCF distribution / L3.3 scenarios), and — the point of the feature — **Copy
Python** emits the exact runnable script via the library's per-level codegen
(`level2_to_code`/`level31_to_code`/`level32_to_code`/`level33_to_code`/`level41_to_code`/`level42_to_code`). **L3.3 has two modes**
(a Mode selector swaps the inspector page): *given thresholds* (percentile + value rows →
`run_level33_ustar_detection(thresholds={16: ..., 50: ...})`, labels `CUT_16/50/84`, same flags as the constant form)
or *detection* (`run_level33_ustar_detection`, with a Method combo → `detection_mode`, TA/SW_IN pickers, bootstrap
params, MP stratification → `detection_kwargs={'mp_kwargs': ...}` for the MP methods only, and a **Thresholds**
selector choosing **CUT** (one for all years → `CUT_16/50/84`) vs **VUT** (one per year → `VUT_16/50/84`, `mode='vut'`)
— mutually exclusive strategies). A **Filter nighttime only** checkbox (both modes) passes `nighttime_only=True` +
`swin_col`. **Add REF (ONEFlux)** (both modes) passes `reference=True` (40 extra scenarios), and L4.1 then runs
`run_level41_mds` + `run_level41_ustar_reference` (`_level41_cfg()["ustar_reference"]`). With REF on, `_run_level41`
and the codegen order L4.1 as MDS -> REF -> rf -> xgb: rf / xgb take the library default `scenarios=None`
(`select_scenarios`), which leaves out the 40 REF versions but keeps the REF scenario once it is selected (L390). The
REF record (`levels.ustar_reference`) goes to the status line (`_ref_text`) and the report panel
(`result.summary()`), and the REF columns (idstr `L4.1_ref`) to Level 4.1's **Add to dataset**. The saved state keeps
the `l33_ustar` `[value, label]` pairs: labels written by `ustar_scenario_labels` (`CUT_50`, `CUT_0125`) map back to
percentiles (`_label_percentile`), free labels from older projects (`CUT_NONE`, `""`) still run through
`run_level33_constant_ustar`. Older projects restore the old "Detect (moving point, ...)" label as detection with
`oneflux_mp`, "Constant thresholds" as given thresholds, and the old Apply items "CUT (constant)" / "VUT (per-year)"
by prefix. The
script-gen lives in the library (`flux/postprocessingchain/codegen.py`: `chain_to_code` for the full
`run_chain`/`FluxConfig` path, the `level*_to_code` functions for the composable path) because it encodes the API call
shape; the GUI only calls it. Needs real EddyPro-FLUXNET input (FC/USTAR/`*_TEST` columns) —
`load_exampledata_parquet_lae_level1_30MIN`, not the default CH-DAV. Latitude, longitude and UTC offset are read-only
mirrors of Project settings (`site.manager`, followed through `ProjectUtcOffset.changed`) and are not saved with the tab
state, so values from older projects are ignored. Without a configured site, `_run`, the Input level and `_code` refuse
(`_site_missing`). `_results_stale` compares `data.meta` (the values `init_flux_data` used) with Project settings and
keeps the Add buttons disabled while they differ. **Fill long gaps** (L4.1 MDS) follows the mode until clicked (`_mds_fill_user` None, saved as `mds_fill_long_gaps`), and `_level41_cfg` sends `fill_long_gaps` only when the box differs from the mode default (the library's None). **L4.2** (stage 6, `_level42_group`): method and mode combos from `widgets/partitioning_mode.py` (saved as values), driver rows shown per variant from the library's `partitioning_inputs` (`_l42_drivers`), **Gap-filled NEE from** (`gapfill_method`) for the variants that read an L4.1 NEE. `_level42_cfg` is the codegen `level42_cfg`. `_run_level42` calls `run_level42_partitioning` and, with **Add GPP / RECO REF (ONEFlux)**, `run_level42_ustar_reference` with the same drivers in the worker. The REF option is enabled only with the NEE REF configured (`_ref_on()` and L4.1 MDS), and the single L4.2 run refuses while `levels.ustar_reference` is missing. The result shows daily means and cumulative sums of GPP / RECO for one scenario (GUI presentation), the REF percentile per product and time resolution in the status line (`_ref42_text`) and the selection summaries in the report panel. L4.2 is additive across variants as in the library. Because the library keeps L4.2 through an L4.1 re-run, `_level_base(5)` starts an L4.1 re-run from the container L4.2 started from (`_l41_data`), so the confirm prompt's "discard Level 4.2" holds.

**USTAR detection (`tabs/ustar_detection.py`):** opened from **Flux ▸ USTAR detection**. Standalone
friction-velocity threshold detection independent of the chain. Pick NEE/TA/USTAR/SW_IN, a **Method**
(`UstarThresholdDetection` mode, stored as the mode value; projects without it restore as `oneflux_mp`) and the MP
stratification (TA/USTAR classes, forward-mode-n → `mp_kwargs`, enabled for the MP methods only). With **Bootstrap
over years** ticked (default), `UstarThresholdDetection.run()` → **VUT** (per-year, ONEFlux pools the neighbouring
years) + **CUT** (all years), with per-year bootstrap counts and `failures_` in the table and status. Unticked, a
**single seasonal detection** (`UstarMovingPointDetection` → per-season + annual threshold table). The single detection
is MP-only, so CP-only and REddyProc force the bootstrap on (the user's choice comes back on an MP method). Iterations
0 = method default (`n_iter=None`), empty percentiles = method default. Runs on a worker thread;
all detection is library work — the small result plot is the only presentation in the tab (a candidate to move to a
library plot helper if reused elsewhere).

**Gap & coverage dashboard (`tabs/gaps.py`):** opened from **Analyze ▸ Gaps & coverage** (single-instance). Pick a
variable; the right side shows KPI stat cards, a two-panel **gap map** (daily-availability heatmap + gap-spike timeline)
and a table of the longest gaps. The map is **clickable both ways**: clicking a table row highlights that gap on the
timeline (a blue span + ring overlay); clicking the timeline calls `GapStats.gap_at(timestamp)` to find the nearest gap,
highlights it, and selects its table row (a `_syncing` flag prevents the two selections echoing). *All* gap logic is the
library's `dv.analysis.GapStats` — the tab reads `.summary` / `.long_gaps`, calls the per-`ax` `plot_availability_heatmap` /
`plot_gap_spike_timeline`, and the new `gap_at()` lookup; it implements no gap maths itself (separation rule). It defaults
to the gappiest column (`df.isna().sum().idxmax()`) so it's useful on open, and a "long gap ≥ records" spinbox re-runs
`GapStats`. The library's panel `plot_*` methods were made embed-safe (`ax.figure.colorbar`, not `plt.colorbar`) so they
render into the shared canvas — a one-line fix that benefits any embedding caller.

**Driver explorer (`tabs/drivers.py`):** opened from **Analyze ▸ Driver explorer** (single-instance). Answers "what
relates to this variable, and at what lag?" Pick a target; a ranked table lists every other variable by correlation
strength (the `r` cell tinted green/red by sign and magnitude), with its best lag and overlap count; clicking a driver
renders the target-vs-driver scatter (shifted by that driver's best lag). The ranking + lead/lag scan is the library's
new `dv.analysis.rank_drivers(df, target, method=, max_lag=)` (returns `[DRIVER, CORR, ABS_CORR, BEST_LAG, N]`); the
scatter is `dv.plotting.ScatterXY`. The tab implements no statistics — it only collects target/method/max-lag, fills the
table/cards, and renders the selected scatter. Target selection is **live**; method and max-lag apply on a **Rank
drivers** button (the lag scan can be heavier). The table sorts numerically via a small `_NumItem` (compares the stored
value, not the display string). Defaults to a continuous flux target (`NEE_CUT_REF_f`) so the ranking is informative on
open. A natural next step: a "send top-N drivers to Feature engineering / gap-filling" handoff.

**Seasonal-trend & anomaly explorer (`tabs/seasonaltrend.py`):** opened from **Analyze ▸ Seasonal trend & anomalies**.
Pick a variable → its daily-mean series is split into **trend / seasonal / residual** (four stacked
panels), and a second **view** shows each year's **anomaly** vs a reference period (red above / blue below). Everything is
library-backed: `dv.times.resample_to_daily_agg` builds the daily series, `dv.analysis.SeasonalTrendDecomposition`
(STL / classical / harmonic) decomposes it, `dv.plotting.LongtermAnomaliesYear` draws the anomaly bars. The tab only
collects method/robust/view/reference-years, lays out the panels, and renders. STL runs at the annual period (365) with
`robust=False` + Loess `*_jump≈12` so it's sub-second (a **Robust** checkbox opts into the slower outlier-resistant fit).
Variable / view / reference-year changes re-render live; **method/robust apply on Update** (STL is the heavy recompute).
On <2 years of data it shows a friendly message (annual decomposition needs two cycles) and keeps the anomaly view
working. *(Building this surfaced and fixed a real library bug: `stl_decompose` never passed `period` to statsmodels and
called `STL.fit(weights=…)`, which isn't supported — STL had been raising on all real data.)*

**3-D surface explorer (`tabs/surface3d.py`):** opened from **Plot ▸ 3D surface**. Pick a variable →
its date×time-of-day grid is rendered as a GPU-accelerated, rotatable relief — the 3-D analogue of the date/time heatmap.
The numeric grid is the **library's** `dv.plotting.datetime_surface_grid(series)` → `DateTimeSurface` (sanitize + pivot to
a complete date×time matrix; pure domain logic, no rendering backend). Everything else is presentation in the tab. Two
**Style**s: an **extruded heatmap** (default) builds a doubled-coordinate "staircase" `StructuredGrid` (`_extruded_grid`)
so each cell is a flat bar with step-risers between neighbours (open underneath — a draped heatmap, not solid bars on a
base plane), coloured by **cell data** (`_staircase_cell_values`) so every top and riser is one flat heatmap colour with
no gradient blending — a riser takes the *taller* neighbour's value so a bar's front matches its top; NaN cells are removed
via `threshold`. The **smooth surface** style adds optional `subdivide` + `smooth_taubin` rounding. The base is normalised
(hours-vs-days ranges differ wildly), the date axis widened by **Y stretch** (≤100), and rows optionally coarsened by day:
`_bin_rows` block-aggregates every N days (NaN-aware mean/median/max/min) or, for the `rolling mean`/`rolling median`
options, `_roll_rows` slides a centred N-day window keeping full resolution (gaps preserved). Relief height comes from the
exaggeration control. Lighting is flat by default (true colours); an optional **Shadows** toggle (off by default) casts
short shadows from an overhead spotlight via `enable_shadows`, with an adjustable length (`Pyvista3DCanvas.apply_shadows`).

**Camera:** `set_view(vector, viewup, tight=)` frames a fixed direction; the preset buttons (Isometric/Top/Front/Back/
Left/Right + tilted Front 20°/Side 20°, from `_VIEWS`) pass `tight=True` so `_fit_tight` maximises the plot in the viewport
for that orientation, while `frame_default` (loose bounding-sphere fit) is used for framing that must survive rotation.
Two timer-driven animations share one **Speed** knob: **Orbit** (`orbit_step`, turntable with a sine rise-and-fall sweep)
and **Flyover** (`fly_to`, a low pass whose look-point sweeps the whole record, camera trailing in cross-section-width
units so it starts close regardless of record length); either stops on any camera interaction (a VTK observer via
`on_interaction_start`) or when a preset is picked. On load / new variable the tab frames to the tight Isometric view;
a settings tweak re-renders in place and keeps the current view. Because a render during tab construction (before the GL
window is realised) can mis-bake the shadow map, `Pyvista3DCanvas.on_first_show` re-renders once the widget is actually
shown.

**Export:** **VR (.glb)** builds a dedicated textured mesh (`_build_export_surface`) — per-cell boxes for the extruded
style (`_extruded_box_geometry`, one texel per bar so every face is uniform) or a UV-mapped sheet for the smooth style —
with the colormap baked into an **emissive** texture (viewers like PowerPoint ignore per-vertex colours and unlit-style
emissive avoids their lighting washing the colours out; saturation is boosted via `_EXPORT_SATURATION`), exported to a true
binary `.glb` through `trimesh`. **3D print (.stl)** writes a watertight solid with a base plate (`_printable_solid`).

3-D uses `pyvista` + `pyvistaqt` + `trimesh` (VTK-based), installed by the `gui` extra. They are lazy-imported, so
`import diive.gui.app` does not load VTK; if they are missing, the tab shows an install notice
(`widgets/pyvista_canvas.py::pyvista_available`) instead of failing. Install: `uv sync --extra gui`.

**3-D X/Y/Z coordinate surface (`tabs/surfacexyz.py`):** the coordinate sibling, opened from **Plot ▸ 3D surface
(X/Y/Z)**. `SurfaceXYZTab` **subclasses** `Surface3DTab` and overrides only the data source — everything else (relief
controls, camera presets, orbit/flyover, glTF/STL export, the whole render/mesh pipeline) is inherited. It renders an
arbitrary Z over two chosen X and Y variables instead of the calendar grid: pick the three via an X/Y/Z `ColumnPicker`
(`_build_top_controls`; drag a name from the list — the shared explorer list is made a drag source via the base's new
`list_draggable` flag — onto a `DropComboBox` field), and the scattered points are gridded by the **library's**
`dv.analysis.GridAggregator` (equal-width bins, Z aggregated per cell) in `_grid_data`, whose `df_agg_wide` (Y-index ×
X-columns) feeds the shared `_render_surface`. Extra controls: **Bins (X/Y)** and **Z aggregator**. Empty bins stay empty —
the tab sets `_drop_gap_risers = True` so `_staircase_cell_values` keeps a riser only between two measured cells (no walls
drape to the base at a measured↔missing edge, unlike the dense date/time grid which keeps `_drop_gap_risers = False`).
**Copy Python** emits `surface_xyz_to_code` (`core/plotting/codegen.py`, GridAggregator + a matplotlib 3-D surface).

**Spectrogram explorer (`tabs/spectrogram.py`):** opened from **Analyze ▸ Spectrogram** (single-instance). Pick a
variable → a spectrogram (short-time FFT) shows how the strength of its cycles changes over time, with a plain-language
**explanation label** above the plot describing what to look for (the bright 1-cycle/day diel band, overtones, the
window trade-off). The transform is `dv.analysis.spectrogram`; the tab maps the record-based result onto **calendar
time × cycles-per-day** axes — records-per-day is inferred from the index spacing, and each segment centre is mapped to
a real timestamp through the non-NaN sample index so the time axis stays correct even across gaps. Window length /
overlap / window function recompute on **Update**; the frequency-axis limit and colormap are live re-renders. The GUI
does no signal processing — it only calls the library and arranges the output.

**Feature engineering:** opened from **Variables ▸ Feature engineering** (a menu-activated tab — `registry.MENU_TAB_CLASSES`
— not shown until selected, and closable; always-on tabs have their close button removed). It runs `FeatureEngineer`
(library) on user-selected variables and emits the new columns via a `featuresCreated` signal; `MainWindow` merges them
into the dataset, records them in a `created` set, and re-pushes. The plotting list tags created columns with a pink
**✦ NEW** pill (delegate `CREATED_ROLE`). Heavy runs go on a worker thread; progress shows in the Log tab. The created
columns are also listed explicitly in a "Newly created features" panel in the tab. Three fixed-width columns
(available / selected / settings) packed left keep it compact. **Timestamp features and the continuous record number
need no selected variable** (they derive from the index) — the run only requires a selected variable when a per-variable
stage (lag/rolling/diff/EMA/poly/STL) is enabled.

**Events (`gui/events.py`, `tabs/events.py`, `widgets/add_event_dialog.py`):** mark *when something happened* —
fertilization, harvest, grazing, a management step. Open **Data ▸ Add event…** (or the **Data ▸ Events** tab) and pick
a single date/time, a from/to range, or a start + duration (calendar pickers). The model is the **library's**
`dv.events`: an `Event` (instant or period), `event_to_flag(event, index)` (the 0/1 yes/no column), and
`overlay_events(ax, events, axis=, colors=)` (the line/span overlay; `colors` is an optional `{category: hex}` override
map). The GUI holds the live list + a `visible` toggle **+ a user `categories` palette** (`{name: hex}`) in the
`events.manager` singleton (like `site.manager`; also a `focus_requested` signal and `duplicate`/`shift`/`request_focus`
helpers); the Events tab presents the events as a **reflowing board of cards** (`widgets/flow_layout.py::FlowLayout`) on a
soft-grey board (so the white cards stand out), one per event — soft shadow, coloured left accent + category pill (with a
stable per-category glyph), title + date settings, a relative-time hint, a position-in-record mini bar (`_SpanBar`) and a
description preview, **accented by its category colour and sorted by start date**. Each card: double-click-to-edit, a
**trashcan** delete (`icons.trash_icon`, reddening on hover), and a **⋯ menu** (show on the Overview, edit, duplicate,
shift ±1 day). The board has a **filter** field (name/category), a **Group** combo (None / Category / Year → light section
headers) and a **Density** combo (Comfortable / Compact), plus a dashed add-event ghost card, **Add event…**, **Manage
categories…** (`widgets/category_dialog.py::CategoryDialog` — add / rename / recolour / remove categories, palette seeded
with generic `category1/2/3` and the last one undeletable; `categories_changed` repaints cards + overlays without
rebuilding columns), and a master **Show events on plots** checkbox (mirrored by a checkable Data-menu action). "Show on
the Overview" fires `events.manager.request_focus(start, end)` → `MainWindow._focus_event_on_overview` → switches to the
Overview and `OverviewTab.focus_on(start, end)` zooms the linked datetime panels onto the event. A category's colour
overrides the library default everywhere via `Event.resolved_color(i, colors=...)` — consistent on the cards and the plot
overlays. `EventsTab.save_state`/`restore_state` persist the group + density choices with a project. Each event becomes a real `EVENT_<name>` 0/1
column (1 = the event took place). Events with the same name share one column, which ORs their flags (L335). `MainWindow._sync_event_columns` reconciles those columns to the event list on every
`events.manager.changed`, tracking the ones it created (`_event_columns`) so it never drops an `EVENT_`-named column that
came in as plain data. The Overview draws the overlays (`_overlay_events`): a dashed line for an instant and a shaded
band for a period on the time-series/cumulative/daily panels (labelled on the time series), and a horizontal line/band on
the date/time heatmap (date is on its y-axis). Events persist in GUI prefs (`config` `"events"`) and inside projects
(`extras["events"]`), and `_set_data` rebuilds their columns on whatever data is loaded so they survive loads.

**Project settings & notes wall (`tabs/site.py`):** the Project settings tab's form writes author/description/site to
`site.manager`; the otherwise-empty right side holds a **`NotesWall`** (`widgets/notes_wall.py`) — a free-positioning
pinboard of sticky-note cards (drag by the header bar, resize by the corner grip, recolour from a palette, delete). The
wall mirrors its `state()` into `site.manager.notes` on every edit (a plain attribute set — no `changed` signal — to
avoid a rebuild loop), and rebuilds from the store only when the notes genuinely differ (e.g. a project was opened). It
reuses the existing site persistence, so notes travel with the project (`extras["site"]`) and GUI prefs with no
`app.py` change. Pure presentation (cards/colours/positions); card text colour is the WCAG-contrast pick.

**Cumulative provenance + tolerant project metadata (library, `diive.core.metadata`):** `MetadataStore.record_derived`
makes a new column **inherit its parent's full history** on first creation (a *copied* snapshot), so a chain like
`FC → FC_LOCALSD → FC_LOCALSD_HAMPEL` shows all three steps in the explorer, not just the last. `MetadataStore.rename`
re-keys records and rewrites parent/provenance links. `MainWindow._rename_variables` renames the store before the
data, so a refused rename leaves both unchanged and shows the error, and it first drops a store record under a target
name that is no longer a column (L337). Deserialization is **tolerant of older project layouts**:
`VariableMetadata.from_dict` accepts an aliased/missing name and either the current `{tag: source}` dict or an older
bare tag list (`_coerce_tag_sources`), and `load_dict` skips malformed entries instead of failing the whole project
load — so a stale `.diive` folder still opens with whatever metadata is recoverable.

**Shared variable list (`VariablePanel`):** every tab's left list MUST be this one widget so styling, pills, filtering
(separator-insensitive subsequence), and width are identical everywhere. Its width is a shared appearance setting
(`theme.manager.list_width`, editable in Appearance). `run_with_loading(name, fn)` shows a busy indicator on the clicked
variable + wait cursor while `fn` (a synchronous matplotlib render) runs — a static cue, since the render blocks the
event loop (true animation would need off-thread Agg rendering). A call made while a run is still queued replaces its
`fn`, so a burst of pushes or clicks renders once, for the latest request; `flush_pending()` runs a queued render at
once for a caller that must act on the result (the Overview's `focus_on`).

**Variable list stays in sync:** every data change (file load, feature add) goes through `MainWindow._push_data()`,
which calls `on_data_loaded(df, created)` on the visible tab only (`_deliver`). Every other tab is marked
`_data_stale` and catches up when shown (`currentChanged` -> `_on_current_tab_changed`), so hidden tabs don't
re-render on every change. A menu tab gets the current data on open and is then subscribed; on close it's removed.
Pinning a stale tab first brings it up to date.

**Rename / delete a variable (any tab):** the `VariablePanel` right-click menu offers **Rename…** and **Delete…**
everywhere — both route through `metadata_store.manager` (`request_rename`/`request_delete` → `renameRequested`/
`deleteRequested`, connected once in `MainWindow`), so no per-tab wiring is needed (same pattern as `editRequested`).
`MainWindow._rename_one_variable` prompts + checks for collisions, then `_rename_variables` renames the column in
`_full_data`, remaps the `created` set, and calls the library `MetadataStore.rename(mapping)` (which re-keys records and
rewrites parent/provenance links so lineage survives). `_delete_variable` drops the column. Both are non-destructive to
the source file and re-derive the active range so every tab refreshes. The **Rename variables** tab (Variables menu) reuses
this: bulk prefix/suffix emits `variablesRenamed`, and a row double-click calls `request_rename`.

**Newly created variables surface in the Overview.** When columns are added (outlier/feature tabs → `featuresCreated` →
`_add_features` → push; `_add_features` asks before a new column replaces an existing one, L334), `OverviewTab.on_data_loaded` diffs the incoming `created` set against the previous one to find
the **new** columns and: clears the list's fuzzy filter (so a non-matching new name isn't hidden), `scroll_to`s the new
row, and auto-selects/plots the new variable (skipping its `FLAG_…_TEST`). The **variable subset is app-wide** — it
narrows `MainWindow._data` (see `_apply_var_subset`/`_reset_var_subset`), so every non-pinned tab (not just the Overview)
sees only the chosen variables; the Overview holds no subset state of its own.

**Tab UX & pinning:** tabs are movable (drag), renamable (**left** double-click → `_rename_tab`), and menu tabs carry a
custom visible "×" (`icons.close_icon`); the always-on Overview/Log are not closable (a `tabCloseRequested` for them —
incl. middle-click — is ignored). `tabBarDoubleClicked` fires for any button, so an `eventFilter` on the tab bar records
the double-click button and `_rename_tab` ignores middle/right ones. **Right-click a menu tab → Pin** freezes it on its current dataset: pinned tabs
(`MainWindow._pinned`) are skipped by `_push_data` (cheap — references + pandas Copy-on-Write) and show a pin glyph
(`icons.pin_icon`); unpin re-syncs. Overview/Log are never pinnable. The app/taskbar icon is drawn from the splash
motif (`splash.app_icon`); a Windows AppUserModelID is set in `_create_application()` (`gui/__init__.py`) so the taskbar uses it. `launch()` creates the app and paints the splash before importing `diive.gui.app`; menu tabs are imported on first open (`registry.LazyTab`); the startup load reads its data on a worker thread.

**Hover tooltip (`HoverAnnotator`):** `MplCanvas` attaches one in its constructor; it works on every figure rendered into the
canvas (Overview, plotting tabs) with no per-tab wiring. On mouse-move it shows a small box with the value under the cursor:
**line** artists snap to the nearest sample along x (`np.nanargmin` over |x - cursor| on the unit-converted floats from `get_xdata(orig=False)`,
not the raw datetimes. Argmin, not `searchsorted`, so non-monotonic lines such as the per-month diel cycle snap correctly) and show a marker; **`pcolormesh`** heatmaps read the cell from the
grid (`get_coordinates()` + reshaped `get_array()`, cached per draw), and 2-D **`AxesImage`** heatmaps (the date/time heatmaps of the Overview, the Heatmap date/time tab and the previews, drawn with `as_image=True`) from their extent and array. A line thinned for drawing carries its full record in `_diive_hover_xy`, which the hover reads instead. Scatter pixel positions are cached per draw (sorted by x) for the 2-D nearest-point pick. It renders by **blitting** (cache the background on
`draw_event`, redraw just the annotation on move), so it never forces a full repaint. Pure presentation — no data/domain logic —
so it lives in the GUI. A **"Hover values"** checkbox in the canvas's bottom row (next to the navigation toolbar) toggles it
(`hover.set_enabled`); the toolbar's own x/y coordinate readout is disabled (`coordinates=False`) since the tooltip replaces it.

**Editable-field styling:** every editable input (`QLineEdit` / `QSpinBox` / `QDoubleSpinBox` / `QComboBox`) gets a tinted
background (the `INPUT_BG` theme token) in `theme.build_qss`, so it's obvious what can be edited; read-only areas (lists,
the flux summary box) stay plain. `INPUT_BG` is editable in the Appearance tab like the other tokens.

**Parameter tooltips from docstrings (not hardcoded):** `diive.core.utils.docstrings.param_docs(obj)` (library) extracts
`{param: description}` from Google-style `Args:` sections and class attribute docstrings (e.g. `FluxConfig` fields). Tabs
map each control to its library param and `setToolTip` from that — the plot-settings panel (`_apply_tooltips`, over the
`plot()` method) and the flux-chain tab (over `init_flux_data` / `FluxConfig` / `run_level2`). Help text stays in sync
with the library automatically; add a control → it gets a tooltip for free if the param is documented.

**Output console:** the **Log** tab (`LogTab` → `ConsolePanel`) mirrors diive's Rich output in colour. It registers a
Rich mirror console via `add_console_sink` (in `diive.core.utils.console`) — the library tees its output to any
registered sink; the panel renders the ANSI stream into a `QTextEdit`. The redirect hook lives in the library; the
panel only renders.

## PySide6 gotchas baked into this code

- **Keep tab instances alive.** `MainWindow` stores tabs in `self._tabs`; Qt owns the QWidgets, but the Python tab
  objects (holding the signal slots) would otherwise be garbage-collected and their signals go inert.
- **A stylesheet touching `QListWidget::item` disables per-item `setBackground`/`setForeground`.** Row colouring is
  therefore done in `VariableDelegate.paint`, not via item roles.
- **A `QPainter` on a device carrying a `devicePixelRatio` applies that transform itself.** `icons.py::_canvas` used to
  call `p.scale(dpr, dpr)` on top of it, so every 16-unit glyph was drawn `dpr` times too large and ran off its icon
  box. It is a no-op at 100% display scaling and only shows on a scaled (4K) screen, which is why it survived so long —
  allocate the bitmap at `_SIZE * dpr`, set the ratio, and then paint in plain logical units.
- **A widget stylesheet applies to the widget AND its children — including a dialog parented to it.** A colour swatch
  styled with a bare `QPushButton { background: … }` rule repainted every button inside the `QColorDialog` it opened
  (OK/Cancel/Pick Screen Color) in the picked colour. Scope such a rule to the widget's own `objectName`
  (`QPushButton#colorswatch { … }`); see `tabs/settings.py::_ColorSwatch` and `tabs/combine_variables.py::_ColorButton`.
- **The matplotlib Qt toolbar recolours icons from the widget palette.** `MplCanvas` sets a light palette *before*
  building the toolbar so icons stay dark on the white background (otherwise white-on-white on dark system themes).
- **Use synchronous `canvas.draw()`, not `draw_idle()`,** after a user action so the plot updates immediately.
- **Combo-box popups show a native frame/shadow as black bars** on the frameless translucent window. `widgets/combo.py::
  install_combo_popup_fix(app)` (called in `_create_application()`) installs one app-wide event filter that re-flags every popup
  container frameless + no-shadow + translucent at creation — fixes all dropdowns from one place.
- **`QMenu` popups render black** the same way (the menu *is* the popup, so the combo trick can't catch them — Polish/Show
  don't route through the app filter reliably). Build every context menu with `widgets/menu.py::studio_menu(parent)`,
  which applies the frameless/no-shadow/translucent + `#studiomenu` treatment the QSS rounds into a white card.
- **Drawn glyphs, not font characters, for tiny buttons.** Unicode marks like `⋯` are missing from many fonts and render
  blank (the card's "more" button was invisible). Use a `QPainter`-drawn icon (`icons.dots_icon` / `locate_icon` /
  `trash_icon`) instead.
- **The global `QWidget { background: CANVAS }` QSS rule paints every widget white.** A tab wanting a different surface
  (e.g. the Events board's grey) must set its own `#objectName` background *and* give child labels
  `background: transparent`, or they stay white.
- **`DiiveTab` is a plain `ABC`, not a `QObject`** — class-level `Signal`s on it won't bind. Put tab signals on a
  small `QObject` helper (see `FeatureEngineerTab`).
- **matplotlib renders synchronously** on the GUI thread (blocks the event loop), so loading indicators are static
  cues, not smooth animations.
- **Hover snapping must use `line.get_xdata(orig=False)`** (the unit-converted floats), not `get_xdata()` (the raw
  datetimes). `event.xdata` and `transData` are in the converted coordinate system; mixing the two snaps to the wrong
  point and breaks `num2date`. The `HoverAnnotator` re-captures its blit background on every `draw_event`, so it stays
  correct across re-renders, pan/zoom, and resize.
- **Constrained layout is frozen after the initial render, but re-solved on resize.** `constrained_layout` re-solves on
  every draw, so during interactive pan/zoom the panels jump as tick-label widths change. `MplCanvas.draw()` turns the
  layout engine off (`set_layout_engine("none")`) once the panels are placed; each new render re-enables it via
  `MplCanvas.reset_layout()` (call that, not `fig.clear()`, when building panels directly — e.g. the Overview's gridspec).
  **But** the first render happens at the tiny pre-show canvas size, so the frozen layout must adapt when the widget gets
  its real size: `_solve_layout` briefly re-enables constrained, solves via `draw_without_rendering()`, and re-freezes.
  `_on_resize` (on `resize_event`) runs it at once for the first resize after a render and debounces the rest
  (`_RELAYOUT_DELAY_MS`), so dragging a window edge or splitter solves once when the size settles. Pan/zoom never
  resizes, so it stays frozen there. Forgetting the resize half leaves panels collapsed. The render is deferred too: the figure canvas (`_ResizeDeferringCanvas`) drops matplotlib's per-event redraw during a resize of a visible canvas and paints the last frame scaled until the settle render; the hover skips blitting while its background's size differs from the figure's.
