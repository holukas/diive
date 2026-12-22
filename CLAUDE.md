# CLAUDE.md - diive Development Guide

Version history: `CHANGELOG.md`. Per-symbol detail lives in the docstrings; this file keeps only rules, decisions and traps the code does not make obvious.

## Behavioral Guidelines

**Bias toward caution over speed. For trivial tasks, use judgment.**

**Think before coding:** State assumptions explicitly. If multiple interpretations exist, present them. If something is unclear, ask. Push back when a simpler approach exists.

**Simplicity first:** Minimum code to solve the problem. No speculative features, abstractions for single-use code, or error handling for impossible scenarios.

**Surgical changes:** Touch only what you must. Don't "improve" adjacent code. Match existing style. Mention unrelated dead code — don't delete it. Remove only imports/variables that YOUR changes made unused.

**Goal-driven execution:** For multi-step tasks, state a plan with verifiable success criteria before coding.

## Environment

Python 3.12-3.13, `uv`. Minimum pins in `pyproject.toml`.

```bash
uv sync                              # core + dev
uv sync --all-extras --all-groups    # everything (extras gui/db/all + groups dev/build)
uv run pytest tests/test_gapfilling.py -v
```

Optional parts are extras: `gui` (PySide6 plus PyVista/VTK for the 3-D tabs), `db` (`influxdb-client`, imported lazily), `mcp` (the local MCP server `diive-mcp` in `diive/mcpserver.py`, which imports `mcp` only in `build_server()`; not part of `all`) and `all` (= `diive[gui,db]` plus JupyterLab for the working group's database notebooks; JupyterLab deliberately has no public extra, users bring their own notebook setup). `dev` and `build` are dependency groups. `--all-extras` leaves out only `build`. pip users get the dev tools with `python -m pip install -e ".[all]" --group dev` (pip 25.1+). The `db` group was removed on 2026-10-20 (it duplicated the extra), so `uv sync --group db` now fails: use `--extra db`. The `gui3d` extra was folded into `gui` the same day. The database tabs are internal for now: without `influxdb-client` the GUI hides **File ▸ Database**, and the public exe leaves it out even if installed (internal build: `build_gui.ps1 -WithDb`, which sets `DIIVE_BUILD_DB=1` for the spec).

## Repository rules

**`.claude/` is not in git:** it lives in the external data folder `F:\Sync\luhk_work\dev-data\diive-data\.claude\` and is linked into the repo root as a directory junction. On a new machine: `New-Item -ItemType Junction -Path .claude -Target <that folder>`. Its `settings.local.json` sets `autoMemoryDirectory` to `F:\Sync\luhk_work\claude\memory\diive\`, so both machines share the memory notes.

**`devnotes/`** holds internal working documents (excluded from the sdist, outside `docs/`): `CODE_REVIEW_FINDINGS.md` (entries `L1`… and `G1`–`G9`, severity classes `S1`–`S5`), `COVERAGE_GAPS.md`, `GUI_PERFORMANCE.md` (re-measure with `devnotes/gui_timing_pass.py`), `TODO.md` (planned features, e.g. monthly records). Items carry a status box (`[ ]` open, `[x]` fixed with its commit, `[-]` won't fix, with reason), a file anchor and evidence. Update the matching entry when you fix something it lists; add new findings there, not in the repo root.

**[CRITICAL] Keep `diive/__init__.py` lazy.** Namespaces (and `diive.io`'s `binary`/`formats`) resolve via PEP 562 `__getattr__`. A plain `from diive import <namespace>` re-imports sklearn/xgboost/shap/statsmodels on `import diive` (~1.4 s). New namespaces go in `_LAZY_SUBMODULES`, the `TYPE_CHECKING` block, `diive.__all__` **and** `packaging/diive_gui.spec`'s `hiddenimports` (PyInstaller cannot follow `__getattr__`). `tests/test_imports.py` checks all four.

**[CRITICAL] `core/` must not import from `gapfilling/`, `flux/` or `preprocessing/`.** Their `__init__`s pull in the ML stack, and it caused a real import cycle (why `prediction_scores` lives in `core/ml/scores.py`). If one leaf function is genuinely needed, import it inside the function (see `aggregated_as_hires` in `core/dfun/frames.py`).

Raw 10/20 Hz tooling moved to [dyco](https://github.com/holukas/dyco); diive starts at averaged flux data.

## Flux partitioning and uncertainty (faithful ports — do not "fix")

Four NEE partitioning ports coexist, with column suffixes `*_NT_OF`, `*_NT_RP`, `*_DT_OF`, `*_DT_RP` (nighttime / daytime, ONEFlux / REddyProc). They are Level 4.2 of the chain. Users pick one like an MDS mode: `PartitioningNEE(method='nighttime'|'daytime', mode='oneflux'|'reddyproc'|'diive')` (`partitioning/nee.py`), `run_level42_partitioning`, `FluxConfig.partition_method`/`partition_mode`, one GUI tab. `mode='diive'` is the default, as for MDS; `mode='oneflux'` (ICOS) is the bitwise reference. The four classes are the backends, and the switch must stay bit-identical to calling them directly. Parity numbers and implementation detail are in each module's docstring.

**`mode='diive'` is where fixes of ONEFlux behaviour go** (as `FluxMDS(mode='diive')`), never into `'oneflux'`. Its backends are subclasses of the ONEFlux ports, `NighttimePartitioningDiive` / `DaytimePartitioningDiive`, with columns `*_NT_DV` / `*_DT_DV` and chain variants `nt_dv` / `dt_dv` (`level42_nt_dv`, `L4.2_dt_dv`). A class attribute selects the tag (`_TAG`) and each fix (`_ZERO_DARK_GPP`). The one deviation so far is daytime: GPP is 0 where `SW_IN` is 0 and ONEFlux's `gpp_vpd` divides 0 by 0, because a large `k` underflows the float32 VPD term (#446, `_gpp_vpd`). Every value that ONEFlux gives as a number stays bitwise the same. Nighttime diive is the ONEFlux port unchanged under DV names. Parity harnesses compare `'oneflux'` only.

- **`*_DT_OF` reproduces a real ONEFlux 1.3.7 bug by default:** the alpha-at-starting-guess guard never fires under float32. `reject_alpha_at_start=True` applies the intended check. The L4.2 chain and the GUI use the default.
- **`*_DT_OF` at L4.2 removes the days around a broken fit from all USTAR scenarios of a year** (`partition_nee_daytime_oneflux_scenarios`), because ONEFlux keeps one error file per year and product, not per u\* percentile. The scenario order decides which fits break (L211).
- **Both ONEFlux ports reproduce ONEFlux run under NumPy 1:** nighttime bitwise, every daytime fit bitwise, in 36 harness runs (CH-DAV 2016/2019, CH-LAE 2017-2019, FLUXNET v1.3 FI-Hyy, FI-Var, IL-Yat, AU-GWW, GF-Guy 2023/2024, DE-Hai 2020/2024, and hourly US-Ha1 2023/2024, US-MMS 2022/2023 and CH-DAV 2016 averaged to hourly). ONEFlux itself run under NumPy 2 gives different results (e.g. its alpha check starts firing) and is not a target.
  - Hourly data (L218): the daytime port copies ONEFlux's half-hourly grid (`library.create_data_structures`: every record twice, the first copy 30 min earlier) and keeps the first copies (`check_cleanup_dt`, `[::2]`). The nighttime port partitions hourly records as they are, as ONEFlux does.
  - Three ONEFlux behaviours found at the FLUXNET sites: no night at polar day/night (L214). A daytime window without measured night records falls back to record 0 and needs the gap-filled NEE (`nee_f`, optional, L4.2 passes the L4.1 fill, L215). After a rejected window, E0 is the leftover LloydTemp value (L216).
  - Parity depends on reproducing NumPy-1 value-based casting explicitly (NumPy 2 / NEP 50 promotes differently): float32 residuals in `leastsq` (its step size follows the residual dtype), the daytime look-up SD via `_tstd_oneflux` (passed to the MDS cascade as `sd_func`), and the best beta start chosen on float32 RMSE (ties).
- The float32/float64 choices in the ONEFlux ports are deliberate parity decisions, documented at each site. Don't normalise dtypes.
- **Both REddyProc ports reproduce native REddyProc 1.3.4:** nighttime ~1e-15, daytime mostly <1e-4, up to 0.02 in single half-hours of ill-conditioned windows, annual sums 0.001 % (CH-DAV 2016/2019, CH-LAE 2017-2019, the six FLUXNET sites above). In windows with only 10-17 records the x87/GP last-bit difference can flip a window (accept vs reject, or the alpha-fixed refit): up to ~3 umol m-2 s-1 in single half-hours and ~2 % in annual RECO (FI-Hyy 2023, AU-GWW 2023, L217, won't fix). The ports copy R's own numerics (`nls`, LINPACK QR, `optim` vmmin, mlegp's SFMT-seeded simplex + lbfgs, R's `exp` double rounding), so replacing any of them with a scipy/numpy call breaks parity. What remains is R-on-Windows x87 `exp()` and 80-bit `sum()`. Don't chase it. E0 is capped at 450, not 350: `sMRFluxPartition` passes the temperature as `FP_Temp_NEW`, so REddyProc's `Tair` branch never runs (L201).
- **Parity harnesses** (outside the repo): `diive-data/references/oneflux_parity/` and `reddyproc_parity/`. Re-run the matching one after any change to a port.
- REddyProc ports and ONEFlux nighttime `sunrise_sunset` keep their own potential-radiation routines for parity. Everything else uses `dv.variables.potrad` (ONEFlux `get_rpot` port, period mean).

**`FluxMDS` modes.** `mode='diive'` (default) is ONEFlux's rules plus the Vekuri et al. (2023) symmetric mean in methods 1/2. The symmetric mean applies to daytime only (SWIN >= 20 W m-2, the paper's day definition, where REddyProc's `Vekuri23` uses 10) and counts ties in both halves (ONEFlux `gf_mds`). Measured records are left out of their own prediction (leave-one-out), because with the symmetric mean a record would echo itself in the scores. The paper recommends the symmetric mean at least above 60 N. Making it the default rests on our own validation at 8 forest sites (68 N to 30 S, `diive-data/references/mds_vekuri_validation/`): lower annual balance error at 6 sites (strongest in the north and the tropics), neutral at two drylands, slightly worse at deciduous DE-Hai (daytime error already negative, likely leaf-out/leaf-fall days mixed in the 14/28-day windows, untested). Don't change the default on a single-site result. `mode='oneflux'` is the bitwise ONEFlux reference: every parity harness or test against ONEFlux must pass it, with `fill_long_gaps=True` when comparing against `gf_mds`/`nee_proc`. By default `mode='oneflux'` removes long gaps as ONEFlux's 2025 FLUXNET product step does (`gapfilling/longgaps.py`, bitwise to `get_indices_to_filter`, L397). In the chain the NEE REF selection and L4.2 read the full fill from the MDS instances (`get_gapfilled_target(full=True)`), as nee_proc and ure do, and only the output columns are masked. `mode='reddyproc'` switches the cascade to `rules='reddyproc'` (REddyProc 1.3.4 `sMDSGapFill`: inclusive look-up window ends, look-ups to +/-70 d, diurnal cycle +/-7..210 d, every gap > 60 d unfilled, L210). Neither reference mode uses leave-one-out.

**MDS cascade** (`gapfilling/similarity.py::mds_gapfill_cascade`) has exactly two callers: `FluxMDS` and the `*_DT_OF` NEE uncertainty. **Edge handling differs on purpose**: `FluxMDS` uses `edge='trim'` (C `gf_mds` reference), the daytime uncertainty `edge='clip'` (ONEFlux Python reference, which produced FLUXNET2015). Don't unify them. `edge='trim'` also selects gf_mds's diurnal-cycle sampling (by record position, windows 13, 19, ... days) and its time-order summation; with those, `FluxMDS(mode='oneflux')` reproduces compiled `gf_mds` bitwise (65 runs, CH-DAV + CH-LAE; harness `diive-data/references/mds_parity_oneflux/`). ONEFlux `nee_proc` gives the gap record its gap-filled driver but samples only measured drivers: opt-in via `swin_qc`/`ta_qc`/`vpd_qc` (0 = measured, NaN = no info; also on `run_level41_mds` and `FluxConfig.mds_*_qc`), bitwise to `nee_proc` (L209). Re-run that harness after any change to the `'trim'` path. `mode='reddyproc'` is checked against native REddyProc in `mds_parity_reddyproc/` (L210). The cascade is dtype-preserving.

**`RandomUncertaintyPAS20` is not an MDS caller.** It shares only the similarity tolerances, with its own window loop, so cascade changes don't reach it. Its cumulative is NaN-safe quadrature, not an object-dtype `ufloat` cumsum (one NaN must not poison the tail).

**Units for these ports are stated in docstrings, not validated** (VPD in kPa by default via `vpd_in_kpa=True`). Don't add unit-guessing warnings or EddyPro-specific hints; the caller owns units. This covers the library. The GUI's MDS tab may keep its warning when the VPD column name (`hPa`/`kPa`) contradicts the "VPD in kPa" box.

## USTAR threshold detection (faithful ports: do not "fix")

`UstarThresholdDetection(mode=...)` (`flux/lowres/ustar_detection.py`) is the entry point, as `FluxMDS(mode=...)` is for MDS. `mode='oneflux'` (default, ICOS and FLUXNET2015) runs ONEFlux moving point (`UstarMovingPointDetection`) and change point (`UstarChangePointDetection`) per calendar year, 100 draws each, and pools them: the VUT of year Y from years Y-1 to Y+1, the CUT from all years, nearest-rank percentiles (`oneflux_percentile`). `'oneflux_mp'` and `'oneflux_cp'` use one method. `'reddyproc'` runs `UstarReddyProcDetection` (REddyProc 1.3.4, 200 values per year, R type 7 quantiles 5/50/95). Its CUT (all years pooled) is a diive extension. Level 3.3 selects the mode with `run_level33_ustar_detection(detection_mode=)` and `FluxConfig.ustar_bootstrap_detection_mode`. `UstarBootstrapThresholds` (3-year data window, higher thresholds, L378) and `UstarVekuriThresholdDetection` (not a published method) are deprecated.

- **Parity:** MP is bitwise to the compiled ONEFlux `ustar_mp` C in 21 cases. CP equals the 8 digits ONEFlux writes in all 1000 values of 10 site-years. REddyProc is bitwise at every stage, including the 199 resamples, in 4 cases. Harnesses (outside the repo): `diive-data/references/ustar_parity/mp/`, `cp/`, `reddyproc/`. Re-run the matching one after any change to a port. The CP reference is the compiled MATLAB `ustar_cp` of ONEFlux, run in WSL on MATLAB Runtime R2018a (`~/mcr`).
- **Reference quirks reproduced on purpose** (L357-L377). ONEFlux MP: bootstrap seasons cut by row position with a 47-row leap-year offset, one big season stays for all later draws, one failed draw drops all MP values of the year, UCRT `qsort` tie order. ONEFlux CP: the port follows the code, not Barr et al. (2013), and a year needs 4000 valid night records (CH-Dav fails every year, as at ICOS). REddyProc: a year with fewer than 3000 night records is pooled into one season, seasons crossing the year boundary change year in the bootstrap, and year values depend on the neighbouring years in the input.
- **ONEFlux-mode input is rounded to `%g`** (6 significant digits, as `qc_auto` writes the yearly files, `_qc_auto_text`) and each year is padded to its full grid. Without the rounding a few records fall into another class.
- **Random draws:** `random_state=42` by default. `random_state='oneflux'` draws the CP resamples from MATLAB's default stream, continued over the years in order (runs sequentially), so CP equals ONEFlux. MP is then unseeded, because ONEFlux seeds it with the clock. The Windows ONEFlux build draws only rows 0-16383 (`RAND_MAX`), diive draws all rows as on Linux (L357).
- **`nighttime_only`** (L3.3 functions, u\* flag classes, `FluxConfig.ustar_nighttime_only`): filter only records with SW_IN below 10 W m-2 or missing, as REddyProc. The default (False) filters day and night, as ONEFlux.
- **One L3.3 entry point for percentile scenarios:** `run_level33_ustar_detection` detects (default, CUT_16/50/84 unchanged) or takes `thresholds={p: value}` (per year `{year: {p: value}}` for `mode='vut'`) with the same labels; `levels.ustar_scenarios` records detected or given. `run_level33_constant_ustar`/`_variable_ustar` stay as the free-label lower level.
- **REF (ONEFlux `NEE_CUT_REF`/`NEE_VUT_REF`):** `reference=True` adds the 40 percentiles 1.25..98.75 (whole percentiles keep `CUT_50`, others get four digits in hundredths, `CUT_0125`, `ustar_scenario_labels`; the label check compares whole `_label_` tokens, so `CUT_16` next to `CUT_1625` is fine), `run_level41_ustar_reference` selects after MDS (`ustar_reference.py`, bitwise to nee_proc, harness `diive-data/references/ustar_parity/ref/`). Quirks reproduced: masking by the QC of the 98.75 version, record counts 720/240 also for hourly data, YY of one year = MM. `run_chain`: `FluxConfig.ustar_threshold_type` ('cut'/'vut') and `ustar_reference`. MDS fills all 43 scenarios (the selection needs them), but RF/XGB and L4.2 default to `levels/_shared.py::select_scenarios`: the requested percentiles plus the REF scenario, so run `run_level41_ustar_reference` before them (L390). The REF equals ONEFlux's only on ONEFlux-filtered input: diive's u\* filter keeps the first record after a low-u\* period (L74), which moved the REF at some time resolutions in every parity case. Keep this stated in the FAQ and docstrings.
- **GPP/RECO REF (ONEFlux `ure`):** `select_partitioning_reference` (bitwise to compiled ure, harness `diive-data/references/ustar_parity/ure/`), chain `run_level42_ustar_reference` partitions the 40 versions plus USTAR50 itself and leaves the variant's own L4.2 results alone, `FluxConfig.partition_reference`. ure has its own missing-value rules (no QC mask, 90 %/10-version reduction), a VUT-only yearly rule and a week-52 start from a loop counter (L396). The pipeline swaps the NEE long-gap masks between VUT and CUT, the chain uses its own type's (L395).

## Gap-filling

**[VALIDATION — expect this question]** ML held-out scores (`scores_traintest_`) come from `test_split='gaps'` (default since #461, `core/ml/splits.py`) or `'random'`. A random split is optimistic: the measured neighbours of a test record are in the training data (8 sites, `diive-data/references/gapfilling_ml_validation/`: random RMSE 1-23 % lower, median 10 %). `'gaps'` holds out artificial gaps with the lengths of the real gaps (Irvin et al. 2021). They may overlap real gaps, and the scores per gap length use the merged gap (`scores_traintest_by_class_`, day and night). The chain draws them once from the middle USTAR scenario. With `'gaps'`, MDS gets no same-record scores in `report_gapfilling_comparison` (it still sees the measured neighbours inside an artificial gap). `SWINGapFillerXGBoost` keeps `'random'` (daytime-only index). If no artificial gap fits, the models fall back to `'random'` with a warning. Do **not** frame long gaps as "MDS territory": MDS degrades on long gaps too.

**[SWIN — expect these questions]** `SWINGapFillerXGBoost` is its own class because the nighttime zero-offset correction is partly a gap-fill (it sets every nighttime record to zero), so correction and fill must run in one place, in order, sharing `nighttime_threshold=0.001`. Without `context_df` it can only reproduce a **climatology** (all features are functions of the timestamp); no timestamp-derived feature raises that ceiling. A second radiation sensor via `context_df` breaks it. Measurements and defaults are in the class docstring; example `examples/gapfilling/gapfill_swin.py`.

**`FeatureEngineer`** names features `.{col}_TYPE{detail}` (e.g. `.Tair_f_POL2`); all per-column stages skip `.`-prefixed columns. Guard that filter with `str(c)` (unnamed Series give non-string labels). New stage: param in `__init__`, `_stagename_features()`, call from `_create_features()`.

**One dataset, one UTC offset.** Timestamps are used as they are, with the UTC offset from Project settings (or `utc_offset`). Which offset does not matter, but every timestamp of a dataset must use it. Data whose offset changes within the dataset (a `Europe/Zurich` index, a logger clock switching to summer time) are not supported, so don't report or fix those cases (L329 daily part, L344).

**`DetectFrequency`** runs at the front of nearly every workflow. Verify any change leaves the *detected frequency* unmoved on the bundled datasets, not just the reported percentage.

## Flux Post-Processing Chain

`diive.flux.postprocessingchain`. "Post-processing" on purpose: raw data -> fluxes happens earlier (EddyPro, dyco). The old path `diive.flux.fluxprocessingchain` is a deprecated alias module (FutureWarning) that maps every submodule onto the new one; new code uses the new path.

L2 → L3.1 → L3.2 → L3.3 → L4.1 → L4.2 (optional). `run_chain(data, FluxConfig)` for the standard pipeline; composable `run_level*` for custom ones (`FluxConfig` is only for `run_chain`). Per-level signatures intentionally differ. Example: `examples/flux/postprocessingchain/postprocessingchain_composable.py`.

- Each level is a pure function; never mutate input. Treat `LevelResults` as immutable (rebuilt via `dataclasses.replace`).
- Re-running level N drops N and every later level (`levels/_rerun.py`); L4.1 is per-method and additive.
- L4.1 features and MDS drivers must be in `data.full_df`, not `fpc_df` — use `add_driver()`.
- `FLAG_*_ISFILLED` is informational only, not consumed by `FlagQCF`.
- **One night for diive's own steps (#460):** `init_flux_data` writes `NIGHTTIME` (`SW_IN_POT` < `nighttime_threshold`, `container.NIGHTTIME_COL`; `DAYTIME` is its complement). An input `NIGHT` (EddyPro) is left alone. The QCF (`FlagQCF(night_col=)`), the L3.2 tests (`StepwiseOutlierDetection(night=)`), the wet-night fill and the reports read it; never compute another night there. Published methods (USTAR detection, MDS, partitioning) keep their own thresholds. `swin_col` was removed from `init_flux_data`.
- USTAR filtering applies only to CO2/CH4/N2O; for H/LE use `thresholds=[0], threshold_labels=['CUT_NONE']`. The storage term is added to H and LE as to FC. Use `run_level31(data, set_storage_to_zero=True)` only where the data have no storage term for the flux.
- **[DELIBERATE DEVIATION from ONEFlux — do not "fix"]** u\* filtering is `ustar >= threshold` only. ONEFlux also drops the first record above the threshold after a period below it; diive keeps it (L74). Missing u\* is rejected, as in ONEFlux.
- Auto-generated threshold labels `CUT_0`, `CUT_1`, … (constant thresholds without labels) are positional, not percentiles.
- Default `daytime_accept_qcf_below`/`nighttime_accept_qcf_below` is `2` (QCF 0 and 1 kept), as in `FlagQCF`, the notebook and FLUXNET (#457).

## Desktop GUI (`diive.gui`)

PySide6, optional `gui` extra, launch `diive-gui`. **File map and per-tab detail: `diive/gui/README.md`.** User manual: `diive/gui/MANUAL.md`. Windows build: `packaging/README.md`.

**[CRITICAL] Strict GUI ↔ library separation.** `diive/gui/` holds only GUI code (widgets, layout, rendering glue, events, presentation). All algorithms and domain logic live in the library; the GUI calls them. Nothing outside `gui/` imports `diive.gui`. If a GUI piece is reusable, domain knowledge or an algorithm, **tell the user and propose moving it** to the library.

### Patterns to follow

- **Reuse the templates, don't hand-roll:** `VariablePanel` for every left-hand list; `WorkerRunner`/`LatestRunner`/`ProcessLatestRunner` (`widgets/worker.py`) for background work with a **pure** `_compute_payload`; `Debouncer` for per-keystroke controls; and the tab bases `_explorer_base`, `_ml_gapfilling_base`, `_outlier_base`, `_correction_base`, `_partitioning_base`, `_derived_variable_base`, `_screening_base`.
- **Registry-driven tabs.** Menu tabs are `LazyTab` factories imported on first open, so `import diive.gui.app` pulls in no ML stack. A menu tab must live in `diive.gui.tabs`. When creating one lazily, call `tab.widget()` before connecting `featuresCreated`.
- **Hidden tabs are not pushed to** (marked `_data_stale`). Make a tab current before reaching into it.
- **Pinned tabs rely on every writer rebinding, not mutating.** A new `df[col] = ...` on the shared frame silently un-freezes every pinned tab; use `assign`.
- **Outlier tabs** need the library detector to meet the contract: `.run(repeat, progress_callback)`, `.filteredseries`, `.overall_flag`, `.last_lower_bound`/`.last_upper_bound`, `.is_daytime`. Extend the library class; don't reimplement detection.
- **Keep console strings cp1252-safe** (ASCII `->`, not `→`).

### PySide6 gotchas (already handled — don't reintroduce)

- **Retain tab instances** (`MainWindow._tabs`); a GC'd `DiiveTab` makes its signals go inert.
- **A stylesheet touching `QListWidget::item` disables per-item colours** — colour rows via `VariableDelegate`.
- **Use synchronous `canvas.draw()`** after user actions (Overview zoom's `draw_idle()` is the deliberate exception).
- **A widget with its own stylesheet loses app-wide tooltip styling** — append `theme.manager.tooltip_qss()`, and wrap bare properties in a selector first (`"QLabel { color:x; }" + tooltip_qss()`), else the `QToolTip` block is dropped.
- **A widget's stylesheet also styles dialogs parented to it** — scope rules to its `objectName` (`QPushButton#colorswatch`).
- **Don't `p.scale(dpr, dpr)` on a `QPainter`** whose device carries a `devicePixelRatio`; verify icon changes at dpr 1.0/1.5/2.0.
- **[CRITICAL] Qt swallows exceptions raised in slots.** Keep the autouse `slot_exceptions` fixture in `tests/test_gui.py`, and assert a concrete post-condition (a value, a column, `_axes_replaced()`), never just "no traceback" — a stale figure passes that.
- **[CRITICAL] Never connect a `self`-capturing lambda to a signal** — neither a singleton's (`theme`/`metadata_store`/`site`/`events`/`db` managers: dead slots fire after close) nor your own child widget's (uncollectable cycle; leaked every `MainWindow` and 28 of 41 tabs). Use a bound method, `widgets/weak_slot.py`'s `weak_slot(method, *args)`, or `act.setData()` + `sender().data()`. Parent/child cycles are *not* this bug. matplotlib's `mpl_connect` has the same asymmetry.
- **Replacing a container's child** (`QScrollArea.setWidget` etc.) can crash inside `gc.collect()`. Take the old widget back and delete it deliberately (`takeWidget()` + `setParent(None)` + `deleteLater()`).
- **`addLayout` into an attached layout wraps the sub-layout's items**, and gc can clear such a wrapper first and double-free the item (0xc0000374 in `gc.collect()`, L399). `DiiveTab.__del__` deletes a dropped tab's root in one piece. A parentless widget tree that is not a tab needs explicit deletion.
- **Window must fit the work area:** `show_filling_workarea()`, not `showMaximized()` (a frameless maximize covers the taskbar).

## Outlier Detection & QC

`StepwiseOutlierDetection` is **not** on `dv.outliers`; import from `diive.preprocessing.outlier_detection`.

**[CONVENTION] Day/night thresholds.** New day/night-capable methods MUST match:

1. The switch is always `separate_day_night` (default `True` only for `Hampel`).
2. One global knob (`n_sigma`, `n_sd`, …) is the source of truth. Per-period overrides are `{knob}_daytime`/`{knob}_nighttime`, **default `None`** (never a literal, which shadows the global), falling back to the global. No lists or packed pairs.
3. Separation is not a no-op with equal thresholds for subset-derived methods (`zScore`, `LocalSD`, `LOF`, `Hampel`), which compute their statistic per period. `Hampel` rolls the same window span and blanks the other period's records, and its double differences use records of one period only, as ONEFlux `qc_auto` does (L239, L255). Unlike ONEFlux it does not count transition records in both periods (that rejected the whole light ramp of radiation). Every non-central difference carries the curvature sign of the central one, or the per-period median shifts the band (L255). It is a no-op only for pointwise `AbsoluteLimits`.
4. A GUI exposing it should expose per-period thresholds (reference: Hampel tab).
5. A removed parameter must say what replaced it: take `**legacy` and call `reject_legacy_params`.

Exceptions: `TrimLow`'s `trim_daytime`/`trim_nighttime` choose which period to trim; `LocalOutlierFactor` has no per-period knobs. `*DaytimeNighttime` names are wrappers or plain aliases.

**[DESIGN — do not revert] Mixed time resolutions in `StepwiseMeteoScreeningDb`** (e.g. 10-min then 1-min records in one download). Findings L153–L198 in `devnotes/CODE_REVIEW_FINDINGS.md` (L192–L198: the GUI tab), and L226–L254 from the notebook production checks.
- The grid is the common divisor of all resolutions and END offsets. Each record sits **only at its own END slot**; the slots in between are empty ("not a record") and must stay NaN through every step, including corrections (`_set_corrected` re-applies the mask). Never back-fill coarse records onto the fine grid: that made removals miss copies, sums count copies, and difference tests reject valid data.
- Rolling-window and difference tests (Hampel, Local SD, rolling z-score, increments z-score) run **per resolution period** on the period's own grid (`_run_per_period` → `StepwiseOutlierDetection.set_pending_flag`), so `'7D'` is converted at each period's own resolution. The window still stretches across missing records (L236). Global tests (z-score, LOF, absolute limits, trim low) run on all records at once.
- `resample()` weights each record by the time it covers (overlap-capped); `mean` is time-weighted, `sum` counts each record once. Coverage is the time the kept records cover, not grid slots, so other resolutions in the download don't change which periods are kept. For single-resolution data every path is bit-identical to the plain implementation, except `sum`, which drops the one-record minimum on purpose (L235). Check that against HEAD after any change here.
- `FlagQCF` treats a row as "not a record" only when the missing-values flag **and** the value are NaN. Plots use display-only copies (`_display_lines`, `_display_heatmap`).
- Dates for manual removal and `correction_setto_value` are END timestamps in the data's own time zone, as users see them after download (the download already applied the UTC offset).

## Coding Standards

- Validate input only at system boundaries. Let exceptions propagate unless you can recover. Comments explain WHY, not WHAT.
- **Console output:** use the Rich helpers from `diive/core/utils/console.py` (`rule`/`info`/`success` at PROGRESS, `warn`/`error` at ERROR, `detail` at DEBUG, `_console.print` for reports). **No `print()` in production code** (allowed in examples, docstrings, `__main__`), no separate `Console`, no `logging` for general output.
- **Import shap with `diive.core.ml.shap_import.import_shap()`, not `import shap`.** shap stores failed optional imports (`cv2`) with their traceback, which keeps the frames of the first importer alive. In the GUI that kept the first ML tab in memory (L313).
- **[CRITICAL] Always pass `verbose=` when the caller has one**, even inside an `if self.verbose >= N:` guard. A bare `detail(msg)` resolves to the module default (PROGRESS), below `detail`'s own DEBUG level, so it never prints.
- **[CRITICAL] Docstrings and example text are reStructuredText, and Read the Docs fails on any warning** (`fail_on_warning: true`). The v0.92.0 docs build failed with 24 such warnings. Rules: a blank line before every list or indented block (also after a line ending in `:`); an Args/Returns entry continues on lines indented one level deeper, never split a name list over two lines; code goes after `::` and a blank line; write `|x|` and names ending in `_` (`FLAG_`) inside double backticks or rephrase, otherwise they are substitutions or links. After editing docstrings or `examples/` text, run `.\docs\build_docs.ps1 -NoGallery` (warnings fail it, as on Read the Docs).
- **Module docstring:** `MODULE_NAME: DESCRIPTIVE_TITLE`, `===` underline, one-line scope, then `Part of the diive library: https://github.com/holukas/diive`.
- **Written text** (docs, comments, commit messages, examples): use the `/detox-llm` skill.
- **CHANGELOG** follows [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/): headings `## [x.y.z] - YYYY-MM-DD`, sections Added, Changed, Deprecated, Removed, Fixed (Fixed last), a 2-3 sentence summary on top of each release, short user-level entries (one sentence, no internals or file paths), and "(changes results)" on entries that change results.
- **Examples** (Sphinx Gallery): `# %%` cells, no file I/O, one year of data. `showplot=True` is fine: the gallery captures those figures (run examples unattended with `MPLBACKEND=Agg`). New example: register in `examples/run_all_examples.py` + `examples/CATALOG.md`, category README, source docstring "Example" section, `examples/README.md` count, CHANGELOG, verify it runs.

## Plotting

- **Two-phase pattern:** `__init__()` takes data and computation params only; `plot(ax=None, ...)` does all styling and can be called repeatedly.
- **`FormatStyle`** is the only way to set chrome (title/labels/fontsizes/grid/legend…). The old flat chrome kwargs were removed in v0.91.0. Data-render (`color`/`cmap`/`vmin`…) and colorbar (`cb_*`) args stay direct `plot()` kwargs.
- **[CRITICAL] Functions taking `ax` use `ax.figure.colorbar(...)` / `fig.tight_layout()`, never `plt.colorbar` / `plt.tight_layout()`** — pyplot targets a different figure in the GUI. Verify with an axes from a bare `Figure()`.
- **Colours:** Material Design; 500-level lines/bars (`#2196F3`, `#F44336`, `#FFC107`), `#455A64` ink. The 300-bar/500-background split applies only to a bar panel sharing a figure with a shaded panel (`analysis/optimumrange.py`). Don't "correct" 400/500 bar fills to 300 (L145).
- Bar labels `va='center_baseline'`; label contrast `'white' if 0.299*r + 0.587*g + 0.114*b < 0.5 else 'black'`; multi-year panel height `max(1.5, n_years * 0.38)`.
- **Use internal column keys** (`_x`/`_y`/`_z`, `_values`) when building a frame from caller-supplied Series; a shared name silently swaps one role's data for another's.
- Don't replace `_ArrayOffsetsLegend` (fast `loc='best'` on large collections and long lines with non-decreasing x, pixel-identical to matplotlib) with a subsample or fixed `loc`. Find scatter collections with `isinstance(c, PathCollection)`, never by class name.
- `RidgeLinePlot` must set gridspec `hspace` at creation; a later `gs.update()` is a no-op for embedded figures.

## Development Workflow

**[CRITICAL] NEVER COMMIT CHANGES.** The user stages and commits exclusively.

**[CRITICAL] NEVER RUN THE EXAMPLE SUITE** (117 examples, several minutes each). Run single examples with `MPLBACKEND=Agg` — 33 call a bare `plt.show()` that blocks without it:

```bash
MPLBACKEND=Agg uv run python examples/gapfilling/gapfill_randomforest.py
```

**Do NOT:** run `uv` commands without explicit approval, skip pre-commit hooks (`--no-verify`), force-push to main/master, include Claude as co-author.

**Commit message style:** one-line title (< 50 chars) + bullet points.

**Release:** bump the version in `pyproject.toml` **and** the fallback `__version__` in `diive/__init__.py`, then push a `vX.Y.Z` tag. `.github/workflows/publish.yml` checks that all three versions match, builds the package and publishes it to PyPI (trusted publishing). Docs build on Read the Docs from `.readthedocs.yml`.

## Testing

```bash
pytest tests/test_gapfilling.py -v
pytest tests/test_postprocessingchain.py -v
pytest tests/test_gui.py -v        # offscreen, needs 'gui' extra
pytest tests/ -v
```

- SHAP importance fluctuates ±5-10%: use flexible ranges (`assertGreater/assertLess`).
- Don't mock databases in integration tests.
- GUI tests wait with `_wait_for_worker(tab)` / `_wait_for_io()`.

---

**Last Updated:** 2026-10-20 | **Version:** v0.93.0
