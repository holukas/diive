# Code Review Findings

Review dates: 2026-08-06 (round 1: core numerics + GUI) · 2026-08-07 (round 2: the modules round 1
left out; round 3: everything both left out) · 2026-08-16 (round 4: the eight files round 3 still
left out) · diive v0.91.0 · branch `indev` (at `af022000`)

Working document. The review itself changed no code; fixes land as separate commits and each one
is recorded in place, in the entry it closes. Findings are ordered by severity within each section;
each carries a file:line anchor and, where marked **[reproduced]**, a runnable repro that was
actually executed during the review.

Scope reviewed: the library's numerical/scientific code (`core/`, `preprocessing/`, `gapfilling/`,
`flux/`, `variables/`, `analysis/`, `core/io/`, `core/metadata/`) and the desktop GUI
(`diive/gui/`). **Left out by rounds 1–2, and since covered by round 3** (see *Round 3* below;
what is still unreviewed after it is listed at the end of *Reviewed and found sound*):
`flux/lowres/selfheating.py`,
`flux/lowres/ustar_mp_detection.py` / `ustarthreshold.py` / `ustar_bootstrap.py` /
`ustar_vekuri_detection.py`, `flux/lowres/timelag_analysis.py`, `analysis/driveranalysis/`,
`analysis/harmonic.py` / `granger.py` / `decoupling.py`, most of `core/plotting/`,
`core/io/db/influx/`, and the GUI's `surface3d.py` / `surfacexyz.py` (PyVista, part of the `gui` extra) and
`icons.py` / `theme.py`. The four NEE-partitioning ports were read (round 2) but not audited
line-by-line against their R/C references — they are faithful ports with dedicated test files, so
auditing them without the reference sources has low yield. (Since 2026-09-29 all four are checked
against native ONEFlux and REddyProc runs; see Round 8, L201-L225.)

Status column: `[ ]` open · `[x]` fixed · `[-]` won't fix / by design (add a note saying why).

---

# Before this work is called done

Fixing the findings is not the whole job. These are deliberately **not** done per-fix — batching
them once the backlog settles avoids rewriting the same entries repeatedly — but they must happen
before a release, and several are already stale today.

### [x] CHANGELOG.md

Drafted 2026-08-15 into `CHANGELOG.md`'s unreleased v0.91.0 entry, as `### Fixed (code review)`.
**Six breaking changes** have landed on `indev` and each needs an entry saying what silently changes
for existing code. Count the `!` commits (`git log af022000..HEAD --oneline | grep '!:'`) rather than
the rows below — this table was recounted twice and was wrong both times, because a row was added
without the count being updated and `85eb97cc` was never listed at all:

| Commit | Breaks |
|---|---|
| `85eb97cc` `refactor!: remove UstarDetectionMPT` | `UstarDetectionMPT` gone from `dv.flux` (it was in `__all__`); superseded by `UstarMovingPointDetection`. Landed with L32's fix |
| `45614fb3` `feat!: remove the H2O self-heating path` | `flux_type` gone from `ScopPhysics` / `ScopOptimizer` / `ScopApplicator`; LE correction no longer offered at all |
| `a327a4ee` `fix!: flag missing records as NaN, not 0` | `overall_flag` is NaN at missing records; any `(flag == 0).count()` changes |
| `876bec12` `feat!: combine variables only where both are available` | `keep_overlap_only` gone from `combine_variables` and its codegen |
| `57b8b845` `refactor!: remove the dead harmonic functions` | `reconstruct_harmonics`, `periodogram`, `fft_decompose`, `multi_scale_harmonics` removed |
| L50's fix | `quality_weighted_decompose` removed; `weights` gone from `stl_decompose`; `quality` / `quality_weighted` gone from `SeasonalTrendDecomposition`. None of it ever weighted anything |

The non-breaking fixes are user-visible too and change numbers people may have already published —
in particular **L48/L49** (FFT amplitudes were ~54% of truth, and one bin off), **L61/L63** (cells
drawn over regions holding no data), **L42** (hqflux reported missing records as valid),
**L54/L55** (`DriverAnalysis` — every number it reports moves, though it is experimental) and
**L51/L52** (`StratifiedAnalysis` now analyses the records and keeps the z bins it used to drop,
so both the curves and the bin count in an existing figure change), **L47/L73** (STL returns
components instead of NaN for any gappy series, and `harmonic_decompose` picks different
components — which also shifts anything built on `features_stl`) and **L30** (a record whose u\*
is missing is now rejected rather than accepted, so u\*-filtered fluxes lose those records — how
many depends entirely on how gappy the site's u\* is). The
v0.91.0 entry already opens with *"Two of these change results silently, with no error and no
warning"*; this round needs the same treatment.

### [x] `diive/gui/MANUAL.md`

The *"Keep overlapping data points only"* checkbox description (line 969) was stale from
`876bec12` and has been **fixed 2026-08-07** — replaced with the overlap-only rule plus the new
record-loss reporting, and `MANUAL.html` regenerated via `diive/gui/build_manual.py`. Fixed
immediately rather than batched because it was left behind by a change in this same effort.

**Sweep done 2026-08-17, no-op.** The two suspected leftovers turned out to have no footprint in the
manual at all: the H2O self-heating path (`45614fb3`) was never exposed in the GUI, so nothing
described it — zero hits for `self-heat` / `flux_type` / the H2O correction. And the outlier flag
semantics (`a327a4ee`, missing records now NaN rather than 0) contradict nothing written, because
the manual names the flag *columns* (`FLAG_{var}_OUTLIER_*_TEST`) but never documents their numeric
values. The only manual entry this campaign made stale was the combine-variables checkbox, fixed
above.

### [x] `CLAUDE.md`

Updated piecemeal so far (the combine-variables tab description, `1c392e66`). Re-read the sections
covering every changed area once the backlog settles: the outlier day/night conventions (flag
semantics), `dv.analysis` and `dv.plotting` namespace tables, and the self-heating notes.

### [x] `docs/`

**Its own separate project, not part of this campaign** (user's decision, 2026-08-15). Do not
pick it up as review follow-up work. The tree
predates this campaign: written against the dead `diive.pkgs.*` layout, with hand-written pages
calling API that no longer exists, and `auto_examples/` is Sphinx-Gallery output whose rebuild
executes every example. Stale generated content was tracked as **L90, now removed** rather than left
open — it is a symptom of this deferral, not a separate defect. Known stale at the time of removal:
`auto_examples/flux/uncertainty.*` (method 2 as "±5 days", method 4 as "5 nearest fluxes", the latter
doubly wrong after L6), `auto_examples/flux/selfheating.*` (passes the removed `flux_type`), and
`api/pkgs/*.rst` (lists the removed `UstarDetectionMPT`; orphaned, no toctree reaches it).
Regenerate once the code has settled.

`docs/auto_examples/` is **generated** by sphinx-gallery from `examples/`, so it regenerates on the
next build — no hand-editing. It is currently stale (`selfheating.py`/`.ipynb`/`.rst` still pass
`flux_type=FLUX_TYPE`). Just remember to rebuild, and check the API pages no longer list the four
deleted harmonic functions.

**Resolved (checked 2026-10-16).** The docs were reworked after this entry was written, mostly on
2026-08-18 (`8c0ccc87`..`e2e6b9dc`) and 2026-09-25 (`0ae90989`). Generated output is no longer
tracked (`9f5d5894`), and the Sphinx-Gallery pages are built fresh from `examples/` on every
Read the Docs build, which runs the examples (`plot_gallery`). No tracked file under `docs/`
mentions `pkgs` any more. The 11 pages in `docs/api/` use `automodule` on the current namespaces,
so removed API such as `UstarDetectionMPT` or the harmonic functions no longer appears and new API
appears on its own. What remains is a build rule, not a defect: `fail_on_warning: true` in
`.readthedocs.yml` fails the build on any Sphinx warning, for example a broken docstring
cross-reference.

### [x] Examples

`examples/analysis/analysis_harmonic.py` is the only caller of `harmonic_analysis`, and it was
written against the buggy amplitudes. **Re-read and corrected 2026-08-17.** The stale part was the
*explanation*, not the numbers: Example 3 said the windows "trade amplitude accuracy against leakage
suppression, so the recovered amplitude shifts slightly between them", which described the bug
exactly — before L49 the window's mean scaled the answer directly, so the windows really did differ
in amplitude accuracy. After the coherent-gain division they do not: a pure on-bin 3.0 cosine now
returns **3.0000 under boxcar, hamming, hann and blackman alike**. The prose now says that, and
attributes the residual real-data spread to its actual cause — the diel cycle is not a pure on-bin
sinusoid, so its energy sits across neighbouring bins and a wider main lobe gathers more of it back
(blackman highest, hamming lowest).

Measured on the example's own call (NEE, June 2015, `period=48`), fixed vs the pre-L48/L49 code path:

```
window      mean    old H1    new H1
hamming    0.540     2.560     9.865
hann       0.500     2.717     9.954
blackman   0.420     2.663    10.138
spread across windows: old 5.9%   new 2.7%     old averages 27% of new
```

Note the old amplitudes are **27%** of the corrected ones, not the ~54% L49 predicts from the hamming
mean alone — the off-by-one bin (L48) compounds it, since the neighbouring bin holds only part of the
peak. The example now prints the spread instead of asserting it, and its plot title carries the
measured number. `harmonic_analysis`'s docstring `Notes:` gained the coherent-gain statement, which
was the API-visible half of L49 and had gone unrecorded. The catalog and README one-liners
("window effect") stay accurate.

---

# Triage index — all 160 findings by severity

The detailed entries below stay grouped by review round and module. This index is the **fix order**.
It covers rounds 1-6 (to L152). Rounds 7-15 (L153-L311) give tier and status in their own tables.

**Ranking rubric.** For a scientific library the ordering is *not* crash-first. A traceback is
self-announcing and nobody publishes one; a plausible-looking wrong number gets into a paper. So:

| Tier | Meaning |
|---|---|
| **S1** | **Silently wrong scientific output.** Runs clean, returns a believable number that is wrong. |
| **S2** | **Silently does nothing, or silently loses data.** The user believes an operation ran; it didn't, or it dropped records without saying so. |
| **S3** | **Crash on a legitimate documented input.** Loud, blocking, but never corrupts a result. |
| **S4** | **Contract mismatch.** Behaviour is defensible; the docstring or the exposed control is wrong about it. |
| **S5** | **Cosmetic, dead code, or latent robustness.** No user-visible wrong outcome today. |
| **?** | **Unresolved — needs a decision or an external source**, and could land at S1 once settled. |

## ? — Decide these first (they gate other work)

| ID | Finding | Where |
|---|---|---|
| ~~L5~~ | ~~Does ONEFlux clip or trim window indices?~~ **Answered 2026-08-07: it trims** — diive clipped, so edge fills were biased. Fixed | `gapfilling/similarity.py:240` |
| ~~L46~~ | ~~Does Burba 2008 intend BUR08 to drop the WPL dilution factor?~~ **Answered 2026-08-07: no, it applies to every method.** Fixed | `flux/lowres/selfheating.py:614` |
| ~~L72~~ | ~~Is InfluxDB v2's *delete* range stop-exclusive? If so the pre-upload delete leaves the last record and duplicates survive~~ **answered 2026-08-17: it is inclusive** — `[min, max]`, so the pre-upload delete does reach the last record. Not a bug; the asymmetry with Flux `range()` is now documented | `core/io/db/influx/influxio.py:122` |

## S1 — Silently wrong scientific output (16 + 1 by design)

| ID | Finding | Where |
|---|---|---|
| ~~L107~~ | ~~`HexbinPlot`'s `mincnt=0` default paints hexagons over cells holding no data — 85% of a two-cloud plot fabricated with `np.sum`, `ValueError` with `np.max`~~ (done 2026-08-16) | `core/plotting/hexbin.py:76` |
| ~~L108~~ | ~~Histogram KDE overlay scaled by the *first* bin width, so it is wrong for any non-uniform bin list — 5.1x above the tallest bar~~ (done 2026-08-16) | `core/plotting/histogram.py:142` |
| ~~L109~~ | ~~`LongtermAnomaliesYear` discards its own `sort_index`, so an unsorted record is plotted **and averaged** in file order~~ (done 2026-08-16) | `core/plotting/bar.py:64` |
| ~~L110~~ | ~~`LongtermAnomaliesYear` keys its working frame by the caller's Series name — a collision zeroes every anomaly (L9 family)~~ (done 2026-08-16) | `core/plotting/bar.py:94` |
| ~~L37~~ | ~~**The H2O/LE self-heating path must be removed**~~ (done 2026-08-07) — no self-heating correction for LE exists in EC science | `flux/lowres/selfheating.py` |
| ~~L28~~ | ~~USTAR bootstrap bypasses the 3000-record minimum `detect()` enforces~~ (done 2026-08-07) | `flux/lowres/ustar_mp_detection.py:561` |
| ~~L14~~ | ~~`combine_variables(keep_overlap_only=False)`: subtract/divide return the **negation / reciprocal**~~ (done 2026-08-07) — option removed | `variables/utilities.py:73` |
| ~~L54~~ | ~~`DriverAnalysis(deseasonalize=True)` fabricates target values by interpolation~~ (done 2026-08-07) | `analysis/driveranalysis/driveranalysis.py:80` |
| ~~L55~~ | ~~Per-regime relevance judged against the *global* model's `.RANDOM` floor~~ (done 2026-08-07) | `analysis/driveranalysis/driveranalysis.py:760` |
| ~~L48~~ | ~~`harmonic_analysis` reads the wrong FFT bin~~ (done 2026-08-07) | `analysis/harmonic.py:89` |
| ~~L49~~ | ~~Windowed FFT amplitudes never corrected for coherent gain~~ (done 2026-08-07) | `analysis/harmonic.py:70` |
| ~~L74~~ | ~~u\* filtering keeps the first high-turbulence record after a low-turbulence period~~ (by design 2026-08-07) — diive favours data availability; documented as a deviation | `flux/lowres/ustarthreshold.py:139` |
| ~~L52~~ | ~~`StratifiedAnalysis` listwise-drops on **every** column — 20 000 rows → 100, silently~~ (done 2026-08-07) | `analysis/decoupling.py:68` |
| ~~L61~~ | ~~`HeatmapYearMonth` mis-places cells when months are non-contiguous~~ (done 2026-08-07) | `core/plotting/heatmap_datetime.py:395` |
| ~~L63~~ | ~~Empty X/Y/Z bins dropped, then rendered as measured cells~~ (done 2026-08-07) — fixed in `GridAggregator`, so `HeatmapXYZ` benefits too | `analysis/gridaggregator.py:429` |
| ~~L2~~ | ~~`WindDirOffset` ignores `hist_n_bins`~~ (done 2026-08-07) — also pinned the bins to the full circle | `preprocessing/corrections/offsetcorrection.py:476` |
| ~~G1~~ | ~~Partitioning tabs run at **(0, 0) UTC** when the project site is unconfigured~~ (done 2026-08-07) — 3 of the 4 ports | `gui/tabs/_partitioning_base.py:300` |

## S2 — Silently does nothing / silently loses data (38)

| ID | Finding | Where |
|---|---|---|
| ~~L151~~ | ~~`ShiftedDistributionPlot` drops NaNs with no report, so a 95%-gappy reference period yields a confident-looking KDE from 5% of the records (spun out of L118)~~ (done 2026-08-17) — **the entry worries along the wrong axis**: random thinning to 5% barely moves the zones, non-random loss at 67% moves them a lot | `core/plotting/shifted_distribution.py:71` |
| ~~L111~~ | ~~`WaterfallPlot` draws a fully missing period as a 0.0 bar under the default `agg='sum'` — 429 of 3652 bars on bundled `LW_IN`; `agg='mean'` drops them instead~~ (done 2026-08-16) — **also `count` and `prod`**, which the entry missed | `core/plotting/waterfall.py:66` |
| ~~L112~~ | ~~`TimeSeries` colour-by draws **measured** records fully transparent wherever the *colour* series has a gap — 80 of 200~~ (done 2026-08-16) — **the markers too**, which the entry missed | `core/plotting/timeseries.py:315` |
| ~~L113~~ | ~~Colour-by silently degrades to a plain line on index mismatch; `cmap`/`show_colorbar`/`color_label` become no-ops~~ (done 2026-08-16) | `core/plotting/timeseries.py:405` |
| ~~L114~~ | ~~Missing years drawn as adjacent bars while the title asserts the full span (L61/L63/L79 family; GUI `dropna()` feeds it)~~ (done 2026-08-16) — fifth and last of the contiguity family | `core/plotting/bar.py:147` |
| ~~L75~~ | ~~25 `detail()` debug lines cannot print at any verbosity~~ (done 2026-08-07) — module default is now settable | `core/utils/console.py:191` |
| ~~L36~~ | ~~Self-heating gap-fill drops every gap before filling~~ (done 2026-08-07) | `flux/lowres/selfheating.py:390` |
| ~~L38~~ | ~~Corrected flux becomes NaN wherever the correction term is missing~~ (done 2026-08-07) — carried through + flagged | `flux/lowres/selfheating.py:1225` |
| ~~L40~~ | ~~Unrecognised `correction_method_base` returns an empty result instead of raising~~ (done 2026-08-07) | `flux/lowres/selfheating.py:270` |
| ~~L45~~ | ~~`ScopOptimizer` silently drops classes with <10 rows~~ (done 2026-08-07) | `flux/lowres/selfheating.py:904` |
| ~~L42~~ | ~~`analyze_highest_quality_flux` counts missing records as valid~~ (done 2026-08-07) — 1519 of 3000 reported as "99.5%" | `flux/lowres/hqflux.py:251` |
| ~~L7~~ | ~~**Outlier flags are never NaN**~~ (done 2026-08-07) — was the root cause of L30 and L42 | `core/base/flagbase.py:182` |
| ~~L30~~ | ~~NaN u\* or NaN per-record threshold → flagged 0 (accepted)~~ (done 2026-08-07) — completes the L7 half-fix | `flux/lowres/ustarthreshold.py:142` |
| ~~L29~~ | ~~A failing bootstrap window is completely silent~~ (done 2026-08-07, with L28) | `flux/lowres/ustar_bootstrap.py:39` |
| ~~L26~~ | ~~`_class_bounds` can emit `end < start` → NaN class mean → up to 11 candidate classes skipped~~ (done 2026-08-07) | `flux/lowres/ustar_mp_detection.py:285` |
| ~~L32~~ | ~~`UstarDetectionMPT` is exported but never stores its results~~ (done 2026-08-07) — class removed | `flux/lowres/ustarthreshold.py:561` |
| ~~L34~~ | ~~`annual_thresholds_` holds the sentinel `10.0` on failure — a plausible threshold that filters everything~~ (done 2026-08-07) | `flux/lowres/ustar_mp_detection.py:520` |
| ~~L47~~ | ~~STL returns an all-NaN decomposition from a **single** NaN; `seasonality_strength` reads 0.0~~ (done 2026-08-07) | `core/times/decomposition_utils.py:133` |
| ~~L50~~ | ~~`quality_weighted_decompose` ignores the weights entirely; `summary()` prints "Quality-weighted: True"~~ (done 2026-08-07) — fake path removed | `core/times/decomposition_utils.py:100` |
| ~~L58~~ | ~~`detect_seasonality` fabricates `primary_period=365` when the periodogram yields nothing~~ (done 2026-08-07) | `core/times/decomposition_utils.py:490` |
| ~~L51~~ | ~~`StratifiedAnalysis` drops z-bins whose rounded label collides — 19 of 120 lost, no warning~~ (done 2026-08-07) | `analysis/decoupling.py:213` |
| ~~L97~~ | ~~`UstarBootstrapThresholds` resamples unseeded in **both** paths~~ (done 2026-08-15) — and a **third** site the entry missed: `UstarMovingPointDetection.bootstrap()`. Seed derived per year, so `n_jobs` cannot change the answer | `flux/lowres/ustar_bootstrap.py:50` |
| ~~L86~~ | ~~`UstarVekuriThresholdDetection.bootstrap()` has no `random_state`, so u* thresholds differ run to run~~ (done 2026-08-15) — **the same defect in `UstarBootstrapThresholds` is open as L97** | `flux/lowres/ustar_vekuri_detection.py` |
| ~~L87~~ | ~~`classical_decompose` passes `extrapolate=` where the parameter is `extrapolate_trend`, so it always raises and the trend edges are always NaN~~ (done 2026-08-15) — dead branch removed; NaN edges kept on purpose | `core/times/decomposition_utils.py:207` |
| ~~L92~~ | ~~`ScreeningTabBase._select` does not bump `_run_id` — G2's bug in the tab cited as the correct pattern~~ (done 2026-08-15) | `gui/tabs/_screening_base.py` |
| ~~L99~~ | ~~Running the test suite **overwrites the developer's real GUI preferences**: three tests call `win.close()`, and `closeEvent` -> `save_config()` writes theme/geometry/`last_project`/`variable_metadata` to the live `QStandardPaths` file, non-atomically~~ (done 2026-08-15) | `gui/config.py` + `tests/test_gui.py` |
| L76 | ~~BUR06 uses a canopy `ra` where Burba 2006 specifies a per-element one and drops `fr`~~ **answered from the paper 2026-08-15, partly wrong**: dropping `fr` is fine, but the SF does **not** absorb the `ra` shape — ~4.8x residual spread *within* each USTAR class. **deferred to a future session**, methodology still open | `flux/lowres/selfheating.py:471` |
| ~~L53~~ | ~~`CompoundExtremes` returns zero classified periods for a single year, silently~~ (done 2026-08-07) | `analysis/compoundextremes.py:168` |
| ~~L59~~ | ~~`multi_scale_harmonics` swallows every exception~~ (done 2026-08-07) — function deleted as dead code | `analysis/harmonic.py:432` |
| ~~L19~~ | ~~`features_stl=True` can produce nothing — any single NaN skips a column, logged only at DEBUG~~ (done 2026-08-07) | `core/ml/feature_engineer.py:726` |
| ~~L16~~ | ~~SWIN short-gap interpolation never fires near dawn/dusk — the night's NaN run inflates the gap length~~ **(not a bug 2026-08-15)** — the run length is redundant where the mask can accept and load-bearing where it isn't; documented + tested instead | `gapfilling/swin.py:794` |
| ~~L4~~ | ~~`keep_records_where`: an "open" bound is not open when `inclusive != 'both'` — drops the extreme record~~ (done 2026-08-15) | `core/dfun/frames.py:110` |
| ~~L17~~ | ~~`MetadataStore.rename` silently drops a record on a name collision~~ (done 2026-08-15) | `core/metadata/__init__.py:325` |
| ~~L64~~ | ~~glTF `.glb` export bakes the texture **mirrored** along the date axis~~ (done 2026-08-15) | `gui/tabs/surface3d.py:744` |
| ~~L66~~ | ~~`datetime_surface_grid` omits the `TIMESTAMP_START` conversion — 3-D surface offset half a period from the heatmap~~ (done 2026-08-15) | `core/plotting/surface_grid.py:68` |
| ~~L67~~ | ~~3-D export buttons write the **previous** variable's relief after a render that produced nothing~~ (done 2026-08-15) | `gui/tabs/surface3d.py:945` |
| ~~G4~~ | ~~`restore_controls` silently keeps the current combo value when the saved entry is gone — can flip the joint-uncertainty divisor~~ (done 2026-08-15) | `gui/widgets/state_utils.py:51` |
| ~~L73~~ | ~~`harmonic_decompose` picks the top-N bins by power, so a windowed strong component's leakage outranks a genuine weaker one — the same component is returned twice~~ (done 2026-08-07) | `core/times/decomposition_utils.py:275` |

## S3 — Crash on legitimate input (24)

| ID | Finding | Where |
|---|---|---|
| ~~L148~~ | ~~`HistogramPlot.__init__` raises `IndexError` on an **empty** series at `series.index[0]` — reachable through `flagbase` when a detector rejects every record; needs a guard in `__init__`, so outside L115/L116~~ (done 2026-08-17) — the raising line is `:71`, not `:62` | `core/plotting/histogram.py:71` |
| ~~L115~~ | ~~`HistogramPlot.plot` raises on a constant series — **inside the outlier detectors' own `showplot=True` diagnostic**~~ (done 2026-08-17) — line is `:183`, and **any** zero-spread series does it, not only a constant one | `core/plotting/histogram.py:183` |
| ~~L116~~ | ~~`HistogramPlot.plot` raises on an all-NaN column (L69 family)~~ (done 2026-08-17) | `core/plotting/histogram.py:118` |
| ~~L117~~ | ~~`WaterfallPlot.plot` raises `IndexError` on an all-NaN column (L69 family)~~ (done 2026-08-17) — a **second** crash waited in the auto-title | `core/plotting/waterfall.py:164` |
| ~~L118~~ | ~~`ShiftedDistributionPlot` dies on an empty / all-NaN / single-record / constant period — unguarded Silverman bandwidth~~ (done 2026-08-17) — **two** conditions, not four; single-record *is* zero spread | `core/plotting/shifted_distribution.py:94` |
| ~~L119~~ | ~~`TimeSeries.plot_interactive()` raises on an unnamed Series; `plot()` and `plot_rangetool()` handle it~~ (done 2026-08-17) — `plot_rangetool()` does **not**: it titles the plot `None` | `core/plotting/timeseries.py:164` |
| ~~L120~~ | ~~`LongtermAnomaliesYear` raises `KeyError: None` on an unnamed Series (same root as L110)~~ (done 2026-08-17) — 2 of its 3 cases were stale; the `nan±nan` one blanks the whole chart | `core/plotting/bar.py:101` |
| ~~L1~~ | ~~`Hampel` crashes on any non-fixed frequency (monthly/yearly/business-day)~~ (done 2026-08-15) | `preprocessing/outlier_detection/hampel.py:228` |
| ~~L3~~ | ~~Frequency detection: off-by-one denominator → clean 2-row series "too irregular", 1-row bare `KeyError`~~ (done 2026-08-15) — one bad denominator caused both the crash and the wrong confidence | `core/times/times.py:1386` |
| ~~L27~~ | ~~`set_storage_to_zero=True` still requires the storage column — the exact case it documents~~ (done 2026-08-15) | `flux/lowres/storage_correction.py:150` |
| ~~L39~~ | ~~`ScopApplicator`'s undocumented column-name contract — legal inputs raise `KeyError`~~ (done 2026-08-15) — names normalised at the boundary | `flux/lowres/selfheating.py:1214` |
| ~~L43~~ | ~~Default fringe-bin trimming empties the time-lag histogram; the `IndexError` escapes the batch helpers~~ (done 2026-08-15) | `flux/lowres/timelag_analysis.py:148` |
| ~~L31~~ | ~~`UstarThresholdConstantScenarios.calc(showplot=True)` crashes on pandas 3~~ (done 2026-08-15) — **two** sites, not the one this entry named | `flux/lowres/ustarthreshold.py:337` |
| ~~L33~~ | ~~`UstarVekuriThresholdDetection.summary()` crashes on its own guard before `detect()`~~ (done 2026-08-15) — guard fixed, not made to raise | `flux/lowres/ustar_vekuri_detection.py:187` |
| ~~L56~~ | ~~`harmonic_decompose` returns `frequencies` one element longer~~ (done 2026-08-07) | `core/times/decomposition_utils.py:307` |
| ~~L65~~ | ~~`RidgeLinePlot` cannot plot any series containing a gap~~ (done 2026-08-15) | `core/plotting/ridgeline.py:196` |
| ~~L69~~ | ~~`Cumulative.plot` raises on an all-NaN column~~ (done 2026-08-15) — also `CumulativeYear.plot` | `core/plotting/cumulative.py:327` |
| ~~L68~~ | ~~`datetime_surface_grid` destroys a variable literally named `DATE` or `TIME`~~ (done 2026-08-15) — **the `HeatmapDateTime` half is S1, not S3**: no crash there, it silently paints the timestamps | `core/plotting/surface_grid.py:71` |
| ~~L13~~ | ~~`transform_yearmonth_matrix_to_longform` hardcodes the column names it drops~~ (done 2026-08-15) | `core/dfun/frames.py:644` |
| ~~L22~~ | ~~`MultiDataFileReader` raises `AttributeError` when every file is empty~~ (done 2026-08-15) | `core/io/filereader.py:320` |
| ~~G2~~ | ~~`_outlier_base._on_done` can `KeyError` when the dataset changes mid-run~~ (done 2026-08-15) — **has a silent half too**: a narrowed frame is adopted with no exception at all | `gui/tabs/_outlier_base.py:666` |
| ~~L79~~ | ~~`transform_yearmonth_matrix_to_longform` rejects non-contiguous month columns — a seasonal record from its own producer raises; 4th instance of the contiguity family (L61/L63)~~ (done 2026-08-15) | `core/dfun/frames.py` |
| ~~L81~~ | ~~`TimeLagAnalysis`: a `histogram_startbin`/`endbin` range excluding every lag empties `results`, then `detect_peak_range` fails~~ (done 2026-08-15) | `flux/lowres/timelag_analysis.py` |
| ~~L101~~ | ~~**Two examples broken by this campaign's own breaking change** since `45614fb3`: `flux_selfheating.py` and `flux_selfheating_production.py` index `LATENT_HEAT_VAPORIZATION_J_UMOL`, removed with the H2O path (L37)~~ (done 2026-08-15) | `examples/flux/lowres/` |

## S4 — Contract mismatch (32)

| ID | Finding | Where |
|---|---|---|
| ~~L149~~ | ~~`LongtermAnomaliesYear`'s "N years" is `end - start + 1`, a label — never a count of the years behind the number~~ (done 2026-08-17) — the sibling "last 10 years" label had a neighbouring defect, fixed with it | `core/plotting/bar.py:141` |
| ~~L121~~ | ~~`ignore_fringe_bins` accepted, documented and stored by `HistogramPlot`; nothing applies it (L62/L91 family)~~ (done 2026-08-17) — implemented against `analysis/histogram.py`'s semantics | `core/plotting/histogram.py:45` |
| ~~L122~~ | ~~`minticks`/`maxticks` accepted, documented and forwarded by hexbin; only `nice_date_ticks` consumes them~~ (done 2026-08-17) — inert in **both** directions, not just as a cap | `core/plotting/hexbin.py:268` |
| ~~L123~~ | ~~`color_bad` accepted, documented and forwarded by hexbin; it takes effect only via `set_cmap`~~ (done 2026-08-17) — **diagnosis wrong**: `ax.hexbin` *removes* NaN cells, so it is inapplicable, not unapplied | `core/plotting/hexbin.py:270` |
| ~~L124~~ | ~~Hexbin's auto `cb_extend` reads the **raw** `z` range while the colorbar maps the aggregate~~ (done 2026-08-17) — also the reverse, unrecorded: **no** arrow while 114 hexagons are clipped | `core/plotting/hexbin.py:330` |
| ~~L125~~ | ~~Hexbin pairs x/y/z positionally, never by index — mispaired silently *(latent)*~~ (done 2026-08-17) — latent in-repo only; the entry's expected values were wrong | `core/plotting/hexbin.py:377` |
| ~~L126~~ | ~~Histogram/hexbin derive bin edges per subset with no way to pin them (L2 family)~~ (done 2026-08-17) — **histogram half wrong** (`n_bins` already pins, and pinning `flagbase` measures worse); hexbin half real, `extent` added | `core/plotting/histogram.py:118` |
| ~~L127~~ | ~~`WindRosePlot.plot(ax=...)` writes the **figure** suptitle and adjusts the caller's layout~~ (done 2026-08-17) — the GUI is on the caller-axes path too, contrary to the entry | `core/plotting/windrose.py:448` |
| ~~L128~~ | ~~The wind rose ignores every `FormatStyle` field but the title~~ (done 2026-08-17) — 7 fields now honoured; the GUI feeds it **two** dead controls, not the full section | `core/plotting/windrose.py:347` |
| ~~L129~~ | ~~`ShiftedDistributionPlot` overrides a caller-set `FormatStyle.ylabel` via `merged()`, and forces grid off~~ (done 2026-08-17) — **five** deviations, incl. a caller title drawn twice | `core/plotting/shifted_distribution.py:186` |
| ~~L130~~ | ~~A zone breakpoint outside the evaluation grid leaves one zone unpainted and mis-places its label~~ (done 2026-08-17) — clip-and-drop; only `bp[0]`/`bp[3]` can escape | `core/plotting/shifted_distribution.py:154` |
| ~~L15~~ | ~~`flag_ssitc_eddypro_test` performs no conversion despite documenting one~~ (done 2026-08-15) | `preprocessing/qaqc/eddyproflags.py:490` |
| ~~L41~~ | ~~`ScopPhysics` documents an RF + MDV gap-fill that does not exist~~ (done 2026-08-15) | `flux/lowres/selfheating.py:152` |
| ~~L44~~ | ~~`TimeLagAnalysis` docstring states three parameter facts the code contradicts~~ (done 2026-08-15) | `flux/lowres/timelag_analysis.py:90` |
| ~~L57~~ | ~~`reconstruct_from_components` forces the trend's NaN onto reconstructions excluding the trend~~ (done 2026-08-15) | `core/times/decomposition_utils.py:420` |
| ~~L60~~ | ~~`seasonality_strength` formula and `'iterations'` return value both mis-documented~~ (done 2026-08-15) | `analysis/seasonaltrend.py:174` |
| ~~L62~~ | ~~`show_less_xticklabels` accepted and documented by `HeatmapDateTime` but never applied~~ (done 2026-08-15) | `core/plotting/heatmap_datetime.py:245` |
| ~~L21~~ | ~~`crosscorr` omits dates for three early-outs while others write NaN~~ (done 2026-08-15) | `preprocessing/qaqc/detect_timestamp_shifts.py` |
| ~~L18~~ | ~~`FeatureEngineer` rolling stages re-engineer already-engineered columns; other stages skip them~~ (done 2026-08-15) | `core/ml/feature_engineer.py` |
| ~~L9~~ | ~~`GridAggregator` keys its frame by Series name — two roles sharing a name collide~~ (done 2026-08-15) | `analysis/gridaggregator.py:119` |
| ~~L11~~ | ~~`JointUncertaintyPAS20` cumulative scenario term not masked to available flux~~ (done 2026-08-15) | `flux/lowres/uncertainty.py:867` |
| ~~L6~~ | ~~Random-uncertainty method 4 uses an asymmetric neighbour window (5 below, 4 above)~~ (done 2026-08-15) | `flux/lowres/uncertainty.py:708` |
| ~~L8~~ | ~~`FlagQCF`'s documented "QCF is NaN if no flag available" branch is unreachable~~ (done 2026-08-15) | `preprocessing/qaqc/qcf.py:640` |
| ~~G3~~ | ~~Pinned tabs are not actually frozen against added columns~~ (done 2026-08-15) | `gui/app.py:899` |
| ~~G6~~ | ~~`WorkerRunner` clears `is_running` before emitting — re-entry window~~ (done 2026-08-15) | `gui/widgets/worker.py:73` |
| ~~L78~~ | ~~`percent_matching`/`confidence` parsed back out of a `'{:.0f}%'` string, so 99.9% reports as 100.0~~ (done 2026-08-15) | `core/times/times.py` |
| ~~L103~~ | ~~`ScopApplicator` labels an **un**-gap-filled input `FCT_UNSC_gfXG`: `__init__` normalises whatever term it is handed to `ColumnConfig.fct_unsc_gf`, so the frame claims a fill that did not happen. Predates L95 (it said `gfRF`) and follows from L39's boundary normalisation~~ (done 2026-08-15) | `flux/lowres/selfheating.py` |
| ~~L83~~ | ~~`histogram_startbin`/`endbin` are seconds but named as bin indices~~ (done 2026-08-15) — also fixed the integer GUI spinboxes that could not express 0.40 s | `flux/lowres/timelag_analysis.py` |
| ~~L84~~ | ~~`ignore_fringe_bins` still described as "bin indices" in `__init__` (they are counts)~~ (done 2026-08-15) | `flux/lowres/timelag_analysis.py` |
| ~~L88~~ | ~~`detect_seasonality`'s `'strength'` is a peak-power ratio, documented as a variance ratio~~ (done 2026-08-15) | `core/times/decomposition_utils.py` |
| ~~L91~~ | ~~`hexbin.py` accepts, documents and forwards `show_less_xticklabels`, and nothing applies it~~ (done 2026-08-15) | `core/plotting/hexbin.py:272` |
| ~~L95~~ | ~~`ScopPhysics.fct_unsc_gf` is `'FCT_UNSC_gfRF'` though the fill is XGBoost~~ (done 2026-08-15) — the suffix was hardcoded twice, which is why it drifted; now one string | `flux/lowres/selfheating.py` |

## S5 — Cosmetic / dead / latent (46)

| ID | Finding | Where |
|---|---|---|
| ~~L152~~ | ~~A multi-panel plot tab re-enables **Update plot** right after its own render: re-applying a panel's saved settings emits `changed`~~ (done 2026-10-16, `6daf1710`) | `gui/tabs/plotting.py:683` |
| ~~L147~~ | ~~**Menu-action lambdas capture `self`** — the actual, sole reason no `MainWindow` is ever collected (L105's real cause)~~ (done 2026-08-16) — all 7 lambdas out of `app.py`; **4 windows live -> 0**. ~55 remain elsewhere in `gui/`, mostly rescued by L106; the unrescued ones are listed in the entry | `gui/app.py:423` |
| ~~L150~~ | ~~`plotfuncs.non_numeric_error(ax)` takes an `ax` and draws with `plt.text` — dead code, zero callers, so latent~~ (done 2026-08-17) — fails **silently**, no warning to notice | `core/plotting/plotfuncs.py:172` |
| ~~L131~~ | ~~Histogram info box appends itself — the text is printed up to four times~~ (done 2026-08-17) — latent in-repo: every call site passes `method='n_bins'` or `show_info=False` | `core/plotting/histogram.py:160` |
| ~~L132~~ | ~~The wind rose drops out-of-range directions without reporting the count~~ (done 2026-08-17) — **mis-tiered: this is S2.** A signed -180..180 column loses 41.7% of the record, leaving empty sectors | `core/plotting/windrose.py:198` |
| ~~L133~~ | ~~`WindRosePlot`'s docstring example calls a function that does not exist — **and reST `Example::` blocks are invisible to both docstring tests** (L85 hole)~~ (done 2026-08-16) — the real count was **41** literal blocks, not 13; the extended check found 5 more dead names | `core/plotting/windrose.py:85` |
| ~~L134~~ | ~~A waterfall contribution of exactly 0.0 is coloured "release" (compounds L111)~~ (done 2026-08-17) — real in the array, **unobservable on canvas**: repainting 1820 zero bars moved 0 pixels | `core/plotting/waterfall.py:142` |
| ~~L135~~ | ~~`zone_colors`/`zone_labels` lengths unvalidated~~ (done 2026-08-17) — **four** failure modes, not two; a 6th label was silently dropped | `core/plotting/shifted_distribution.py:171` |
| ~~L136~~ | ~~Colour-by replaces the caller's axes limits instead of `update_datalim` + `autoscale_view`~~ (done 2026-08-17) — also overwrote limits the caller set deliberately | `core/plotting/timeseries.py:330` |
| ~~L137~~ | ~~A second `plot()` on the **same** axes stacks artists and colorbars — timeseries/bar/shifted-distribution~~ (done 2026-08-17) — **not one defect**: two classes fixed, one documented; family is wider | `core/plotting/timeseries.py:339` |
| ~~L138~~ | ~~`fig.tight_layout()` on a figure built `layout='constrained'` — warns and silently disables the engine~~ (done 2026-08-17) — **mis-tiered: S3 in `timeseries.py`**, where the default colour-by call *raises* | `core/plotting/bar.py:173` |
| ~~L139~~ | ~~`LongtermAnomaliesYear.get()` before `plot()` raises `AttributeError`~~ (done 2026-08-17) — the sibling shape alone would only relocate the crash | `core/plotting/bar.py:176` |
| ~~L140~~ | ~~`icons.py`'s `('calculate', _ln_gear)` rule is unreachable~~ (done 2026-08-17) — not shadowing: the label is a Qt section header, which never reaches `menu_icon` | `gui/icons.py:571` |
| ~~L141~~ | ~~Icons baked at 16x16 with `devicePixelRatio` 1 — blurry at Windows 150%/200% scaling~~ (done 2026-08-17) — measured: 0 fully-opaque px when upscaled, 69% when painted natively | `gui/icons.py:26` |
| ~~L142~~ | ~~Sub-pixel coordinates discarded by PySide6's integer `drawLine` overload (~12 glyphs)~~ (done 2026-08-17) — **18** glyphs, and `_ln_lag` (named here) is not one of them | `gui/icons.py` |
| ~~L143~~ | ~~`menu_icon(None)` raises, though the docstring promises unknown labels fall back~~ (done 2026-08-17) | `gui/icons.py:730` |
| ~~L144~~ | ~~Both bokeh methods call `show(p)` unconditionally — no `showplot` toggle (L104 family)~~ (done 2026-08-17) — they also returned `None`, so the toggle needed a return value to be usable | `core/plotting/timeseries.py:217` |
| ~~L145~~ | ~~`bar.py` uses Material 400-level colours where the convention specifies 300~~ (done 2026-08-17) — **the convention was wrong, not the code**; fixed in `CLAUDE.md`, no colour changed | `core/plotting/bar.py:143` |
| ~~L146~~ | ~~`ShiftedDistributionPlot` uses the population sd (ddof=0) for its zone boundaries~~ (done 2026-08-17) — **mis-tiered: S1 for a short reference**, 1% of records reclassified at n=30, 20.6% at n=2 | `core/plotting/shifted_distribution.py:75` |
| ~~L10~~ | ~~`vectorize_timestamps` `.SEASON` as `Int64` forces object-dtype arrays into every ML fit~~ (done 2026-08-15) | `core/times/times.py:1245` |
| ~~L12~~ | ~~`LocalSD`: values exactly on the limit are in neither `ok` nor `rejected`~~ (done 2026-08-15) | `preprocessing/outlier_detection/localsd.py:279` |
| ~~L20~~ | ~~`lagged_variants` edge-fill is conditional but documented as unconditional~~ (done 2026-08-15) | `variables/temporal.py:461` |
| ~~L23~~ | ~~`sort_multiindex_columns_names` mutates the list it iterates (reverses moved columns)~~ (done 2026-08-15) | `core/dfun/frames.py:510` |
| ~~L24~~ | ~~Nested-quote f-string prints a literal `{limit}`; `_calculate_gap_sizes` is dead~~ (done 2026-08-15) | `gapfilling/interpolate.py:143` |
| ~~L25~~ | ~~`_extract_and_convert_flag_from_multidigit` turns a scalar `0` code into NaN~~ (done 2026-08-15) | `preprocessing/qaqc/eddyproflags.py:47` |
| ~~L35~~ | ~~USTAR docstring examples import from the wrong namespace~~ (done 2026-08-15) | `flux/lowres/ustar_bootstrap.py:133` |
| ~~L70~~ | ~~Rolling cell aggregator uses an `n+1`-row window for even `n`~~ (done 2026-08-15) | `gui/tabs/surface3d.py:98` |
| ~~L71~~ | ~~`convert_ts_to_timezone` cannot accept the `DatetimeIndex` its docstring promises~~ (done 2026-08-15) | `core/io/db/influx/common.py:59` |
| ~~G5~~ | ~~`_screening_base._run` starts unbounded concurrent worker threads~~ (done 2026-08-15) | `gui/tabs/_screening_base.py:729` |
| ~~G7~~ | ~~`_compute_payload` writes tab state from the worker thread~~ (done 2026-08-15) | `gui/tabs/_outlier_base.py:463` |
| ~~G8~~ | ~~`save_config` catches only `OSError`~~ (done 2026-08-15) | `gui/config.py:36` |
| ~~G9~~ | ~~Project load transiently materialises the previous session's event columns~~ (done 2026-08-15) | `gui/app.py:1372` |
| ~~L77~~ | ~~`MultiDataFileReader.metadata_df`'s guard tests `self._data_df`, the wrong attribute~~ (done 2026-08-15) | `core/io/filereader.py` |
| ~~L80~~ | ~~`UstarVekuriThresholdDetection.bootstrap_results_` initialised, never read~~ (done 2026-08-15) | `flux/lowres/ustar_vekuri_detection.py` |
| ~~L82~~ | ~~Exceptions in Qt-invoked slots are swallowed — GUI tests driving via signals may be weaker than they look~~ (done 2026-08-15) — the guard uncovered a real leaked-slot bug 44 tests were passing over | `tests/test_gui.py` (methodology) |
| ~~L85~~ | ~~No doctest runner anywhere — docstring examples are never executed (L35 had been broken twice over)~~ (done 2026-08-16) — 34 samples → 22, 12 executed by `test_docstring_examples.py`, 10 excluded with a stated reason each; found two more stale samples on the way | `tests/` (methodology) |
| ~~L104~~ | ~~`ScopPhysics.plot_diel_cycles()`, `ScopOptimizer.plot()` and `ScopApplicator.plot_dashboard()` call `plt.show()` unconditionally with no `showplot` toggle, so an example cannot satisfy the disable-showplot standard and figures accumulate~~ (done 2026-08-15) | `flux/lowres/selfheating.py` |
| ~~L105~~ | ~~`FramelessResizeHelper` stores `self._window` while also being parented to that window's grip, so **no `MainWindow` can ever be garbage-collected**~~ (done 2026-08-16) — **diagnosis was wrong**: the collector *can* break that cycle; the weakref only makes collection refcount-deterministic. The real pin is **L147** | `gui/widgets/frameless.py:28` |
| ~~L106~~ | ~~Parentless widgets accumulate for the session~~ (done 2026-08-16) — two passes: `_on_tab_close` deletes the page (**511 leaked widgets per open/close -> 1**), and the `self`-capturing lambdas that made a `DiiveTab` uncollectable are gone (**28 of 41 tab classes leaked on drop -> 0**; suite-end live widgets **13 149 -> 133**, live tabs **0**). `CopyPythonButton._provider` was **not** part of it | `gui/app.py:792`, `gui/widgets/weak_slot.py` |
| ~~L98~~ | ~~`run_all_examples.py` forces no matplotlib backend, so the 16 examples ending in `plt.show()` block~~ (done 2026-08-15) — corrected: the 120 s timeout meant **spurious failures**, not a permanent hang | `examples/run_all_examples.py` |
| ~~L89~~ | ~~`-9999` at position 6 still reads as a passing flag~~ (done 2026-08-15) — **two** holes, not one: `-1` at position 1 read as a soft warning | `preprocessing/qaqc/eddyproflags.py` |
| ~~L93~~ | ~~`EventManager.load_dict({})` early-returns without clearing, so previous events survive~~ (done 2026-08-15) | `gui/events.py` |
| ~~L94~~ | ~~`crosscorr`'s `len(pot_arr) == 0` branch is unreachable dead code~~ (annotated, kept 2026-08-15) | `preprocessing/qaqc/detect_timestamp_shifts.py` |
| ~~L96~~ | ~~`ScatterXY` uses `plt.colorbar` instead of `ax.figure.colorbar`~~ (done 2026-08-15) — also `DetectTimestampShifts.plot_radiation_fingerprint` | `core/plotting/scatter.py:169` |
| ~~L100~~ | ~~4 test modules never set the matplotlib backend and inherit `Agg` from an alphabetically earlier module; the real default here is `qtagg`, so they pass serially by accident~~ (done 2026-08-15) | `tests/` (methodology) |
| ~~L102~~ | ~~`show_values=True` on a large date/time heatmap draws one text artist per cell (17 520 for a year of half-hourly data) with no guard: 15.8 s to render, and every later re-layout walks them - the next tab open went 1.2 s -> 43.1 s~~ (done 2026-08-15) | `core/plotting/heatmap_base.py` |

## Cross-cutting observations

- **`selfheating.py` has no test coverage at all** — six findings (L36–L41, L45) live in ~1700
  untested lines. A single smoke test would have caught the gap-fill no-op and the silent
  empty-result-on-typo.
- **L7 is a root cause, not an isolated finding.** The "missing record → flag 0" rule in
  `FlagBase.repeat` propagates into L30 (u\* filtering) and L42 (hqflux statistics). Fixing L7
  resolves the family; fixing L30/L42 individually does not.
- **Three findings share one shape: "the aggregator kept only the bins that occurred, and the
  consumer treated them as contiguous"** — L61 (`HeatmapYearMonth`), L63 (`GridAggregator` →
  X/Y/Z surface and `HeatmapXYZ`). Worth one shared fix in the reindex step.
- **`analysis/harmonic.py` + `decomposition_utils.py` carry four S1/S2 numerical defects
  (L47–L50, L56–L59)** between them. If the FFT/STL surface is not actively used, deprecating it
  is cheaper than repairing it.

---

## Library — real bugs

### [x] L1. `Hampel` crashes on any non-fixed frequency (monthly / yearly / business-day)

> **Fixed 2026-08-15.** `_gap_flanking_records` guards the `index.freq.nanos` read and falls through
> to the existing median-of-diffs branch, so a non-fixed offset takes its step from the timestamps.
> A `try/except ValueError` on that single attribute is deliberate: pandas 3 offers no non-raising
> fixedness test (`Day` is no longer a `Tick` yet has working `.nanos`, and `hasattr` propagates the
> error), so the attempt *is* the test. The fixed-frequency path is unchanged code, so today's
> numbers cannot move — confirmed, `test_outlierdetection.py`'s exact-value assertions still pass.
> Covered by `TestNonFixedFrequencyIndex` (monthly `MS`, yearly `YS`), which also asserts
> `_untestable` stays False in the interior, pinning the computed step rather than only the absence
> of a crash. Mutation-checked: `ValueError: <YearBegin: month=1> is a non-fixed frequency`.

`diive/preprocessing/outlier_detection/hampel.py:228`

```python
if index.freq is not None:
    step = pd.Timedelta(index.freq.nanos, unit='ns')   # ValueError on MS / YS / B
else:
    step = pd.Series(index).diff().median()            # this branch handles it fine
```

`DateOffset.nanos` raises for non-fixed offsets. The `else` branch already computes a usable step
the same way; the guard simply never reaches it. `_gap_flanking_records`'s own docstring promises an
all-False fallback "when the index is not a usable time axis" — this case slips past that promise
and takes the whole detector down.

**[reproduced]**

```python
idx = pd.date_range('2000-01-01', periods=60, freq='MS', name='TIMESTAMP_MIDDLE')
s = pd.Series(np.random.randn(60), index=idx, name='x')
dv.outliers.Hampel(series=s, separate_day_night=False, window_length=12).run(repeat=False)
# ValueError: <MonthBegin> is a non-fixed frequency
```

Suggested fix: wrap the `.nanos` access (or test `index.freq.nanos` availability) and fall through
to the median-diff branch.

---

### [x] L2. `WindDirOffset` silently ignores its `hist_n_bins` argument

> **Fixed 2026-08-07.** Both histograms now go through one `_wind_histogram()` helper that
> honours `hist_n_bins`. The follow-on question raised in this entry — that `np.histogram`
> derives its edges from each subset's own range, so bin *i* was not the same direction in
> two histograms — is fixed at the same time: the edges are pinned to
> `linspace(0, 360, hist_n_bins + 1)`. Correlating bin-by-bin is only meaningful once they
> mean the same thing, so the two are really one fix.
>
> `_correct_degrees` now wraps with `% 360` instead of a single add/subtract: it handles any
> offset magnitude (the old form only covered one wrap) and maps an exact 360 to 0, keeping
> the domain the half-open [0, 360) a compass actually has.
>
> Covered by `TestWindDirOffsetCircularBinning` (coarse-bin recovery at 36/72/360 bins, an
> offset planted across north, output stays on the circle, wrap magnitudes, full-circle bin
> span). Mutation-checked: reinstating the hardcoded 360 fails 2 of them. The pre-existing
> `test_winddiroffset` still passes with its exact values unchanged.

`diive/preprocessing/corrections/offsetcorrection.py:476` vs `:495`

The per-year histogram hardcodes `n_bins=360`; only the reference histogram uses `self.hist_n_bins`.
With any `hist_n_bins != 360` the two `COUNTS` series have different lengths, and `Series.corr()`
aligns them on the RangeIndex — so the correlation is computed over a truncated, mismatched bin set
and the "best" offset is picked from garbage. No error is raised.

Suggested fix: pass `n_bins=self.hist_n_bins` at line 476. Consider also fixing the bin **edges**
across years (`np.histogram` with an int `bins` derives edges from each subset's own min/max, so
bin *i* is not the same wind-direction interval in two different years — it happens to work only
because wind direction spans ~0–360 in every year).

---

### [x] L3. Frequency detection: off-by-one denominator breaks short series and mis-reports confidence

> **Fixed 2026-08-15.** One fix, two lines. Dividing the modal-delta count by the number of
> *intervals* (`len(df) - 1`) rather than rows corrects both the reported confidence and the 2-row
> failure — the same expression caused both. The 1-row `KeyError` needed a second line: an
> empty-mode guard returning `'-not-enough-datarows-'`, which routes to `DetectFrequency`'s existing
> informative `RuntimeError` instead of `KeyError: 0`.
>
> Because this runs at the front of nearly every diive workflow, the no-change claim was verified
> rather than asserted: all four bundled datasets detect the identical frequency before and after
> (only the reported match rises to a correct 100%), and a 3000-trial randomised sweep shows the
> detected frequency can change in exactly one arithmetically constrained case — even `n` where the
> top delta occurs `n/2` times, a genuine majority of `n-1` intervals that the old code rejected
> outright. So the change only *adds* detections.
>
> Mutation-checked both lines separately: `('30min', '99% occurrence')` vs `100%` and `98.0 != 100.0`
> for the denominator, `KeyError: 0` for the guard. See L78 for the string-parsing wart left behind.

`diive/core/times/times.py:1386-1393`

```python
n_rows = df['delta'].size          # n rows, but only n-1 deltas exist
most_frequent_delta_perc = most_frequent_delta_counts / n_rows
if most_frequent_delta_perc > 0.50:
```

Three consequences, all **[reproduced]**:

| Input | Actual | Expected |
|---|---|---|
| Perfectly regular 100-record index | `percent_matching = 99.0` | `100.0` |
| Clean 2-record 30-min series | `RuntimeError: timestamps are too irregular` (1/2 is not > 0.50) | `'30min'` |
| 1-record series (allowed by `TimestampSanitizer._validate_input`) | bare `KeyError: 0` from `df['delta'].mode()[0]` | the informative `RuntimeError` |

`percent_matching` and `confidence` are public — `DetectFrequency.percent_matching` and
`TimestampSanitizer.get_status()['frequency_percent_matching']` both surface the wrong number.

Suggested fix: divide by `n_rows - 1` (or `df['delta'].count()`), and guard `mode()` against an
empty result so a 1-record input reaches the intended `RuntimeError`.

---

### [x] L4. `keep_records_where`: an "open" bound is not open when `inclusive != 'both'`

> **Fixed 2026-08-15.** An unset bound now substitutes `-np.inf` / `np.inf` instead of the
> condition's observed `min()` / `max()`, so the open side stays open for every `inclusive` value.
>
> Neither sibling needed a change, both checked: `select_records_to_code` omits `lower`/`upper`
> when they are `None`, so generated code inherits the fix; the GUI's own `min()`/`max()`
> substitution (`select_records.py:541`) only sizes the shaded preview band — an infinite span
> would wreck the y-limits — while the mask itself comes from this function, so the preview
> markers and the result now agree.
>
> Covered by `TestKeepRecordsWhere::test_open_bound_stays_open_for_all_inclusive` (open-lower and
> open-upper across all four `inclusive` values, via `subTest`). Mutation-checked: reinstating the
> `cond.min()`/`cond.max()` lines fails exactly the four exclusive-on-the-open-side combinations
> (`open lower` + `neither`/`right`, `open upper` + `neither`/`left`).

`diive/core/dfun/frames.py:110-112`

```python
eff_lower = cond.min() if lower is None else lower
eff_upper = cond.max() if upper is None else upper
mask = cond.between(eff_lower, eff_upper, inclusive=inclusive)
```

The docstring says "an unset bound means that side is open (no limit)", but substituting the
observed min/max and then passing `inclusive='neither'` (or `'left'`/`'right'`) **excludes the
extreme record**.

**[reproduced]** — condition values `[10, 20, 30, 40, 50]`, `upper=40, inclusive='neither'`:

```
[nan, 2.0, 3.0, nan, nan]     # the record at the minimum (C=10) was dropped
```

Reachable straight from the GUI: **Select records by condition** exposes both the "use lower/upper"
checkboxes and the `inclusive` dropdown (`diive/gui/tabs/select_records.py:381`).

Suggested fix: use `-np.inf` / `np.inf` for the unset side instead of the observed extremes.

---

## Library — worth confirming against the reference implementation

### [x] L5. MDS cascade clips window positions instead of trimming them — edge records counted many times

> **Answered and fixed 2026-08-07 against the ONEFlux source.** ONEFlux **trims**, never clips.
> For methods 1 and 2 it narrows the bounds before looping (`common.c:2525-2533`:
> `if (window_start < 0) window_start = 0;` / `if (window_end > end_window) window_end =
> end_window;`, then `for (window_current = window_start; window_current < window_end; ...)`),
> and the diurnal method skips out-of-range positions outright (`:2630`:
> `if (((window_current+y) < 0) || (window_current+y) >= end_window) continue;`). Either way a
> real record enters a fill **at most once**, so diive's `np.clip` was a bias, not fidelity.
> `window_idx` now returns only in-range positions. Measured on the 40-day synthetic record from
> this entry:
>
> ```
>                   before (clip)              after (trim)
> gap at idx 2      fill -3.3071  sd 0.5381  count 453    fill -4.0003  sd 0.6638  count 120
> gap in middle     fill -5.2940  sd 0.7179  count 271    unchanged
> gap near end      fill -6.5064  sd 0.5293  count 490    fill -6.5465  sd 0.9359  count 157
> ```
>
> Note the SD as much as the mean: duplicates carry no spread, so the reported uncertainty at the
> edges was understated by nearly half. Interior fills are bit-identical, which is why the
> "~5e-7 vs native ONEFlux" validation never caught it. Covered by three tests in
> `test_uncertainty.py`; mutation-checked.
>
> **Revised 2026-09-23: true for the C tool only.** The check above read ONEFlux's C code
> (`gf_mds`, the MDS gap-filler's reference), which does trim. The cascade has a second caller,
> the daytime-partitioning uncertainty, and *its* reference is ONEFlux's Python
> `daytime.uncert_via_gapFill`, which clips (`numpy.clip(w, 0, n - 1, out=w)` in each of its six
> loops, `daytime.py:2097` ff.), almost certainly reproducing the PV-Wave original it was
> validated against. `mds_gapfill_cascade` now takes `edge='trim'|'clip'`: trim stays the
> default and `FluxMDS` is bitwise unchanged; `daytime_oneflux` passes `'clip'`. On CH-DAV 2016
> that changed the uncertainty of 172 records, all within 336 records of the year end. Clipping
> is still the statistical defect described here; the daytime port reproduces it because it is
> what generated FLUXNET2015 daytime output. `test_mds_clip_folds_the_window_onto_the_edge_record`
> and `test_uncertainty_lookup_clips_at_the_record_edges` cover it; mutation-checked.
>
> **Update 2026-09-29 (L207).** `'trim'` still differed from `gf_mds` in the diurnal-cycle stage
> (clock-hour matching, other window widths) and in summation order. It now follows `gf_mds` in
> full, and `FluxMDS` reproduces compiled `gf_mds` bit for bit (harness
> `diive-data/references/mds_parity_oneflux/`). `'clip'` is unchanged.

`diive/gapfilling/similarity.py:240-248`

```python
w = index + off
np.clip(w, 0, n - 1, out=w)
```

Near the start/end of the record every out-of-range offset collapses onto position `0` (or `n-1`),
and those duplicates flow into `nongap`, the similarity mask, the mean, the SD and `count`.

**[reproduced]** on a synthetic 40-day half-hourly record: a gap at position 2 reports
`count = 509` from a ±7-day window that contains only **338 distinct** records — the first records
are weighted ~300× in the fill.

**Decision needed.** The module header states this is a faithful port of ONEFlux's
`uncert_via_gapFill`, "validated to ~5e-7 against a native ONEFlux run on CH-DAV".

- If ONEFlux clips the same way → this is correct and should stay; add a comment saying so, because
  the code reads like an oversight.
- If ONEFlux filters out-of-range indices instead → fills in the first/last half-window are biased,
  and the largest cascade windows (up to 427 days, loop 6) push that band deep into the record.

Affects `FluxMDS` and the daytime-partitioning NEE uncertainty
(`daytime_oneflux._uncert_via_gapfill`), the only two callers of the cascade.

> **Correction, 2026-08-17.** This line originally also named `RandomUncertaintyPAS20` as affected,
> "(shared kernel)". It is not. PAS20 imports only the similarity *tolerances* (`TA_TOLERANCE`,
> `VPD_TOLERANCE`, `swin_tolerance`) and runs its own window loop, which bounds itself with
> `np.searchsorted` and therefore already truncates at the record edges rather than folding onto
> record 0 or n-1. Checked in both windowed methods (`_method1`, `_method2`).

---

### [x] L6. Random-uncertainty method 4 uses an asymmetric neighbour window

`diive/flux/lowres/uncertainty.py:708-710`

```python
start_ix = max(0, cur_ix - 5)
end_ix = cur_ix + 5
seg = randunc_sorted[start_ix:end_ix]   # exclusive stop -> 5 below, self, only 4 above
```

The docstring says "the fluxes closest in magnitude"; the slice is skewed toward lower fluxes.
`cur_ix + 6` makes it symmetric. Method 4 is a last-resort fallback (diive extension, not ONEFlux),
so the numeric impact is small — but it isn't what's documented.

---

## Library — contract / documentation mismatches

### [x] L7. Outlier flags never contain NaN — missing records come out flagged 0 ("valid")

> **Fixed 2026-08-07.** `FlagBase` gained a `nan_flag_at_missing` class attribute (default True);
> `repeat()` now masks `overall_flag` to NaN wherever the input record is missing. `MissingValues`
> sets it False — missing records are that detector's subject, so the mask would have erased its
> entire output. The seven wrong docstring claims were rewritten, `trim.py`'s (correct for the *old*
> behaviour, so newly wrong) was updated, and the outlier codegen comment now reads
> `# 0 = ok, 2 = outlier, NaN = input missing`. `FlagQCF` output is bit-identical before and after
> (verified), so the flux chain is unaffected. Resolves **L42**; see **L30** for what it does *not*
> resolve.

`diive/core/base/flagbase.py:182`

```python
overall_flag = iteration_flags_df[iteration_flags_df == 2].sum(axis=1)
```

An all-NaN row sums to `0`, so records that were **missing in the input** end up with flag 0. Every
detector module docstring claims otherwise — `zscore.py:13`, `hampel.py:21`, `localsd.py:24`, … all
say "NaN: Original missing data preserved".

**[reproduced]** — a series with a 5-record gap: `flag.iloc[10:15] == [0.0]*5`, and
`flag.isna().any()` is `False`.

Fed into `FlagQCF`, a missing record therefore contributes 0 to the flag sums and lands as QCF=0
("good quality"). The flux chain compensates via the separate `flag_missingvals_test`, so this bites
standalone detector use. Either make the behaviour match the docstrings (mask the flag where the
input is NaN) or fix the docstrings — currently they contradict the code in nine modules.

---

### [x] L8. `FlagQCF`: "QCF is NaN if no flag is available" is unreachable

`diive/preprocessing/qaqc/qcf.py:640-645`, docstring at `:222`

`_calculate_flagsums` produces `0` (not NaN) for rows with no flags, so the `sumflags == 0` branch
immediately sets QCF=0. The NaN initialisation and the documented "or NaN if no flags available"
describe a state that cannot occur.

---

## Library — lower severity

### [x] L9. `GridAggregator` builds its frame from a dict keyed by Series names

`diive/analysis/gridaggregator.py:119-123`

```python
self._df_long = pd.DataFrame({self.x_col_name: self.x,
                              self.y_col_name: self.y,
                              self.z_col_name: self.z})
```

If two of x/y/z carry the same name, one silently overwrites the other and the `BIN_*` column names
collide too. Harmless when the two roles are literally the same column (the common GUI case in the
3-D X/Y/Z surface tab), wrong when two *different* Series happen to share a name. `ScatterXY`
already guards exactly this with internal `_x`/`_y`/`_z` keys — apply the same pattern here.

### [x] L10. `vectorize_timestamps` makes `.SEASON` a nullable `Int64`, forcing object-dtype arrays

`diive/core/times/times.py:1245` (`insert_season` returns `.astype('Int64')`)

One nullable-extension column turns the whole frame's `.to_numpy()` into **object dtype**
(**[reproduced]**). That array flows through `convert_to_arrays` into `model.fit` / `predict` /
`shap` on every ML gap-fill and every fallback fill. sklearn and XGBoost both accept it (verified),
so nothing breaks — but every run pays a hidden object→float conversion. A plain `int` cast (or
`.astype('float64')`) avoids it.

### [x] L11. `JointUncertaintyPAS20`: cumulative scenario term is not masked to available flux

`diive/flux/lowres/uncertainty.py:867-871` — the random term uses `.where(flux.notna())`, the
scenario term does not. If the scenario columns have NaN where the flux does not (or vice versa),
the two cumulative terms sum over different record sets.

### [x] L12. `LocalSD`: values exactly on the limit are in neither `ok` nor `rejected`

`diive/preprocessing/outlier_detection/localsd.py:279-282` — `ok` uses `<`/`>`, `rejected` uses
`>`/`<`, so an exact-limit record gets a NaN flag for that iteration (resolving to 0 via L7).
Same effective outcome as "ok", but the asymmetry is easy to misread.

### [x] L13. `transform_yearmonth_matrix_to_longform` hardcodes the column names it drops

> **Fixed 2026-08-15.** Pins the axis names (`rename_axis(index='YEAR', columns='MONTH')`) before
> melting, so the later lookups and `drop` always match; `rename_axis` copies, so the caller's frame
> keeps its own names. Two distinct failures existed on documented input — unnamed axes gave
> `KeyError: None`, any other naming gave `KeyError: "['YEAR', 'MONTH'] not found in axis"`.
>
> Covered by `TestYearMonthMatrixToLongform` (4 tests incl. a round-trip from
> `resample_to_monthly_agg_matrix`). Mutation-checked, and worth recording: the round-trip test
> **kept passing** with the bug reinstated, because the producer names its axes correctly — the
> other three carry the regression. A test that does not discriminate is not evidence.
>
> A second defect in the same function is **not** fixed and is filed separately as L79.

`diive/core/dfun/frames.py:644` — derives `rows`/`cols` generically but then
`drop(['YEAR', 'MONTH'])`, so any matrix not produced by `resample_to_monthly_agg_matrix` raises
`KeyError`.

---

## GUI — real bugs

### [x] G1. Partitioning tabs run with (0, 0) at UTC when the project site is unconfigured

> **Fixed 2026-08-07.** `BasePartitioningTab` gained a `needs_coords` property and a
> `_coords_missing()` guard, called from both `_run()` and `_python_code()` (the snippet would
> otherwise carry `lat=0.0, lon=0.0`). Message and behaviour mirror the existing guards in
> `_outlier_base.py:426` and `_correction_base.py:342`.
>
> **Correction to the original finding: it affected 3 of the 4 tabs, not all four.**
> `DaytimePartitioningOneFluxTab` declares no `needs_lat/lon/utc` because ONEFlux's daytime
> split is measured-`Rg` ≤ 4 / > 4 with no solar geometry — it never reads a coordinate.
> Regression test `test_partitioning_tabs_refuse_to_run_without_site_coords` covers all four
> (three must refuse, one must not) and was mutation-checked: with the guard removed it fails
> with `NighttimePartitioningOneFluxTab started a run`.

`diive/gui/tabs/_partitioning_base.py:227-236` and `:300-336`

`_seed_site()` returns early when `site.manager.configured` is False, leaving `lat`/`lon`/`utc` at
their `QDoubleSpinBox`/`QSpinBox` defaults of **0.0 / 0.0 / 0**. `_run()` validates the input
*columns* but never checks `site.manager.configured`, so all four partitioning tabs (Nighttime
ONEFlux/REddyProc, Daytime REddyProc/ONEFlux) will happily run at the equator on the Greenwich
meridian in UTC. Every port uses those coordinates for its day/night split (`sunrise_sunset`,
potential radiation), so the output is systematically wrong with no warning.

This is inconsistent with the rest of the GUI, which guards this exact case:

- `_outlier_base.py:426` — refuses to run, with an explicit "running now would silently split at
  (0, 0) at UTC and corrupt the result" message.
- `_correction_base.py:342` — same guard behind `needs_coords`.
- `derived_potrad.py:125` — `_compute` raises.

Suggested fix: add the same `configured` guard to `BasePartitioningTab._run` (and ideally to
`_python_code`, which currently emits a snippet with `lat=0.0, lon=0.0`).

---

### [x] G2. `_outlier_base._on_done` can raise `KeyError` when the dataset changes mid-run

> **Fixed 2026-08-15.** `_on_done` discards a completed detection whose target column or frame index
> no longer matches the dataset the tab now holds, after resetting `run_btn`/`progress` so the tab
> stays usable. The run's index travels in the **payload**, not in a new `self._run_*` attribute, so
> `_compute_payload` still writes no tab state — G7 stays exactly as fixable as before, and G6 does
> not interact (a second run would carry its own payload index). No `run_id` counter: `WorkerRunner`
> allows one job in flight here, so out-of-order completion is impossible.
>
> **This entry understates the severity.** Mutating away only the index check, keeping the column
> check, produces *no exception at all* — the narrowed frame's result is silently adopted
> (`assert <17519 rows x 2 columns> is None`). So G2 has a silent-corruption half as well as the
> `KeyError` half, and by this document's own rubric that half ranks above S3.
>
> `_rerender_last` was tightened too, which goes slightly beyond this entry's text — the entry says
> it "already guards exactly this", but it guarded only the missing-column half. Mutation 3:
> `IndexingError: Unalignable boolean Series provided as indexer` after a record extension. Covered by
> `test_outlier_tab_discards_result_when_dataset_changed_midrun` (4 cases incl. the unchanged frame,
> so the guard is not a blanket refusal). See L82 for a testing caveat found here that affects other
> GUI tests.

`diive/gui/tabs/_outlier_base.py:666`

```python
self._draw(self._df[payload["var"]], ...)
```

Detection runs on a background thread, so the GUI stays live: the user can create a feature, narrow
the date range, or delete/rename a variable while it runs. `on_data_loaded` (`:392`) then rebinds
`self._df` and may clear `self._var`. When the worker finishes, `_on_done` indexes the *new* frame
with the *old* variable name — `KeyError` inside a Qt slot if the column is gone, and a plot of a
differently-indexed series against the old flag/cleaned arrays if the range merely changed.

`_rerender_last` (`:691-694`) already guards exactly this (`p["var"] not in self._df.columns`); the
completion slot does not. `_screening_base` solves the general problem properly with a `run_id`
staleness check (`:710-712`, `:785`) — that pattern is the model to copy.

---

### [x] G3. Pinned tabs are not actually frozen against added columns

`diive/gui/app.py:899` (`_add_features`) and `:1035` (`_sync_event_columns`)

```python
for col in new_df.columns:
    self._full_data[col] = new_df[col]     # in-place mutation
```

When no date range is active, `_apply_range` sets `self._data = self._full_data` — the **same
object** that was pushed to every tab. `_push_data` skips pinned tabs so they don't receive a new
frame, but they still hold a reference to the frame that is now being mutated, so newly created
columns leak into them. Column **drops** (`:1025`, `:1066`) rebind instead of mutating, so those do
*not* leak — the freeze is inconsistent in both directions, and it only applies at all when a date
range happens to be active.

Suggested fix: build a new frame in `_add_features` (`self._full_data = self._full_data.assign(...)`)
so every mutation rebinds, matching the drop path.

---

## GUI — lower severity

### [x] G4. `restore_controls` silently keeps the current value when a saved combo entry is gone

> **Fixed 2026-08-15.** `restore_controls` now returns the list of keys it could not apply, and
> `set_widget_value` returns `bool` (`False` only when a non-editable `QComboBox` has no matching
> item). The change is purely additive — every existing caller ignores the return value and
> behaves exactly as before — so no tab was forced to change.
>
> Wiring was deliberately partial, targeting the tabs where a silent fallback changes a *number*:
> joint uncertainty (the `JOINT_DIVISOR_IQR` 1.349 → `JOINT_DIVISOR_1SIGMA` 2.0 case this entry
> names), random uncertainty, and all four partitioning tabs via `_partitioning_base`. Left
> unwired: fluxchain, features, select_records, compound_extremes, the ML/MDS gap-fillers, the
> outlier/correction/derived bases, ustar_detection, seasonaltrend, spectrogram, timelag and the
> two 3-D surface tabs. Message wording lives in `unrestored_message()` in the GUI, per the
> separation rule.
>
> Covered by `test_restore_controls_reports_missing_combo_entry`, which asserts the reported key
> set, the labelled status text, **and** that the divisor really did fall back — the reason the
> warning matters. Mutation-checked: restoring the silent branch gives
> `AssertionError: assert set() == {'divisor_combo', 'randunc'}`.

`diive/gui/widgets/state_utils.py:51-57`

```python
i = w.findText(str(value))
if i >= 0:
    w.setCurrentIndex(i)
# else: keep whatever is selected — no signal to the user
```

Reopening a project whose columns were renamed (or whose preset labels changed) leaves the affected
tab pointing at a *different* input than was saved, with no indication. Affects every tab using
`save_controls`/`restore_controls` — notably the partitioning input pickers and the joint-uncertainty
**divisor** preset (`uncertainty_jointunc.py:62-63`), where a silent fallback to index 0 changes
`JOINT_DIVISOR_IQR` (1.349) back to `JOINT_DIVISOR_1SIGMA` (2.0).

Suggested fix: return a list of unrestored keys and surface it in the tab's status line.

### [x] G5. `_screening_base._run` starts an unbounded number of concurrent worker threads

`diive/gui/tabs/_screening_base.py:729-733` — no `is_running` guard. Stale *results* are correctly
discarded via `run_id`, but rapid chain edits stack up CPU-heavy threads that all run to completion.
`WorkerRunner` (used by the other tabs) already has the guard.

### [x] G6. `WorkerRunner` clears `is_running` before emitting

`diive/gui/widgets/worker.py:73` and `:80` — `self._running = False` precedes the queued
cross-thread `emit`, so `is_running` reads False during the window before the GUI thread processes
`done`/`failed`. Callers that use it as a re-entry guard (`_ml_gapfilling_base.py:708`,
`_partitioning_base.py:301`) can therefore start a second run whose result arrives interleaved with
the first. Also, `str(err)` is empty for some exception types, leaving a bare "Failed: " in the
status line.

### [x] G7. `_compute_payload` writes tab state from the worker thread

`diive/gui/tabs/_outlier_base.py:463` — `self._live_is_daytime = ...` is assigned off the GUI
thread, in a method whose own call site comments that "the worker must not read live Qt widgets".
Single attribute assignment so it's GIL-safe in practice, but it contradicts the stated contract;
carry it in the returned payload instead.

### [x] G8. `save_config` only catches `OSError`

`diive/gui/config.py:36-41` — a non-JSON-serializable value anywhere in the persisted blob (theme,
site, events, `variable_metadata`) raises `TypeError` out of `MainWindow.closeEvent`. All current
producers emit plain types, so this is latent, not active. Catching `(OSError, TypeError, ValueError)`
would match the module's stated "all failures are swallowed" contract.

### [x] G9. Project load transiently materialises the *previous* session's event columns

`diive/gui/app.py:1372` vs `:1380` — `_set_data` calls `_sync_event_columns()` while
`events.manager` still holds the outgoing session's events, so their `EVENT_*` columns are created
on the incoming data and then replaced when the project's own events load eight lines later. Net
result is correct; the intermediate state is wasted work and briefly wrong.

---

## Round 2 — library: real bugs

### [x] L14. `combine_variables(keep_overlap_only=False)`: subtract/divide return the negation / reciprocal, not the surviving record

> **Fixed 2026-08-07 by removing the option, not by repairing it** (project owner's call).
> Combining two variables is defined only where both were measured; arithmetic is now always
> overlap-only. The sign flip was a symptom — even for the commutative methods a one-sided
> `A + B` returns `B`, which is not a sum but `B` wearing a sum's label. Substituting a value
> for a gap is a *gap-filling* decision, and `method='fillgaps'` already states it plainly,
> so no capability was lost.
>
> Because the fix costs records, the GUI now reports what it costs: *"750 values. 250
> record(s) dropped where only one variable was available (100 only NEE, 150 only RECO)."*
> — the split matters, since a large one-sided count usually means the two variables cover
> different periods rather than that the data are bad. `fillgaps` reports instead how many
> gaps it filled.
>
> Removed from the library signature, the codegen, the GUI checkbox, its state key and its
> provenance params; `CLAUDE.md`'s tab description updated. The old test pinned the buggy
> values (`sub == [-9.0, 2.0, -30.0, -36.0]`) and was replaced by one asserting NaN at every
> one-sided record, plus a GUI test for the loss reporting.

`diive/variables/utilities.py:73`

```python
fill_value = None if keep_overlap_only else identity
result = getattr(series1, op)(series2, fill_value=fill_value)
```

The docstring promises that with `keep_overlap_only=False` "a missing value is treated as the
operation's identity (0 for add/subtract, 1 for multiply/divide), so **records present in only one
input survive**". That holds for `add` and `multiply` (commutative with their identity) but **not**
for `subtract` and `divide` when the *left* operand is the missing one:

**[reproduced]** — `A = [nan, 2, nan, 4]`, `B = [5, nan, 8, 2]`, `keep_overlap_only=False`:

| method | result | records 0 and 2 (A missing, B present) |
|---|---|---|
| `add` | `[5, 2, 8, 6]` | 5, 8 — B survives ✔ |
| `multiply` | `[5, 2, 8, 8]` | 5, 8 — B survives ✔ |
| `subtract` | `[-5, 2, -8, 2]` | **−5, −8** — B *negated* ✘ |
| `divide` | `[0.2, 2, 0.125, 2]` | **0.2, 0.125** — B *inverted* ✘ |

User-visible through the GUI's **Combine variables** tab, where "keep overlapping only" is a plain
checkbox. Computing e.g. `NEE - RECO` with it unticked silently yields `-RECO` wherever NEE is
missing.

Suggested fix: either restrict `keep_overlap_only=False` to the commutative methods (raise for
subtract/divide), or fill only the *right* operand for the non-commutative ones, or — cheapest —
correct the docstring and warn in the GUI.

---

### [x] L15. `flag_ssitc_eddypro_test` performs no conversion despite documenting one

`diive/preprocessing/qaqc/eddyproflags.py:490`

```python
ssitc_flag = Series(index=df.index, data=df[flagname], name=flagname_out)
```

The raw EddyPro column is copied verbatim. Its docstring says twice that the flag "is extracted from
EddyPro FluxNet output and **converted to diive standard format (0=good, 2=bad)**". Every *other*
flag function in this module really does convert (via `_extract_and_convert_flag_from_multidigit`
or explicit thresholding); SSITC is the only pass-through.

Consequence: EddyPro's Mauder & Foken value **1** (intermediate quality) lands in `FlagQCF` as a
**soft** flag, so those records pass QCF as marginal rather than being rejected as the docstring
implies.

The pass-through is probably the *intended* behaviour — the `setflag_timeperiod` parameter exists
precisely so a user can promote 1→2 for chosen periods, and FLUXNET treats SSITC 0/1 as usable. If
so, **the docstring is the bug** and should say "values 0/1/2 are passed through; 1 becomes a diive
soft flag". Decide which, but they cannot both stand.

---

### [-] L16. SWIN short-gap interpolation silently never fires near dawn/dusk

> **Not a bug — closed 2026-08-15 after re-examination; the behaviour is now documented and
> regression-tested.** The diagnosis in this entry is wrong, and acting on it would have
> introduced a bug.
>
> Acceptance also requires `interp.notna()`, and `interp` is computed **per calendar day with
> `limit_area='inside'`**. A record can therefore only be accepted if a kt-valid record exists
> before *and* after it within the same day, which bounds its whole-series kt-NaN run to those
> anchors; since the above-floor band is contiguous within a day, the whole-series run length
> **equals** the daytime-only run length on exactly the records the mask can accept. Measured, not
> just argued: 0 differences across all 239 possible 2-record gap positions and 800 randomised
> multi-gap scenarios (4 densities, limits 1/2/4/16).
>
> What the repro above actually placed was a gap **on** the day's first two above-floor records.
> Its run length is indeed 20 rather than 2, but `interp` is NaN there either way — there is no
> earlier observation that day to interpolate from. A dawn gap one record later *is* interpolated
> today (flag 4, verified). The docstring's existing "could not be anchored" was already the
> correct explanation.
>
> The proposed fix would also break a documented promise. When the above-floor band splits *inside*
> one calendar day (solar noon near calendar midnight — a site near the date line, or a wrong
> `utc_offset`), per-day interpolation happily anchors across that dark band and the whole-series
> run length is the only thing refusing it. So the count is load-bearing exactly where it is not
> redundant.
>
> Recorded where it can be seen: a WHY comment at the run-length lines, and a docstring paragraph
> stating that a gap touching a day's first/last above-floor record goes to the model however short
> it is. Covered by `test_swin_gapfiller_short_gap_interpolation_at_day_edges` — four identical
> 2-record gaps (dawn-adjacent, midday, on the day's first, on its last) asserting flags 4/4/1/1,
> plus the split-band night-bridging guard. Mutation-checked in the reverse direction: applying the
> proposed change leaves the dawn/midday/edge assertions passing (confirming the no-op) and fails
> the night-bridging guard.

`diive/gapfilling/swin.py:794-799`

```python
missing = kt.isna()
run_length = missing.groupby((~missing).cumsum()).transform('sum')
accepted = missing & (run_length <= limit) & interp.notna() & series.isna()
```

`kt` (the clearness index) is NaN wherever `SW_IN_POT` is below the floor — i.e. through every
night. The run-length is computed over the whole series, so a daytime gap adjacent to dawn or dusk
is merged into the neighbouring night's NaN run and its `run_length` becomes hundreds of records.
The `<= limit` test then rejects it.

**[reproduced]** — synthetic 5-day half-hourly CH-DAV-like series, `interpolate_short_gaps=2`, two
identical 2-record gaps:

```
dawn gap interpolated?   [False, False]
midday gap interpolated? [True, True]
```

So the documented "2-record limit" is really "2-record limit, and only away from the day edges".
The docstring's stated exclusions are only "gaps that were too long or could not be anchored".
Given `'auto'` sets `limit=2`, this quietly removes most of the benefit at exactly the times of day
where SW_IN changes fastest. Either compute the run length over daytime records only, or document
the edge behaviour.

---

## Round 2 — library: contract / documentation mismatches

### [x] L17. `MetadataStore.rename` silently drops an entry on a name collision

> **Fixed 2026-08-15.** `MetadataStore.rename` now raises `ValueError` on a collision, checked
> before any mutation so a rejected rename leaves the store untouched.
>
> Collision is judged on the **result**, not the input: it builds the post-rename name of every
> stored entry (renamed or not) and raises if any appears twice. So `{A: B}` with `B` already
> stored raises, and so does `{A: C, B: C}`, while a simultaneous swap `{A: B, B: A}` and a
> whole-set prefix rename produce distinct results and still work — both are real workflows and
> both are asserted.
>
> `MainWindow._rename_variables` (`gui/app.py`) validates its mapping the same way against
> `_full_data.columns` (the frame can hold columns the store does not) and aborts with a warning
> instead of handing the frame duplicate labels.
>
> Covered by `test_rename_collision_raises`, `test_rename_swap_is_allowed`,
> `test_rename_bulk_prefix_is_allowed`. Mutation-checked: deleting the guard gives
> `AssertionError: ValueError not raised`.

`diive/core/metadata/__init__.py:325`

```python
self._items = {md.name: md for md in self._items.values()}
```

Renaming `A` → `B` when `B` already exists collapses the two records into one (last wins) — the
metadata, provenance and tags of the loser are lost with no error. The GUI's single-variable rename
guards against this (`app.py:1084`), and the prefix/suffix tab renames every column simultaneously
so it cannot collide — but the library API is unguarded, and `MainWindow._rename_variables`
(`app.py:1091`) does not validate its `mapping` either, so a colliding mapping would additionally
give the DataFrame duplicate column labels.

Suggested fix: raise on a collision in `MetadataStore.rename`.

### [x] L18. `FeatureEngineer`: the rolling stages re-engineer already-engineered columns, the others don't

`diive/core/ml/feature_engineer.py` — `_rolling_features` / `_rolling_features_advanced` select
`feature_cols` with no `.`-prefix filter, while `_differencing_features`, `_ema_features`,
`_polynomial_features` and `_stl_features` all exclude `.`-prefixed (already engineered) columns.

Running the engineer on a frame that already contains engineered columns — exactly what the GUI's
`Data ▸ Feature engineering` tab enables, since its output is merged into the dataset and shows up
in the picker on the next run — therefore produces names like `..Tair_f_POL2_MEAN12` from the
rolling stages only. Inconsistent, and it grows the feature count quadratically across repeat runs.

(Related, harmless: `_create_features` passes the *expanded* frame to the polynomial stage
(`:455`) while every other stage gets `df[self.original_input_features]`. The `.`-prefix filter
inside `_polynomial_features` neutralises the difference, so this is a readability wart, not a bug.)

### [x] L19. `features_stl=True` can silently produce nothing

> **Fixed 2026-08-07, after L47.** The blanket skip is gone: it existed because `stl_decompose`
> could not fit around a gap, which L47 settled. A gappy driver now gets its STL features, and
> those components are NaN in exactly the records the column itself already loses — measured on
> a 300-gap driver, zero records lost beyond the source, so the feature costs nothing in model
> rows. `'classical'` genuinely cannot decompose gaps (statsmodels raises); that column alone is
> skipped, and the message is now a `warn()` rather than a DEBUG line, plus a summary warning
> when *no* column could be decomposed. Verified: 4 STL columns instead of 3 under `'stl'` and
> `'harmonic'`, 3 under `'classical'` with the reason printed.

`diive/core/ml/feature_engineer.py:726` — `_stl_features` skips any column containing a single NaN,
and only says so via `detail()` (DEBUG level, verbose ≥ 3). Real flux drivers essentially always
have gaps, so a user who enables STL features at the default verbosity gets no STL features and no
visible indication. Promote the skip message to `warn()`, or gap-fill the driver before decomposing.

### [x] L20. `lagged_variants`: the edge-fill is conditional but documented as unconditional

`diive/variables/temporal.py:461` — the shift-induced NaNs at the series edges are backfilled only
when the source column is **completely gap-free** (`n_missing_vals_before == 0`). For any real
driver with gaps they stay NaN, which then drops those rows from `model_df.dropna()` and demotes
them to the flag-2 fallback. The closing verbose message states unconditionally that the shift
"created gaps which were then filled with the nearest value".

The behaviour is defensible (don't fill genuine gaps) and is already documented as a *consequence*
in the SWIN class docstring; only the message here is wrong.

### [x] L21. `crosscorr` omits dates instead of writing NaN for three of its early-outs

`diive/preprocessing/qaqc/detect_timestamp_shifts.py` — the `pot_sum < 100` and clearness-index
branches write `{'shift_minutes': nan, 'max_corr': nan}`, but the `(pot > 0).sum() < 5`,
`sun_up.sum() < 5` and `len(pot_arr) == 0` branches `continue` without writing anything. The result
frame therefore has *missing rows* for some days and *NaN rows* for others, so callers aligning it
to a full date index get holes where they expect NaN.

---

## Round 2 — library: lower severity

### [x] L22. `MultiDataFileReader` raises `AttributeError` when every file is empty

> **Fixed 2026-08-15.** Raises a clear `ValueError` rather than returning an empty result: an empty
> frame has no timestamp index to reindex and would travel on into `continuous_timestamp_freq` and
> into the GUI as an inexplicably blank dataset. Two messages so the cause is named — no files given
> vs all files empty, the latter including the first path so a bad glob is visible.
>
> The partially-empty case (some files empty, some not) was verified to already work — real example
> file + a 0-byte file merges to 1488×101, `progress_callback` still fires for the skipped file — and
> locked in with its own test rather than assumed. Covered by `TestMultiDataFileReaderEmptyFiles`
> (3 tests). Mutation-checked: `AttributeError: 'NoneType' object has no attribute 'columns'`.
>
> An adjacent copy-paste defect found here is filed separately as L77.

`diive/core/io/filereader.py:320` — `data_df` stays `None` if every file raises `EmptyDataError`
(or the file list is empty), and `sort_multiindex_columns_names(df=None, ...)` then fails with
`'NoneType' object has no attribute 'columns'` instead of a clear "no readable data" error.

### [x] L23. `sort_multiindex_columns_names` mutates the list it is iterating

`diive/core/dfun/frames.py:510` and `:516`

```python
for ix, col in enumerate(cols_list):
    if col[0].startswith('.'):
        cols_list.insert(0, cols_list.pop(ix))
```

`pop(ix)` + `insert(0, …)` leaves positions after `ix` unchanged, so nothing is skipped — but the
moved columns end up in **reverse** order at the front, in both the `priority_vars` block and the
dot-prefix block. Cosmetic (column ordering only), but the pattern is a trap for the next edit.

### [x] L24. `interpolate.py`: a nested-quote f-string prints a literal `{limit}`

`diive/gapfilling/interpolate.py:143` and `:183`

```python
_console.print(f"\n{'Gap Analysis (limit={limit})':-^80}")
```

The `{limit}` sits inside a single-quoted literal *within* the f-string, so it is never
interpolated: the verbose report header reads `Gap Analysis (limit={limit})`.

Also in this module: `_calculate_gap_sizes` (`:19`) is dead — nothing calls it; the module reads
`GAP_LENGTH` off `GapFinder` directly. Flagging, not removing.

### [x] L25. `_extract_and_convert_flag_from_multidigit` turns a scalar `0` code into NaN

`diive/preprocessing/qaqc/eddyproflags.py:47-52` — the float→string round-trip makes `0` become
`'0.0'`, so `str[1]` reads `'.'` and `to_numeric(errors='coerce')` yields NaN rather than flag 0.
Harmless in effect (NaN contributes 0 to the QCF sums, same as a 0 flag) and EddyPro normally writes
9-digit codes or `-9999`, so this is latent — but it is accidental rather than intended.

---

## Round 2 — GUI

No new GUI defects beyond G1–G9 were found in this pass. Areas re-checked and found sound:

- **`tabs/plotting.py` view preservation** — the restore loop is correctly gated on
  `len(prev_limits) == len(axes)` (`:674`), so changing the panel count cannot index out of range.
- **`tabs/fluxchain.py` level gating** — `_run_level` blocks on `self._reached < idx - 1` and
  `_finalize` rolls `_reached` back when an earlier level is re-run; the worker receives the
  container and levels are pure functions, so no shared-state mutation.
- **`tabs/meteo_screening.py` END→MIDDLE conversion** — resamples on a renamed *copy*, converts via
  `convert_series_timestamp_to_middle`, and picks a collision-free output name.
- **`tabs/select_records.py`** — the GUI mask chain and `select_records_to_code`'s emitted snippet
  agree for both keep and remove, including NaN-condition handling. (It does, however, reach L4:
  the "use lower/upper" checkboxes combined with the `inclusive` dropdown hit the open-bound bug.)
- **`tabs/combine_variables.py`** — correctly delegates to the library; the defect is L14, in the
  library function, not the tab.

## Round 3 — the previously unreviewed modules

Covered by four parallel reviewers on 2026-08-07: the USTAR detection family, self-heating /
time-lag, the `analysis` package + decomposition utilities, and `core/plotting` + the InfluxDB layer
+ the 3-D surface tabs. Every finding below carries a repro that was executed. Items marked
**[verified independently]** were additionally re-run by the lead reviewer against the source.

### USTAR detection (`flux/lowres/ustar*.py`, `storage_correction.py`)

**[x] L26. `_class_bounds` can emit a class with `end < start`, giving a NaN class mean**

> **Fixed 2026-08-07 against the C source.** Two deviations, not one. (1) The tie-extension loop
> was missing C's `if ( ustar_class_start == ustar_class_end )` branch (`ustar.c:713`), which
> adopts the next value and keeps walking when a tie run has overshot this class's nominal end;
> without it the class comes out inverted. (2) Inverted classes still arise in C, and there the
> mean is **0.0** — its accumulation loop `for (y = start; y <= end; y++)` simply never runs —
> whereas diive's cumulative-sum shortcut returned a *plausible* value (0.215 where C has 0.0)
> because the negative count and negative numerator cancel; only the exactly-zero-width case
> gave the NaN reported here. `_class_means` now treats `end < start` as empty, like `start < 0`.
> Verified against a line-by-line transcription of the C loop over five tie patterns (heavy
> 2-decimal ties, one long run, all-equal, no ties, 1-decimal): bounds identical, means identical
> to the C accumulation loop. On CH-LAE the thresholds do not move (0.5198 / 0.3259 / 0.5499 /
> 0.4964), matching this entry's own finding that no final threshold flipped.
`ustar_mp_detection.py:285` — the tie-extension loop advances `class_end` past tied values, but the
next iteration recomputes `class_end` without checking it is still `>= class_start`. A run of equal
u* values longer than one class width yields `(class_start, class_start-1)`; `_class_means` then
computes `0/0` → NaN (plus a numpy RuntimeWarning) although its docstring promises "empty classes ->
0.0, as in C". `_forward_mode` skips every candidate class whose 10-wide look-ahead window contains
the NaN, silently dropping up to 11 candidates. Triggered by u* reported at 2-decimal precision:
`degenerate classes: 3` on 6000 synthetic nighttime records. No final threshold flipped across 30
seeds, so the wrong *intermediate* value is confirmed but a wrong *result* is not.

**[x] L27. `set_storage_to_zero=True` still requires the storage column — the exact case it documents**

> **Fixed 2026-08-15.** With `set_storage_to_zero=True` and the storage column absent, `strgcol` is
> set to `None` and the three sites that read it cope: `storage_correction()` selects only the flux
> column, `report()` prints a "storage term set to zero" line instead of computing availability, and
> `showplot()` derives its scale from the flux. The explicit-`strgcol` existence check now raises only
> when the storage term is actually used; the real (non-zero) paths are untouched. Covered by
> `test_level31_set_storage_to_zero_without_storage_column`, which drives the documented H/LE path
> end to end (`init_flux_data(fluxcol='LE')` → L2 → L3.1 with `SLE_SINGLE` dropped) and asserts
> `LE_L3.1` equals measured `LE`. Mutation-checked: `KeyError: "['SLE_SINGLE'] not in index"`.


`storage_correction.py:150` — the flag is documented for "fluxes where no storage profile is
available (e.g. H, LE)", and `run_level31`'s docstring repeats it, but `_detect_storage_var()` runs
unconditionally in `__init__` and `storage_correction()` opens with `self.df[[fluxcol, strgcol]]`.
Following the documented advice crashes: `KeyError: "['SLE_SINGLE'] not in index"`.

**[x] L28. The 3000-record minimum is enforced in `detect()` but bypassed by every bootstrap path**

> **Fixed 2026-08-07.** The check moved into `_night_valid_arrays()`, the one point every
> public entry goes through, so `detect()`, `bootstrap()` and `bootstrap_annual_samples()`
> now share it. Verified: at 1000 records all three refuse with the same message; at 6000 all
> three run.
>
> **This dragged in most of L29.** With the minimum enforced, `UstarBootstrapThresholds`'s
> blanket `except` turned the refusal into a silent all-NaN result — trading a confident wrong
> number for an undiagnosable one, which is not a fix. The worker now returns
> `(year, samples, reason)` and both the sequential and parallel branches report an empty
> window at `warn` level (always visible) with the reason attached:
>
> ```
> !   2020: no valid thresholds - ValueError: Insufficient data: 1600 records, need at least 3000
> ```
>
> Covered by `TestRecordMinimumIsEnforcedEverywhere` and
> `TestBootstrapReportsWhyAWindowFailed` (which also checks a mistyped column name is not
> reported as missing data). Mutation-checked: 4 tests fail with the shared check removed.
`ustar_mp_detection.py:561`, `:596` — `bootstrap_annual_samples()` / `bootstrap()` call
`_night_valid_arrays()` and `_compute_seasonal()` directly, skipping the `MIN_SAMPLES_PERIOD` gate
the class docstring advertises. `UstarBootstrapThresholds` takes that fast path, so
`run_level33_ustar_detection` emits a threshold from a record `detect()` refuses (1000 records:
`detect()` raises, `bootstrap()` returns 0.419).

**[x] L29. A failing bootstrap window is completely silent**

> **Closed 2026-08-07.** The remaining half was the unreachable `detail()`, and the root cause
> is general: `detail()` defaults to `verbose=VERBOSE_PROGRESS` (2) while its own `min_level` is
> `VERBOSE_DEBUG` (3), so a bare `detail(...)` can never print at any setting — and wrapping it
> in `if self.verbose >= 2:` (the house convention) hides that rather than fixing it. The
> bootstrap call now passes `verbose=self.verbose`, as do five more in the u\* files
> (`ustar_mp_detection.py` x3, `ustar_vekuri_detection.py` x3) that had the same defect. Verified:
> the per-season lines now print at `verbose=3`, where they never printed before. **A sweep found
> 25 more across the library — filed as L75.**

> **Mostly fixed 2026-08-07 alongside L28** (see there): the blanket `except` now carries the
> reason out and both execution branches report it at `warn` level, so an empty window no
> longer looks like a quiet NaN. **Still open:** the `detail()` at `ustar_bootstrap.py:232`
> ("running sequentially") is still called without `verbose=`, so it cannot print at any
> setting — the sequential and parallel branches therefore still announce themselves
> differently.
`ustar_bootstrap.py:39`, `:264` — the fast path wraps detector construction *and* all iterations in
`except Exception: samples = []`, and the only signal is `detail(...)` called without `verbose=`, so
it never prints at any level. A typo'd column name gives `CUT (pooled): p16=nan p50=nan p84=nan`
with no error; `run_level33_ustar_detection` then misdiagnoses it as "insufficient nighttime
records". (The sequential branch uses `detail`, the parallel branch at `:288` uses `info` — so the
two report differently.)

**[x] L30. NaN USTAR or NaN per-record threshold is flagged 0 (accepted), not rejected**

> **Fixed 2026-08-07.** u\* filtering is a *positive* test: a record is kept only where the
> measured turbulence can be shown to reach the threshold, so a record with no USTAR fails it.
> `_flagtests` now derives the rejected set as the complement of the passing set
> (`rejected = ~(ustar >= threshold)`) instead of testing `ustar < threshold`, which matched
> neither way against NaN. Masking the flag to NaN instead would **not** have worked:
> `FlagQCF._calculate_flagsums` sums only 1s and 2s, so a NaN flag is accepted downstream just
> the same. The NaN *threshold* half is now a validation error rather than a silent
> mass-rejection: `FlagMultipleVariableUstarThresholds.calc` raises if the reindexed threshold
> Series does not cover every record, which is what its docstring already required. Verified on
> a 6-record frame: flux present + USTAR missing now flags 2 (was 0); flux missing still flags
> NaN (L7); a threshold Series with two holes raises naming the scenario.
>
> **Confirmed against ONEFlux** (`nee_proc/src/dataset.c:4555` VUT, `:4840` CUT): the reference
> filter is `if (USTAR_VALUE < threshold) NEE = INVALID_VALUE`, and a missing USTAR *is*
> `INVALID_VALUE` (= `-9999`, `common.h:159`), which is below every threshold — so ONEFlux
> rejects exactly these records. diive accepting them was a real deviation, not a judgement call.
>
> **Scope note on the threshold-Series guard:** it protects a hand-built Series passed through
> the composable API. The in-chain VUT path never hits it — `run_level33_ustar_detection`
> (`levels/level33.py:536`) expands the per-*year* VUT table to per-record values and already
> falls back to the pooled CUT threshold for a year with none, so its Series spans the record
> by construction.

> **Partially addressed 2026-08-07 by the L7 fix.** `FlagBase` now masks the flag to NaN where the
> *flux* is missing, so that half is covered. The half that matters here is **not**: a record with a
> present flux but a NaN `ustar` (or a NaN per-record threshold) is still flagged 0 — verified:
>
> ```
>                      NEE  USTAR  flag
> 2023-01-01 01:00:00  3.0    NaN   0.0     <- turbulence unknown, still "accepted"
> 2023-01-01 02:00:00  NaN   0.50   NaN     <- flux missing, now correctly NaN
> ```
>
> Closing this needs the u\* flaggers to mask on `ustar.notna()` (and on the threshold Series) too,
> or to validate the threshold Series for NaN as their docstring already claims they require.
`ustarthreshold.py:142` — same root cause as **L7**: neither comparison matches, the record lands in
neither index, and `FlagBase.repeat`'s all-NaN row sums to 0. `FlagMultipleVariableUstarThresholds`
documents that the threshold Series "must … contain no NaN" but never validates it, so a
partially-covered VUT series silently passes low-turbulence data. The in-library caller
(`level33.py:531`) fills NaN years from CUT, so the chain is currently safe; the exposure is via the
public class.

**[x] L31. `UstarThresholdConstantScenarios.calc(showplot=True)` crashes on pandas 3**

> **Fixed 2026-08-15.** `counts` comes from `describe().loc['count']` and is indexed by column name,
> so the lookups in `_bartxt` must be positional: `counts.div(counts.iloc[0])` and
> `counts_perc.iloc[ix]`. **This entry named only the first site**; the second has the identical
> defect one line later and would crash immediately after. Mutation-checked the second site *alone*
> (first restored) to prove the test covers both edits: `KeyError: 0` either way. Covered by
> `TestScenarioPlotCountsAreAddressedPositionally`, asserting all 6 bar annotations and that the
> unfiltered column reads 100%; `matplotlib.use("Agg")` added to `test_ustar_mp.py`, which had no
> backend pin. Display-only code — no threshold value moved.


`ustarthreshold.py:337`, `:345` — `counts.div(counts[0])` uses positional `__getitem__` on a
label-indexed Series, removed in pandas 3 (the project pins 3.0+). `KeyError: 0`. Plotting is the
only purpose of this class.

**[x] L32. `UstarDetectionMPT` is publicly exported but half of it references attributes that never exist**

> **Removed 2026-08-07** (653 lines), with its `dv.flux` export. Nothing in the library, GUI,
> tests or examples used it, and `UstarMovingPointDetection` is the faithful ONEFlux port of the
> same algorithm, wired into the chain, the bootstrap wrapper and the GUI. Keeping a second,
> half-broken implementation that only *prints* its threshold invited someone to use it. A static
> pass confirmed the diagnosis before deletion: `set_yearly_thresholds`, `collect_year_results`
> and `collect_yearly_thresholds` between them read 11 attributes that are never assigned
> anywhere in the class. The removal made `info`, `warn`, `insert_season` and `potrad` unused in
> the module; those imports went with it.
`ustarthreshold.py:561` — it is in `diive/flux/__init__.py.__all__`. `set_yearly_thresholds`,
`collect_year_results` and `collect_yearly_thresholds` reference ten attributes that are never
assigned anywhere in the file; `collect_yearly_thresholds` also reads `yearly_thresholds_df` before
assignment. `run()` never calls the collectors, so `results_seasons_df`/`results_years_df` stay
all-NaN and the detected threshold is only *printed*, never stored — contradicting the class
docstring. `bts_results_df` is not reset in `run()`, so a second run mixes both runs' quantiles.

**[x] L33. `UstarVekuriThresholdDetection.summary()` crashes before `detect()`**

> **Fixed 2026-08-15.** `summary()` before `detect()` is deliberately **not** made an error: the
> method already intends to return "Run detect() first", and the sibling ONEFlux port
> `UstarMovingPointDetection` behaves identically, so raising would put a gratuitous divergence
> between two classes users swap between. The actual bug was `results_ = {}` in `__init__` — a dict
> has no `.empty`, so the guard itself raised `AttributeError`. Now `pd.DataFrame()`, as is
> `bootstrap_stats_`, which was documented in Attributes but never assigned (the entry's second
> half); `bootstrap()` now assigns it. Docstrings updated to match. Covered by
> `TestVekuriSummaryBeforeDetect`. Mutation-checked: `AttributeError: 'dict' object has no attribute
> 'empty'`. No computed number touched. See L80 for dead code noticed alongside.


`ustar_vekuri_detection.py:187` — `__init__` sets `results_ = {}` (a dict) while `summary()` does
`if self.results_.empty:` to print its "run detect() first" message, so the guard itself raises
`AttributeError`. `UstarMovingPointDetection` gets this right with `pd.DataFrame()`. Also, the
documented `bootstrap_stats_` attribute is never assigned (`:432`) — always an `AttributeError`.

**[x] L34. `annual_thresholds_` holds the sentinel `10.0` when detection fails**

> **Fixed 2026-08-07.** `detect()` stores the aggregate as it comes out of `_aggregate_annual`
> — NaN when no season yielded a threshold — so the attribute and `get_annual_thresholds()`
> now agree, and the accessor's sentinel-to-NaN conversion is gone with them. The sentinel
> stays where it belongs, inside the ONEFlux port's own comparisons. Verified on a synthetic
> record with constant USTAR (nothing detectable): all four seasons NaN, `annual_thresholds_`
> NaN, was 10.0. All consumers (`ustar_bootstrap`, the GUI detection tab, the examples) read
> through the accessor, so none of them saw the sentinel.
`ustar_mp_detection.py:520` — only the `get_annual_thresholds()` accessor converts
`THRESHOLD_NOT_FOUND` back to NaN. The attribute is documented in the class Attributes section with
no mention of the sentinel, so reading it directly after a failed detection yields 10.0 m/s — a
plausible-looking threshold that would filter out every record.

**[x] L75. 25 `detail()` calls across the library can never print**

> **Fixed 2026-08-07.** Threading `verbose=` through was not available: **24 of the 25 sites have
> no verbosity source at all** — no `self.verbose`, no `verbose` parameter — so closing it that
> way would have meant adding a parameter to 20+ public functions. Instead the helpers now
> default to `verbose=None`, meaning "use the module default", and that default is settable:
> `dv.set_verbosity(dv.VERBOSE_DEBUG)` / `get_verbosity()` (exported at top level). Behaviour at
> the default (PROGRESS) is unchanged — `detail()` still stays quiet, `info()` still prints — but
> the 25 lines are now *reachable*, which they were not at any setting before. An explicit
> `verbose=` at the call site still wins. The CLAUDE.md convention that produced the defect
> ("call helpers WITHOUT `verbose=` inside a guard") is corrected in the same commit.
⚠ **[found 2026-08-07 while closing L29]**

`detail()` (`core/utils/console.py:191`) defaults to `verbose=VERBOSE_PROGRESS` (2) but its own
`min_level` is `VERBOSE_DEBUG` (3), so **a bare `detail(msg)` prints at no verbosity setting at
all**. The house convention in CLAUDE.md — "when using `if self.verbose >= N:` guards, call
helpers WITHOUT `verbose=` inside the block" — is what produces the defect: the guard reads as if
it controls visibility, and the call silently refuses. Every one of these is a debug line the
author believed they had written:

| File | Lines |
|---|---|
| `flux/lowres/storage_correction.py` | 222, 223, 224, 225, 251, 276, 336 |
| `preprocessing/qaqc/meteoscreening.py` | 678, 866, 870 |
| `flux/lowres/selfheating.py` | 895, 1252, 1263 |
| `preprocessing/corrections/offsetcorrection.py` | 103, 470 |
| `core/io/files.py` | 169, 267 |
| `flux/postprocessingchain/levels/` | `level41.py:190`, `_init.py:198`, `_qcf.py:69` |
| `preprocessing/corrections/setto.py` | 73 |
| `preprocessing/outlier_detection/manualremoval.py` | 149 |
| `preprocessing/qaqc/eddyproflags.py` | 503 |
| `preprocessing/qaqc/qcf.py` | 239 |
| `core/io/db/base.py` | 47 |

The seven in the u\* files were fixed with L29; these are the rest. Two ways to close it: pass
`verbose=` at every call site, or give `detail()` a default that can actually fire. The second is
one line but changes what every existing call does, so it needs a deliberate decision — and the
CLAUDE.md convention should be corrected either way, since following it is what causes this.

**[x] L35. USTAR docstring examples import from the wrong namespace**
`ustar_bootstrap.py:133`, `ustar_vekuri_detection.py:80` — `dv.UstarBootstrapThresholds`,
`dv.UstarMovingPointDetection`, `dv.UstarVekuriThresholdDetection` all live on `dv.flux`; the
snippets raise `AttributeError` as written.

**[-] L74. u\* filtering keeps the first high-turbulence record after a low-turbulence period**
⚠ **[found 2026-08-07 while cross-checking L30 against ONEFlux and Pastorello 2020]**

> **Won't fix — deliberate deviation, decided 2026-08-07.** ONEFlux is the stricter of the two
> and its reasoning is sound, but diive favours data availability here: the record is kept, and
> a user who cares about the flush burst can drop those records themselves. Documented as an
> explicit deviation in `FlagMultipleConstantUstarThresholds` (with the reason and the
> reference), and pointed at from `FlagSingleConstantUstarThreshold` and
> `FlagMultipleVariableUstarThresholds`, so it cannot be mistaken for an oversight and
> "corrected" later. Everything else in the u\* comparison follows ONEFlux, including L30.

`ustarthreshold.py:139` (`FlagSingleConstantUstarThreshold._flagtests`) — the flag is a pure
element-wise `ustar >= threshold`. FLUXNET/ONEFlux discards **one more** record than that: the
first half-hour *above* the threshold that follows a period below it. ONEFlux does it in both
filter branches, `nee_proc/src/dataset.c:4571` (VUT) and `:4859` (CUT):

```c
/* filter out also the first value after a low turbulence period (even if just one hh) */
if ( row < rows_count-1 ) {
    if ( !IS_INVALID_VALUE(datasets[dataset].rows[index+row+1].value[NEE_VALUE]) ) {
        datasets[dataset].rows[index+row+1].value[NEE_VALUE] = INVALID_VALUE;
```

and Pastorello et al. 2020 (Sci Data 7:225, *The FLUXNET2015 dataset…*) states the reason:
"removing also the first half-hour with high turbulence after a period of low turbulence to
avoid false emission pulses due to CO2 accumulated under the canopy."

So diive keeps precisely the records that carry the flushed sub-canopy CO2 burst, which biases
nighttime NEE (and therefore RECO, and the partitioned GPP) — in the one direction the rule
exists to prevent. It affects every u\* scenario, CUT and VUT, and both flagger classes.

ONEFlux also grades the removal in its NEE flags (1 = first record removed for low u\*, 2 = a
subsequent one, 3 = the high-u\* record removed at the end of the period); diive's flag is 0/2
only, so a fix has to decide whether to reproduce that granularity or just reject.

Everything else in the port was checked against the same reference and matches: the constants
(`ustar_mp/src/types.h` — 3000 / 160 / 100 / 0.5 / 0.2 / 1.0 / window 10 / night SW_IN 10),
`median_ustar_threshold` (`ustar.c:214`, excludes both INVALID and NOT_FOUND, even/odd median)
against `_detect_season`, and `forward_mode` (`ustar.c`, percentile check disabled) against
`_forward_mode` — same loop bounds, same `meanws(i+1+y, window)`, same
`fx_mean[i+y] >= mean*THRESHOLD_CHECK` plateau test, same `ustar_mean[i]` return.

---

### Self-heating and time lag (`flux/lowres/selfheating.py`, `timelag_analysis.py`, `hqflux.py`)

**[x] L36. `_gapfill()` drops every gap before gap-filling — the gap-fill is a no-op** ⚠ **[verified independently]**

> **Fixed 2026-08-07.** The `dropna()` now names the *driver* columns
> (`dropna(subset=drivers)`), so a record missing only the target — which is what a gap *is* —
> stays in the frame for XGBoost to fill. Measured on CH-LAE 2016-06..08: gaps after gap-filling
> 497 -> 0 (before: 497 in, 497 out). This also fixes the secondary effect noted here, since the
> lag/rolling features are no longer built across removed rows.
`selfheating.py:390` — `pd.DataFrame.from_dict(frame).dropna()` uses `how='any'` over all columns
*including the target* `FCT_UNSC`, so exactly the rows to be filled are deleted from the training
frame. XGBoost reports `Filling 0 missing records`, `fct_unsc_gf` comes back identical to
`fct_unsc`, and the console blames "expected at edges with insufficient drivers". With the
`.dropna()` removed, the same setup fills all 740 gaps. Secondary effect: the lag/rolling features
built afterwards span the removed rows, so they reach across arbitrary time jumps.

**[x] L37. The whole H2O / LE self-heating path should not exist — remove it, do not fix it**
`selfheating.py` (see the removal scope below)

> **Removed 2026-08-07.** `flux_type` / `FluxType`, `_calc_latent_heat_vaporization_j_umol` and the
> `self.lv` attribute, both `latent_heat_vaporization` parameters, the dead `_fct_for_opt` block, the
> `Lv` column and its unit conversion, and the `'LE' if …` prefix are all gone; `col_flux_corr` is
> now always `NEE_OP_CORR`. The `flux_type="CO2"` argument was dropped from all 9 example call sites
> (it had exactly one legal value left). Verified by a three-stage smoke test: `ScopOptimizer`
> recovers a planted scaling factor of 1.500 exactly on the CO2 path — the same input returned
> 0.0666 through the H2O branch, confirming the removed path was the broken one.

**Scientific verdict (project owner, 2026-08-07): there is no self-heating correction for LE. Whether
a Burba-type correction applies to the latent heat flux is an unresolved question in eddy covariance,
so diive must not offer one.** The `flux_type="H2O"` branch is therefore out of scope by definition,
regardless of whether its arithmetic is right — and it is not: `_fct_for_opt = fct_unsc *
latent_heat_vaporization` (`:862`) is assigned on both branches and **never read again** (the name
appears only on lines 862 and 865), so `:872` stores the *unconverted* term, the optimizer fits
µmol m-2 s-1 against LE in W m-2, `SF_MEDIAN` silently absorbs Lv, and `ScopApplicator.run()`
(`:1219`) multiplies by Lv a second time — a true SF of 1.500 comes back as 0.0666. That is
evidence the path was never exercised, not a defect worth repairing.

**The removal is low-risk — the H2O path is entirely unused:**

- Both examples pass `flux_type="CO2"` at all 9 call sites (`examples/flux/lowres/
  flux_selfheating.py`, `flux_selfheating_production.py`); neither ever constructs an H2O run.
- **No test references the module at all** — `Scop*` and `selfheating` appear nowhere under `tests/`.
- No GUI reference.
- Only `ScopApplicator` is exported (`diive/flux/lowres/__init__.py:12`, `:24`); `ScopPhysics` and
  `ScopOptimizer` are not in any `__all__`.

**Removal scope** (every site that exists only to serve H2O/LE):

| Location | What it is |
|---|---|
| `:105` | `FluxType = Literal["CO2", "H2O"]` — and every `flux_type` parameter/attribute it types (`:172`, `:833`, `:1166`) |
| `:230-231` | `self.lv = self._calc_latent_heat_vaporization_j_umol(ta=self.ta)` |
| `:460-475` | `_calc_latent_heat_vaporization_j_umol` (its docstring: "Needed for the correction of the latent heat flux LE") |
| `:841`, `:857-865` | `ScopOptimizer`'s `latent_heat_vaporization` parameter and the dead `_fct_for_opt` branch |
| `:1172`, `:1186`, `:1198-1200`, `:1216-1221` | `ScopApplicator`'s `latent_heat_vaporization` parameter, the `Lv` column, and the `if flux_type == "H2O"` unit conversion |
| `:1191` | `prefix = 'LE' if self.flux_type == 'H2O' else 'NEE'` → always `'NEE'` |
| `:17`, `:77`, `:186`, `:297`, `:791`, `:808`, `:844-846`, `:1066`, `:1153`, `:1175-1177`, `:1439` | Docstrings and console lines advertising LE / H2O support |

Note the module-level docstring at `:17` currently states the correction "can be applied to CO2
fluxes (NEE, µmol m-2 s-1) **and optionally to H2O fluxes (LE, W m-2)**" — that sentence is the
claim to retract.

Also worth recording while this module is open: **`selfheating.py` has no test coverage whatsoever**,
which is the common context for L36, L38, L39, L40, L41 and L45 below.

**[x] L38. Corrected flux silently becomes NaN wherever the correction term is missing**

> **Fixed 2026-08-07.** A record with a measured flux but no correction term is now carried
> through *uncorrected* instead of being deleted (`flux + FCT.fillna(0)`), and the new
> informational flag `FLAG_NEE_OP_CORR_ISCORRECTED` says which is which: 1 = corrected,
> 0 = carried through, NaN = no measured flux. `run()` warns with the count. Consistent with how
> diive treats this trade-off elsewhere (see L74): keep the measurement, state what happened.
`selfheating.py:1225` — `flux_corr = flux_openpath + FCT` propagates NaN, so a record with a valid
open-path flux but no correction term drops out of the deliverable rather than being carried through
uncorrected or flagged. Combined with L36 this deletes real measurements: 200 of 1000 records lost
in the reviewer's run.

**[x] L39. `ScopApplicator` has an undocumented column-name contract; legal inputs raise `KeyError`**

> **Fixed 2026-08-15.** Any legal input is now **accepted** rather than the contract being tightened:
> `__init__` renames `fct_unsc` → `ColumnConfig.fct_unsc_gf` and `daytime` → `ColumnConfig.daytime`
> at the boundary. That is the right direction because the rest of the class already reads both
> columns through its own `ColumnConfig` — the canonical-name convention was the intended design and
> simply was not applied at the entry point, so one rename replaces changes at ~10 downstream `.name`
> sites. It also fixes `name=None` inputs. Docstring now states which names are normalised and which
> are kept.
>
> All three legal inputs the entry names were reproduced first (`FCT_UNSC`, `FCT_UNSC_gfXG`,
> `DAYTIME_FLAG` — each `KeyError`). Covered by `TestApplicatorAcceptsAnyInputSeriesName`, which
> asserts the corrected series is *numerically identical* across namings, not merely that it runs.
> Mutation-checked: all three `KeyError`s return. No H2O/LE leftover in this path. L41 is untouched
> and stays a one-line change (`fct_unsc_gf` is still `'FCT_UNSC_gfRF'` though the fill is XGBoost).


`selfheating.py:1214` — `run()` looks up the hardcoded `'FCT_UNSC_gfRF'`, but `__init__` stores the
series under `fct_unsc.name`. Passing what `ScopPhysics.run(gapfill=False)` produces (`FCT_UNSC`) or
`physics.fct_unsc_gf` (`FCT_UNSC_gfXG`) raises. Independently, `:1250` passes `by=self.daytime.name`
into `merge_asof` while the right-hand table always names that column `DAYTIME`, so a day/night flag
named anything else raises before any correction happens.

**[x] L40. An unrecognised `correction_method_base` returns an empty result instead of raising**

> **Fixed 2026-08-07.** The `if/elif` chain has an `else` that raises `ValueError` naming the
> three valid options.
`selfheating.py:270` — the `if/elif/elif` chain has no `else`, so a typo leaves `fct_unsc` as the
empty placeholder from `__init__`. `run()` completes without warning and every consumer sees an
empty correction.

**[~] L76. BUR06 uses a canopy aerodynamic resistance where Burba 2006 specifies a per-element one, and drops the retained fraction `fr`**

> **Answered from the paper 2026-08-15** (Burba et al. 2006, AMS progress report, supplied by the
> user). Documented in `_flux_correction_term_unscaled_jar09_bur06`. **The entry's own conclusion —
> "the fitted SF absorbs both" — is half wrong, and measurement says so.**
>
> What the paper specifies: Eq. 8 carries `fr`, the fraction of instrument sensible heat retained in
> the optical path; Eqs. 10/11 give per-element forced-convection resistances
> `ra ~ 7.4*sqrt(d/U)` for the can (d=0.133 m) and ball (d=0.042 m); Eqs. 12-16 build `fr` from
> boundary-layer thicknesses and a Reynolds number.
>
> **`fr` being dropped is fine.** It is near-constant (~0.06 on the bundled CH-LAE record), and a
> near-constant factor is exactly what a fitted scaling factor absorbs.
>
> **The `ra` form is not fine, and the scaling factor does not rescue it.** In the paper's own
> formulation the U-dependence of `fr` and of `ra` largely cancel, so `fr/ra` is nearly flat in wind
> speed; the bulk `ustar**2/u` is not. Measured on CH-LAE (n=27331, U 0.2-11.9 m/s), the ratio of the
> two forms varies by a **factor of ~30 across USTAR classes** — absorbed, because `ScopOptimizer`
> fits one constant per class — but still spreads by a **factor of ~4.8 (p10-p90) within each of the
> 20 USTAR classes**, worst 9.3. A per-class constant cannot absorb a within-class spread. So the
> correction's wind-speed dependence is wrong by up to several-fold, and worst at low wind, which is
> when self-heating matters most (the paper reports gradients "may exceed 2 C per 1 mm" in cold, calm
> air).
>
> **Why it is still not simply a bug.** Sect. 5.2 explicitly sanctions solving Eq. 9 for the `fr/ra`
> ratio empirically against a closed-path reference *"in place of the Eqs. 9-16"* — which is what
> diive does. But it asks for that ratio *"for different wind speeds and directions"*, i.e. as a
> function; USTAR classes are only a partial proxy. And Sect. 5.1 cautions that Eqs. 10-16 assume a
> near-vertical instrument, laminar boundary layers and no flow obstruction, so the paper's form is
> not automatically better for a given site.
>
> **DEFERRED TO A FUTURE SESSION (user's decision, 2026-08-15). Do not pick this up as review
> follow-up work.** Open methodology questions remain beyond what this entry settles — the paper is a
> progress report, its Sect. 5.1 caveats are unresolved, and Burba et al. (2008) supersedes parts of
> it. The measurement below stands and is worth keeping; the choice it feeds does not belong to this
> campaign.
>
> When it is taken up, the scoped question is: implement Eqs. 10-16 as a selectable
> `ra` method and compare both against the reference instrument (CH-LAE has IRGA72 and IRGA75, so this
> is testable on the bundled data), or keep the bulk form and justify it on its own terms. Either way
> the residual within-class spread should be stated wherever this correction's uncertainty is reported.
⚠ **[found 2026-08-07 while reading Burba et al. 2006 alongside 2008]**

`selfheating.py:471` / `:584` — Burba et al. (2006), *Correcting apparent off-season CO2 uptake…*
(AMS 2006), Eq. (8)/(9), gives the correction for already-WPL-corrected data as

```
Fc_new = Fc + fr * (Ts - Ta) / (ra * (Ta + 273.15)) * qc * (1 + 1.6077 rho_v/rho_d)
```

with **two** things diive does not have:

1. **`ra` is a per-element instrument resistance**, `ra = 7.4 * sqrt(d/U)` (Eqs. 10-11), with
   `d = 0.133 m` for the can and `0.042 m` for the ball — the resistance of the boundary layer on
   the instrument body. diive passes `ra = u/u*^2`
   (`variables/thermodynamic.py:19`), the canopy-scale momentum-transfer resistance. On CH-LAE
   these differ by a factor of ~6 (median 11.46 vs 1.87 s m-1).
2. **`fr`, the fraction of instrument heat retained in the optical path** (= H_P/H_I, estimated as
   the summed thermal boundary-layer thicknesses of can and ball over the 0.128 m pathlength).
   2006 introduces it because "the wind will remove much of the warmed air from the optical path,
   carrying away most of H without affecting the measurements". diive has no `fr`.

Neither is fatal in diive's pipeline, because `ScopOptimizer` **fits** a scaling factor (bounded
0-50) against a closed-path reference, and that fitted factor absorbs both the resistance
mis-scaling and the missing `fr`. But it means BUR06/JAR09 as implemented are *semi-empirical*:
the physics term sets the shape, the fitted SF sets the magnitude. That should be stated, because
the class docstrings present them as the published formulations, and because a user who runs
`ScopPhysics` **without** the optimizer gets a correction term whose absolute scale is not the
paper's.

Not to be confused with L46 (the dilution factor), which is settled: 2006 Eq. (8), 2008 Eq. (1)
and the LI-7500 poster all carry `(1 + 1.6077 rho_v/rho_d)`, and 2006 even quantifies it as
"typically very small, on the order of 0.5-2%" — diive measured +1.16 % on CH-LAE.

**[x] L41. `ScopPhysics` documents an RF + MDV gap-fill that does not exist**
`selfheating.py:152` — the class docstring promises "a hybrid approach using Random Forest and Mean
Diurnal Variation (MDV)", `stats()` prints "-> Imputed (RF + MDV)" (`:311`) and the output column is
`FCT_UNSC_gfRF` (`:127`). The implementation is XGBoost-only with no MDV stage, and (L36) imputes
nothing. The name mismatch also means `physics.fct_unsc_gf` and `results_df['FCT_UNSC_gfRF']` carry
different `.name`s.

**[x] L42. `analyze_highest_quality_flux` counts missing records as valid**

> **Fixed 2026-08-07** as a consequence of L7 (the flag is now NaN at missing records, so
> `(flag == 0).sum()` counts only records that were actually tested), plus an explicit
> `n_measured` in the summary and rates expressed *per measured record* rather than per
> potential record — an unmeasured record was never a candidate for being an outlier.
`hqflux.py:251` — `n_valid = (flag == 0).sum()`, and per **L7** Hampel flags never-measured records
as 0. A run with 1519 of 3000 records containing data reports `Valid records: 2986 (99.5%)`. The
same numbers are returned in the public `summary` dict.

**[x] L43. Default fringe-bin trimming can empty the time-lag histogram; the `IndexError` escapes the batch helpers**

> **Fixed 2026-08-15.** `Histogram(method='uniques')` yields `n_unique - 1` bins, so
> `ignore_fringe_bins` is now compared against that count first. If trimming would remove every bin
> it is **skipped for that gas** with a visible `warn` naming the bin/value counts — trimming anyway
> and returning a peak from a partly-trimmed histogram would convert this crash into a quietly wrong
> number, which this document ranks as worse. Below two distinct lag values a `ValueError` explains
> why, and `analyze_all_gases` / `plot_all_gases` already catch `ValueError`, so the batch warns and
> continues as their docstrings promise instead of aborting on a bare `IndexError`.
>
> New test file `tests/test_timelag.py` (nothing existing fits — `TimeLagAnalysis` is `dv.flux`
> lowres). Mutation-checked: `IndexError: list index out of range` at `peak = peakbins[0]`. A related
> emptying path is filed separately as L81.


`timelag_analysis.py:148` — `ignore_fringe_bins or [5, 10]` drops 5 leading and 10 trailing bins;
`Histogram(method='uniques')` produces `n_unique - 1` bins, so a TLAG column with few distinct lag
values leaves nothing and `peakbins[0]` raises a bare `IndexError`. `analyze_all_gases` /
`plot_all_gases` catch only `ValueError`, so the whole batch aborts — contradicting their
docstrings' "Failed analyses … print warnings but do not raise exceptions".

**[x] L44. `TimeLagAnalysis` class docstring states three parameter facts the code contradicts**
`timelag_analysis.py:90` — (a) `ignore_fringe_bins` "Default: None" but the code defaults to
`[5, 10]`; (b) `zoom_margin` "Default: [0.5, 0.8]" but code and `__init__` docstring both say
`[0.5, 1.5]`; (c) `histogram_startbin`/`histogram_endbin` are documented as bin *indices* but are
compared against `BIN_START_INCL` (`:410`), i.e. they are lag values in **seconds**.

**[x] L45. `ScopOptimizer` silently drops classes with fewer than 10 valid rows**

> **Fixed 2026-08-07.** The threshold is now the named constant `MIN_ROWS_PER_CLASS`, skipped
> classes are collected in `skipped_classes` (daytime, class, complete records, total records)
> and reported by `run()` at `warn` level, spelling out that their records will take a
> neighbouring class's factor. Verified on a fixture whose top quartile keeps 3 of 100 complete
> records: `1 of 4 classes had fewer than 10 complete records ...  daytime=1 class=3: 3 complete
> of 100 records`.
`selfheating.py:904` — `if len(valid_bin) < 10: continue` emits nothing. `_assign_scaling_factors`
then resolves those records via `merge_asof(direction='backward')` to a neighbouring regime's SF,
and `stats()` prints no target bin count, so a missing bin is invisible.

**[x] L46. BUR08 omits the water-vapour dilution factor that BUR06/JAR09 applies**

> **Answered and fixed 2026-08-07 from the source papers** (supplied by the user:
> Burba et al. 2008, *Glob Change Biol* 14:1854-1876, and the LI-7500 poster
> *Additional Heat Flux Term in the WPL Correction for the Open-path Gas Analyzer*).
> The factor belongs to **every** method. In the paper the instrument-surface fluxes are
> *added to the ambient sensible heat flux* — Method 4, `S = rho*Cp*w'T'a + Sbot + Stop +
> 0.15*Sspar` — and that total `S` enters WPL equation (1), whose sensible-heat term carries
> `(1 + 1.6077 rho_v/rho_d)`. The poster states the already-WPL-corrected form diive implements,
> verbatim and with the factor:
>
> ```
> Fc_new = Fct + (Sbot + Stop + Sspar)/(rho*Cp) * (qc/Ta) * (1 + 1.6077 rho_v/rho_d)
> ```
>
> So BUR08 was missing it, and `correction_method_base` silently changed two things at once.
> Measured on CH-LAE 2016-2017: BUR08 mean correction term 0.528266 -> 0.534392 (+1.16 %),
> median 0.585076 -> 0.592756 (+1.31 %) — the ~1 % this entry predicted. One record fewer
> (24947 -> 24946): a record with no humidity cannot carry the factor, exactly as for the other
> two methods. Covered by `tests/test_selfheating.py`, which pins that all three methods scale
> with humidity by the same factor; mutation-checked.
`selfheating.py:614` vs `:639` — `_flux_correction_term_unscaled_bur08` lacks the
`1 + 1.6077*(rho_v/rho_d)` factor its sibling applies, so switching `correction_method_base` changes
both the surface-temperature model and whether the WPL-style factor is applied (~1% systematic
offset at typical humidity). Settling this needs the Burba 2008 source equation.

---

### `analysis` package and decomposition utilities

**[x] L47. STL silently returns an all-NaN decomposition when the input contains a single NaN** ⚠ **[verified independently]**

> **Fixed 2026-08-07.** `stl_decompose` now fits on a linearly interpolated copy
> (`limit_direction='both'`, so leading and trailing gaps are covered too — one of them is
> enough to poison the fit) and masks the gaps back out of all three components. A gap in the
> input is a gap in the output; no interpolated value is ever returned. The count is reported:
> an `info` line and `n_interpolated` in the result dict. An all-NaN series now raises instead
> of returning NaN components. Verified: one gap in 1460 gave `trend non-NaN: 0` before, 1459
> after, and the components still sum back to the measured records. Same pattern as the L54 fix.
`core/times/decomposition_utils.py:133` — `statsmodels.STL` has no NaN handling and propagates
rather than raising. One missing day in 1460 gives `trend non-NaN: 0 of 1460`, `seasonality_strength
= 0.0`, and `summary()` prints `nan ± nan` happily. This contradicts four separate docstring claims
("Robust decomposition for … series with gaps", "Input time series (may contain NaN)", "Handles
edge cases: … all-NaN sections", and the module header). It reaches `SeasonalTrendDecomposition`
(`seasonaltrend.py:301`), whose docstring repeats "may contain NaN". Gaps are the normal state of EC
data, so the default path for a real series yields a silent no-result. (The `classical` method at
least raises.)

**[x] L48. `harmonic_analysis` reads the amplitude/phase from the wrong FFT bin (off by one)** ⚠ **[verified independently]**

> **Fixed 2026-08-07, together with L49.** Not originally in scope, but the two are entangled
> in this function: correcting the amplitude scale while still reading the neighbouring bin
> leaves it returning 0.0, so the L49 fix would have been unobservable here. The full-rfft bin
> number is now converted to the DC-stripped index (`bin_full - 1`), and `actual_frequency`
> reports the bin actually read.
`analysis/harmonic.py:89` — `idx = int(np.round(target_freq * n))` is an index into the *full* rfft
array, but it indexes `amplitudes`/`phases`/`power`, which were built as `fft_vals[1:]` (DC
removed). Every harmonic is read one bin high. Confirmed on a pure cosine of amplitude 3.0 sitting
exactly on bin 20:

```
target_f 0.02000  actual_f 0.02100  amplitude 0.0000      <- reported
full-rfft amplitude at bin 20 (the true one): 3.0
full-rfft amplitude at bin 21: 0.0
```

The top-level `'amplitudes'` array in the same result dict *is* correctly aligned, so the harmonics
list and the spectrum disagree with each other.

**[x] L49. Windowed FFT amplitudes are never corrected for the window's coherent gain**

> **Fixed 2026-08-07.** `harmonic_analysis` and `harmonic_decompose` now divide by the
> window's coherent gain (its mean), so a reported amplitude is the signal's rather than the
> windowed signal's. Verified: a 3.0 cosine returns 3.0 under boxcar, hamming, hann and
> blackman. `fft_decompose`, the third site, was deleted as dead code.
`analysis/harmonic.py:70`, `decomposition_utils.py:266` — `harmonic_analysis`, `fft_decompose` and
`harmonic_decompose` all apply a window (default `'hamming'`, mean ≈ 0.54) and then report
`2*|rfft(x)|/n` without dividing by the window mean. Every amplitude is ~0.54× the truth, the
reconstruction is 54% of the signal, and `residual = original − reconstructed` is dominated by the
missing 46% rather than by reconstruction error. `fft_decompose` reports 1.62 for a true 3.0;
with `window='boxcar'` it returns exactly 3.0 and a residual of 1.8e-14.

**[x] L50. `quality_weighted_decompose` and `stl_decompose(weights=...)` ignore the weights entirely**

> **Resolved 2026-08-07 by removing the fake path** (user's call, offered against keeping the
> API honest or inventing a threshold rule). statsmodels' STL takes no observation weights and
> there is no way to inject them, so the feature could not be delivered — and nothing in the
> library, GUI, tests or examples used it. Gone: `weights` from `stl_decompose`,
> `quality_weighted_decompose` entirely, and `quality` / `quality_weighted` from
> `SeasonalTrendDecomposition` along with the "Quality-weighted:" summary line. `robust=` is
> the real outlier knob and stays. **Breaking change** — needs a changelog entry.
`decomposition_utils.py:100` — `weights_norm` is computed and never used, the STL fit takes no
weights, and `:152` returns the *raw* weights rather than the normalised ones. The docstrings
promise "High-quality observations influence the fit more"; `SeasonalTrendDecomposition.summary()`
prints `Quality-weighted: True` for a run in which no weighting happened. With 100 records corrupted
by +40 and flagged quality 0, weighted and unweighted output are byte-identical.

**[x] L51. `StratifiedAnalysis` silently discards z-bins whose rounded label collides**

> **Fixed 2026-08-07.** The label is now built once for all bins by `_z_bin_labels`, which
> widens the rounding (2 decimals, then 3, …) until every label is distinct, and falls back to
> a positional suffix for bins that agree to nine decimals. Verified on 60 quantile bins over a
> z range of 0.1, where the medians sit ~0.0017 apart: 60 bins in, 60 stored (before: 11).
> The legend keeps reading in real units — the extra decimals appear only when they are needed
> to tell two bins apart.
`analysis/decoupling.py:213` — per-bin results are keyed by `f"{median:.2f}"`, so two adjacent
quantile bins that round to the same 2 decimals overwrite each other. 120 z-groups iterated → 101
stored, **19 silently lost**, with no warning (the existing `warn` covers only x-bin failures) and a
plot legend that blames "not generated" classes. Guaranteed with `conversion='percentile'` at large
`n_bins_z` (the permitted range reaches 120, where bin spacing 1/120 is below the rounding
resolution).

**[x] L52. `StratifiedAnalysis` listwise-drops rows on *every* column of the input frame**

> **Fixed 2026-08-07.** The three analysis variables are extracted *before* the `dropna`, so
> only gaps in `zvar`/`xvar`/`yvar` remove a record. What is kept is no longer silent: the
> constructor stores `n_records_input` / `n_records_used` and prints how many records were
> dropped and which three variables decided it. The on-plot count text is therefore about the
> data rather than about an unrelated column. The narrower frame also keeps `conversion` from
> z-scoring columns nobody asked about.
`analysis/decoupling.py:68` — `df.copy().dropna()` drops any row with a NaN anywhere in `df`, not
just in `zvar`/`xvar`/`yvar`. The documented input is "df: Dataframe with variables", so passing the
working dataframe — the obvious call — silently reduces the analysis: 20 000 rows → **100** with one
unrelated gappy column present. The on-plot count text reports the survivor count as if it were the
data.

**[x] L53. `CompoundExtremes` returns zero classified periods for a single year, silently**

> **Fixed 2026-08-07.** An empty classification now raises instead of being returned as a result
> that is indistinguishable from "no extremes occurred", and the message names the cause and the
> way out: seasonal standardization compares each calendar month against the same month in other
> years, so it needs at least two years — the error reports how many the record actually spans
> and points at `standardize_by='record'`. A *partial* loss no longer passes unmentioned either:
> the count of unclassifiable periods is reported at `warn` level and the rest are still
> returned. Verified on CH-DAV: one year raises, the same year with `standardize_by='record'`
> classifies all 12 months, five years classify all 60, and a 13-month slice keeps 2 periods
> while warning about the 11 it dropped. The GUI tab already wraps construction in try/except,
> so the message lands in its status line.
`analysis/compoundextremes.py:168` — with the documented defaults (`agg='monthly'`,
`standardize_by='season'`) the z-score groups by calendar month; one year gives each group a single
member, so `transform('std')` (ddof=1) is NaN and every row is dropped. `results` is empty and
`counts` all zeros, with no warning — indistinguishable from "no extremes occurred". `season` is
documented as "the default and the standard choice" and the GUI exposes it.

**[x] L54. `DriverAnalysis(deseasonalize=True)` silently linear-interpolates every gap**

> **Fixed 2026-08-07.** `_stl_components` still interpolates — statsmodels' STL has no NaN
> handling, so there is no way to fit without it — but the interpolated positions are masked
> back to NaN in all three components before they leave the function. A gap in the input is a
> gap in the output, so `_build_matrix.dropna()` removes those rows again and no fabricated
> record reaches a model or the chronological hold-out. That covers all three call sites at
> once (`_apply_deseasonalize`, `scale_resolved`'s STL components, `granger`), which is why
> the fix went into the helper rather than into `_apply_deseasonalize`.
>
> On the example CH-DAV month used by `analysis_driveranalysis.py` (1488 records, 579 measured
> after QCF filtering), `deseasonalize=True` and `deseasonalize=False` now both build a
> 579-row matrix. Covered by `TestDeseasonalizeKeepsGaps`; mutation-checked (both tests fail
> with the mask removed). `granger()` is unaffected in shape — `GrangerCausality` drops NaN
> itself — it just no longer tests interpolated values.

`analysis/driveranalysis/driveranalysis.py:80` — `_stl_components` opens with
`series.interpolate(limit_direction='both')`, and the interpolated values survive into
`trend + resid`; `_apply_deseasonalize`'s `reindex` (`:288`) is a no-op because the index is already
full. Target and drivers come back gap-free, so rows `_build_matrix` would have dropped enter the
model with fabricated target values — including the chronological hold-out that `fit_model` scores.
A 4-day gap (200 NaN) comes back with 0 NaN. `granger()` (`:774`) shares the path. The constructor
documents `deseasonalize` only as "STL-deseasonalize target and drivers up front".

**[x] L55. Per-regime and per-scale relevance is judged against the *global* model's `.RANDOM` floor**

> **Fixed 2026-08-07.** `_fit_importance` now returns `(importance, random_baseline, extras)`
> instead of discarding the baseline; `scale_resolved` and `stratified` keep it per column
> (`_scale_baselines` / `_stratified_baselines`), and `_temporal_fields` judges each column
> against the floor of the fit that produced it via the new `_relevances_vs_own_floor`. A
> column with no recorded floor still falls back to the headline model's.
>
> The per-submodel floors are not a detail: on the CH-DAV example month they span
> `stl_trend 0.013 … daily 0.392` against a global `0.246`, so individual labels do move —
> SW_IN at `stl_trend` reads `no` against the global floor and `yes` against its own. The two
> day/night floors happened to land within 1% of each other on that dataset, so no regime
> verdict changed there; the reviewer's four-season repro is the case where it does.
>
> Covered by `TestPerSubmodelNoiseFloor`; mutation-checked (the relevance test fails when the
> lookup is replaced by the global floor).

`analysis/driveranalysis/driveranalysis.py:760` — `_fit_importance` discards the `random_val`
`_shap_per_driver` returns (`imp, _ = ...`), and `_temporal_fields` (`:896`, `:902`) compares each
throwaway model's importances against `self._random_baseline` from the headline model. Each submodel
is fitted on a different subset with its own noise scale, so the comparison is apples-to-oranges —
and it decides the headline verdict, since `regime_dependence` is the sole trigger for
`verdict='context_dependent'` (`:1043`). Measured: against the global floor VPD is "yes" in all four
seasons (`regime_dependence=False`); against each model's own floor it is weak/weak/yes/yes
(`regime_dependence=True`).

**[x] L56. `harmonic_decompose` returns `frequencies` one element longer than the arrays it pairs with**

> **Fixed 2026-08-07.** `frequencies` now drops the DC bin, so it pairs element-wise with
> `amplitudes`/`phases`/`spectrum` as documented; the docstring states the pairing explicitly.
`decomposition_utils.py:307` — `frequencies` is the full `rfftfreq(n)` (`n//2+1`) while
`amplitudes`/`phases`/`spectrum` exclude DC (`n//2`). The docstring presents them as a matched set,
so `plot(frequencies, amplitudes)` raises. `harmonic_analysis` prepends a zero to fix exactly this —
the two functions disagree.

**[x] L57. `reconstruct_from_components` forces the trend's NaN onto reconstructions that exclude the trend**
`decomposition_utils.py:420` — `result[trend.isna()] = np.nan` runs unconditionally, ignoring
`components_to_use`. A seasonal-only reconstruction from a classical decomposition is blanked at the
`(period-1)//2` edges where the trend is NaN by design, even though the seasonal component is fully
defined there (30 NaN in the output, 0 in the seasonal input).

**[x] L58. `detect_seasonality` fabricates a period of 365 when the periodogram yields nothing**

> **Fixed 2026-08-07.** The fallback is gone: with no candidate period in `[2, max_period]`
> the function raises `ValueError` naming the range, the number of valid values, and the way
> out (pass `seasonal_period` explicitly). A failed detection can no longer be mistaken for a
> successful one, and `_get_seasonal_period` no longer decomposes a 5-point series at period
> 365. The "no peaks -> use max power" branch is untouched; that one is a real answer.
`decomposition_utils.py:490` — with no frequency bin in `[2, max_period]` it returns
`primary_period=365`, `secondary_periods=[7, 30]` and `strength=0.0`, with no warning.
`SeasonalTrendDecomposition._get_seasonal_period` (`seasonaltrend.py:342`) calls it whenever
`seasonal_period` is not supplied, so a short series is decomposed at period 365 with no signal that
detection failed (`n=5 -> 365, [7, 30], 0.0`).

**[x] L59. `multi_scale_harmonics` swallows every exception and returns an empty result**

> **Resolved 2026-08-07 by deleting the function.** It had no caller anywhere — library, GUI,
> tests or examples — and was not in `dv.analysis.__all__`. Removed along with
> `reconstruct_harmonics`, `periodogram` and `fft_decompose` for the same reason. The dead
> `signal.hamming` fallback went with them; the two surviving functions now let
> `signal.get_window` raise on a bad window name instead of masking it.
>
> Checked before removing: the GUI spectrogram tab calls only `dv.analysis.spectrogram`, which
> goes straight to `scipy.signal.spectrogram`. The only internal edge was
> `multi_scale_harmonics` -> `harmonic_analysis`, i.e. dead calling live.
`analysis/harmonic.py:432` — a bare `except Exception: continue` drops any failed period silently.
Related: the `signal.hamming` fallback at `:68` / `:330` is dead on scipy ≥ 1.13 (the attribute no
longer exists), so a bad `window` name raises `AttributeError` instead of falling back, every period
fails, and the caller receives `{'scales': []}` as if the analysis had run and found nothing.

**[x] L60. Two more docstring claims the code does not honour**
`seasonaltrend.py:174` — `seasonality_strength` documents "Ratio of seasonal variance to total
variance of **trend** + residual" but computes `var_seasonal / (var_seasonal + var_residual)`; the
trend is not involved. `decomposition_utils.py:59` — the returned `'iterations'` is `decomp.nobs`
(an observation count, a shape tuple on the installed statsmodels), printed as `iterations=` by the
verbose message.

---

### `core/plotting`, InfluxDB layer, 3-D surface tabs

**[x] L61. `HeatmapYearMonth` draws month cells at the wrong positions when months are not contiguous** ⚠ **[verified independently]**

> **Fixed 2026-08-07.** `_prepare_data` reindexes the matrix onto the complete year x month
> lattice (months 1-12, years min..max) before `_set_bounds` turns the labels into pcolormesh
> boundaries. The Nov-Feb repro now gives 12 cells each exactly one month wide against 12
> ticks, with the unobserved months NaN. Covered by `TestHeatmapYearMonthLattice`;
> mutation-checked (3 of its 4 tests fail with the reindex removed).
`core/plotting/heatmap_datetime.py:395` (`_set_bounds`) and `:527` (ticks) — `_set_bounds` uses the
surviving month labels directly as `pcolormesh` **boundaries** and appends only `last+1`, so a
record that skips months draws each cell all the way to the next surviving label. Reproduced on
Nov 2019 – Feb 2020:

```
plotdf columns : [1, 2, 10, 11, 12]      <- non-contiguous
x boundaries   : [1, 2, 10, 11, 12, 13]  <- cell "2" spans x=2..10, eight months wide
z shape        : (2, 5)
xticks         : 12 ticks labelled '1'..'12'
```

February's mean is painted across the region labelled March–September. `HeatmapDateTime` is safe
(`TimestampSanitizer(regularize=True)` guarantees a complete lattice); `HeatmapXYZ._prepare_data`
(`heatmap_xyz.py:269`) shares the construction — see L63.

**[x] L62. `show_less_xticklabels` is accepted and documented by `HeatmapDateTime` but never applied** ⚠ **[verified independently]**
`core/plotting/heatmap_datetime.py:245` — the parameter is documented, forwarded to `super().plot()`
and stored (`heatmap_base.py:304`), but only `HeatmapYearMonth` reads it (`:537`). Label visibility
is identical with `True` and `False`. The GUI exposes the same checkbox for both heatmap types and
`heatmap_datetime_to_code` emits it into copied snippets, so the control silently does nothing.

**[x] L63. Missing equal-width bins are dropped, so empty regions of an X/Y/Z surface render as measured cells**

> **Fixed 2026-08-07 in `GridAggregator`**, so the x/y/z heatmap and the 3-D surface are both
> covered. Each binning method now records every label it defined (not just the occupied
> ones) and `_transform_and_pivot` reindexes onto that for **all** binning types — the
> reindex previously ran for `'custom'` only, yet `min_n_vals_per_bin` can empty a bin of any
> type. The bimodal repro now returns the full 30x30 grid with the void preserved as 25 empty
> columns and evenly spaced labels, and the 150 aggregated values unchanged.
>
> One trap worth recording: the expected labels must be read off the *categories* of the
> `pd.cut` result, not off its `retbins` edges. `pd.cut` rounds the edges it labels with
> (`precision=3`), so `retbins` gives near-misses (`0.046955` vs the label `0.047`) that match
> nothing on reindex — which silently blanks the entire grid. Caught by the repro, not by the
> tests, which is why the first attempt looked plausible.
>
> Covered by `TestEmptyBinsArePreserved`; mutation-checked (2 of its 4 tests fail when the
> reindex is restricted to `'custom'` again).
`gui/tabs/surfacexyz.py:129`, root cause `analysis/gridaggregator.py:429` — `_transform_and_pivot`
reindexes onto the full bin lattice only for `binning_type == 'custom'`; for `equal_width` (what the
tab uses) `pivot_table` emits only occurring labels and `dropna=True` removes all-NaN bins.
`surfacexyz` then treats the survivors as cell *centres*, and `_cell_edges` widens each to the
midpoint of its neighbour — filling the gap with real data. Bimodal X (500 points in 0–10, 500 in
95–100, `n_bins=30`) collapses to 5 columns; the cell centred on 6.71 spans 5%–52% of the plot
width. This also defeats `_drop_gap_risers = True` (`surfacexyz.py:44`, commented "keep them truly
empty") because those bins are never NaN cells. `HeatmapXYZ` has the same exposure.

**[x] L64. glTF / `.glb` export bakes the texture mirrored along the date axis**

> **Fixed 2026-08-15.** The UV row coordinate is flipped (`1.0 - v`) in both export paths
> (`_smooth_export_arrays`, `_extruded_export_arrays`), matching glTF/trimesh's lower-left texture
> origin; `u` untouched.
>
> Covered by `test_surface3d_export_texture_rows_not_mirrored`, which samples through the real
> `trimesh.visual.uv_to_color` on a monotone 4×2 grid (one texel per cell) and asserts vertex row
> `i` samples texel row `i` for both styles, plus a guard that the reversed mapping is wrong.
> Mutation-checked per path: reverting either gives exactly reversed row colours
> (`[255, 255, 170, …]` where `[0, 0, 85, …]` is required). Confirmed end-to-end through
> `_build_export_surface`: early dates now bake blue, late dates red.


`gui/tabs/surface3d.py:744` and `:817` — UV rows are assigned `v = i/(d-1)` (top-left texture
origin) but trimesh/glTF use a **lower**-left origin, so vertex row `i` samples texel row `d-1-i`.
Geometry is right, colours are flipped: an exported annual NEE surface paints the winter ridge with
the summer colours. Verified against the installed trimesh 4.12.2 with a monotone 4×2 grid — the
sampled row colours came back exactly reversed. Both the smooth and extruded paths are affected;
`u` is correct.

**[x] L65. `RidgeLinePlot` cannot plot any series that contains a gap**

> **Fixed 2026-08-15.** `dropna()` once in `__init__`, before grouping — one place rather than at the
> two `kde.fit` sites — so a group left with no valid values simply gets no ridge, and an all-NaN
> series raises a `ValueError` that says so. Docstring documents both. Covered by
> `test_ridgeline_plots_a_series_that_contains_gaps` (scattered gaps plus one month blanked → 11
> ridges, July absent). Mutation-checked: `ValueError: Input X contains NaN. KernelDensity does not
> accept missing values…`.


`core/plotting/ridgeline.py:196`, `:234` — `np.array(series)` goes straight into
`KernelDensity.fit`, which rejects NaN. Every gappy time series raises
`ValueError: Input X contains NaN`. The GUI path works only because `ridgeline_to_code` and the
plotting tab `.dropna()` first (`codegen.py:248`), so the library's public API is strictly worse
than the GUI's.

**[x] L66. `datetime_surface_grid` does not force `TIMESTAMP_START`, so the 3-D surface is offset from the 2-D heatmap**

> **Fixed 2026-08-15.** `datetime_surface_grid` now converts to `TIMESTAMP_START`, mirroring
> `HeatmapBase._setup_timestamp` (same `index.name` guard, same `insert_timestamp(convention='start',
> set_as_index=True)`). Converting — rather than correcting the docstring — is right because
> `_setup_timestamp` runs `TimestampSanitizer` with exactly the arguments this function already
> used; the missing conversion was the *only* divergence, and the surface is documented as the
> heatmap's 3-D analogue.
>
> Covered by `test_datetime_surface_grid_axes_match_the_heatmap`, asserting the grid's hours, dates
> and z all equal `HeatmapDateTime`'s for the same series (its x/y are pcolormesh boundaries, hence
> the dropped trailing bound). Verified independently outside the suite: hours `[0.5 1.5 2.5 3.5]`
> for both, dates and z equal.
>
> **Two pre-existing assertions in `test_datetime_surface_grid_shape_and_axes` moved with the fix**
> because they encoded the offset: `x_hours[0]` 0.0 → 0.5 and `len(y_days)` `3*365` → `3*365 + 1`.
> Both follow from the shift being *earlier*: the fixture's MIDDLE stamps sit at `:00`, so START is
> `:30` of the previous hour — the sorted hour list starts at 0.5 (23.5 sorts last) and the first
> record moves onto the preceding date, adding one leading row. The heatmap has always had that row.
>
> `surface3d.py` needed no change (it consumes the grid generically) and was owned by another
> change at the time; L68, in the same function, is untouched and still open.


`core/plotting/surface_grid.py:68` — the docstring claims "the same preparation the 2-D heatmap
uses", but `HeatmapBase._setup_timestamp` additionally converts to `TIMESTAMP_START` via
`insert_timestamp` (`heatmap_base.py:145`) while this only calls
`TimestampSanitizer(output_middle_timestamp=False)`, which leaves a `TIMESTAMP_MIDDLE` index alone.
Since MIDDLE is diive's working convention, the surface's time-of-day axis sits half a period later
than the heatmap's for the same data (`heatmap hours [0, 0.5, 1.0]` vs `surface [0.25, 0.75, 1.25]`).

**[x] L67. 3-D export buttons write a stale surface after a render that produced nothing**

> **Fixed 2026-08-15.** A new `_clear_grid_state()` helper clears the stashed
> `_grid_xn/_yn/_height/_z/_style` and is called from both early returns — `_compute`'s
> `data is None` branch and `_render_surface`'s `not finite.any()` branch — so the export handlers'
> `_grid_height is None` guard actually holds.
>
> Covered by `test_surface3d_export_state_cleared_when_render_shows_nothing`, exercising both
> branches and both classes (`Surface3DTab` with an all-NaN variable after a good one, and the
> `SurfaceXYZTab` subclass with a Z role that is not a real column). Mutation-checked per branch:
> reverting either leaves the previous variable's grid stashed (`shape=(21, 48)`, and the 30×30
> XYZ grid). The test stubs `Pyvista3DCanvas` because VTK cannot create a GL context under
> `QT_QPA_PLATFORM=offscreen`; mesh construction is pure CPU, so the pipeline still runs.


`gui/tabs/surface3d.py:945`, `:915` — `_render_surface` returns at `if not finite.any():` *before*
assigning `_grid_xn/_yn/_height/_z/_style` (`:963`), and `_compute` returns early when
`_grid_data()` is None; neither clears the previous grid. The export handlers guard only on
`self._grid_height is None`. Render a normal variable, then select an all-NaN one: the canvas
clears but "VR (.glb)" / "3-D print (.stl)" still write the *previous* variable's relief under a
filename built from the *current* target.

**[x] L68. `datetime_surface_grid` silently destroys a variable named `DATE` or `TIME`**

> **Fixed 2026-08-15.** Both files pivot through an internal value key
> (`series.rename('_values')`, `values='_values'`) — the `ScatterXY` `_x`/`_y`/`_z` precedent — so the
> `DATE`/`TIME` helper columns can never collide with the data column. L66's `TIMESTAMP_START`
> conversion is untouched.
>
> **This was filed at the wrong severity for its second half.** In `HeatmapDateTime._prepare_data`
> there is no crash at all: `to_numpy()` without `dtype=float` yields an object array, so the heatmap
> **silently paints the timestamps** and produces a plausible-looking wrong figure. By this document's
> rubric that half is S1, not S3 — the entry's own "the crash is the lucky outcome" remark was more
> literally true than it read.
>
> Covered by `test_datetime_surface_grid_keeps_a_variable_named_date` (subtests for both names,
> asserting the grid's and the heatmap's `z` equal the un-renamed series'). Mutation-checked per file:
> `TypeError: float() argument must be … not 'datetime.time'` for the grid, and
> `TypeError: unsupported operand type(s) for -: 'datetime.time' and 'float'` with only
> `heatmap_datetime.py` reverted — proving the heatmap half is genuinely covered.


`core/plotting/surface_grid.py:71` — `df["DATE"] = df.index.date` overwrites the data column when
`series.name` is one of those. The crash (`TypeError: float() argument must be … not
'datetime.time'`) is the lucky outcome; the defect is the silent overwrite.
`HeatmapDateTime._prepare_data` (`heatmap_datetime.py:96`) has the identical construction.

**[x] L69. `Cumulative.plot` raises on an all-NaN column**

> **Fixed 2026-08-15.** `valid = series.dropna()` computed once; an empty column is labelled
> `"{col}: no data"` so the legend keeps one entry per column and states there is nothing there, and
> the end-point marker/annotation is skipped rather than annotating `nan`. The same one-liner was
> applied to `CumulativeYear.plot`, which this entry names as the same pattern. Covered by
> `test_cumulative_labels_an_all_nan_column_instead_of_raising`. Mutation-checked twice, so both
> halves bite: `IndexError: single positional indexer is out-of-bounds` for the label, and
> `'nan' unexpectedly found in '262800 nan'` for the marker guard.


`core/plotting/cumulative.py:327` — `series.dropna().iloc[-1]` inside an f-string label indexes an
empty Series when a column has no valid values (normal for a scenario column that was never filled).
Same pattern at `cumulative.py:186` in `CumulativeYear`. `IndexError: single positional indexer is
out-of-bounds`.

**[x] L70. Rolling cell aggregator uses an `n+1`-row window for even `n`**
`gui/tabs/surface3d.py:98` — `z[max(0, i-half) : i+half+1]` with `half = n//2` gives five rows for
`n = 4`. The docstring says "a centred rolling window of `n` rows" and the tooltip says "the window
width"; every even setting of the "Y cell (days)" spin box smooths one day wider than requested.

**[x] L71. `convert_ts_to_timezone` cannot accept the `DatetimeIndex` its docstring promises**
`core/io/db/influx/common.py:59` — the body calls `.dt.tz_convert(...)`, which exists only on a
Series. The one in-tree caller passes a Series, so this is documentation-only — but the function is
exported from the influx package and reads as index-safe.

**[x] L72. Answered: InfluxDB v2's delete range is inclusive of `stop`, so there is no bug**

> **Answered 2026-08-17.** The user-facing manual never states it — `write-data/delete-data/` and
> the `influx delete` CLI reference both only say data "between the specified start and stop times",
> and the API reference's field descriptions ("earliest time to delete data from" / "latest time to
> delete data from") are suggestive but not binding. The binding statement is the storage engine's
> own contract, which the HTTP delete request's `start`/`stop` map straight onto as `min`/`max`:
>
> > `DeleteBucketRangePredicate` deletes data within a bucket from the storage engine. Any data
> > deleted must be in `[min, max]` […]
> >
> > — `influxdata/influxdb/v2/storage`, pkg.go.dev
>
> A closed interval on both ends. So `upload_singlevar`'s pre-upload delete does reach the record at
> `var_df.index[-1]`, and it achieves its stated purpose. **No code change needed.**
>
> The asymmetry the entry suspected is real, just harmless here: a Flux **query** `range(start:,
> stop:)` *is* stop-exclusive while a **delete** of the same two timestamps is not, so the same pair
> of bounds covers one more record when deleting than when reading it back. Recorded in `delete`'s
> docstring, since that is where the next reader will look for it.

`core/io/db/influx/influxio.py:122` — `upload_singlevar`'s pre-upload delete uses
`stop = str(var_df.index[-1])`. If the delete range is stop-exclusive (as the Flux *query* range is,
which the code documents), the final record of the range survives and the delete does not achieve
its stated purpose of avoiding duplicates when only a tag changed. No live database was available;
settling this needs one, or the InfluxDB v2 delete-API docs.

---

## Reviewed and found sound (no action)

Recorded so a future pass doesn't re-derive these:

- **No `pyplot` anywhere in `diive/gui/`** — the GUI↔library separation on the plotting side holds;
  all embedded figures go through `MplCanvas`'s explicit `Figure` + `FigureCanvasQTAgg`.
- **PySide6 holds only a weak reference to a bound-method receiver**, even when the receiver is a
  plain (non-`QObject`) `DiiveTab`. **[verified]** — so the ~15 `theme.manager` / `site.manager` /
  `metadata_store.manager` connections made by closable tabs do *not* leak the tab or fire zombie
  slots after close. No teardown needed.
- **`potrad`** (`diive/variables/radiation.py`) — window-mean accumulation, day indexing, solar-noon
  shift and New-Year straddling all check out.
- **`_rerun.py` cascade logic** — level ordering, additive-level handling and `filteredseries`
  restoration are consistent.
- **`_screening_base`'s `run_id` staleness protocol** — the correct pattern; see G2.
- **`load_parquet_many` / `MultiDataFileReader` merging** — `combine_first` preserves both column
  order and `index.freq` on current pandas (**[verified]**), so a multi-file load is not silently
  reordered or de-frequencied as older pandas would have done.
- **`neighboring_years`** (long-term gap-filling) — the year-pool selection matches its documented
  example for the first, middle and last years, and for 1- and 2-year records.
- **`potrad`-driven `_partitioning_base` inputs, `_ml_gapfilling_base` completion payload** — the ML
  tab carries `observed` in the payload rather than re-indexing `self._df`, so it does not have G2's
  problem.
- **`FeatureEngineer` rolling/EMA windows are past-only** (`center=False`), so no look-ahead leaks
  into the gap-filling features.
- **`swin.py` `_interpolate_short_gaps` protects observations** — `& series.isna()` in the accept
  mask means interpolation can never overwrite a measured value (the defect is L16, coverage, not
  corruption).

Round 3 additions (checked by the parallel reviewers, no defect found):

- **USTAR**: `_month_per_group` end-of-period shift (incl. the January→December wrap); `_pearson`'s
  zero-denominator guard and the correlation being taken on raw class records; bootstrap resampling
  semantics in `_iter_bootstrap_seasonal`; the one-big-season fallback and `_aggregate_annual`'s
  max-across-valid-seasons rule; `UstarBootstrapThresholds._get_window_years` for 1/2/3-year records
  and the first/last year; `FlagMultipleConstantUstarThresholds` /
  `FlagMultipleVariableUstarThresholds` flag naming and the element-wise `ustar >= threshold`
  broadcast. `FluxStorageCorrectionSinglePointEddyPro` never mutates the caller's frame and its
  rolling-median fill is correct — but note the window is uncapped in time, so a sparse storage
  column can be filled from values thousands of records away (documented behaviour; the ISFILLED
  flag is the only signal).
- **Self-heating**: the BUR06/JAR09 correction term matches Burba 2006 eq. 8 (Kelvin applied only to
  the denominator, ΔT left in °C) and the BUR08 unit chain resolves to µmol m-2 s-1;
  `merge_asof(..., by=)` row order verified empirically, so the positional write-back is aligned;
  `_block_bootstrap_indices` is a correct circular block bootstrap; `_remove_outliers_fast`'s
  MAD scaling is right and it only mutates freshly computed series; the MDV fallback in
  `_assign_scaling_factors` is correctly scoped by period.
- **Analysis**: the recorded `stl_decompose` fix is complete and numerically correct (recomposition
  error 3.6e-15; recovered amplitude 11.4 for a true 10, slope 2.93 for a true 2.9) — only the NaN
  and `weights` claims around it are wrong (L47, L50). `quantiles.percentiles101`, `profile`'s gap
  counting and overview guards, `granger`'s explicit index intersection and statsmodels column
  order, `compoundextremes`' alignment and zero-variance guards, `harmonic.spectrogram`'s
  segment-centre→timestamp mapping across gaps, ALE bin assignment and count-weighted centring, and
  `driveranalysis`' lag naming/parsing round-trip all check out.
- **Plotting**: `HeatmapDateTime`'s data path (complete lattice, START conversion, single-day case);
  `HeatmapBase.set_cmap`'s copy-before-`set_bad`; `TreeRingPlot`'s leap-year slot mapping and
  `shading='flat'` shapes; `DielCycle`'s aggregate plumbing; `ScatterXY`'s unique `_x`/`_y`/`_z`
  keys; `FormatStyle.apply`'s `None`-resolution and non-mutating `merged()`; every kwarg emitted by
  `codegen.py` exists on the corresponding `plot()` signature (checked across all eleven classes);
  no caller mutation anywhere in the plotting data path.
- **InfluxDB**: Flux `range(start:, stop:)` stop-exclusivity matches the documented behaviour;
  `_format_utc_offset` handles negative and fractional offsets; schema helpers push `start` back so
  the 30-day default cannot hide history; `delete()`'s falsy-but-not-`True` guards genuinely prevent
  a silent no-op and `measurements=True` is scoped to `data_version`; **no token or credential is
  written to disk or logged anywhere** in `influxio.py` / `config.py`.
- **3-D surface render pipeline**: `StructuredGrid` scalar ordering vs `ravel(order="F")`,
  `_staircase_cell_values` slicing and taller-neighbour rule, `_extruded_grid`/`_cell_edges`
  doubling incl. `N == 1`, `_bin_rows` reshape and NaN padding, `_roll_rows` gap preservation,
  `_MAX_ROWS` striding, and axis orientation vs labels.
- **`gui/theme.py`**: `load_dict` re-pins the structural tokens so a stale config cannot shadow
  them; `tag_color` is deterministic and its luminance branch correct; `reset()` deep-copies.

Still not reviewed even after round 3: `windrose.py`, `hexbin.py`, `histogram.py`, `waterfall.py`,
`shifted_distribution.py`, `timeseries.py`, `bar.py` in `core/plotting`, and `gui/icons.py`.
**All eight were reviewed in round 4 (2026-08-16) — see the *Round 4* section. Nothing in the
reviewed scope is now unreviewed.**

---

**[x] L73. `harmonic_decompose` returns the same component twice under a window**

> **Fixed 2026-08-07.** Selection is now over the spectral *peaks* (`find_peaks`, ranked by
> power) rather than the strongest bins, so a leakage shoulder — which sits on the flank of
> its peak, not on a local maximum — can no longer be returned as a component. The two-component
> repro now yields `[(50, 3.0), (25, 1.0)]` under boxcar, hamming, hann and blackman alike.
> Fewer than `n_harmonics` components come back when the spectrum holds fewer peaks; a
> monotonic spectrum falls back to the old behaviour.
>
> **Knock-on:** the reconstruction is built from N distinct components instead of N bins, so it
> carries slightly less of the signal's energy (a component's leakage skirt no longer adds bins).
> Where that reconstruction is used as a *feature* it is marginally weaker:
> `test_gapfilling_stl_features_xgboost` (3 trees, harmonic STL features) moved mae 2.79 -> 3.01,
> r2 0.53 -> 0.47, and its `mae < 3.0` bound was widened to 3.5 with that noted at the assertion.
> Distinct components are what the function documents; reconstruction fidelity is a separate
> knob (it would take reconstructing each component from its whole peak, not just the peak bin).
`core/times/decomposition_utils.py:275`

Found while fixing L49 — not a regression from it. `top_idx = np.argsort(-powers)[:n_harmonics]`
takes the strongest N bins, but a window spreads a tone across several bins, so the leakage
shoulder of a strong component can outrank a genuine weaker one. A two-component signal
(amplitude 3.0 at period 50, 1.0 at period 25) with the default hamming window:

```
boxcar   picked (period, amplitude): [(50, 3.0), (25, 1.0)]     <- both components
hamming  picked (period, amplitude): [(53, 1.278), (50, 3.0)]   <- period 50 twice
```

The amplitudes are now correct (L49); the *selection* is not. The reconstruction therefore
double-counts one component and misses the other, and `residual` absorbs the difference.
Reachable from the GUI Seasonal-trend tab's "Harmonic" option.

Fixing it means peak-picking with mainlobe exclusion (skip bins adjacent to one already
taken) rather than a plain top-N — a design change, so it is recorded rather than done.

---

# Round 4 — found while fixing S3 (2026-08-15)

Six defects noticed *adjacent* to an S3 fix and deliberately left alone, so that each fix stayed
surgical. Each was reported by the agent that found it rather than folded into an unrelated commit.
None is reproduced beyond what its note says.

**[x] L77. `MultiDataFileReader.metadata_df` tests the wrong attribute**
`core/io/filereader.py` — the `metadata_df` property's emptiness guard checks `self._data_df`, not
`self._metadata_df`, so it reports on the wrong frame. Found while fixing L22, and now unreachable
via that path (L22's `ValueError` fires first), which is exactly why it should be recorded rather
than left to be rediscovered. Both properties also still carry bare
`raise Exception('data is empty')` fallbacks.

**[x] L78. `percent_matching` / `confidence` are recovered by parsing a formatted string**
`core/times/times.py` — `DetectFrequency` stores its match rate as `'{:.0f}% occurrence'` and later
parses the number back out of that string, so both values are rounded to whole percent: a genuine
99.9% is reported as `100.0`, indistinguishable from a perfectly regular record. Found while fixing
L3, which corrected the *denominator* feeding this; the rounding is a separate defect and survives
the fix. S4 — the number is defensible, the precision it implies is not.

**[x] L79. `transform_yearmonth_matrix_to_longform` rejects non-contiguous month columns**
`core/dfun/frames.py` — with non-contiguous months `pd.infer_freq` returns `None`, so the
`freqstr == 'MS'` guard trips and the function raises
`ValueError('Failed building monthly timestamp for long-form time series.')`. Reachable from its own
documented producer: a seasonal record (e.g. June–August across 2018–2020) makes
`resample_to_monthly_agg_matrix` emit a 3-column matrix that this function then refuses. The
docstring's own example (`MONTH 1 2 3`) hits the same path. Found while fixing L13.

**This is the fourth instance of the shape already called out under *Cross-cutting observations*** —
"the aggregator kept only the bins that occurred, and the consumer treated them as contiguous"
(L61 `HeatmapYearMonth`, L63 `GridAggregator`). Worth fixing as that family rather than one-off.

**[x] L80. `UstarVekuriThresholdDetection.bootstrap_results_` is never read**
`flux/lowres/ustar_vekuri_detection.py` — initialised in `__init__` and never assigned or read;
`bootstrap()` builds its own local `boot_results`. Dead attribute, not deleted per the
"mention, don't delete" rule. Found while fixing L33.

**[x] L81. `TimeLagAnalysis`: a bin range excluding every lag empties `results`**
`flux/lowres/timelag_analysis.py` — with `histogram_startbin`/`histogram_endbin` set so that no lag
value falls inside, `results` ends up empty and `detect_peak_range` fails on the zero-size array.
A second route to the emptiness L43 fixed for `ignore_fringe_bins`, through different parameters.
Overlaps L44's territory (the `TimeLagAnalysis` docstring/parameter contract), so it belongs with
that entry.

**[x] L82. An exception inside a Qt-invoked slot is swallowed, so GUI tests can pass over a crash**
`gui/` (methodology, not one file) — PySide6's signal machinery absorbs exceptions raised inside a
slot it invokes, so a test that exercises a widget *through a signal* (e.g. toggling a checkbox whose
`toggled` handler raises) sees no failure. G2's regression test calls `_rerender_last()` directly for
this reason. **This casts doubt on any existing GUI test that drives behaviour via signals and
asserts only that nothing raised** — those tests may be weaker than they look. Worth an audit of
`tests/test_gui.py` for that pattern. Found while fixing G2.

---

# Round 5 — found while fixing S4/S5 (2026-08-15)

Fourteen defects noticed *adjacent* to a fix and deliberately left alone. Three are S2 (silent), and
those three are the ones to take first.

**[x] L86. `UstarVekuriThresholdDetection.bootstrap()` is not reproducible**

> **Fixed 2026-08-15.** New `random_state: int | None = 42` on `__init__`, threaded into the
> resample as `self.random_state + boot_idx` so the draws still differ from each other while the run
> as a whole is reproducible; `None` restores the old non-deterministic behaviour. Covered by
> `TestVekuriBootstrapIsReproducible` — one test that two same-seed runs agree, and one that two
> *different* seeds disagree, so the seed is proven to reach `sample` rather than the first test
> passing because the bootstrap collapsed to a constant. Mutation-checked: unseeded gives
> `DataFrame.iloc[:, 0] (column name="mean") values are different (50.0 %)`.
>
> **The same defect is still open in `UstarBootstrapThresholds` — see L97, and it matters more:**
> that is the class the flux chain uses for CUT/VUT detection.
`flux/lowres/ustar_vekuri_detection.py` — calls `df.sample` with no `random_state`, so the bootstrap
percentiles differ run to run (observed: one season's p50 moved 0.1634 -> 0.1488 across two runs).
These thresholds feed u\* filtering and therefore the whole flux chain. CLAUDE.md is explicit that the
rf/xgb seeds are pinned *because* output drifts without them; this path was missed. Found while fixing L80.

**[x] L87. `classical_decompose` passes a parameter name that does not exist**

> **Fixed 2026-08-15 by removing the dead branch, NOT by enabling extrapolation.** The
> `try: extrapolate='freq' / except TypeError: <no extrapolation>` pair always took the fallback, so
> the behaviour users have always had is the no-extrapolation one; the branch merely read as if
> extrapolation happened. Measured before deciding: `extrapolate_trend='freq'` fills all 30 edge NaN
> in both trend and residual and leaves interior trend values identical.
>
> Enabling it was the first attempt and was reverted. The L2 analogy in this entry does not hold —
> `hist_n_bins` was a *caller's* argument being ignored, whereas `extrapolate` was an internal
> literal no user ever passed, so no expectation was being violated. Switching it on would fill
> (period-1)//2 records at each end with a least-squares extrapolation indistinguishable from a
> measured trend, and shift `seasonality_strength` because the residual variance would gain those
> records. The docstring now states the NaN edges are deliberate and why.
>
> Covered by `TestClassicalDecomposeRequestsNoExtrapolation`: one test pinning the NaN counts, one
> pinning the interior trend against a manual centred rolling mean so enabling extrapolation later
> cannot pass unnoticed. Mutation-checked in the meaningful direction — switching extrapolation on
> fails 3 tests, two of them **L57's**, which confirms the NaN edges are load-bearing for that
> contract rather than incidental. Reinstating the original misspelling is behaviour-identical by
> construction and no test can catch it; that is the nature of a dead-code fix.
`core/times/decomposition_utils.py:207` — passes `extrapolate='freq'` to `seasonal_decompose`, whose
parameter is `extrapolate_trend`. It therefore *always* raises `TypeError` and *always* falls into the
no-extrapolation fallback, so the trend edges are unconditionally NaN. A silently-ignored argument, the
same species as L2. This dead kwarg is what made **L57** visible on real data. Found while fixing L57.

**[x] L92. `ScreeningTabBase._select` does not bump `_run_id`**

> **Fixed 2026-08-15.** `_run_id += 1` in `_show_variable`, not `_select`: it is the common path for
> both a user pick and a data reload, and it is already where the "clear any prior run (it's now
> stale)" logic lives — its docstring claimed the staleness the code did not enforce. G5's `_running`
> flag does not cover this: switching variable does not stop the running worker, so the stale result
> still arrives and only the id check can reject it.
>
> Covered by `test_stepwise_screening_discards_a_run_for_the_previous_variable`, which blocks a
> stand-in worker mid-run (no sleeps), switches variable, then hands the stale payload to `_on_done`
> **directly** rather than through a signal — per L82, a signal-driven version could pass over a
> crash. Mutation-checked: `AssertionError: switching variable must invalidate the run in flight`
> / `assert 1 != 1`.
`gui/tabs/_screening_base.py` — switching the selected variable mid-run can still adopt the previous
variable's chain result, with no exception. This is **G2's bug, in the tab this document cites as the
correct `run_id` pattern to copy**. Found while fixing G5.

**[x] L83. `histogram_startbin` / `histogram_endbin` are seconds, not bin indices**
> **Fixed 2026-08-15** (`76674429`). Renamed to `histogram_start_seconds` / `histogram_end_seconds`;
> the `histogram_` prefix stays because these bound the analysed histogram, a different range from the
> neighbouring `lag_window_min`/`lag_window_max`. An old name raises a `TypeError` naming its
> replacement, the way the outlier detectors answer their pre-unification names, while anything else
> still raises the normal unexpected-keyword error so a typo cannot pass through `**legacy`.
>
> **A second defect fell out of it:** the GUI fields were `QSpinBox`, i.e. integer-only, so a 0.40 s
> bound could not be entered at all. Now `QDoubleSpinBox`, labelled "(s)". A misleading name had
> produced a matching wrong widget. Two CHANGELOG bullets this rename falsified were corrected too.
`flux/lowres/timelag_analysis.py` — L44 corrected the types and docstrings, but the parameter *names*
still say "bin". Renaming is a public-API change, deferred.

**[x] L84. `ignore_fringe_bins` described as "bin indices" in `__init__`**

> **Fixed 2026-08-15.** Doc-only. The `__init__` entry now says the values are
> [leading, trailing] *counts* of bins to drop, not indices, states the real default
> (`None`, meaning `[5, 10]`), and mentions that trimming is skipped with a warning when it
> would empty the histogram (L43).
`flux/lowres/timelag_analysis.py` — `Histogram` treats `[i, j]` as *counts* of leading/trailing bins to
drop. L44 fixed the class docstring; the same loose wording survives in `__init__`.

**[x] L85. Docstring examples are not executed by anything**

> **Fixed 2026-08-16.** `tests/test_docstring_examples.py` runs the samples. It parses the tree for
> sample-bearing modules, imports them, and executes every `>>>` sample through `doctest` unless its
> name is in a module-level `SKIP` dict carrying a one-line reason. A new sample is therefore
> executed without anyone remembering to register it, and a second test fails on a `SKIP` key that
> no longer matches a real sample, so the exclusion list cannot rot. 0.7 s for the doctest pass.
>
> **The `>>>` samples: 34 became 30.** Twelve were dropped as internal helpers, none reachable from
> `dv.*`: `ColumnNamesSanitizer` and `MultiDataFileReader` in `core/io/filereader.py`, eight
> `core/times/times.py` step functions, and both `FluxStorageCorrectionSinglePointEddyPro` samples.
> `Args:`/`Parameters:` text was left alone, so the GUI tooltips are untouched. Every keeper is a
> public entry point and a self-contained call-shape snippet of at most four statements — 17 of the
> original keepers referenced names they never defined (`df`, `data`, `ax1`, `radiation`,
> `corrupted_data`), fixed with a two-line setup rather than a `doctest_namespace` fixture.
> **17 execute; 13 are excluded**, each with its reason in `SKIP`: `GrangerCausality` (statsmodels'
> `grangercausalitytests` prints its own report to stdout, which doctest reads as unexpected
> output), `TimeSeries.plot_interactive` / `.plot_rangetool` (bokeh `show()` opens a browser tab),
> the three USTAR detectors, the four partitioning ports (~20 s/year), `GapFillingResult` (trains a
> random forest on the full record), `run_chain` and `add_driver` (need a built `FluxLevelData`).
>
> **The reST half was the bigger hole**, and it is why L133 exists. `test_docstring_refs` and the new
> runner both keyed off `>>>`, so a sample written as an `Example::` literal block was checked by
> nothing. A grep for `Example::` finds 13 such blocks — but reST introduces a literal block with
> *any* line ending in `::`, and there are **41**, including
> `Example (recommended with GridAggregator)::`. Two things close it: six blocks that name public API
> were converted to `>>>` (`GapFillingResult`, `HeatmapXYZ.from_gridaggregator`, `TreeRingPlot`,
> `WindRosePlot`, `run_chain`, `add_driver`), and `test_docstring_refs` now resolves `dv.<attr>`
> inside literal blocks **and inside attribute docstrings**, which are invisible at runtime and so
> unreachable by `doctest` at all. Seven blocks stay literal on purpose: five `container.py` samples
> that call methods on a `data` the reader already holds and name no importable symbol, the
> `FluxConfig.level2_test_settings` dict literal, and the `swin.py` `feature_kwargs=` fragment, which
> is not even a statement. reST directives (`.. note::`, `.. warning::`) are skipped — their bodies
> are prose.
>
> **Eight broken samples, every one documentation wrong against correct code.** Two among the `>>>`
> samples: the `FlagQCF` module sample documented `series=` / `outname=` / `swinpot=`, a signature the
> class has not taken in a long time (`TypeError` on the first line), and `classify_variable('TA_f')`
> was documented as returning `None` when the `TA_` rule classifies it as meteo. Six in the reST
> blocks: `WindRosePlot` called a `dv.load_exampledata_EDDYPRO_FULL_OUTPUT_CSV_30MIN` that is not a
> top-level export (**L133**); `TreeRingPlot` called a non-existent `dv.plot_treering` *and* passed a
> `title=` removed in v0.91.0; `HeatmapXYZ.from_gridaggregator` called `dv.ga` and `dv.heatmap_xyz`,
> neither of which exists, and passed `show_values=` to Phase 1 where it raises `TypeError`; and the
> `heatmap_xyz` and `hexbin` **module** docstrings repeated the same dead names — found only after the
> literal-block check went in, which is the argument for that check.
>
> Two side findings fixed while there. Five prose "Top-level alias" claims named functions that do not
> exist (`dv.plot_heatmap_xyz`, `dv.hexbinplot` twice, `dv.heatmap_datetime`, `dv.plot_treering`), all
> corrected to the real `dv.plotting.*` names. And `HeatmapXYZ.from_gridaggregator`'s `**kwargs` entry
> advertised `figsize` / `cmap` / `vmin` / `vmax` / `show_values` — every one a Phase-2 `plot()`
> argument that raises `TypeError` if passed to Phase 1.

> **First step done 2026-08-15; the entry stayed open because nothing *executed* a sample yet.**
> `tests/test_docstring_refs.py` now checks the two things that can be checked without any doctest
> infrastructure: every `examples/...` pointer resolves on disk, and every `dv.<attr>` inside a `>>>`
> line resolves on the real public API. Milliseconds to run, and it would have caught L35.
>
> Landing it required fixing what it found — 43 pointer occurrences across 30 dead paths (a folder
> rename), and 7 bad `dv.` references (`dv.TimestampSanitizer`, `dv.TimeSince`,
> `dv.plot_longterm_anomalies_year`, the last of which never existed).
>
> **A survey of all 34 samples informs what is left** (2026-08-15): 11 of 34 were faulty, 7 badly
> enough to raise on the first line; 29 of 34 reference names they never define, so a doctest runner
> needs a `doctest_namespace` fixture and most samples need rewriting; 7 are too heavy to execute
> (bootstrap loops, the partitioning ports at ~20 s/year). Also established: `core/utils/docstrings`
> and the GUI tooltips read **only** `Args:`/`Parameters:` text, never the `>>>` block, so pruning
> samples cannot change the GUI — but Sphinx autodoc does publish them.
>
> Agreed direction: keep a ≤4-line call-shape snippet on public entry points plus the pointer, drop
> the ~15 samples on internal helpers, and make only the cheap subset executable — a pointer cannot
> serve `help()` or an IDE hover, which is where the question gets asked.
`tests/` — there is no doctest runner (`grep -rn doctest` over the config and tests is empty), and
`test_docstrings.py` only tests the tooltip-extraction helpers. **L35 was a docstring example that had
been broken twice over** (wrong namespace *and* a column that does not exist in the example data) and
nothing caught it. A doctest or example-execution pass would have.

**[x] L88. `detect_seasonality`'s `'strength'` is mis-documented**

> **Fixed 2026-08-15.** Doc-only; the code is a legitimate measure, the description was of a
> different one. It is the share of periodogram power in the detected peaks,
> `sum(power at peaks) / sum(power over all periods)` — a power ratio, not the variance ratio the
> docstring claimed. The docstring now also says it is **not** the same quantity as
> `seasonality_strength` in `analysis/seasonaltrend.py`, which works on the decomposed
> components; having two differently-defined "strength" numbers is the trap L60 already hit.
`core/times/decomposition_utils.py` — documented as "seasonal var / total var", actually a
peak-power / total-power ratio. Same species as L60(a), not named in that entry. Found while fixing L60.

**[x] L89. `-9999` at position 6 yields flag 0**

> **Fixed 2026-08-15.** Negative codes are now treated as missing, like NaN. Reproduced first,
> and it was **two** holes rather than the one this entry names: `-9999` at position 6 read as
> `0.0` ("tested and good"), and `-1` at position 1 read as `1.0` (a soft warning). The cause is
> that the digit is taken from the string form, where the minus sign shifts every position —
> `-9999` becomes `'-9999.0'`, whose character 6 is `'0'`.
>
> Deliberately still not touching the float->string round-trip itself, as L25 decided: one
> `where(flag >= 0)` fixes the reachable defect without changing how valid codes are parsed.
> Covered by `test_negative_code_is_not_testable`, which checks both positions via subTest and
> asserts a real flag at the same position is still read, so the guard is not a blanket veto.
> Mutation-checked: both subtests fail with the guard removed.
`preprocessing/qaqc/eddyproflags.py` — L25 fixed the scalar-`0` case narrowly and deliberately did not
touch the float->string round-trip; a junk `-9999` value still reads as a passing flag at some positions.

**[x] L91. `hexbin.py` also accepts `show_less_xticklabels` and never applies it**

> **Fixed 2026-08-15.** The same hide block `HeatmapDateTime` uses (L62), placed after
> `format()`, which is what sets the tick labels. `HeatmapBase` only *stores* the flag — every
> subclass has to apply it, which is why this went missing in one of the three.
> Covered by `TestHexbinShowLessXticklabels`: one test that the thinned labels equal every second
> original label, one that the flag off changes nothing. Mutation-checked: both fail with the
> block removed, the second showing the two label lists identical.
`core/plotting/hexbin.py:272` — accepts, documents and forwards it, and nothing applies it. L62's exact
defect in a second file. Found while fixing L62.

**[x] L93. `EventManager.load_dict({})` does not clear**

> **Fixed 2026-08-15.** An empty load now clears the events and emits `changed`, matching the
> non-empty path. A load replaces state, so opening a project with no events must not leave the
> previous project's standing. Both callers pass `{}` when nothing is saved, and the project-open
> path (`project.extras.get("events") or {}`) is the one that leaked; the startup path is a no-op
> because events are already empty there.
> Covered by `test_event_manager_load_dict_clears_on_empty`, which also asserts a non-empty load
> still restores, so the change is not a blanket wipe. Mutation-checked:
> `AssertionError: an empty load must clear the previous events`.
`gui/events.py` — early-returns on an empty dict, so opening a project with no events keeps the previous
session's events. Adjacent to G9. Found while fixing G9.

**[-] L94. `crosscorr`'s `len(pot_arr) == 0` branch is unreachable**

> **Closed 2026-08-15 as annotate-don't-delete.** The branch is unreachable as analysed, and L21
> already made it consistent with the other early-outs (a NaN row, not an omitted date). Deleting
> a defensive guard buys nothing and would turn a wrong-but-safe path into a crash if the
> reachability analysis is off, so it stays with a comment recording why. CLAUDE.md's rule is to
> mention dead code rather than remove it; this entry was that mention, and the comment carries it
> to where a reader will see it.
`preprocessing/qaqc/detect_timestamp_shifts.py` — `window` always spans at least the sun-up rows, which
the preceding check guarantees non-empty. L21 made it consistent anyway; it is dead code.

**[x] L95. `ScopPhysics.fct_unsc_gf` carries a legacy RF name**
> **Fixed 2026-08-15** (`20cb27f3`). Straight rename to `FCT_UNSC_gfXG`, no alias: two columns
> differing only by a regressor tag invite publishing numbers from the one that names the wrong method,
> and v0.91.0 is unreleased with breaking changes already listed.
>
> **The root cause was worth more than the rename.** The suffix was hardcoded in two places - once as
> `ColumnConfig`'s results key, once as `_gapfill`'s lookup into `XGBoostTS` output - which is why they
> drifted. `_gapfill` now looks the column up under `ColumnConfig` itself, so the emitted column, the
> series `.name` and the lookup key are one string by construction: a future regressor change raises
> `KeyError` rather than shipping a mislabelled column. Confirmed the regressor is genuinely fixed
> (`_gapfill` instantiates `XGBoostTS`; no argument selects it). See L103 for the applicator's
> remaining mislabel.
`flux/lowres/selfheating.py` — `ColumnConfig.fct_unsc_gf` is `'FCT_UNSC_gfRF'` while the fill is
XGBoost, so `physics.fct_unsc_gf.name` is `'FCT_UNSC_gfXG'` but `get_results()` carries `FCT_UNSC_gfRF`.
L41 documented this rather than renaming: the name is indexed by two examples, the generated docs and
`tests/test_selfheating.py`, so a rename is **breaking**. Deferred, not forgotten.

**[x] L96. `ScatterXY` uses `plt.colorbar`**

> **Fixed 2026-08-15.** `ax.figure.colorbar` in `ScatterXY`, and `fig.colorbar` +
> `fig.tight_layout()` in `DetectTimestampShifts.plot_radiation_fingerprint`, which had the same
> defect plus a `plt.tight_layout()` on the same wrong figure. Verified by passing an axes belonging
> to a bare `Figure()` (not created through pyplot) and asserting no warning; mutation-checked, the
> warning returns. A repo-wide sweep found the two remaining `plt.colorbar` callers create their own
> figure and accept no `ax`, so pyplot's current figure is correct there. The rule is now in
> CLAUDE.md's **Plotting** conventions rather than buried in one tab's bullet, which is why it was
> missed twice.
`core/plotting/scatter.py:169` — against CLAUDE.md's rule that library plots use `ax.figure.colorbar` so
they embed in a GUI figure; emits `UserWarning: Adding colorbar to a different Figure`. Found while
auditing for L82.

## Also for the CHANGELOG (behaviour changes from this round)

- **L79** — `transform_yearmonth_matrix_to_longform` now always returns a full-year span, so a
  partial-year matrix that was contiguous within one year is padded to 12 months with NaN.
- **L60** — the `'iterations'` key is gone from `stl_decompose`'s result dict (it held a shape tuple,
  not a count).
- **L6** — random-uncertainty method 4 now averages 10 neighbours rather than 9; affects only records
  that fall through to method 4 (~0.01% on CH-DAV).
- **L11** — a joint-uncertainty cumulative record with incomplete scenario inputs is now NaN rather
  than a wrong number.
- **L78** — `frequency_percent_matching` / `confidence` are no longer rounded to whole percent.
- **L82's fix** — `VariablePanel` no longer leaks a dead slot per closed tab; in the real GUI this was
  raising and swallowing one `RuntimeError` per closed tab on every metadata edit.

**[x] L97. `UstarBootstrapThresholds` resamples unseeded, in both of its paths**

> **Fixed 2026-08-15.** New `random_state: int | None = 42` on `UstarBootstrapThresholds`, and the
> same on `UstarMovingPointDetection` — which turned out to be a **third** unseeded site this entry
> did not name: its own `bootstrap()` built `np.random.default_rng()` with no seed
> (`ustar_mp_detection.py:660`). Both wrapper paths are now seeded: the fast path gets
> `rng=np.random.default_rng(seed)`, and the generic loop gets `random_state=seed + i` so its draws
> differ from each other the way the fast path's single Generator already did.
>
> **The seed is derived per window year** (`_seed_for`, `random_state + year`), which was the open
> design question. A single shared seed would be deterministic but wrong in a subtler way: every
> window would resample the same positions, correlating years that are meant to be independent
> draws. Deriving from the year also makes the result independent of `n_jobs` and of the order
> windows finish in — asserted, and measured identical for `n_jobs=1` vs `2`.
>
> Covered by `TestBootstrapThresholdsAreReproducible`: same seed agrees, *different* seeds disagree
> (so the seed is proven to reach both paths), serial equals parallel, and the per-year seeds are
> distinct with `None` propagating. Mutation-checked: reverting both paths gives
> `DataFrame.iloc[:, 0] (column name="p16") values are different (100.0 %)`.
>
> Since the default is 42, `run_chain`'s CUT detection (`level33.py`) becomes reproducible with no
> change at the call site. No threshold algorithm was touched, so ONEFlux parity is unaffected —
> seeding chooses which resamples are drawn, not how a threshold is computed.
>
> One self-inflicted bug found and fixed en route: the first edit put `_seed_for` inside `__init__`,
> which left the results-storage assignments after it unreachable. `test_vut_before_run_raises`
> caught it.
`flux/lowres/ustar_bootstrap.py:50` — the generic loop calls
`df_window.sample(n=..., replace=True)` with no `random_state`, and the fast path
(`:36`) calls `detector.bootstrap_annual_samples(n_iter)` without the `rng` that method
**already accepts** (`ustar_mp_detection.py:598`). So VUT and CUT thresholds differ between
runs. Found while fixing L86, and this is the more consequential half: `run_chain` does its
CUT detection through this class, whereas the Vekuri detector is a standalone tool.

Not fixed with L86 because it needs a design decision L86 did not: with `n_jobs > 1` the
years run in parallel, so a single seed must be **derived per year** (`seed + year`, or a
`SeedSequence` spawn) — one shared seed would make every year draw the same resample
indices, which is worse than unseeded. Inventing that scheme silently for the flux chain's
u\* thresholds is not a one-liner, so it is recorded instead.

**[x] L98. The example suite reports spurious timeouts: `plt.show()` blocks**

> **Fixed 2026-08-15.** `run_all_examples.py` now runs each example with `MPLBACKEND=Agg`, and a
> caller-set `MPLBACKEND` still wins so the plots can be watched deliberately. Also corrected the
> timeout message, which said 60 seconds against a 120 s timeout.
>
> **This entry's original wording was wrong and is corrected here:** the runner has a 120 s
> `subprocess.run` timeout, so the suite did *not* stall forever. Each of the 16 blocking examples
> burned the full 120 s and was then reported as a **timeout failure it had not earned** — worse in
> one way than a hang, because the run completes and the report looks like 16 broken examples.
>
> Measured on `analysis/analysis_gapstats.py` through the runner's own `run_example()`:
> `timeout, 120.0s` with a window backend versus `pass, 1.8s` with the new default. 16 of the 113
> listed examples end in a bare `plt.show()`.
>
> CLAUDE.md's "NEVER RUN EXAMPLE SUITE" rule is kept — 113 examples is genuinely expensive — but it
> now states that the reason is cost rather than breakage, and the documented single-example command
> carries `MPLBACKEND=Agg`, since running one of those 16 by hand hits the same block. Headless, that
> block is indistinguishable from a slow example; the giveaway is an output file that stops growing.
`examples/run_all_examples.py` — sets no matplotlib backend, and **16 of ~76 examples end with a
bare `plt.show()`**. With PySide6 installed the Qt backend is the default, so `plt.show()` blocks
until a human closes the window. Running the suite headless stalls on the first such example
indefinitely — not slowly, permanently. Found while verifying `outlier_stepwise.py` after L12's
fix: two log checks 20 minutes apart were byte-identical, and `MPLBACKEND=Agg` made the same
example finish in seconds (exit 0).

This is distinct from the `showplot=True` item on CLAUDE.md's example checklist — the detectors in
these examples all pass `showplot=False` correctly; it is the trailing hand-rolled figure that
blocks. **It may also be the unstated reason for CLAUDE.md's "[CRITICAL] NEVER RUN EXAMPLE SUITE"
rule**, which currently gives none; if so, the rule and this finding should cross-reference.

The fix is one line in the runner (force `Agg`, or set `MPLBACKEND` in its environment), but it
changes how the suite behaves for someone running it interactively to look at the plots, so it is
recorded rather than done. The alternative — dropping `plt.show()` from 16 examples — is worse:
it is what a human running one example by hand actually wants.

**[x] L99. Running the test suite overwrites the developer's real GUI preferences**
> **Fixed 2026-08-15** in two parts. The test side in `ebdf57f0`: a session fixture in
> `tests/conftest.py` redirects `config.config_file`, so the suite no longer overwrites the developer's
> real preferences. The library side in `2c84d943`: `save_config` serialises first (so an
> unserializable value fails before touching the filesystem), then writes a uniquely named temp file in
> the target's own directory, flushes, `fsync`s and `os.replace`s it - `os.rename` is not atomic over
> an existing file on Windows - cleaning up the temp file on every failure path.
>
> G8's `(OSError, TypeError, ValueError)` swallowing is unchanged, and its promise that the previous
> file survives a `TypeError` is now actually true rather than accidentally true. A further defect
> found on the way: `load_config` returned valid-JSON-that-is-not-an-object (`null`, a list) as-is, it
> reached the first `cfg.get()` and crashed startup; now falls back to `{}`.
`gui/config.py` + `tests/test_gui.py` — three GUI tests call `win.close()`. `MainWindow.closeEvent`
calls `config.save_config()`, which writes theme, geometry, `last_project` and `variable_metadata` to
the **live** `QStandardPaths` application-config file, with a non-atomic `write_text`. So running the
test suite silently replaces the developer's own saved preferences with whatever state a test
happened to leave behind, and a crash mid-write truncates the file.

Two separate defects in one: the tests should not touch the real config path (a session fixture
redirecting it to a tmp dir fixes that side), and `save_config` should write atomically — write to a
temporary file in the same directory and `os.replace` — so an interrupted save cannot destroy an
existing config. The second half is a library defect independent of the tests, and G8 already touched
this function's error handling without noticing it.

Found while profiling the test suite for runtime, not by looking for it.

**[x] L100. Four test modules inherit their matplotlib backend from an unrelated module**
> **Fixed 2026-08-15** (`ebdf57f0`). `matplotlib.use("Agg")` at `tests/conftest.py` import time, before
> any test module is imported, so the backend is stated once instead of inherited from whichever module
> sorted first.
`tests/` (methodology) — the default backend in this environment is `qtagg`, not `Agg`.
`test_analyses.py`, `test_heatmap_xyz.py`, `test_hexbin_plot.py` and `test_selfheating.py` never set
one, and pass only because an alphabetically earlier module (`test_corrections.py`,
`test_events.py`, …) calls `matplotlib.use("Agg")` first and the backend is process-global.

Same family as the console-rebinding order dependency fixed in `752e42a8`: correct serially by
accident, and it breaks the moment tests are distributed across processes or run as a subset. The fix
is one `matplotlib.use('Agg')` in a `conftest.py`, before any test module imports. Related to L98 —
the example suite had the same "no backend pinned" problem from the other direction.

**[x] L101. Two examples were broken by this campaign and nobody could see it**
> **Fixed 2026-08-15** (`21b4e2a5`, `d9435e3c`). `ScopOptimizer` no longer takes the
> `latent_heat_vaporization` kwarg at all - it was only the umol->W conversion for the removed LE path
> - so dropping it is the whole functional fix and nothing the examples taught for CO2 is lost.
>
> Both examples were corrected beyond the crash, recorded here because it goes past the finding: the
> quickstart claimed Random Forest gap-filling (it is XGBoost) and had no reference to judge the
> correction against; the production example printed a non-cp1252 character that would have raised
> `UnicodeEncodeError` the moment the `KeyError` was fixed, and its "Phase 2" fitted and re-applied to
> the *same data* while claiming to teach transfer - it now calibrates on one half-year and applies to
> a held-back one. Hardcoded scaling-factor ranges belonging to the old period were removed.
> 166 s-then-crash -> exit 0 in 4 s and 6 s. See L104 for the `plt.show()` issue underneath.
`examples/flux/lowres/flux_selfheating.py:98` and `flux_selfheating_production.py:136` both do
`results_physics_df["LATENT_HEAT_VAPORIZATION_J_UMOL"]` and raise `KeyError`. That column was removed
by **`45614fb3` `feat!: remove the H2O self-heating path`** — L37's fix, from this review. `grep`
confirms the name exists nowhere in `diive/` any more.

**The interesting part is why it went unnoticed for the whole campaign.** L98: the example runner
pinned no matplotlib backend, so 16 examples blocked on `plt.show()` and were reported as timeout
failures. Against that noise, two genuine failures were indistinguishable from the spurious ones —
and CLAUDE.md's "NEVER RUN EXAMPLE SUITE" rule meant nobody looked. Fixing L98 is what made these
visible: the after-run reports exactly 2 failures instead of 3-plus-noise.

So this is not really an S3 crash on its own; it is the cost of a breaking change landing without the
one check that would have caught it. The *fix* is small (drop or replace those two lines, since LE
self-heating no longer exists as a concept — see the `no-selfheating-correction-for-le` note), but it
belongs with a decision about what those two examples should now demonstrate, which is why it is
recorded rather than patched blind.

Found by running the example suite for timing, not by looking for it.

**[x] L102. `show_values` has no cell-count guard, so it can appear to hang the GUI**
> **Fixed 2026-08-15** (`7789c7f6`). `show_vals_in_plot` skips above `SHOW_VALUES_MAX_CELLS = 2000`,
> overridable per call as `plot(show_values_max_cells=...)`, `None` for no limit. The limit was measured
> rather than guessed - 144 / 1000 / 2000 / 4000 / 17520 cells - at the point where both the render and
> the following redraw stay under a second.
>
> Two deliberate choices: the guard lives in the library on the grid size, so it covers every caller
> including `HeatmapXYZ` and plain scripts rather than only the GUI; and it **warns** instead of
> skipping quietly, which would have converted a visible slowness into a silently ignored parameter,
> the L2/L62 defect class. The warning passes `verbose=self.verbose or None`, because
> `HeatmapBase.verbose` defaults `False` which resolves to silent and would have hidden the one
> explanation for the missing labels. Year/month heatmaps cannot reach the limit (12 cells a year) and
> the GUI test's 3-day range is ~144 cells, so both still label.
`gui/widgets/plot_settings.py` (the checkbox) + `core/plotting/heatmap_base.py`
(`show_vals_in_plot`) — the overlay writes one text artist per cell. That is fine for a
year/month heatmap (12 x N cells, which is what it was designed for) and unusable for a
date/time heatmap, where one year of half-hourly data is **17 520 cells**.

Measured on the GUI test fixture (one year, CH-DAV):

| | render | next tab open | text artists |
|---|---|---|---|
| `show_values=True` | 15.84 s | 43.12 s | 17 520 |
| `show_values=False` | 0.22 s | 1.15 s | 0 |

The second column is the real problem: the artists persist, so **every subsequent
re-layout in the whole application** walks them. A user ticking the box on a multi-year
heatmap gets no feedback and a frozen window, and would reasonably force-quit. 17 520
overlaid numbers are also illegible, so the render is expensive *and* useless.

Options, in the order I would consider them: skip the overlay with a status-line note
above some cell count; or gate the checkbox on the current cell count so it cannot be
ticked where it cannot work; or draw labels only for the visible axes range. The first is
smallest and honest. Not fixed here because which of the three is right is a UX decision.

Found while cutting `test_plot_settings_live_render` from 283 s to 11 s — that one
checkbox was ~58 s of it, and the test never actually checked the labels appeared.

**[x] L103. `ScopApplicator` labels an un-gap-filled input as gap-filled**
> **Fixed 2026-08-15** (`d60ff96d`). `ScopApplicator.__init__` normalises the input to the neutral
> `ColumnConfig.fct_unsc` ('FCT_UNSC') instead of `.fct_unsc_gf`. The class gap-fills nothing and
> explicitly accepts an ungapfilled term, so a `_gf` label on its own results column asserted a fill
> that provably had not happened. L39's accept-any-input-name behaviour is untouched, and L95's
> single-source property holds - the name still lives only in `ColumnConfig`, a different field of it.
>
> Breaking, but narrowly: only code reading `ScopApplicator.get_results()["FCT_UNSC_gfXG"]` is
> affected, and nothing in the repo did. `ScopPhysics`'s own column of that name is unchanged.
> Mutation-checked: pointing the rename back at `fct_unsc_gf` fails both new tests.
`flux/lowres/selfheating.py` — `ScopApplicator.__init__` renames whatever correction term it is
handed to `ColumnConfig.fct_unsc_gf`, which is L39's deliberate boundary normalisation (accept any
input name, work internally under one). The side effect is that its own results frame labels an input
that was never gap-filled `FCT_UNSC_gfXG`, i.e. claims a fill that did not happen.

The mislabel predates the L95 rename — it said `FCT_UNSC_gfRF` before, so L95 changed which wrong
name it uses, not the wrongness. Found while doing L95, and left alone because L39's normalisation is
intentional and the fix is a design call: the applicator's internal name should probably be the
neutral `FCT_UNSC`, but that touches the column its results frame exposes.

**[x] L104. Three self-heating plots call `plt.show()` with no `showplot` toggle**
> **Fixed 2026-08-15** (library half committed by mistake in `cc0857eb`, remainder in `d60ff96d`).
> All three plots take `showplot: bool = True` and **return their figure**, matching
> `DailyCorrelation.plot`. Returning the figure is what answers the accumulation half of the finding:
> with `showplot=False` and no handle, a loop caller could not close a 24x20-inch figure. The
> production example passes `showplot=False` at all five call sites - five calls against three library
> sites, which is why the finding saw three warnings - and its `FigureCanvasAgg` warnings are gone.
>
> Mutation-checked twice: restoring the unconditional `plt.show()` fails all three tests, and
> returning `None` instead of the figure fails all three, so the flag is pinned in both directions
> rather than only when off.
`flux/lowres/selfheating.py` — `ScopPhysics.plot_diel_cycles()`, `ScopOptimizer.plot()` and
`ScopApplicator.plot_dashboard()` each call `plt.show()` unconditionally. Consequences:

- an example using them **cannot** satisfy CLAUDE.md's "disable `showplot=True`" standard, because
  there is no parameter to disable; `examples/flux/lowres/flux_selfheating_production.py` emits three
  `FigureCanvasAgg is non-interactive` warnings for this reason;
- figures accumulate rather than being closed (the dashboard is 24x20 in), so a script calling these
  in a loop grows its figure count until matplotlib warns;
- it is the same shape as L98 from the other direction — library code deciding to open a window,
  where the caller should decide.

Every other diive plot class takes `showplot` or an `ax`. These three predate that convention. Found
while repairing the examples for L101.

**[x] L105. No `MainWindow` can ever be garbage-collected**

> **Fixed 2026-08-16 — with a correction to this entry's diagnosis.**
> `FramelessResizeHelper._window` is now a `weakref.ref`, and the single deref in `eventFilter`
> resolves it and falls through when the referent is gone (a raise there would be swallowed by Qt).
> That form matches `header_bar.py`, which already reaches the window through `self.window()` rather
> than storing it.
>
> **But this entry blamed the wrong code.** A direct-referrer census of a leaked `MainWindow` showed
> two referrers before the change and one after; the survivor is a closure cell from
> `MainWindow._build_menus`. Stub `_build_menus` out and 4 of 4 windows are collected **with the
> pre-fix strong reference too** — PySide6 traverses the Qt parent/child tree in `tp_traverse`, so the
> collector *can* break the window -> grip -> helper -> window cycle. What it cannot break is
> `act.triggered.connect(lambda _checked, lab=label: self._open_menu_tab(lab))` (`gui/app.py:423`,
> `:436`, ~30 sibling sites): the lambda captures `self`, the `QAction` holds it on the C++ side where
> the collector cannot see it, and the QAction is parented to the window. The headline stays true and
> the measured leak is **unchanged** — 4 built, 4 live, before and after. Recorded as **L147**.
>
> What the weakref does buy was measured with the cyclic collector disabled, so only refcounting can
> free the window: before, 4 of 4 survived the last `del` (both a minimal frameless shell and a real
> `MainWindow` with menus stubbed); after, 0 of 4. The window now dies deterministically at its last
> reference instead of waiting for a gc generation pass, and the helper is off its referrer list.
>
> Covered by `test_frameless_helper_does_not_pin_its_window` (gc off, three shells, every weakref dead
> — a concrete post-condition, not the absence of a traceback) and
> `test_frameless_resize_starts_native_resize` (an edge press hands `Edge.RightEdge` to
> `startSystemResize` and consumes the event; an interior press does neither). `startSystemResize`
> hands off to the window manager, so an offscreen test can assert the handoff but **not** an actual
> geometry change — real edge-drag resizing on a desktop session is unverified. Mutation-checked:
> restoring the strong reference fails the leak test with three live shells. Full GUI suite: 123
> passed.
>
> `tests/test_gui.py`'s `shiboken6.delete` workaround **stays** — windows still leak via L147, and it
> also destroys the C++ widget tree, which no Python-side change achieves. Its docstring at
> `tests/test_gui.py:95` still names `FramelessResizeHelper._window` as the cause and is now wrong.

`gui/widgets/frameless.py:28-31` — `FramelessResizeHelper.__init__` parents itself to the window's
size grip *and* stores `self._window = window`. That closes a window -> grip -> helper -> window
reference cycle through Qt's C++ parentage, which Python's collector cannot break, so the
`MainWindow` wrapper outlives every attempt to drop it: measured, dropping the last reference and
running `gc.collect()` freed nothing and the live `MainWindow` count grew 1, 2, 3, … (+14 top-level
widgets each time).

In the shipped app this is close to harmless — there is normally one window for the process
lifetime. It matters because **each leaked window stays subscribed to the process-wide singletons**
(`theme.manager`, `metadata_store.manager`, `site.manager`, `events.manager`, `db.manager`), so every
emit fans out into all of them. Measured `theme.manager.apply()`: **2.15 s behind one window, 21 s
behind thirty.** A `weakref` for `_window` would be the library-side fix.

Found while cutting `tests/test_gui.py` from 25 min to 5.5 min (`606554db`); the test suite now
destroys each window explicitly with `shiboken6.delete`, which works around it but does not fix it.
Related to the "retain tab instances" gotcha in CLAUDE.md, which is the same lifetime problem from
the other direction.

**[x] L106. Parentless widgets accumulate for the whole session**

> **Fixed 2026-08-16, in two passes.**
>
> **The orphan `QFrame`s are not authored frames at all.** Instrumenting `QFrame`/`QWidget`/`QMenu`
> `__init__` with a creation stack over the real suite shows no separate creation site: they are
> `QComboBoxPrivateContainer`s — one popup container per `QComboBox`, which PySide6 wraps as a plain
> `QFrame`. So "46 parentless `QFrame`s per test" is just the flux-chain tab's 46 combo boxes, and
> what actually survives is **the whole tab**.
>
> **Fixed at tab close.** `MainWindow._on_tab_close` (`gui/app.py:792`) called `removeTab` and
> stopped. `QTabWidget.removeTab` only *detaches* the page; it never deletes it, and nothing on the
> Python side collects it either, so every closed tab's entire widget tree stayed alive and
> parentless for the rest of the session. Measured on the flux-chain tab: **511 widgets leaked per
> open/close**, never released (155 -> 666 -> 1177 -> 1688 over three cycles). `widget.setParent(None)`
> + `deleteLater()` — the pattern `corrections_panel.py:272` and `stepwise_cards.py:110` already use —
> takes that to **+1 per cycle**, and `theme.manager.apply()` after three cycles from **0.987 s to
> 0.090 s** (`app.setStyleSheet` re-polishes every live widget, so the cost tracks the count). It also
> *releases* the `DiiveTab`: once the C++ children die, the connections and `__dict__`s holding `self`
> go with them, so the tab is collected and its `theme`/`site`/`events`/`db` manager subscriptions
> drop — no stale-slot window. `tests/test_gui.py`: 123 passed.
>
> **Pass 2 — why nothing was collected: `self`-capturing lambdas in Qt connections.** A `DiiveTab` was
> uncollectable the moment it was built. PySide6 holds a **bound method** connected to a signal only
> weakly, but a **lambda** is owned by the connection object, which lives on the C++ side — so
> tab -> root widget -> C++ children -> connection -> closure -> tab is a cycle with no Python leg and
> the collector cannot walk it. **Same family as L147**, one level down: there the lambda pins the
> window, here it pins the tab. Pass 1 hid it in the shipped app (deleting the C++ children destroys
> the connections), but not in the suite, which builds tabs and drops them.
>
> **The blocking set was much smaller than the grep suggests.** ~95 `self`-referencing lambdas exist
> under `gui/tabs`, but most capture a *sub-widget* (`_PanelPills`, `_EventCard`, `_ColorSwatch`), not
> the tab. Probing every registered tab — build, push data, drop, `gc.collect()`, read
> `gc.get_referrers` — narrowed it to **30 sites in 13 files**, five of them shared templates covering
> 25 of the 41 tab classes (`_outlier_base.py:152`, `_correction_base.py:129`,
> `_ml_gapfilling_base.py:385`, `_screening_base.py` x8, `plotting.py:209`). Two sites are built only
> *after* interaction and a build-time sweep misses them: the screening step cards
> (`_screening_base.py:499-504`, only after a run — the reason a first pass still ended with 3 live
> `StepwiseScreeningTab`) and the event cards (`events.py:615-619`).
>
> **Fix:** 43 lambda sites removed across 15 files — 29 to a new `weak_slot(method, *args)`
> (`gui/widgets/weak_slot.py`; binds the arguments a signal does not carry, holds the method's object
> weakly, truncates signal args to the target's arity the way Qt does), 12 to a plain bound method,
> and 2 to `widget.setDisabled` (`toggled(on)` is exactly the old `setEnabled(not on)`). Measured:
> **28 of 41 tab classes leaked on drop -> 0** (64 instances probed); flux-chain **+509 widgets per
> build/drop cycle -> +0**; `theme.manager.apply()` after three such cycles **0.65 s -> 0.000 s**;
> suite-end **13 149 live widgets -> 133, live `DiiveTab` -> 0**; `test_live_theme_edit` **~18 s ->
> 7.57 s** in-file (2.5 s alone). Regression test `test_dropped_tab_is_collectable`.
>
> **`CopyPythonButton._provider` was a red herring — correction to the earlier diagnosis.** A bound
> method of the tab stored in a child `QPushButton`'s `__dict__` does **not** pin the tab: PySide6
> traverses a wrapper's instance dict, so that cycle is collectable. It appeared in `get_referrers`
> only as a co-referrer of a tab the lambdas were already holding. A `weakref.WeakMethod` version was
> written, measured to change nothing, and reverted — the same mistake as the L105 weakref, made twice
> in one campaign.
>
> **Freeing the Events tab exposed a latent crash.** Once collectable, `EventsTab` took the process
> down with an access violation inside `gc.collect()` — not an exception, so `slot_exceptions` would
> never have caught it. `_refresh` runs twice (from `build()`, then on the first data push) and
> `QScrollArea.setWidget` destroys the old board on the C++ side while its Python wrappers live on;
> collecting those in the same pass that frees the tab puts a virtual call
> (`_AddCard.mousePressEvent`, a Python override on a `QFrame` subclass) on a half-finalized wrapper.
> Fixed by taking the old board back and deleting it deliberately (`takeWidget` + `setParent(None)` +
> `deleteLater()`). Verified with `DeferredDelete` drained, so the tab is genuinely freed rather than
> the crash merely deferred. **Generalizes:** any Python `QWidget` subclass with a virtual override,
> destroyed implicitly by a container swap, is the same hazard.
>
> **Not a regression risk for open tabs** (CLAUDE.md "retain tab instances"): `MainWindow._tabs`
> retention is what keeps a tab alive, and the change only makes a tab collectable when nothing holds
> it. Verified against a live window with seven open tabs after `gc.collect()`: all survive,
> `VariablePanel.selected` still reaches `_select`, `weak_slot` slots with bound arguments still fire,
> the Plot Update button still re-renders, `theme.manager` / `metadata_store.manager` emits still land,
> and a data push still repopulates a variable list — 12/12, zero swallowed slot exceptions.

`gui/` — after 31 GUI tests, with every `MainWindow` explicitly destroyed, **201 top-level and 4593
total widgets** were still alive with *no* Python referrer: 137 `QFrame`, 36 `QMenu`, 24 `QWidget`,
4 `MplCanvas`. Largest single contributor is the flux-chain tab, **46 parentless `QFrame`s per test**
(`test_flux_chain_tab_level32`); the wind rose adds 7 and the screening tab 2.

Why it is not merely untidy: `app.setStyleSheet` re-polishes **every** widget in the application, so
an accumulating pool of orphans slows every theme change. It is why `test_live_theme_edit` is still
9-10 s inside the file against 2.5 s alone, after the window leak (L105) was dealt with. In a
long-running GUI session the same growth applies to any app-wide restyle.

Two known-correct sites were ruled out — `corrections_panel.py:272` and `stepwise_cards.py:110` both
do `setParent(None)` + `deleteLater()` properly — so the `QFrame`s come from somewhere else in
`diive/gui` that was not located. Finding the source is the first step, not a fix.

---

# Round 4 — the eight files rounds 1-3 left unreviewed

Review date: 2026-08-16 · two parallel reviewers, four files each · diive v0.91.0 · branch `indev`.

Scope: `core/plotting/windrose.py`, `hexbin.py`, `histogram.py`, `waterfall.py`,
`shifted_distribution.py`, `timeseries.py`, `bar.py`, and `gui/icons.py` — the list recorded at the
end of *Reviewed and found sound* as still outstanding after round 3. **That list is now empty.**

Every finding below was reproduced with executed output; nothing here is a hypothesis. L125 is
reproduced but latent (no diive call site currently triggers it) and is marked as such.

## S1 — silently wrong scientific output

**[x] L107. `HexbinPlot`'s `mincnt=0` default paints hexagons over cells holding no data**
> **Fixed 2026-08-16** (`6f7d6bb9`). `mincnt` defaults to `1` and below 1 raises, naming `mincnt=1` as the
> replacement the way the outlier detectors answer their removed parameter names. `1` over `None` because
> matplotlib's `None` already resolves to 1, and `None` would print as `mincnt=None` in copied GUI code.
>
> **Measured before fixing, and it refines this entry.** Two clouds, n=1000, `gridsize=10`, 11 of 116 cells
> occupied; emptiness checked against a reference `hexbin(reduce_C_function=len)` rather than assumed:
> `np.sum` drew 116 hexagons of which **105 covered empty cells (91% fabricated)**; `np.max` raised
> `ValueError: zero-size array to reduction operation maximum` and produced no plot at all; **diive's shipped
> `np.median` default drew 0 fabricated cells** — matplotlib discards the NaN — but emitted **210
> `RuntimeWarning`s**. So the default path was already rendering correctly and only the summing reducers
> fabricated. Breaking twice over: an explicit `mincnt=0` now raises, and a plot that relied on the old
> default with a summing reducer loses its invented cells. The GUI spinbox floors at 1 so it cannot request
> what the library rejects.
`core/plotting/hexbin.py:76` — matplotlib's own default is `mincnt=None` -> 1, and its docs state
that `mincnt=0` "will pass empty input to the reduction function". Since matplotlib unified the
cutoff to `len(acc) >= mincnt` (`axes/_axes.py:5329`), diive's `0` means *include cells with zero
points*, and what happens next depends entirely on the reducer — which the `__init__` docstring
advertises as "`np.mean`, `np.sum`, etc.":

| reducer | result for an empty cell |
|---|---|
| `np.sum` | `0.0` — the hexagon **is drawn and coloured as a measured zero** |
| `np.max` | `ValueError: zero-size array to reduction operation maximum` |
| `np.median` (diive default) | NaN + one `RuntimeWarning` per empty cell, dropped from the render |

**[reproduced]** On a synthetic two-cloud record with a genuinely empty region between the clusters
(`gridsize=10`, `reduce_C_function=np.sum`): **116 hexagons drawn, 99 of them holding no data at
all** — 85% of the plot fabricated. With `mincnt=1`: 17 hexagons, none empty. On the bundled
`load_exampledata_parquet()` (`Tair_f` x `VPD_f` x `NEE_CUT_REF_f`, 175 296 records) the default call
also emits **202 `RuntimeWarning`s** (`Mean of empty slice`, `invalid value encountered in scalar
divide`).

This is the L61/L63/L79 family — "the aggregator kept bins that never occurred and the consumer
rendered them" — with the twist that the fabricated cells carry a *plausible* value rather than a
misplaced one.

Suggested fix: default `mincnt: int = 1`, and say in the docstring that `0` passes empty input to the
reducer. One line, and it also removes the 202 warnings from the default plot.

**[x] L108. `HistogramPlot`'s KDE overlay is scaled by the *first* bin width**
> **Fixed 2026-08-16** (`965f425d`). The bars are raw counts, so the comparable curve value at `x` is
> `N * density(x) * (width of the bin containing x)`; the width is now looked up per bin from
> `np.diff(edges)` instead of being taken from `edges[1] - edges[0]`.
>
> Measured on edges `[0,5,8,9,10,11,12,15,20]`: the curve peaked **4.47x** above the tallest bar, now
> **1.54x**, and that residual is legitimate — it sits inside the 3-wide bin where the density rises steeply
> and is pointwise correct. The bin-averaged curve now tracks the counts (80/78, 72/66, 96/104). **Uniform
> bins are unchanged** — the plotted curve still equals the old single-width expression to 2.8e-13, verified
> independently — and no call site in `diive/`, `tests/` or `examples/` passes an edge list, so nothing
> shipped moves. Mutation-checked: restoring `bin_widths[0]` fails both non-uniform tests and correctly
> leaves the uniform test passing, since the bug is a no-op there.
`core/plotting/histogram.py:142` -> `:146` — the density is rescaled onto the counts axis as
`density * N * bin_width`, with `bin_width = self.edges[1] - self.edges[0]`. That identity holds only
for uniform bins. `n_bins` is documented as "int or list", and an explicit edge list need not be
uniform, so the curve is off by `w_i / w_0` in every bin — drawn on the same axis as the bars, where
it reads as a fit.

**[reproduced]** edges `[0, 5, 8, 9, 10, 11, 12, 15, 20]` over `normal(10, 2)`:

```
counts         : [2, 73, 74, 103, 110, 85, 49, 4]
bin_width used : 5.0        (the first bin; the narrow bins are 1.0)
max KDE y      : 561.54     vs max count: 110.0
```

The KDE tops out 5.1x above the tallest bar. Suggested fix: scale per bin from `np.diff(edges)`
interpolated at `xvals`, or refuse the overlay when the edges are non-uniform.

**[x] L109. `LongtermAnomaliesYear` discards its own `sort_index`, so an unsorted record is plotted and averaged in file order**
> **Fixed 2026-08-16** (`f580914e`). `self.series = self.series.sort_index(ascending=True)` — the result was
> being computed and discarded.
>
> Scoped precisely: this moves bar order, x-axis labels, results-frame row order and the **"last 10 years
> mean ± sd"** annotation, but **only for a record that arrives out of chronological order**. Per-year
> `anomaly` / `reference_mean` / `reference_sd` are **unaffected**, because the reference subset is selected
> by year comparison, which is order-independent. Sorted input is byte-identical. The GUI path resamples
> yearly and already arrives sorted. Mutation-checked with a seeded 31-year shuffle.
`core/plotting/bar.py:64`

```python
self.series.sort_index(ascending=True)   # return value discarded; nothing else sorts
```

pandas returns a new object. Nothing else in the class sorts, so the bars are drawn in input order
**and** `_annotate_reference` (`:75`) computes its "last 10 years mean ± sd" from `tail(10)` of the
same unsorted frame — ten arbitrary years reported as a decade.

**[reproduced]** 31-year record, identical values, shuffled index:

```
sorted   'last 10 years' -> [2011 ... 2020]   mean=9.914 sd=0.807
shuffled 'last 10 years' -> [2006, 1990, 2005, 2020, 2019, 1999, 1998, 2002, 2001, 1995]
shuffled                                      mean=9.417 sd=0.827
```

The printed period label ("2006-1995") is visibly odd, but the mean and sd are believable numbers
over the wrong decade. The GUI path is safe (`gui/tabs/seasonaltrend.py:194` resamples yearly, so it
arrives sorted); this bites library and notebook callers who build the yearly series by hand.

Suggested fix: assign the result.

**[x] L110. `LongtermAnomaliesYear` builds its working frame keyed by the caller's Series name**
> **Fixed 2026-08-16** (`f580914e`). Built on an internal `_VALUECOL = '_values'` key with the caller's name
> restored last, in a new `anomalies_df` property — the **L9 / `ScatterXY` / L68 pattern**, fourth instance,
> no new mechanism. Deliberately **not** a collision guard: the same name legitimately appearing twice is the
> case that pattern exists to support.
>
> Only bites when the caller's Series is named `reference_mean`, `reference_sd`, `anomaly`, `anomaly_above`
> or `anomaly_below`; previously the data column was overwritten *before* the subtraction, so every anomaly
> came out 0.0 or a constant. No public column name changed, so no consumer needed editing. `anomalies_df` is
> now a property returning a copy, the contract `GridAggregator.df_long` already had. Mutation-checked over
> all three colliding names.
>
> **Incidentally closes part of L120:** an unnamed Series no longer raises `KeyError: None`.
`core/plotting/bar.py:94-104` — the L9 / `ScatterXY` family. `_calc_reference` does
`pd.DataFrame(self.series)` (column = the caller's name) and then adds `reference_mean`,
`reference_sd` and `anomaly` beside it. A collision overwrites the data column *before* the anomaly
is computed.

**[reproduced]** correct anomalies are `[-0.5, 0.5, 1.5, 2.5]`:

```
series named 'reference_mean' -> anomaly = [0.0, 0.0, 0.0, 0.0]
series named 'reference_sd'   -> anomaly = [-9.793, -9.793, -9.793, -9.793]
```

Low likelihood (a variable named `reference_mean` is unusual), but the established internal-key fix
(`_values`) is cheap and also closes L120.

## S2 — silently does nothing / silently loses data

**[x] L151. `ShiftedDistributionPlot` drops NaNs with no report**
> **Fixed 2026-08-17.** Each period's `dropna()` runs through a new `_period_values()`, which keeps
> the counts as public attributes (`n_ref_records`/`n_ref_used`/`n_ref_missing` and the `n_comp_*`
> trio) and emits an unconditional `warn()` naming records held, records missing, the percentage and
> the number the density was actually built from; the reference period's message adds that its mean
> and sd set the zone breakpoints. Not gated on the new `verbose` flag, same as the wind rose's
> out-of-range warning (L132) and for the same reason: the flag switches the report on, losing
> records is something every caller must see. `verbose=True` prints a `report()` Rich table (records
> / used / missing / used % / mean / sd per period, plus the breakpoints) — seven columns, because a
> nine-column version truncated the row labels to `Refer…` on an 80-column console.
>
> The sample size also went **onto the figure**, which is what the finding was really about: both
> legend labels now end in `n = 23285 of 70128` when records were dropped, `n = 70128` when none
> were. A caller-supplied `ref_label`/`comp_label` gets it appended too — renaming the periods must
> not be a way to take the count off the plot. An empty period keeps its existing `: no data` label,
> which already states n = 0. The KDE/zone code (L118/L129/L130/L135/L146) is untouched.
>
> **Measured** on the bundled CH-DAV record, reference 2013-2016 vs comparison 2019-2022 (70 128
> records each): `NEE_CUT_REF_orig` fits its reference density on 23 285 records (66.8% missing),
> `LE_orig` on 47 454 (32.3%), `LW_IN` on 49 305 (29.7%), `Tair_f` on all 70 128 — and before the fix
> all four produced the same-looking figure and the same-looking legend. Measured NEE against its
> gap-filled counterpart over the identical period: mean -4.080 vs -0.684, sd 6.496 vs 5.355,
> breakpoints `[-23.57, -10.58, 2.42, 15.41]` vs `[-16.75, -6.04, 4.67, 15.38]` — the -3 sd cut 6.82
> µmol lower, the ±1 sd band 12.99 wide instead of 10.71.
>
> **One correction to the entry's diagnosis: "95% gaps" is the wrong axis to worry along.** Thinning
> the `LW_IN` reference at random from 49 305 records to 2 504 moves the breakpoints by only
> 0.27-1.98 W m-2 — a 5%-complete but *randomly* sampled reference gives essentially the right zones.
> What distorts them is loss that is not missing at random, which is the normal case for a measured
> flux: NEE's 66.8% is nighttime- and u\*-selected, and it moves the zones far more than LW_IN's 95%
> random thinning does. The invisibility was the real defect either way, since nothing on the figure
> distinguished the two situations.
>
> Tests: `TestMissingValueAccounting` (12 tests) plus updated legend expectations in
> `TestOrdinaryComparisonUnchanged`. Reverting the source fails 12 of them; three further tests in the
> class are guards that pass either way by construction (a complete record must warn about nothing,
> the report must stay off by default, an empty period must keep `: no data`). No GUI or codegen
> change needed — the GUI passes no `verbose`, so the warning reaches the Log tab through the console
> tee, and `shifted_distribution_to_code` stays as it is, matching `windrose_to_code`.
`core/plotting/shifted_distribution.py:71-72` — spun out of L118, whose crash half is fixed. Each
period is `dropna()`ed and the count is never surfaced, so a reference period that is 95% gaps
produces a KDE from 5% of the records that is visually indistinguishable from a complete one — and
the zone breakpoints derived from its mean and sd inherit that. Nothing in the plot states the sample
size. Needs a verbosity channel the class does not currently have, which is why it was not folded
into L118.

**[x] L111. `WaterfallPlot` turns a fully missing period into a 0.0 contribution bar under the default `agg='sum'`**
> **Fixed 2026-08-16.** Mask on the record count instead of trusting the trailing `dropna()`:
> `resampler.agg(agg).where(resampler.count() > 0).dropna()`. Chosen over `min_count=1` because `agg`
> is a free-form string — a hardcoded "sum-like" name list would need keeping in sync, and measurement
> showed it would have missed two cases.
>
> **This entry undercounts the affected aggregations.** Measured on the same 429 empty groups: `sum` -> 0.0,
> `count` -> 0 and `prod` -> 1.0 all survive `dropna()`; `mean`, `median`, `min`, `max`, `std`, `var`,
> `first`, `last` return NaN and were already dropped. So three aggregations fabricated bars, not one.
>
> Only periods holding **zero** measurements move: on CH-DAV `LW_IN` all seven aggregations now return
> **3223** bars (was 3652 for `sum`/`count`/`prod`). The 3223 retained values are element-wise identical
> to the pre-fix subset, and the final running total is bit-identical (`43153901.57400006`, diff exactly
> 0.0) — adding 0 was already a no-op for the total, the defect was purely visual. A gap-free series and
> a partly covered period are unchanged (max abs diff 0.0); `resample=None` untouched. Mutation-checked:
> 5 of 9 new tests fail with the old line restored.
`core/plotting/waterfall.py:66` — `series.dropna()` then `.resample(...).agg(agg).dropna()`. Pandas'
`sum` over an empty group returns `0.0` (`min_count=0`), not NaN, so the trailing `dropna()` cannot
remove it. A period with **no measurements at all** is drawn as a zero-height bar with a flat
connector — visually identical to a period whose fluxes genuinely balanced. The running total is
unaffected (adding 0 == skipping), so nothing warns.

**[reproduced]** on bundled CH-DAV `LW_IN`, 2013-2022, with exactly the call the GUI Overview
waterfall panel makes (`resample="D", agg="sum"`):

```
bars drawn: 3652   bars for days with NO data: 429   of those drawn as exactly 0.0: 429
```

`agg='mean'` returns NaN for the same group and drops the period (30 bars vs 27 on a synthetic
3-day outage), so the two aggregations disagree about what the plot even contains. Compounded by
L134: those 429 fabricated bars are painted in the "release" colour.

Suggested fix: `min_count=1` for sum-like aggregations, or mask periods whose `count()` is 0 before
aggregating, so an empty period is NaN for every `agg`.

**[x] L112. `TimeSeries` colour-by renders *measured* data fully transparent wherever the colour series has a gap**
> **Fixed 2026-08-16.** `cmap.copy()` + `set_bad('#90A4AE')` (blue-grey 300, the house 300-level for lines) so a
> missing colour value paints a visible neutral instead of `(0, 0, 0, 0)`.
>
> Chosen over the entry's other suggestion — extending `keep` to drop those segments — because dropping removes
> the measured record from the plot entirely, which is the same defect in a different colour, and because a broken
> line is this module's own established signal for *missing data* (that is what `keep` is for). A neutral grey
> keeps "measured but uncoloured" distinct from both a value on the scale and a gap.
>
> **The entry names the mechanism but misses half of its reach.** Measured on the resolved RGBA after
> `fig.canvas.draw()`: **81 of 199 segments** *and* **80 of 200 markers** were exactly transparent — the entry
> does not mention the markers. They were *exactly* transparent rather than merely faint because an all-zero bad
> colour makes `Colormap.__call__` discard the collection alpha outright
> (`if (lut[-1] == 0).all(): rgba[mask_bad] = (0,0,0,0)`), so `lc.set_alpha(0.95)` could not rescue them. Measured
> records touched by a visible segment went 120/200 -> 200/200.
>
> Moves only segments and markers whose colour value is NaN. A colour series without NaNs is bit-identical
> (segments, colour array, resolved RGBA, x/y limits, colorbar count — `array_equal` True, max abs diff 0.0),
> checked against `git show HEAD` across default, `marker=True, cmap='plasma'`, and explicit
> `color_vmin`/`color_vmax`. Mutation-checked; one mutation (`set_bad` without `.copy()`) initially passed because
> `colormaps[name]` already returns a copy, so the test was rewritten to pass a `Colormap` **instance**, which is
> the only path `.copy()` actually protects.
`core/plotting/timeseries.py:315-317`

```python
seg_c = (color_vals[:-1] + color_vals[1:]) / 2.0
keep = ~(np.isnan(y[:-1]) | np.isnan(y[1:]))   # gaps in y only, never in the colour
```

A gap in the colour driver leaves `seg_c` NaN, which maps to the colormap's "bad" colour — whose
matplotlib default is `(0, 0, 0, 0)`, fully transparent. Measured records vanish, and the result is
indistinguishable from a data gap.

**[reproduced]** complete `FC`, gappy colour driver: **80 of 200 measured records drawn fully
transparent**; the plain path draws all 200. GUI-reachable — the Time-series plot tab passes any
picked variable straight through (`gui/tabs/plotting.py:1206-1215`), and meteo drivers routinely
have gaps.

Suggested fix: extend `keep` to cover `isnan(seg_c)` and draw those segments in a neutral grey, or
`cmap.copy().set_bad(<visible grey>)` — anything that stops "measured but uncoloured" from reading as
"missing".

**[x] L113. Colour-by silently degrades to a plain line when the colour series does not align**
> **Fixed 2026-08-16.** `warn()` in the fallback branch naming the surviving record count, the likely cause
> (TIMESTAMP_END vs MIDDLE, or a differently resampled driver), and the exact arguments it turns into no-ops.
> Both docstring claims corrected: `__init__`'s `color_series` and `plot()`'s "`color` is ignored when a
> `color_series` was given" now state the fallback.
>
> Entry confirmed verbatim: zero shared timestamps gave 0 `LineCollection`s, 1 figure axes (no colorbar), plain
> fallback, no output — and the scalar `color` *was* applied, so the docstring was false exactly there.
>
> Fires only when alignment leaves fewer than two finite colour values. A **partial** overlap already took the
> coloured branch before the fix and still does, silently — verified by a deliberate over-broad mutation (warn
> whenever any colour value is missing), which failed the partial-overlap test and proved the warning does not
> spam an ordinary gappy driver. Text is ASCII-only for cp1252 stdout. `TimeSeries` carries no `verbose`, so
> `warn()` resolves to the module default, matching the existing `heatmap_base.py:488` call.
`core/plotting/timeseries.py:82-84` and `:405` — `color_series.reindex(self.series.index)` yields
all-NaN when the indices differ (TIMESTAMP_END vs MIDDLE, or a differently-resampled driver). The
guard at `:405` then takes the plain-line branch with no warning, so `cmap`, `show_colorbar` and
`color_label` all become no-ops.

**[reproduced]** zero index overlap: `0` `LineCollection`s drawn, `0` colorbar axes, plain fallback
taken. The fallback is described only in a code comment, and the `plot()` docstring's claim that the
scalar `color` "is ignored when a `color_series` was given" is false in exactly this branch.

Suggested fix: `warn()` on the fallback naming zero-overlap as the likely cause, and correct the
docstring.

**[x] L114. `LongtermAnomaliesYear` draws missing years as adjacent bars while the title asserts the full span**
> **Fixed 2026-08-16.** `self.series.reindex(range(first_year, last_year + 1))` in `__init__`, after the L109
> `sort_index` and before `_calc_reference`. Fifth instance of the contiguity family and the **same local
> reindex-onto-the-full-lattice fix** L61, L63 and L79 each used — no helper extracted, because the three prior
> sites differ in what the lattice is (month columns, X/Y bins, years) and a two-line reindex does not carry an
> abstraction.
>
> Entry accurate, reproduced verbatim (1950-2021, 1980-1991 absent): 60 rows / 120 patches -> 72 / 144, x labels
> around the gap go `'1976','1978','1992'` -> `'1978','1980'...'1990','1992'`, the 1979->1992 centre distance goes
> from one bar width to thirteen, xlim `(-1, 60)` -> `(-1, 72)`.
>
> Moves only a record skipping at least one calendar year between its first and last. Reference mean and sd are
> **identical** (`8.295044236242315 / 0.3174063843351433`) — `mean()`/`std()` skip NaN, so injected years cannot
> shift them — and per-year `TA`/`reference_mean`/`reference_sd`/`anomaly` on the 60 measured years are max abs
> diff 0.0. A gapless record is bit-identical (`anomalies_df.equals` True). One semantic change beyond the plot:
> the "last 10 years" annotation now covers the last 10 **calendar** years rather than the last 10 *measured*
> years, which it had been mislabelling with their wider span (`12.50±3.03sd (2008-2020)`). Mutation-checked, 4 of
> 5 new tests fail with the reindex removed.
>
> **Two follow-ups, reported not acted on.** (1) The GUI `dropna()` at `gui/tabs/seasonaltrend.py:196` is now
> harmless — the library restores the holes itself. It is redundant (`resample("YE")` already emits every calendar
> year), worth deleting for clarity, not a defect. (2) An **empty** series now raises `ValueError: cannot convert
> float NaN to integer` in `__init__` where it previously raised `IndexError` later in `plot()`. The class has
> never supported an empty series and the GUI guards `self._yearly.empty` before constructing, so nothing
> reachable regresses; no guard added, per "no error handling for impossible scenarios".
`core/plotting/bar.py:147-160`, title at `:163` — `plot.bar` is categorical, so a year absent from
the index consumes zero axis width. Fourth member of the L61/L63/L79 family, and GUI-reachable:
`gui/tabs/seasonaltrend.py:196` calls `yearly.dropna()`, which *removes* empty years rather than
keeping them as NaN rows.

**[reproduced]** 1950-2021 with 1980-1991 absent:

```
n years present : 60
title           : TA anomaly per year (1950-2021)
visible x labels: ['1950','1952', ... ,'1976','1978','1992','1994', ... ,'2020']
```

The 12-year outage is a single bar-width jump between two evenly spaced ticks, and
`locator_params(nbins=50)` thins the labels so 1979-1991 carry no tick at all.

Suggested fix: reindex onto `range(first, last + 1)` before plotting so NaN bars leave visible holes,
or use `ax.bar(x=years, ...)` on a numeric axis.

## S3 — crash on legitimate input

**[x] L148. `HistogramPlot.__init__` raises `IndexError` on an empty series**
> **Fixed 2026-08-17.** `histogram.py:71-76` — `first_date`/`last_date` fall back to `None` on an
> empty index instead of indexing it. **Two corrections to this entry.** The raising line is `:71`,
> not `:62` — it moved when the `s`-deprecation block landed above it. And `showplot` is a
> **constructor** argument of the detector, not a `run()` one (the same correction L115 records), so
> the repro is `dv.outliers.AbsoluteLimits(constant_5_series, minval=100, maxval=200,
> showplot=True).run()`, raising at `flagbase.py:257` -> `histogram.py:71`.
>
> `first_date`/`last_date` feed exactly one thing — the default title
> `"{name} (between {first} and {last})"`, passed to `FormatStyle.apply` at the two exits of `plot`.
> So the fix is the guard plus a `_default_title()` helper (`:105`) that both exits now call: an
> empty series titles the panel `X (no records)` rather than `X (between None and None)`, which
> would read like a real date span. Nothing else in the class reads either attribute.
>
> It composes with L116 rather than duplicating it: `plot`'s `dropna().empty` branch is True for an
> empty series, so the empty case takes the existing "no data" axes and never reaches
> `_trimmed_edges` (L121), the info box (L131) or the z-score gate (L115). Of `flagbase.py`'s eight
> construction sites only `defaultplot`'s `self.series[ok]` can be empty-indexed; the six in
> `plot_outlier_daytime_nighttime` slice columns of a full-index frame, so they are
> all-NaN-but-non-empty — L116's case, already covered.
>
> Non-empty output is unmoved: counts, every bin edge, xlim/ylim, title, labels, every axes text,
> every bar's (x, width, height), every line's full x/y data, axes count and the twiny axis's
> label/ticks/tick-labels, dumped at full `repr()` precision over four configurations (default,
> `ignore_fringe_bins=[1,1]`, KDE+mean+median, `method='uniform'`) plus the all-NaN and constant
> series — byte-identical before and after (19 556 bytes). Three tests added to
> `tests/test_histogram.py` (direct empty construction, its title, and the end-to-end detector path
> asserting exactly one "no data" panel on `detector.fig`), plus a title assertion on the existing
> non-empty control; all three fail with the original `IndexError` when the guard is reverted.
> `tests/test_histogram.py` 24 passed / 11 subtests, `test_outlierdetection.py` + `test_plots.py`
> 68 passed / 15 subtests.
`core/plotting/histogram.py:62` — `self.first_date = series.index[0]`:
`IndexError: index 0 is out of bounds for axis 0 with size 0`. Found while fixing L115/L116 and left
open because it needs a guard in `__init__`, where those two are both in `plot`.

**[reproduced]** end to end through the detectors' own diagnostic, the same path L115 names — a
detector that rejects *every* record hands `plot` an empty retained subset:

```python
dv.outliers.AbsoluteLimits(constant_5_series, minval=100, maxval=200, showplot=True).run()
```

L116's `dropna().empty` guard in `plot` cannot help: the object never gets that far.

**[x] L115. `HistogramPlot.plot` raises on a constant series, inside the outlier detectors' own diagnostic plot**
> **Fixed 2026-08-17.** The overlay is gated on `show_zscores and np.isfinite(zscores).any()`. Only the
> twiny overlay disappears — the histogram of a constant series is still worth showing, so the bars,
> counts, peak highlight and info box are untouched.
>
> **Three corrections to this entry.** The raising line is **183**, not 177 (177 is `self.ax.twiny()`).
> It dies on the **retained (`ok`) subset** at `flagbase.py:248`, the second of the two histograms, not
> the raw one. And the trigger is zero spread, not "constant": a **single record** and **two equal
> records** raise identically, since `np.std` is 0 for all three. `showplot` is a *constructor*
> argument, which the entry's `run(showplot=True)` snippet gets wrong.
>
> Moves only a series whose z-scores are all non-finite. An ordinary series is byte-identical across
> three configurations (default, `show_zscores=False`, KDE+mean+median): counts, edges, per-bar
> geometry and facecolour, text, line ydata, xlim, xticks, twiny presence and all seven z-score
> vlines. Mutation-checked with two reverts and two deliberately over-broad guards.
`core/plotting/histogram.py:177` — `zscore()` divides by `np.std`, which is 0 for a constant series,
so every z-score is NaN and `int(math.floor(zscores.min()))` fails. `show_zscores` defaults to
**True**, and `core/base/flagbase.py:243,248` draws `HistogramPlot(...)` on both the raw series and
the retained (`ok`) subset.

**[reproduced]** `dv.outliers.AbsoluteLimits(...).run(showplot=True)` on a constant 5.0 series with
three spikes:

```
File ".../histogram.py", line 177, in plot
    for z in range(int(math.floor(zscores.min())), int(math.ceil(zscores.max()))):
ValueError: cannot convert float NaN to integer
```

So any detector run with `showplot=True` on a variable whose retained subset is constant dies inside
its own diagnostic. Suggested fix: skip the z-score overlay when `zscores` holds no finite value.

**[x] L116. `HistogramPlot.plot` raises on an all-NaN column**
> **Fixed 2026-08-17.** L69's precedent: an early-out drawing `"{name}: no data"` on a titled axes.
> Confirmed independent of `show_zscores`, so it is genuinely the `ax.hist` range autodetection.
> `hist.counts`/`hist.edges` stay `None` for that case. Ordinary series byte-identical (see L115).
`core/plotting/histogram.py:118` — the closed L69 family. `ax.hist` autodetects the range:
`ValueError: autodetected range of [nan, nan] is not finite`. Reached through the same `flagbase`
path and through the GUI Overview histogram panel (which catches it and prints "Cannot plot").
Suggested fix: early-out with an empty-axes message, as L69 did.

**[x] L117. `WaterfallPlot.plot` raises `IndexError` on an all-NaN column**
> **Fixed 2026-08-17.** L69's precedent again: a centred `"{varname}: no data"` on a tick-free axes,
> returning before the chrome. The guard returns early rather than only skipping the end marker because
> the empty case hits a **second** crash immediately after — `_apply_format`'s automatic title reads
> `contributions.index.min().date()` on the now-empty index. The entry does not mention that.
>
> All four empty-after-`dropna()` paths land on the same line: all-NaN, all-NaN with `resample=None`,
> an empty series, and an unnamed all-NaN series (which gets `"No data"`, since `"None: no data"` reads
> like a variable called None). There is **no separate "all-NaN after resampling" case** — L111's count
> mask already collapses it into the all-NaN case. Single-record and one-valid-record inputs never
> raised. Ordinary gappy series bit-identical, max abs diff 0.0 across bars, connectors, marker,
> annotation and limits. Mutation-checked three ways, including a guard forced always-on.
`core/plotting/waterfall.py:164` — `dropna()` empties the series, `__init__` still succeeds, and
`plot` indexes `self.cumulative.index[-1]`: `IndexError: index -1 is out of bounds for axis 0 with
size 0`. Same L69 family. Suggested fix: guard on `self.cumulative.empty`.

**[x] L118. `ShiftedDistributionPlot.__init__` dies with an opaque error on an empty, all-NaN, single-record or constant period**
> **Fixed 2026-08-17.** `__init__` confirmed as the raising method for all four (the object never gets
> built), but **the four cases collapse to two conditions**, and the entry's split is wrong about which:
> `self._ref_data` is an ndarray, so `.std()` is `ddof=0` and is `0.0` for a **single record** exactly as
> for a constant period. Single-record is not a third case — it is zero spread. The real split is
> `n == 0` versus `n >= 1 and std == 0`, and each gets a different answer:
>
> - **Zero spread (constant, or single record) draws the spike.** The distribution is real, so treating
>   it as "no data" would be wrong. When Silverman returns `bw <= 0`, fall back to
>   `(x[-1] - x[0]) / 200`. Measured on a constant comparison period of 5.0 over a 26.48-unit grid:
>   peak at **x = 4.988** (within one 0.0265 grid cell of the true value), **integral 1.0000000** — a
>   genuine normalised density, not a stub — **FWHM 1.1% of the plotted range**, 94% of the mass inside
>   ±1%. Zone breakpoints for a constant reference correctly collapse onto the single value.
> - **No records (empty or all-NaN) draws nothing and says so.** L69's precedent: `_fit_kde` returns
>   `None` and `plot` labels that period `"Reference (…): no data"` in the legend, one entry per period.
>   An empty *reference* also leaves the breakpoints NaN, so the breakpoint lines and five zone labels
>   are skipped rather than drawn at NaN, and the comparison is filled unzoned in the neutral colour —
>   without which it survives only as an alpha-0.4 hairline.
>
> **Three cases the entry does not list**, all measured: a constant *comparison* period (it names only a
> constant reference); a single-record *reference* period; and **both periods empty**, which fails
> *earlier and differently* — `ValueError: zero-size array to reduction operation minimum which has no
> identity` at `:88`, before `_fit_kde` is reached, so a bandwidth-only guard would not have covered it.
> That case now states `"No data in reference or comparison period"` on a tick-free axes. The empty and
> all-NaN paths also emitted four numpy `RuntimeWarning`s on the way to the exception; those are gone.
>
> A valid two-period comparison is unchanged: max abs diff **0.0** on the grid, both KDE curves, the four
> breakpoints, all 4016 line coordinates, the five zone-label positions and both axis limits, with
> identical artist counts, legend text and title. Six mutations, each biting only its intended tests —
> one (M6) exists solely to prove the unchanged-path test is not vacuous, recomputing the pre-fix
> Silverman grid inline and asserting exact array equality.
>
> **Not addressed:** this entry's trailing sub-finding, that NaNs are dropped at `:71-72` with no report
> so a 95%-gappy reference yields a confident-looking KDE. It needs a verbosity channel the class does
> not have, and is not a crash. Filed separately as **L151**.
`core/plotting/shifted_distribution.py:94` — Silverman's
`bw = 1.06 * data.std() * len(data) ** (-0.2)` has no guard.

**[reproduced]**, all four ordinary user paths:

```
empty comp period        : ZeroDivisionError: 0.0 cannot be raised to a negative power
all-NaN ref period       : ZeroDivisionError: 0.0 cannot be raised to a negative power
constant ref period      : InvalidParameterError: 'bandwidth' ... Got np.float64(0.0)
single-record comp period: InvalidParameterError: 'bandwidth' ... Got np.float64(0.0)
```

A mistyped period, a variable that starts mid-record, or a genuinely constant period (precipitation
in a dry reference decade, snow depth, a flag) all land here. The GUI paints the raw message on the
canvas (`gui/tabs/plotting.py:882`), so the user sees *"Cannot plot 'TA': 0.0 cannot be raised to a
negative power"*.

Suggested fix: validate both periods in `__init__` and raise a named error ("reference period
1990-2000 contains 0 non-missing records / has zero variance"). Related, same file: NaNs are dropped
at `:71-72` with no report, so a 95%-gappy reference period yields a confident-looking KDE from 5% of
the records.

**[x] L119. `TimeSeries.plot_interactive()` raises on an unnamed Series, which `plot()` handles fine**
> **Fixed 2026-08-17.** One module-level `_display_name(series)` helper returning `str(series.name)` or
> `'value'`, substituted at every name-derived label site in the two bokeh methods. `plot()` untouched.
>
> **The entry's "both siblings succeed" claim is true but flattering.** On the same unnamed input
> `plot()` is genuinely clean (blank title and label), but `plot_rangetool()` renders the literal string
> **`None`** as its plot title, from `title=f"{self.series.name}"`. So it was one crash plus one silent
> cosmetic defect, not one crash and two clean siblings. **Six more sites** carry the same missing-`None`
> handling — titles, y-axis labels, and `output_file`'s filename (`None_interactive.html`) — in both
> bokeh methods; only the legend was fatal, the rest degraded silently. All are in this fix.
> `p.xaxis.axis_label = self.series.index.name` is deliberately left alone: `None` there correctly means
> an unnamed index.
>
> The fallback is `'value'` because both methods already name the bokeh data column `df['value']` — there
> was no existing convention to match, since `plot()` uses no fallback and `plot_rangetool()`'s was the
> bug. Nothing moves for a named Series: the full bokeh document serialised under `HEAD` and after is
> byte-identical for both methods (10728 and 12637 chars). Three mutations, all nine new tests made to
> fail; assertions read the real bokeh objects (`legend.items[i].label.value`, `fig.title.text`,
> `curstate().file`), never absence of an exception. Line reference in this entry (`:156`) predates
> commit `4c97f48d`; the call is at `:164`.
`core/plotting/timeseries.py:156` — `legend_label=self.series.name` is `None`, which bokeh rejects
(`ValueError: legend_label value must be a string`). `plot()` and `plot_rangetool()` both succeed on
the same input, so the inconsistency sits inside one class. Suggested fix:
`str(self.series.name or "value")`.

**[x] L120. `LongtermAnomaliesYear` raises `KeyError: None` on an unnamed Series**
> **Partly closed 2026-08-16 by L110's fix** (`f580914e`): an unnamed Series no longer raises
> `KeyError: None`, because the working frame is keyed internally rather than by `series.name`. The
> other two cases in this entry are untouched — an empty series still raises `IndexError`, and a
> reference period outside the record still annotates `nan±nan`.
>
> **Closed 2026-08-17.** Both remaining cases now raise a `ValueError` naming the class and the input.
> **Two of this entry's three cases were stale by the time they were fixed**, in opposite directions:
>
> - *Unnamed Series* — genuinely closed, re-verified. (Cosmetic leftover, not a defect: `anomalies_df`'s
>   data column comes back labelled `NaN`, because the caller's name *is* `None`.)
> - *Empty series* — the entry says `IndexError` at `:83` in `plot()`. **L114's reindex moved it a day
>   earlier**, to `ValueError: cannot convert float NaN to integer` in `__init__`. Fixed as a **named
>   error only, not a recovery path**: the old message named `int(self.data_first_year)`, an internal
>   detail introduced the previous day, so what a caller saw was unstable across two commits. It is one
>   condition and no control flow, and it is user-visible — `gui/tabs/seasonaltrend.py:276` renders
>   `f"Cannot plot:\n{err}"` onto the canvas, so the message *is* the UI.
> - *Reference period outside the record* — reproduced, and **worse than this entry states**. It is not
>   just an odd annotation: `reference_mean` is NaN, so **every** anomaly is NaN and all 42 bars are
>   flat. An empty chart under a title asserting the record's full span.
>
> **Two cases the entry misses**, both measured: an **all-NaN but non-empty** series produces the same
> blank chart and passes the GUI's `self._yearly.empty` guard; and a reference period landing **wholly
> inside an outage** does too — which is the *GUI-reachable* one, since the reference spin boxes are
> clamped to `[record.min, record.max]` (`seasonaltrend.py:202-205`). A reversed period (`start > end`)
> is also reachable. Hence `ref_subset.dropna().empty` rather than `len(...) == 0`: after L114's reindex
> a window inside an outage has rows, all NaN.
>
> A *partial* overlap still plots, over the overlapping years only. Five scenarios fingerprinted before
> and after — `anomalies_df`, patch heights and positions, both annotation strings, title, ylabel, xlim,
> tick count — every field identical, max abs diff 0.0. Composes with the L109 sort, the L110
> `_VALUECOL` key and the L114 reindex, none of which are touched. Mutation-checked; two of the six tests
> are labelled no-regression guards rather than claimed as coverage.
>
> **Spun out:** the partial-overlap annotation prints the *nominal* span, not the years behind the
> number — filed as **L149**.

`core/plotting/bar.py:101` — same root cause as L110; the internal-key fix closes both. Two
neighbours in the same family: an *empty* series gives `IndexError: index 0 is out of bounds` at
`:83` (`last10.index[0]`), and a reference period outside the record annotates
`"reference period mean: nan±nansd"` rather than raising.

## S4 — contract mismatch

**[x] L149. `LongtermAnomaliesYear`'s reference "N years" is a label, not a count**
> **Fixed 2026-08-17.** `self._ref_n_years = int(ref_subset.count())`. `count()` not `len()`: after L114's
> reindex an outage inside the window is rows, all NaN.
>
> Entry correct as filed, confirmed on four cases. Wrong exactly when the window is not fully measured —
> partial overlap (11 printed, 6 measured) or an outage inside it (11 printed, 8 measured); a gapless
> window and a single-year window already printed the truth.
>
> **Printed the measured count rather than the entry's "both" option**, because `end - start + 1` is fully
> derivable from the span printed immediately beside it: `(1995-2005, 11 years)` states one fact twice.
> Replacing the number makes the line carry two independent facts — which window, and how many years are
> behind the statistic — at the same length, and stays byte-identical whenever they coincide.
>
> **The sibling "last 10 years" annotation has a neighbouring defect, fixed with it.** On a record shorter
> than ten calendar years it printed `last 10 years mean: 2.20±1.92sd (2016-2020)` — the label asserts ten,
> the span beside it says five, and the figure contradicts itself with no outside knowledge needed. Now
> `len(last10)`, byte-identical for any record of ≥10 years. Its *outage-in-the-tail* case is deliberately
> **not** changed: both halves name the window, which after L114 really is those ten calendar years, and
> NaN-skipping is the class's convention throughout (`reference_mean` does the same) — no count is claimed,
> so none is misstated. `tests/test_plots.py` asserts `"(2011-2020)"` verbatim, which is a signal that the
> parenthesis is an established contract.
>
> Nine scenarios fingerprinted: exactly three annotation strings move, each one a case where the old text
> was false; the other six and every other rendered field are bit-identical, max abs diff 0.0. Four
> mutations, two of them deliberately over-broad — including the "N requested, M measured" variant that was
> rejected — both of which failed the no-regression guards, so those guards are not vacuous.
>
> Pre-existing, left alone: the `1 years` grammar, and `±nansd` when N=1 (`std()` is ddof=1).
`core/plotting/bar.py:141` — `ref_n_years = end - start + 1` is the *nominal* span of the requested
period, never the number of measured years the mean and sd were actually computed over. Spun out of
L120, where a partial overlap was measured as behaving correctly in every respect but this.

**[reproduced]** record 2000-2020, reference period 1995-2005 — 6 overlapping years:

```
reference period mean: <computed over 6 years>  (1995-2005, 11 years)
```

The number is right and its stated provenance is wrong, which is the worse half. It also mislabels
any reference window containing an outage, which after L114's reindex is a window with NaN rows.
Suggested fix: count `ref_subset.dropna()`, or print both ("11 years requested, 6 measured").

**[x] L121. `ignore_fringe_bins` is accepted, documented and stored by `HistogramPlot`, and nothing applies it**
> **Fixed 2026-08-17 by implementing it**, the L62/L91 direction — and here it is not a guess, because
> `analysis/histogram.py:107` carries the reference semantics one module away: bin the full series on the
> full grid, then drop the first `i` and last `j` bins (`counts[i:len(counts)-j]`; the `len()`-based stop
> matters, `j == 0` must trim nothing).
>
> Entry confirmed: `False` and `[1, 1]` returned identical counts, edges and bar counts. The fix re-bins on
> the trimmed edge array rather than slicing counts afterwards, so it stays a single `ax.hist` call — that
> call is what draws the bars, the bar labels and the peak highlight. Verified equal to `analysis.Histogram`
> for trims `[1,1]`, `[2,0]`, `[0,3]`, `[3,4]`, with surviving bars keeping their original geometry.
> Trimming every bin now raises naming the parameter, instead of matplotlib's `attempt to get argmax of an
> empty sequence`. The info box states the trim — otherwise it asserts `n_bins: 10` above 8 bars.
>
> Moves only a call passing a truthy `ignore_fringe_bins`. Every caller in diive, the examples and the GUI
> passes `False` or nothing, so all are unchanged to the last float (8 fingerprint cases, max abs diff 0.0).
> Mutation-checked, including an over-broad mutation flipping the default, which also broke a pre-existing
> test.
>
> **Reported, not acted on:** the parameter now does something but is unreachable from the GUI and absent
> from `histogram_to_code` — a candidate for both, and the timelag tab already exposes the same idea as two
> spinboxes (`gui/tabs/timelag.py:249`). Also `histogram.py:214`'s
> `info_txt += f"…" if self.method == 'n_bins' else info_txt` re-appends the whole accumulated string in the
> `else` branch (dead today, `method` is always `'n_bins'`; same shape two lines down). And with a trim
> active the KDE is scaled by `counts.sum()` while `gaussian_kde` is fitted on all records, so the curve
> sits low by `N_kept / N_all` — the same convention that already applies when an explicit edge list clips
> data, so no new behaviour class.
`core/plotting/histogram.py:36`, `:45`, `:61` — the L62/L91 defect exactly. The name is not
speculative: `analysis/histogram.py:107` carries a working `_ignore_fringe_bins`, so the plotting
class looks like it inherited the parameter and lost the behaviour. **[reproduced]** counts with
`False` and with `[1, 1]` are identical; the identifier occurs 4 times in the module, never in a
computation.

**[x] L122. `minticks` / `maxticks` are accepted, documented and forwarded by `hexbin.py`, and nothing applies them**
> **Fixed 2026-08-17 by implementing them**, the L91 direction: a per-axis
> `MaxNLocator(nbins=maxticks-1, min_n_ticks=minticks, steps=[1,2,2.5,5,10])` installed after `format()`,
> and only when one of the two is set. Defaults moved `3`/`10` -> `None`, which is a documented-default
> change and not a behaviour change, since 3 and 10 never did anything.
>
> **Stronger than the entry:** not only do `maxticks=3` and `maxticks=30` agree, `minticks=20, maxticks=3`
> also yields the same seven ticks. Inert in both directions.
>
> Nothing moves unless you pass one of them (`maxticks=3` -> 2 visible x-ticks, `=30` -> 21, `minticks=8`
> -> at least 8). `heatmap_base.py` needed no change; its own handling is correct for the date-axis
> heatmaps that actually reach `nice_date_ticks`.
`core/plotting/hexbin.py:268-269`, `:299-300`, `:360-361` — sibling of the already-fixed L91 in the
same file. `HeatmapBase.plot` only *stores* them; the sole consumer of `self.minticks` in the whole
plotting package is `heatmap_datetime.py:308,314` (`nice_date_ticks`), which hexbin never reaches —
its axes are not date axes. **[reproduced]** `maxticks=3` and `maxticks=30` give identical ticks.

**[x] L123. `color_bad` is accepted, documented and forwarded by `hexbin.py`, and nothing applies it**
> **Closed 2026-08-17 as a docstring fix — the entry's diagnosis is wrong, and that changes the direction.**
> It is right that nothing applies it, but it implies applying it would work (the L91 shape). It would not:
> `ax.hexbin` computes `good_idxs = ~np.isnan(accum)` and **removes** those hexagons
> (`matplotlib/axes/_axes.py`, mpl 3.10.9). Measured on data whose whole corner has NaN `z`: **45 hexagons
> drawn, 0 NaN**, and still 0 NaN after applying `cmap.set_bad('red')` by hand. A hexbin has no bad cells
> for `color_bad` to paint. It is **inapplicable, not unapplied**.
>
> So implementing is impossible and removal is blocked: `codegen.py:306` and `gui/tabs/plotting.py:917`
> both pass `color_bad=`. The docstring now states it is ignored and names the matplotlib mechanism, which
> also propagates to the GUI tooltip via `param_docs`. Nothing moves at runtime.
>
> **The mutation that mattered was the one that did *not* fail.** Handing `ax.hexbin` a masked `C` — the
> plausible "make `color_bad` work" edit — left all 52 tests passing, which is the evidence for this
> direction rather than L91's.
>
> **Reported, not acted on:** the GUI still builds a "Missing color" combo on the hexbin panel
> (`gui/widgets/plot_settings.py:716-720`, emitted at `:1690`) and both the GUI and codegen pass the dead
> keyword. The honest fix drops the widget and the two pass-throughs, which would then let `color_bad` leave
> the hexbin signature — a coordinated GUI + codegen + library change.
`core/plotting/hexbin.py:270`, `:301`, `:362` — third sibling in the same file. `color_bad` takes
effect only through `HeatmapBase.set_cmap`, called from `plot_pcolormesh`; hexbin renders via
`ax.hexbin` and calls neither. **[reproduced]** stored value `grey`, colormap bad colour actually
used `[0, 0, 0, 0]`.

**[x] L124. Hexbin's auto `cb_extend` is derived from the raw `z` range while the colorbar maps the aggregate**
> **Fixed 2026-08-17.** The raw-`z` block is gone; a new `_auto_cb_extend(vmin, vmax)` reads
> `self.p.get_array()` — the drawn aggregate — and runs after `ax.hexbin`, before `format()`.
>
> **The entry records half of it.** It says the aggregate range "is always narrower". That holds for
> `np.median` but not for the reducers the docstring advertises:
>
> | reducer | raw range | aggregate range | auto `cb_extend` | actually clipped |
> |---|---|---|---|---|
> | `np.median` | -16.95 … 22.27 | 1.29 … 8.41 | `'both'` | **0** — false arrows |
> | `np.sum` | -16.95 … 22.27 | 14.08 … 179.77 | `'neither'` | **114** — missing arrows |
>
> So the second, unrecorded failure is the opposite of the filed one: arrows *absent* while data really is
> clipped. Moves only when `vmin` or `vmax` is set and the aggregate range differs from the raw range on
> that side; an explicit `cb_extend` still wins.
`core/plotting/hexbin.py:330-344` — `z_min`/`z_max` come from `self.z` (per-record), but the
mappable's data is the per-hexagon reduction, whose range is always narrower. **[reproduced]** raw
range `-3.7719 … 14.7499`, aggregate range `-3.2043 … 14.6104`; setting `vmin`/`vmax` to exactly the
aggregate range clips nothing and still draws both extension arrows, asserting data outside the
colour scale. Suggested fix: compare against `self.p.get_array()` after the hexbin is drawn, or
document that `cb_extend` refers to the raw range.

**[x] L125. Hexbin pairs `x` / `y` / `z` positionally, never by index**  *(latent)*
> **Fixed 2026-08-17.** An alignment block after the name check, via
> `pd.concat([x, y, z], axis=1, keys=['_x','_y','_z'])` — the L9 / `ScatterXY` internal-key pattern — run
> **only when the three indexes differ**, and raising if aligning changes the record count, so a disjoint
> index fails loudly instead of plotting a mispaired hexbin.
>
> **"Latent" is right for the repo but understated.** The GUI (`plotting.py:912`), codegen and both examples
> slice one dataframe, so in-tree nothing can hit it. But the public API takes three free-standing Series
> and the only cross-check was equal length, so a library user assembling x, y and z from different sources
> is not protected. **The entry's expected values are also wrong**: for z indexed `3,2,1,0` it claims
> `[40, 30, 20, 10]`, which assumes hexagon order equals value order; the offsets are
> `[[1,1],[4,4],[1.75,2.5],[3.25,2.5]]`, so the correct aligned result is `[40, 10, 30, 20]` against a
> positional `[10, 40, 20, 30]`.
>
> Moves only when the three indexes are not identical. The `index.equals` guard is a **fast path**, not a
> correctness path — aligning unconditionally passed all 52 tests; it exists to avoid building a 3-column
> copy of the whole record on every plot, and no test asserts it, correctly.
`core/plotting/hexbin.py:108-109`, `:377-379` — the only cross-Series validation is equal length, and
each is taken through `.to_numpy()`. Three Series carrying the same labels in a different order are
mispaired silently. **[reproduced]** z passed with index `3,2,1,0` yields aggregate values
`[10, 40, 20, 30]` where index alignment would give `[40, 30, 20, 10]`. No diive call site currently
passes misaligned Series, so this is latent. Suggested fix:
`pd.concat([x, y, z], axis=1, keys=['_x','_y','_z'])` — the internal-key idiom already used by
`ScatterXY` and `GridAggregator` aligns and makes the frame collision-proof at once.

**[x] L126. Histogram and hexbin derive bin edges per subset, with no way to pin them — and `flagbase` puts two such panels side by side**
> **Closed 2026-08-17 in two halves, which turned out to need opposite answers.**
>
> **Histogram half — the entry is wrong.** It states there is "no `range=` or explicit-edge argument on
> either `__init__` or `plot`". `n_bins` **already** accepts an edge sequence and pins the grid exactly:
> `n_bins=np.linspace(-10, 15, 11)` gives `edges == [-10, -7.5, …, 15]`, and the same sequence handed to a
> series and to a subset produces bar-for-bar identical geometry. The existing `NONUNIFORM_EDGES` fixture in
> `tests/test_histogram.py` and the KDE comment both already rely on it. The docstring said only
> "int or list", which is presumably how the reviewer concluded no such control exists. Fixed there.
>
> **And pinning the `flagbase` figure would make it strictly worse**, measured on real detector output
> (`zScoreRolling` on the spiked July record; raw -40.34…338.92, cleaned 2.15…28.47):
>
> | shared bins | occupied, raw panel | occupied, cleaned panel |
> |---|---|---|
> | 10 | 10 | **1** |
> | 30 | 23 | 3 |
> | 50 | 32 | 5 |
> | 100 | 41 | 8 |
>
> The shared grid must be the raw grid, and the raw grid is set by the very outliers the plot exists to
> remove — so the "after" panel collapses toward a single bar, and no bin count escapes it. The two
> distributions differ in scale *because* the detection worked. `flagbase.defaultplot` therefore keeps
> independent grids and carries a WHY comment with these numbers so the next reviewer does not re-file it
> (the L94 annotate-don't-delete precedent), plus a pointer at the second such figure,
> `plot_outlier_daytime_nighttime`.
>
> **Hexbin half — the entry is right.** No `extent` on `__init__` or `plot`; a random 50/50 split of one
> record at `gridsize=6` gave first centres `[0.005187, 0.064230]` vs `[0.010675, 0.247793]` and different
> x-limits, so cell *i* was a different region in the two panels. A new `extent` parameter pins it; with it
> the two subsets get identical offsets and identical limits. Nothing moves unless it is passed.
>
> **Reported, not acted on:** `extent` is library-only — neither `hexbin_to_code` nor the GUI panel exposes
> it, so a GUI user still cannot pin one grid across two subsets.
`core/plotting/histogram.py:118-123` (no `range=` or explicit-edge argument on either `__init__` or
`plot`) — the L2 (`WindDirOffset`) family: bin *i* is not the same interval across two histograms of
related subsets. `core/base/flagbase.py:243,248` draws `HistogramPlot(series)` and
`HistogramPlot(series[ok])` in one figure with `n_bins=None` for both, inviting exactly the
before/after shape comparison the differing grids invalidate.

**[reproduced]**

```
full-series edges : [-9.0, -6.7, -4.4, -2.1, 0.2, 2.5, 4.8, 7.1, 9.4, 11.7, 14.0]   width 2.3
'ok'-subset edges : [-2.686, -2.111, ... , 3.056]                                   width 0.574
-> bar 5 left covers (0.2, 2.5); bar 5 right covers (-0.39, 0.19)
```

Hexbin has the identical gap (no `extent=`): daytime and nighttime subsets get different hex grids,
first hexagon centre `[0.0534, 6.7152]` vs `[0.0638, 0.0461]`. Suggested fix: expose the pinned-grid
control (`range=` / explicit edges; `extent=` for hexbin) so a caller comparing subsets can share one
grid.

**[x] L127. `WindRosePlot.plot(ax=...)` writes the *figure* suptitle and adjusts the caller's figure layout**
> **Fixed 2026-08-17.** `own_fig = ax is None` recorded at figure creation; the suptitle +
> `subplots_adjust(top=0.92)` path now runs only for a figure the class made itself, and a caller-supplied
> axes gets `ax.set_title(...)` padded clear of the compass ring.
>
> **The entry's impact assessment is wrong.** It says the impact is limited because the GUI gives the rose
> its own figure. `gui/tabs/plotting.py:1114` does `fig.add_subplot(111, projection="polar")` and passes
> `ax=`, so the GUI is on the caller-axes path too — it simply has no neighbour to disturb.
> `windrose_to_code` emits the same shape. Measured on a two-panel figure: the caller's
> `fig.suptitle('CALLER SUPTITLE')` was **destroyed** (replaced by the plot title) and the neighbour's
> height grew by 0.04, while the rose's own axes title stayed empty.
>
> Moves only when you pass your own `ax` **and** set a title. **GUI-visible consequence, intended:** the
> wind-rose title moves from figure level (`y=0.97`) to an axes title above the rose, and one
> `subplots_adjust` call that fought the GUI canvas layout is gone.
`core/plotting/windrose.py:448-451` — when a title is set the class calls `self.fig.suptitle(...)`
and `self.fig.subplots_adjust(top=0.92)` even for a caller-supplied axes. **[reproduced]** plotting
into one panel of a multi-panel figure sets the figure suptitle to `'panel A'` and leaves
`axes[0].get_title()` empty. Impact today is limited (the GUI gives the rose its own figure), but it
is a live trap for anyone composing panels. Suggested fix: `ax.set_title(...)` when `ax` was passed
in; keep the suptitle path for the figure the class created itself.

**[x] L128. The wind rose ignores every `FormatStyle` field except the title, and the GUI feeds it the full shared Format section**
> **Fixed 2026-08-17** following the `TreeRingPlot` precedent (inline chrome, honest docstring), but with the
> honoured set widened to everything the rose actually draws. Now honoured: `ticks_fontsize` (compass +
> radial, as a fallback under the dedicated `sector_label_fontsize`), `chrome_color`, `show_grid`,
> `grid_color`, `facecolor`, plus the existing title trio. Each applied **only when non-`None`**, so the
> default render is untouched.
>
> **The "full shared Format section" half is wrong.** The wind-rose panel calls
> `_build_format_group(fields=["title", "fonts"])` (`plot_settings.py:1046`), exposing Title, Title font,
> Axis-label font and Tick font — not the whole section. So the GUI-visible dead controls were exactly
> **Tick font** and **Axis-label font**; the grid and chrome-colour part is a library-caller gap, not a GUI
> one (`chrome_color` has no GUI widget for any plot type). A 25-field audit confirmed only `title` and its
> three modifiers had any effect before.
>
> **Deliberately not honoured, with reasons in the docstring:** `xlabel`/`ylabel`/`xunits`/`yunits` and their
> fonts — the angular axis *is* the compass ring and the radial axis is named by the colorbar, so matplotlib
> would place the text under the disc, colliding with the S label; `zlabel` — the colorbar label has its own
> `cb_label` with a non-trivial auto default, and CLAUDE.md keeps `cb_*`/`zlabel` as direct `plot()` kwargs;
> the four legend fields — the rose creates no labelled artists; `show_zeroline` — the polar equivalent
> already exists as `show_zero_circle`; and `spine_linewidth`/`ticks_direction`/`ticks_length`/`ticks_width`
> — these describe cartesian spines a polar axes lacks **and** their `apply()` semantics resolve `None` to a
> theme value, so honouring them would change the rose's default look for every existing caller. That last
> point was decisive.
>
> Four renders × 26 properties compared before and after: `before == after` exactly, max abs diff 0.0. Nine
> mutations, four of them over-broad — two changing a single default (grid alpha 0.3 -> 0.31, bar width
> 0.9 -> 0.8) purely to prove the no-regression test is not vacuous on chrome and geometry independently.
>
> **Reported, not acted on.** (1) The GUI's "Axis-label font" row is still inert for the rose, because the
> `"fonts"` group bundles title/axis-label/tick fonts; the honest fix is to split the group or drop the row
> for this type. (2) **`FormatStyle.apply(ax)` raises `KeyError: 'top'` on *any* polar axes** —
> `plotfuncs.format_spines` walks the four cartesian spines. That is why both `windrose.py` and
> `treering.py` hand-roll their chrome; making `apply` polar-safe would let them share one path.
`core/plotting/windrose.py:347-354`, hardcoded chrome at `:438-446` — the docstring is honest ("only
the `title` / title-font fields apply"), so the *library* contract holds. The *exposure* does not:
`gui/tabs/plotting.py:1122` passes `FormatStyle(**opts["_format"])` from the one shared Format
section, so its grid, chrome-colour and axis-label-font controls are inert for this plot type with no
indication. **[reproduced]** `show_grid=False` leaves 8 gridlines drawn and visible;
`chrome_color='red'` leaves tick labels black. Suggested fix: honour at least `show_grid` and
`chrome_color` on the polar axes (one line each), or hide the inapplicable controls for this type.

**[x] L129. `ShiftedDistributionPlot.plot()` overrides a caller-set `FormatStyle.ylabel` and forces the grid off while documenting it as controllable**
> **Fixed 2026-08-17.** `apply(default_ylabel="Density")` replaces `merged(ylabel=...)` — the family
> convention, 12 `default_ylabel=` call sites against this one `merged(ylabel=)`. The chrome copy now forces
> exactly two fields, `title=""` and `show_legend=False`, the two the class re-draws with its own placement.
>
> **Five deviations, not the two this entry names.** Unlisted and the worst of them: a caller-set title was
> drawn **twice** — `apply()` wrote a centred copy while the class wrote the left-aligned one — because the
> class passed `default_title=""`, which suppresses `apply()`'s title only while `style.title is None`.
> `show_title=False` did not help; the centred copy survived it. Also collateral: `grid_color` was inert
> because the grid was hardcoded off. `show_zeroline=False` was dropped as an override of nothing —
> `apply()` draws the zeroline only when handed `zeroline_data`, which this plot never passes.
>
> **Is forcing the grid off defensible? As a default, not as an override.** There is a real reason to want
> it off: this plot's own ±1σ/±3σ markers are white dashed verticals, and `apply()` draws the grid as grey
> dashed lines, so two dashed families compete and the one carrying the meaning is the fainter. But that
> argues for a default, not for denying the caller. `heatmap_base.py:553` already shows the family's answer —
> `format_style or FormatStyle(show_grid=False)`, so a caller who passes a style wins outright. Adopted.
> This also removes the latent trap that `merged()` returns `self` and the following lines mutated it.
>
> Moves only when a `format_style` is passed — which means **any** explicitly constructed `FormatStyle`, a
> bare `FormatStyle()` included, now draws a grid where none appeared before. Default `plot()` byte-identical
> across four cases, max abs diff 0.0.
>
> **GUI regression this fix would have shipped, fixed with it:** the shifted-distribution tab had no grid
> control (`plot_settings.py:1185`, `fields=["title", "xlabel", "fonts"]`), so `_format_values()` never
> emitted the key and the dataclass default `True` applied — the GUI would have drawn a grid the user could
> not switch off. Added `"show_grid"` to that field list and `SHIFTEDDIST` to the unticked-by-default tuple
> at `:1455`, matching the library default. `codegen.py` needed nothing: it builds `FormatStyle` from the
> same `_format` dict, so canvas and generated script move together.
`core/plotting/shifted_distribution.py:186-189` — `chrome = style.merged(ylabel="Density")`.
`merged()` applies every non-`None` override unconditionally, so it *replaces* a caller-set ylabel
instead of supplying a default; the correct call is `apply(default_ylabel="Density")`, which is what
the rest of the family does. Grid is then hard-forced off three lines later, while the `format_style`
docstring at `:126-128` advertises the style as covering "*(title/x-label/font sizes/colours/ticks/
grid)*". **[reproduced]** caller asks for `'Probability density (1/K)'` and `show_grid=True`; the axes
shows `'Density'` with no grid. The caller's style object is *not* mutated (`merged()` copies), and
the GUI is unaffected (`plot_settings.py:1184` omits both controls for this tab), so this is a
library-caller bug only.

Latent, same lines: `merged()` returns `self` when it receives no non-`None` overrides, and the next
three lines mutate the result in place. It is safe today only because `ylabel="Density"` is always
passed; dropping that argument would start mutating the caller's `FormatStyle`.

**[x] L130. A zone breakpoint outside the evaluation grid leaves one zone unpainted and mis-places its label**
> **Fixed 2026-08-17, clip-and-drop.** The drawn edges are clipped into the grid; a zone whose raw interval
> comes out inverted lies entirely off the plotted range, so it is neither painted nor labelled, and its
> breakpoint line is skipped as well.
>
> Argued from what the zones mean: they partition the reference distribution's σ-space, but the plot shows
> only the range where records exist, so a zone's *drawn* extent is its intersection with that range.
> Clipping keeps a partly visible zone honest — its label re-centres on what is actually painted. A zone
> whose intersection is empty is not in the view at all, so painting a degenerate sliver or writing its
> label over the neighbour asserts something false. **Extending the grid to cover the breakpoints was
> rejected**: it pads every skewed plot with a wide empty margin and changes the KDE evaluation range for a
> cosmetic reason.
>
> Reproduced on both bounded shapes — RH-like against 100 (`bp[3]=104.52` outside a grid ending 102.69: 4
> fills for 5 labels, "Extremely hot" written at x=103.60 over nothing, "Hot" centred on an *inverted*
> interval rather than its fill) and gamma against 0 (`bp[0]=-6.12`, same shape). **One correction:** the
> axis stretching the entry describes happens only when the off-grid breakpoint clears matplotlib's 5%
> autoscale margin — the RH case's `xlim` was unchanged, the gamma case stretched by 3.0 units.
>
> Also proved, and it makes the test complete: only `bp[0]` and `bp[3]` can escape the grid, since
> `bp[1] = mean-1σ ≥ min(all)-σ_ref = x[0]` and `bp[2] = mean+1σ ≤ max(all)+σ_ref = x[-1]` hold by
> construction. So an out-of-range breakpoint always inverts exactly the outermost zone, and "inverted
> interval" is a complete test for "off the plotted range".
>
> Moves only when a ±3σ breakpoint falls outside the grid — skewed or bounded variables. A symmetric normal
> reference is untouched. **One mutation is worth recording:** using `<` instead of `<=` in the in-view test
> broke L118's constant-reference and single-record tests, since equal-edged zones must stay in view — which
> is why the rule is `<=`. And `test_every_zone_label_sits_over_the_zone_it_names` **survived every mutation
> on the first pass**, i.e. it was vacuous; adding a zero-width assertion made it bite. Second vacuous test
> the mutation step has caught in this campaign.
`core/plotting/shifted_distribution.py:154`, `:166-172`, `:208` — `zone_edges = [x[0]] + breakpoints
+ [x[-1]]` assumes the ±3σ breakpoints lie inside the grid, but the grid spans `[all_min - 1σ,
all_max + 1σ]`. For any skewed or bounded variable a breakpoint falls outside, `zone_edges` stops
being monotonic, the inverted interval yields an empty mask (zone silently not drawn), and the label
lands at the midpoint of the inverted interval.

**[reproduced]**, bounded-above (RH-like):

```
grid span  : 40.59 -> 104.53
zone_edges : [40.59, 82.89, 91.95, 101.02, 110.09, 104.53]   monotonic: False
  Hot            x=105.55   <- beyond the data end, outside its own fill
  Extremely hot  x=107.31   <- 1.8 units from "Hot" on a 76-unit axis: overlapping
zone fills drawn: 5   -> one zone missing
```

Bounded-below (gamma/precipitation) reproduces identically. The `axvline` at the out-of-range
breakpoint also stretches the x-axis into empty space. Because the zone labels are the interpretive
key of this plot, a label sitting over a region it does not describe is a contract error, not a
cosmetic one. Suggested fix: clip the breakpoints into `[x[0], x[-1]]` before building `zone_edges`,
and skip the label when the clipped interval is empty.

## S5 — cosmetic / dead / latent

**[x] L150. `non_numeric_error` takes an `ax` and draws on pyplot's current figure**
> **Fixed 2026-08-17.** `plt.text` -> `ax.text`. Zero-callers claim re-verified (only its own definition
> and this file). Kept rather than deleted, per CLAUDE.md's mention-dead-code rule.
>
> Worth recording how it fails: **silently**. Drawing on an axes of a bare `Figure()` while a pyplot
> figure existed gave `warnings: []`, `texts on the bare figure's axes: []`, and the message on pyplot's
> current axes -- no `Adding colorbar to a different Figure` equivalent to notice. Nothing moves today; the
> fix takes effect the first time someone uses it.
`core/plotting/plotfuncs.py:172` — the CLAUDE.md colorbar rule (L107's family) in a helper whose
whole job is to write on the axes it is handed:

```python
def non_numeric_error(ax):
    plt.text(0.5, 0.5, 'Sorry, no plot. Data are non-numeric.', ..., transform=ax.transAxes, ...)
```

`transform=ax.transAxes` positions it in that axes' coordinates while `plt.text` puts it on pyplot's
current axes, so in the GUI the message lands on a different figure than the one it describes.
**Latent, not live: the function has zero callers in the whole repo.** Noticed while fixing L117,
where it was the obvious helper to reach for and was deliberately not used. Suggested fix:
`ax.text(...)`, or delete it.

**[x] L131. Histogram info box appends itself, printing the text up to four times**
> **Fixed 2026-08-17.** The two `x += y if cond else x` lines become plain `if`s.
>
> "Up to four times" is exact, and doubling-once is separately reachable with `highlight_peak=False`
> (only one of the two buggy lines runs). **Latent in-repo**, established by auditing every construction:
> `gui/tabs/plotting.py:1287`, `codegen.py:226`, both examples and the tests all pass `method='n_bins'`;
> the two sites that omit `method` -- `flagbase.py` and `gui/tabs/overview.py:922` -- both pass
> `show_info=False`. So no in-repo path renders the corrupted box, but `method` is an optional public
> parameter documented as "e.g. `'n_bins'`", so a library user who omits it and leaves the default
> `show_info=True` sees it live.
>
> `method='n_bins'` is byte-identical (8 fingerprint cases, max abs diff 0.0). Four mutations, two
> over-broad.
`core/plotting/histogram.py:160,162` — `info_txt += f"..." if self.method == 'n_bins' else info_txt`
appends `info_txt` to itself on the false branch. Two such lines run, so the string doubles twice.
**[reproduced]** `'method: uniformmethod: uniformmethod: uniformmethod: uniform'`. Suggested fix: a
plain `if`.

**[x] L132. The wind rose drops out-of-range directions without reporting the count**
> **Fixed 2026-08-17**, and **this is S2, not S5** -- the rubric's S2 is literally "it dropped records
> without saying so". Left in the S5 table for provenance; treat the tier as S2.
>
> Measured on the real CH-FRU 2021 record (16 994 paired records) with plausible defects injected:
>
> | record | dropped | visible? |
> |---|---|---|
> | as-is | 0 (0.0%) | -- |
> | signed `-180..180` convention | **7 091 (41.7%)** | three sectors sit at exactly `N_VALS=0` |
> | hand-rolled `+40 deg`, no modulo | 867 (5.1%) | nothing looks wrong |
> | `-9999` every 10th record | 1 698 (10.0%) | nothing looks wrong |
>
> A signed column loses 41.7% and leaves empty sectors that read as "no wind from the west". Both bundled
> records are clean (0 out of range), which argues for the *low end* of S2, not for cosmetic.
>
> **Reports rather than wraps, and that is the whole decision.** `-9999 % 360 == 81.0` (ENE) and
> `999 % 360 == 279.0` (WNW) -- wrapping turns a fill value into a plausible bearing, and nothing at that
> point distinguishes a sentinel from a legitimately wrappable `-5`. Raising was rejected too: many records
> carry a handful of genuinely disposable bad values. `360.0` still folds to `0.0`, unchanged. NaN is not
> counted -- `dropna()` removes it at the pairing step, before the range screen. Count also exposed as
> `n_out_of_range`, sibling to `n_used`.
>
> **The entry's causes are partly wrong:** `WindDirOffset` cannot produce this -- `_correct_degrees` is
> `s % 360` on every output path. The real sources are raw fill values, an alternative signed convention,
> and hand-rolled shifts.
>
> The warning is deliberately **not** gated on `self.verbose`: that flag means "emit the Rich per-sector
> report" and defaults to `False`, so gating would make the fix inert in the default case -- mutation M5
> proves it. `warn()` follows the module verbosity, so `dv.set_verbosity(VERBOSE_SILENT)` still silences it.
>
> Nothing renders differently; five renders byte-identical, **0 extra characters** emitted on a clean
> record. Six mutations, all caught.
`core/plotting/windrose.py:198`, mirrored at `:235` — `df[(df['wd'] >= 0) & (df['wd'] <= 360)]`
silently removes sentinels (-9999, 999) and anything off the circle. Dropping them is right; being
silent is not — `report()` prints `n_used` but never how many were rejected or why, so a
wind-direction column in radians or carrying a bad sentinel yields a rose built on a fraction of the
record with no hint. **[reproduced]** 8 records in (1 NaN + 3 out of range) -> `n_used: 4`. On the
real EddyPro example the count is clean (`445 of 468`, matching `co2_flux` non-NaN exactly), so this
is a robustness gap rather than an active loss.

**[x] L133. `WindRosePlot`'s class-docstring example is not runnable, and no test can see it**

> **Fixed 2026-08-16, together with L85's second pass.** The sample was converted to a `>>>` block
> with the correct import, and `test_docstring_refs` was extended to resolve `dv.<attr>` inside reST
> literal blocks and attribute docstrings — so the whole family is now checked, not just this one.
> Turning that check on immediately found **five more** dead names nobody had listed (the
> `heatmap_xyz` and `hexbin` module docstrings, `TreeRingPlot`, and
> `HeatmapXYZ.from_gridaggregator`), plus five stale "Top-level alias" prose claims. See L85 for the
> full accounting; the count of `::`-introduced literal blocks is **41**, not the 13 this entry
> found by grepping for `Example::`.

`core/plotting/windrose.py:85` — calls `dv.load_exampledata_EDDYPRO_FULL_OUTPUT_CSV_30MIN()`, which
does not exist (`diive/__init__.py` exports only `load_exampledata_parquet` / `_lae`):
`AttributeError` on the second line. The bundled example file gets it right
(`from diive.configs.exampledata import ...`); only the docstring is wrong. The rest of the sample
runs once the import is corrected.

**This is an L85 coverage hole, not just a typo.** The sample is a reST `Example::` literal block, not
a `>>>` block, so neither `test_docstring_refs.py` nor the new `test_docstring_examples.py` sees it.
There are **13 such blocks across 7 files** (`core/ml/results.py`, `core/plotting/heatmap_xyz.py`,
`treering.py`, `windrose.py`, `flux/postprocessingchain/container.py`, `run_chain.py`,
`gapfilling/swin.py`), none of them currently checked by anything.

**[x] L134. A waterfall contribution of exactly 0.0 is coloured "release"**
> **Closed 2026-08-17 as a docstring fix -- the colour is real in the array and unobservable on the canvas.**
>
> **This entry is wrong in both directions.** Its premise is that L111's fabricated bars were what made this
> matter; in fact `LW_IN` now has **zero** 0.0 bars after L111, while genuine zeros are common elsewhere --
> bundled CH-DAV `PREC_TOT_T1_25+20_1` is **1820 of 3649 daily bars (49.9%)**. Not "almost never".
>
> But `plot()` hardcodes `edgecolor='none'`, so a 0.0 contribution is a zero-height rectangle covering zero
> area. **Repainting all 1820 zero bars of the real precipitation waterfall bright green moved 0 pixels** of
> the RGBA buffer -- reproduced at dpi 100 and 600, under `patch.force_edgecolor=True`, `patch.linewidth=5`,
> `patch.antialiased=False`, and the `ggplot` / `seaborn-v0_8` / `bmh` styles. A zero period is already drawn
> honestly: nothing but the flat connector.
>
> So a `color_zero` parameter would be a control whose value can never reach the canvas -- the speculative
> machinery CLAUDE.md forbids, and untestable visually. The real defect was that the docstring described only
> negative and positive, leaving 0.0 undefined; it now states which side 0.0 falls on and why that has no
> visual consequence. Five mutations, including the entry's own suggested fix. The pixel test was itself
> rewritten mid-task after its first version proved to be killed by a shape guard rather than by the pixel
> count.
>
> **Residual, not L134 and no colour choice would fix it:** after L111 a genuine 0.0 period and a dropped
> empty period look identical, both being just a flat connector.
`core/plotting/waterfall.py:142` — `uptake_mask = contributions < 0` puts 0.0 in the `False` bucket,
taking the red release colour the docstring reserves for positive values. **[reproduced]**
`[1.0, 0.0, -1.0]` -> `[red, red, blue]`. Compounds L111: a no-data period is painted as a red
release day.

**[x] L135. `zone_colors` / `zone_labels` lengths are unvalidated**
> **Fixed 2026-08-17.** A five-entry check after the zone lists are resolved, raising `ValueError` naming the
> argument and the count, plus `strict=True` on the label zip as a second net (it caught mutation M8).
>
> **Four failure modes, not the two implied:** 3 colours -> `IndexError` mid-draw, leaving a half-rendered
> axes; 3 labels -> only 3 zones labelled against 5 fills; **6 labels -> the 6th silently dropped**;
> 6 colours -> silently ignored. The deprecated constructor path was equally unvalidated.
>
> Raised at `plot()`, not `__init__`: the two sources (deprecated constructor args, `plot()` args) are
> *resolved* in `plot()`, so one check covers both, where an `__init__` check would need duplicating and
> still miss the `plot()` path. Every valid call is byte-identical. No caller breaks -- the GUI's
> `_SHIFTEDDIST_ZONE_PRESETS` are 5-entry or `None`, codegen passes the same dict.
`core/plotting/shifted_distribution.py:171`, `:209` — the docstring says 5 of each. Three colours
raise `IndexError: list index out of range`; three labels silently under-label (`zip(...,
strict=False)`), leaving 2 zones unlabelled. **[reproduced]** both.

**[x] L136. Colour-by replaces the caller's axes limits with its own data range**
> **Fixed 2026-08-17** with `update_datalim` + `autoscale_view`, exactly as the entry prescribes.
>
> Confirmed, and it is two defects: the caller's *other artists* were pushed out of view (ylim
> `(49.68, 50.29)` -> `(-7.15, 9.50)`), and limits the caller set **deliberately** via `ax.set_ylim(-100, 100)`
> were overwritten. The new code respects both for free, since matplotlib turns autoscaling off on an
> explicit `set_ylim`. L112's comment called the explicit limits deliberate; they were wrong either way.
>
> **The fix does change the lone plot, on x only.** ylim is max abs diff **0.0** in every case -- the old
> `pad = span*0.05` is exactly matplotlib's default margin, and autoscale reproduces the constant-series
> `or 1.0` fallback via its own singular-axis expansion. xlim moves by 0.2073 days each end, the 5% margin
> `set_xlim(nanmin, nanmax)` omitted -- and the new value is **byte-identical to the plain path's xlim**, so
> the two paths now agree in all 6 edge cases where they previously disagreed. Only an all-NaN series differs
> in kind, and both old and new are matplotlib defaults for "no data".
>
> `update_datalim` is **not** redundant with `add_collection`'s built-in autolim, which is why the entry is
> right to name it: an isolated finite record no segment touches (surrounded by NaN) was placed outside the
> view by bare autoscale (`ylim[1]=1.05` for a y=99 record).
`core/plotting/timeseries.py:330-335` — `LineCollection` genuinely does not autoscale, but the fix is
`update_datalim` + `autoscale_view`, not `set_xlim`/`set_ylim`. **[reproduced]** ylim
`(47.25, 52.75)` -> `(-1.1, 1.1)`, putting a pre-existing series at y=50 off-screen.

**[x] L137. A second `plot()` on the same axes stacks artists and colorbars**
> **Closed 2026-08-17 across its three files, with two different answers** -- the three classes do not have
> the same defect, which the entry treats as one.
>
> **`shifted_distribution.py` and `bar.py`: fixed by taking back only this instance's own artists**, and only
> when handed the same axes. A blanket `ax.clear()` was rejected in both -- measured to destroy artists the
> caller drew, and no plot class in `core/plotting` clears a caller's axes; the only precedent,
> `RidgeLinePlot`, clears a figure it owns end to end, and `plotfuncs.clear_ax` has no callers. Re-plotting
> onto a *different* axes still leaves both drawn, which is what the two-phase contract promises.
>
> **`timeseries.py`: documented as appending, not changed.** Clearing there would destroy exactly what L136
> restores -- compositing onto a caller's axes -- and the GUI already calls `fig.clear()`/`ax.clear()` before
> every render, so appending is not GUI-reachable. The docstring now states it, names the colorbar cost, and
> gives both escapes (`show_colorbar=False`, `ax.clear()`).
>
> **The entry undercounts on two of the three and overcounts on the third.** For `bar.py` it names
> `(patches, texts)` and misses that `lines` (the FormatStyle zero line) and `ax.containers` stack too:
> `12/1/1/2 -> 24/2/2/4 -> 36/3/3/6`. For `shifted_distribution.py` "and colorbars" **does not apply** -- that
> class draws none, `len(fig.axes)` stays 1, and matplotlib *replaces* the legend rather than stacking it;
> only three artist families stack. For `timeseries.py` the colorbar half is real and is the only symptom
> that costs geometry (main-axes width 0.651 -> 0.547 -> 0.459); with `show_colorbar=False` the axes count
> stays 1 while collections still stack, so artist stacking is the cause and the colorbar is one extra axes
> per call on top.
>
> **The family is wider than the three classes named:** `CumulativeYear` and `WaterfallPlot` stack
> identically. Not fixed here.
>
> A `WeakKeyDictionary` per-axes tracker was tried in `bar.py` and **measured not to work**: stored artists
> back-reference their axes, so five discarded figures stayed alive, and `BarContainer` is not weakref-able,
> so weak values cannot rescue it. A single slot keyed to the `self.ax` the class already holds retains
> nothing extra; the trade-off is that `plot(ax1) -> plot(ax2) -> plot(ax1)` still stacks on ax1.
`core/plotting/timeseries.py:339`, `bar.py:147`, `shifted_distribution.py:158` — all three classes.
**[reproduced]** TimeSeries figure axes after 1/2/3 calls: 2/3/4 (each colorbar steals more width);
bar `(patches, texts)` `(12,1)` -> `(24,2)`; shifted distribution `(collections, lines, texts)`
`(6,6,5)` -> `(12,12,10)`. The two-phase docstrings promise re-callability "with different styling",
which holds across *different* axes; the same-axes limitation is worth stating.

**[x] L138. `fig.tight_layout()` on a figure built with `layout='constrained'`**
> **Fixed 2026-08-17 in both files by dropping the call**, letting the constrained engine the figure asked
> for do its job. **`ax=None` path only; the `ax=` path never touched it.**
>
> **In `timeseries.py` this is not a warning, it is a crash -- S3, not S5.** The exact trigger is
> `ax=None` + `color_series` + `show_colorbar=True`, i.e. **the default colour-by call**
> `TimeSeries(series=s, color_series=c).plot()`, which raises `RuntimeError: Colorbar layout of new layout
> engine not compatible with old engine, and a colorbar has been created.` and draws nothing at all.
> matplotlib downgrades to a warning when no colorbar exists and refuses when one does, so the plain path
> and `show_colorbar=False` only warn. One cause, one fix.
>
> In `bar.py` it warns exactly as filed, and the colorbar variant is unreachable -- checked, not assumed:
> the file contains `colorbar` zero times and `FormatStyle` creates none on any path.
>
> **`tight_layout` was papering over nothing and cost area.** Stress render (24 pt title, 20 pt y-label,
> 18 pt ticks, 7-digit tick labels): nothing clipped either way in both files. The axes gets *bigger* --
> `bar.py` +5.8% to +6.1% in area across three record lengths, a uniform
> `(-0.0089, -0.0156, +0.0089, +0.0156)` shift; `timeseries.py` max 0.031 in figure fractions. `bar.py`'s
> two-line annotation is anchored at `(0.98, 0.02)` in **axes** coordinates, so it rides with the axes and
> figure padding could never clip it.
>
> Mutations worth recording: forcing `set_layout_engine('none')` (kills the engine *without* warning) fails
> the engine assertion while passing the warning assertion, proving the two are not restatements of each
> other.
`core/plotting/bar.py:173`, `timeseries.py:431` — `ax=None` path only. **[reproduced]**
`UserWarning: The figure layout has changed to tight` — the constrained engine is silently disabled.

**[x] L139. `LongtermAnomaliesYear.get()` before `plot()` raises `AttributeError`**
> **Fixed 2026-08-17**, and matching the siblings alone would **not** have fixed it. Every sibling
> (`cumulative.py`, `waterfall.py`, `histogram.py`, `scatter.py`, `shifted_distribution.py`,
> `heatmap_base.py`) sets `self.ax = None` in `__init__`, so `get()` returns `None` -- which just relocates
> the same unhelpful crash to the caller's next line as `'NoneType' object has no attribute ...`. So both:
> the sibling shape, plus a `RuntimeError` from `get()` naming the skipped step.
>
> Moves only a `get()` before `plot()`; no caller in the repo uses `get()` at all.
`core/plotting/bar.py:176-178` — `self.ax` is created only in `plot()`.

**[x] L140. `icons.py`'s `('calculate', _ln_gear)` rule is unreachable**
> **Fixed 2026-08-17.** Mechanism established: **not shadowing** -- no earlier rule matches inside
> `"calculate"`, so it is reachable in principle and dead because nothing is ever passed to `menu_icon`
> containing that word. "Calculate" exists only as `variables_menu.addSection("Calculate")`, and Qt renders
> section headers without an icon.
>
> All 91 real labels audited against the rule table: **no label gets a wrong glyph**, so this is dead code
> rather than over-matching -- but it is also a **live cosmetic miss**, since the two calculators the rule was
> written for, `VPD (TA + RH)` and `Potential radiation`, were falling back to the generic chart glyph.
> Neither reordered nor plainly deleted: the unreachable keyword is replaced by the two labels it was meant
> for (`"vpd"`, `"radiation"`), with a comment recording why a `"calculate"` rule can never fire. Verified
> neither keyword collides with any other label. The other 89 labels route exactly as before.
>
> **Reported, not acted on:** `diive on &PyPI` also falls back to the generic glyph -- same cosmetic class,
> separate label, no rule added.
`gui/icons.py:571` — the comment claims it covers "derived-variable calculators (VPD, …)", but no
menu label contains "calculate"; it is an `addSection` header (`app.py:481`) and never passed to
`menu_icon`. **[reproduced]** *Potential radiation*, *VPD (TA + RH)* and *diive on &PyPI* fall back to
the generic chart glyph. The other 90 of 93 real labels resolve correctly.

**[x] L141. Icons are baked at 16x16 with `devicePixelRatio` 1**
> **Fixed 2026-08-17** inside `_canvas()`: allocate `_SIZE*dpr` px, `setDevicePixelRatio(dpr)`,
> `p.scale(dpr, dpr)` -- so all 52 glyph bodies keep their 16x16 logical coordinates untouched.
>
> Blur confirmed as real, not theoretical: `_ln_grid` as a 16 px bitmap smooth-scaled to 32 gives 848 ink
> pixels and **0 fully opaque**; painted natively at 32 it gives 487 ink pixels, 337 opaque (69%).
>
> `QIcon.addPixmap` at several sizes was rejected -- it needs each glyph body run once per size, i.e.
> converting every `_ln_*` into a draw-callback, a restructure. A fixed `2.0` was rejected because querying
> the sharpest connected screen means a ratio-1 machine renders **byte-identically to today** (verified)
> instead of being downscaled. At 150%/200% the bitmap becomes 24x24 / 32x32 tagged with that ratio;
> `deviceIndependentSize` stays 16x16.
`gui/icons.py:26-31` — at Windows 150%/200% display scaling Qt upscales the bitmap, so the glyphs are
blurry on exactly the hardware this runs on. **[reproduced]** `requested 16x16 @dpr=2.0 -> got 16x16
px, devicePixelRatio=1.0`; `availableSizes(): [QSize(16,16)]`.

**[x] L142. Sub-pixel coordinates are discarded by PySide6's integer `drawLine` overload**
> **Fixed 2026-08-17** with a `_line(p, x1, y1, x2, y2)` helper next to `_poly` (its float counterpart), and
> **all 51** scalar call sites routed through it -- not only the fractional subset, because the integer ones
> are provably byte-identical either way and a mixed file re-introduces the trap on the next edit. A test
> enforces that no glyph calls the 4-scalar overload.
>
> **The entry undercounts and names one wrong glyph.** 51 static call sites, 83 executions, and **52
> executions carry at least one fraction across 18 glyph functions**, not ~12: `_ln_calendar`, `_ln_clock`,
> `_ln_correction`, `_ln_database`, `_ln_export`, `_ln_gear`, `_ln_github`, `_ln_info`, `_ln_issue`,
> `_ln_outlier`, `_ln_partition`, `_ln_profile`, `_ln_props`, `_ln_settings`, `_ln_surface3d`,
> `_ln_uncertainty`, `_ln_waterfall`, `_ln_windrose`. The entry names `_ln_lag`, whose scalar arguments are
> **all integers**. The loop-driven cases are invisible to a source grep, which is presumably how the count
> came out low. Behaviour is **truncation, not rounding**: `drawLine(4.2, 9, 5.6, 9)` renders byte-identical
> to `(4,9,5,9)`, differs from `(4,9,6,9)`, and differs from the `QPointF` render by 6 px / 268 alpha units.
>
> 18 glyphs shift by a fraction of a pixel, worst `_ln_correction` at 78 differing px (max alpha delta 170);
> the other **34** icons are byte-identical.
`gui/icons.py`, ~12 glyphs (`_ln_gear`, `_ln_waterfall`, `_ln_windrose`, `_ln_clock`, `_ln_calendar`,
`_ln_lag`, …) — `p.drawLine(4.2, 9, 5.6, 9)` binds `drawLine(int,int,int,int)`, while the `QRectF` /
`QPointF` / `_poly` calls in the same functions keep sub-pixel placement. **[reproduced]** the float
call renders identically to the truncated-int call.

**[x] L143. `menu_icon(None)` raises `AttributeError`**
> **Fixed 2026-08-17.** `key = (label or "")`, signature widened to `str | None`, docstring matched.
> Confirmed as `AttributeError: 'NoneType' object has no attribute 'lower'`. Only the `None`/`""` path
> changes, from a raise to the generic glyph.
`gui/icons.py:730` — no current caller passes `None`; noted only because the docstring promises that
unknown labels fall back.

**[x] L144. Both bokeh methods call `show(p)` unconditionally**
> **Fixed 2026-08-17** with **`showplot: bool = True`**, matching the house convention (`WaterfallPlot.plot`,
> `Cumulative.plot`, and codegen's emitted `showplot=False`) rather than inventing a name. Both methods now
> also **return** the bokeh object (`figure` / `column`), which they previously did not -- without that,
> `showplot=False` would build a plot and hand back nothing.
>
> Callers today are `stepwiseoutlierdetection.py:150,155`, `meteoscreening.py:303,309` and two examples, all
> no-arg; **no codegen and no GUI caller** of either method. Nothing moves for them: both bokeh documents
> serialise to identical length (11051 / 12981 chars) and `show()` is still called exactly once by default.
> That L119's tests had to neutralise `show` by rebinding the module-level import is itself the argument for
> a real control.
`core/plotting/timeseries.py:217`, `:295` — the L104 family: no `showplot` toggle, so they always try
to open a browser. Documented behaviour, hence low priority.

**[x] L145. `bar.py` uses Material 400-level colours where the convention specifies 300**
> **Closed 2026-08-17 by fixing the convention, not the code -- no colour changed.** The finding's premise is
> wrong: `bar.py` is not out of step, `CLAUDE.md` was.
>
> Three measurements:
> 1. **The CLAUDE.md line contradicted itself in one sentence** -- it said "300-level (bars/lines)" and then
>    listed `#2196F3 / #F44336 / #FFC107 / #455A64`, which are 500/500/500/**700**. The hexes given as the
>    example were the *background* palette.
> 2. A hex census of the whole plotting package: **no diive plot fills a bar or draws a line with a
>    300-level colour.** Bars are 400 (`histogram.py`, `bar.py`) or 500 (`waterfall.py`); lines are 500
>    throughout (`timeseries.py`, `cumulative.py`, `LightTheme` defaults).
> 3. L145's proposed `#E57373` / `#64B5F6` appear nowhere in the package as a bar or line colour.
>
> The rule is real but **figure-specific**: it is the two-panel optimum-range rule -- a bar/line panel sharing
> a figure with a shaded-background panel takes the lighter 300 shade so the two do not clash.
> `analysis/optimumrange.py` is the only file in the package carrying the full 300+500 pairing. The CLAUDE.md
> bullet generalised it to the whole package and lost which half the hexes belonged to.
>
> So `bar.py` at 400 sits with the majority of bar charts; moving it to 300 would have made it the sole
> 300-level bar chart in diive. The CLAUDE.md bullet now states the default (500 lines, 400/500 bars), scopes
> the 300/500 split to the two-panel case, names `optimumrange.py` as the reference, and warns against
> exactly this misreading. A test pins `bar.py`'s current colours so the next reviewer's "correction" fails
> loudly.
`core/plotting/bar.py:143-144` — `#EF5350` / `#42A5F5` against CLAUDE.md's `#E57373` / `#64B5F6` for
bars and lines.

**[x] L146. `ShiftedDistributionPlot` uses the population sd for its zone boundaries**
> **Fixed 2026-08-17** with ddof=1 plus an explicit `n == 1` branch. **This is S1 for a short reference and
> S5 only for a long one** -- and this entry was written from an 11 000-record measurement, which is the one
> regime where the bug cannot bite. Left in the S5 table for provenance; treat the tier as conditional.
>
> The error is **systematic and always in one direction**: the population sd understates a sample's spread,
> so every zone was too narrow and both "Extremely cold/hot" buckets over-counted. Magnitude is purely
> `sqrt(n/(n-1)) - 1` per sigma, i.e. a function of reference length alone:
>
> | n (ref) | delta(+3sd) | records reclassified |
> |---|---|---|
> | 2 | +2.506471 | **826 (20.56%)** |
> | 3 | +1.539347 | 399 (9.93%) |
> | 5 | +1.185857 | 226 (5.62%) |
> | 10 | +0.431135 | 122 (3.04%) |
> | 30 | +0.117500 | **40 (1.00%)** |
> | 100 | +0.035038 | 14 (0.35%) |
> | 1000 | +0.004453 | 2 (0.05%) |
> | 4018 | +0.001120 | 0 (0.00%) |
>
> It crosses 1% of records reclassified at **n = 30**, one month of daily data. On real CH-DAV `Tair_f` with
> a 2013-2016 reference (n = 70 128) the +3sd moves 0.000156 degC -- invisible, which is the climatological
> case this class is built for.
>
> **The `n == 1` branch is load-bearing, not defensive:** `np.std(ddof=1)` on one record is NaN, which would
> set all four breakpoints NaN, take `has_zones` False, and **silently delete the zones from a single-record
> reference -- undoing L118's decision that a single record is a real spike.** It keeps 0.0 there, so the
> breakpoints still collapse onto the value.
>
> Downstream, because the grid margin *is* the reference sd, the evaluation grid moves 0.000373 and both KDE
> curves by <= 2.9e-6 in density on the long reference. Two existing test assertions legitimately followed the
> change; both stay exact-equality and mutation M1 proves they still bite.
`core/plotting/shifted_distribution.py:75` — `.values.std()` is ddof=0 where the rest of diive uses
pandas' ddof=1. **[reproduced]** on an 11 000-record reference the +3σ breakpoint differs by 0.0022
(ddof=0 `5.971005` vs ddof=1 `5.971748`) — negligible for a long reference period, not for a short
one.

## Round 4 — reviewed and found sound (no action)

**`windrose.py`**

- **The 0/360 wrap is handled correctly.** Sector 0 is centred on North by the half-sector shift at
  `:183`, and 360 folds to 0 at `:201`. Directions `[0, 10, 350, 359, 360, 22.4, 337.6]` all land in
  `N`; `22.6` / `337.4` correctly land in `NE` / `NW`. **Sector edges are pinned to the full circle**
  (`i * 360/n`), *not* derived from the observed range — the L2 family does not apply here.
- **Binning is exhaustive and equal-width**: one reading per degree over 0-359 gives
  `[45, 45, 45, 45, 45, 45, 45, 45]`, all 360 binned. Verified for `n_sectors` 2, 3, 5, 8, 16.
- **Degrees -> radians happens once**, at `:399` and `:437`; the sector arithmetic stays in degrees.
  No mixed-unit path.
- **The results table agrees with the drawn wedges**, verified numerically on synthetic *and* real
  EddyPro data: per bar, the signed radial extent equals `results[col]` exactly. The GUI's side table
  (`gui/tabs/plotting.py:1050`) is filled from the same `rose.results` object it plots, so table and
  picture cannot drift.
- **Negative aggregates render correctly** — bars anchored at the zero ring
  (`bottoms = min(v, 0)`, `heights = |v|`), `rorigin` set below `rmin`; verified against
  `ax.patches` geometry.
- `fig.colorbar` at `:463`, not `plt.colorbar` — no warning against an axes on a bare `Figure()`.
- No caller-frame mutation; two-phase respected. An all-NaN variable raises a deliberate
  `ValueError("No finite aggregated values to plot (all sectors empty).")`.
- **Calm/zero wind is not special-cased** — `wd == 0` is a valid North bearing and is binned as such.
  Defensible (there is no wind-speed input to define "calm"), but worth knowing.

**`hexbin.py`**

- **NaN in `z` really is ignored, as documented** — matplotlib calls `cbook.delete_masked_points`
  before binning, so a NaN removes one record, not the hexagon. 10% NaN blanked 0 of 77 hexagons.
- `show_values` places labels correctly (`get_offsets()` is in data coordinates and `get_array()` is
  filtered by the same `good_idxs`, so the zip cannot skew).
- Colorbar goes through `HeatmapBase.format` -> `fig.colorbar`; no warning against a bare `Figure()`.
- `HeatmapBase.format`'s `self.series.name` auto-title — which `HexbinPlot` has no `self.series` for —
  is unreachable here, since hexbin calls `format()` without `shown_freq`.
- No caller-frame mutation, including with `normalize_axes=True`. Percentile output spans `(0, 100]`,
  not `[0, 100]` — harmless, but not what "0-100 scale" literally says.
- L91 (`show_less_xticklabels`) is applied at `:412-415`. Confirmed fixed.

**`histogram.py`**

- Counts exclude NaN and `counts.sum()` equals the non-NaN record count (40 of 50 on a 20%-gappy
  series) — no silent double-counting.
- A gappy series does **not** crash (matplotlib uses `np.nanmin`/`np.nanmax` for the auto range);
  only the all-NaN and constant cases do (L115/L116). A 0/2 flag column plots fine.
- No caller-frame mutation; no `plt.colorbar`/`plt.tight_layout`; chrome routed through
  `style.apply(...)` at `:203` with no removed flat kwargs surviving.

**`waterfall.py`**

- **The running total is exact**: `sum(contributions) == cumulative.iloc[-1] == sum(raw series)` to
  floating point on a 30-day half-hourly record.
- **Negative increments are placed correctly and the connectors line up.** For `[+2, -3, +1.5]` the
  bars span `[0,2] -> [2,-1] -> [-1,0.5]` and the connectors sit at exactly `cumulative[:-1]`.
- `uptake_is_negative=False` flips colours only; the cumulative is bit-identical. Single-record input
  works. No `plt.*`, no caller-frame mutation, `series_units` folded onto a *copied* `FormatStyle`.

**`timeseries.py`, `bar.py`, `shifted_distribution.py`**

- **No pyplot leakage in any of the three.** `timeseries.py:339` uses `ax.figure.colorbar(...)`;
  verified against an axes on a bare `Figure()` never created through pyplot — the colorbar lands on
  the caller's figure with **zero warnings**. No `plt.colorbar`, `plt.tight_layout`, `plt.show`,
  `plt.gca` or `plt.subplots` anywhere; `fig.show()` fires only when the class created the figure.
- **No caller-frame mutation** — verified with `.equals()` before/after a full `plot()`, for both the
  series and the colour series.
- **`FormatStyle` compliance**: no leftover flat chrome kwargs on any `plot()` signature.
  `TimeSeries.plot` round-trips a full style correctly (title, units-appended ylabel, `show_grid` and
  `show_legend` honoured); `LongtermAnomaliesYear.plot` routes everything through `style.apply(...)`
  with correct `default_*` and `zeroline_data`. `ShiftedDistributionPlot` is the only offender (L129),
  and even there the caller's style object is not mutated.
- **`ShiftedDistributionPlot`'s distribution alignment is sound** — the L2 concern does not apply.
  Both KDEs are evaluated on the **same** 1000-point grid spanning both periods, and both integrate
  to 1.000 by trapezoid. Each curve gets its own Silverman bandwidth (1.2038 / 1.2070), fitted to its
  own data — the standard choice. Overlapping ref/comp periods are permitted without warning, which
  is defensible since a "vs. full record" reference is a legitimate framing.
- **`TimeSeries` degenerate inputs all survive**: all-NaN (plain and coloured), single-record (the
  `>= 2 finite` guard catches it), duplicate timestamps, and `drop_gaps=True` combined with a colour
  series (indices stay aligned, 490/490). Default gap handling is correct and correctly documented —
  NaNs are kept so matplotlib breaks the line. `drop_gaps=True` does bridge gaps (max plotted step
  `1 day 16:30` on 30-min data), which is what the parameter means and what the docstring says.
- **`timeseries.py`'s internal frame keys are literals** (`df['date']` / `df['value']` built from the
  index and `.to_numpy()`), so a Series named `date`, `value`, `DATE` or `TIME` cannot collide — the
  L68 hazard does not reach here. No resampling happens in the module, so the START/MIDDLE
  half-period question (L66/L68) does not arise.
- **`bar.py`'s bar conventions are not applicable, correctly**: the class draws no value labels and
  sets no figure height, so the contrast formula, `va='center_baseline'` and the dynamic-height rule
  have nothing to apply to. Negative and zero values split into two non-overlapping columns drawn at
  identical positions and width; NaN falls into neither and leaves the slot empty.

**`gui/icons.py`**

- All 44 `_ln_*` factories and all 8 public builders run, call `p.end()`, and produce a non-blank
  16x16 icon; a fresh `QPainter.begin()` succeeds afterwards, so **no painter is left active**.
- **No domain knowledge or algorithm in the module** — it is a keyword table over drawing primitives,
  correctly GUI-only. The one piece of domain mapping that exists (variable name -> pill kind) is
  properly in the library.
- **Ink comes from `theme.manager.tokens["INK"]` and follows a live edit** (`#1E2226` -> `#FF0000`
  verified end-to-end on a rendered pixmap). The only two hex literals are the `_line_ink` fallback
  for isolated test contexts.
- `menu_icon` handles empty string, whitespace, digits, unicode and `&` mnemonics without raising.
  The `_LINE_RULES` ordering comment is accurate: every documented precedence trap ("reset" before
  "set to", "screening" before "database", "removal" before "manual", "partition"/"time lag" before
  "time", "gap-filling" before "gap", "open project" before "open") fires in the right order.

## Round 4 — coverage limits

- These classes were not exercised *through* the GUI; the four relevant call sites
  (`gui/tabs/plotting.py`, `gui/tabs/overview.py`, `core/base/flagbase.py`) were read to judge realism
  and are quoted where they matter.
- The bundled examples were not run end to end (the never-run-the-example-suite rule). The wind-rose
  docstring snippet was re-run on its own, which is how L133 surfaced.
- `HeatmapBase` is out of scope; it was read only far enough to trace which hexbin parameters die
  there (L122/L123). Its own `minticks` / `color_bad` handling for `HeatmapDateTime` / `HeatmapXYZ` is
  correct and untouched by these findings.
- `codegen.py`'s `histogram_to_code` / `waterfall_to_code` round-trips were not audited.
- Bokeh visual output was exercised only to model construction, with `show` / `output_file`
  monkeypatched. The rendered HTML, `window_axis='x'` auto-scaling and the `RangeTool` linkage were
  not verified, nor was `init_range` edge behaviour for 1- and 2-record series.
- The 44 rendered glyphs were verified non-blank and correctly inked, but not inspected to judge
  whether each reads as its intended object.

---

**[x] L147. Menu-action lambdas capture `self`, which is what actually pins every `MainWindow`**

> **Fixed 2026-08-16.** Every `self`-capturing lambda is out of `gui/app.py` — all seven, not just the
> menu ones. The five menu sites collapsed into one `MainWindow._menu_tab_action(label)`:
> `act.setData(label)` plus `connect(self._on_menu_tab_action)`, which reads the label back off
> `sender().data()`. Sweeping the whole file found two siblings with the identical shape (emitter is a
> long-lived child of the window): the tab close button (`:822`), whose slot now matches `sender()`
> against `bar.tabButton(i, RightSide)` instead of closing over the page widget, and the tab
> pin/unpin entry (`:845`), whose tab now travels on `act.setData(tab)` — that menu is parented to the
> window and never deleted, so its action outlives the click. `_make_close_button` lost its now-unused
> `widget` parameter. `&`-escaping, icons, mnemonics and label->tab routing are unchanged.
>
> This form rather than a `functools.partial` or a weakref dance: PySide6 holds a connected bound
> method's receiver only **weakly**, which is why the neighbouring `_act(text, self._open_file)` calls
> never leaked. The label/tab has to survive on the Qt side, and `QAction.data()` is where Qt already
> keeps per-action payload.
>
> Measured (offscreen, weakrefs after `gc.collect()`): 4 minimal windows built and dropped — **4 live
> before, 0 after**. Realistic path (data auto-loaded, `show()`n, a menu tab opened and closed through
> its close button), 3 windows — **3 live before, 0 after**. Before the fix the leaked window's only
> Python referrers were closure cells (1 minimal, 65 realistic); after, none, so there is no second
> pin behind this one — with L105's weakref in place the window is now fully released.
>
> Covered by `test_mainwindow_is_garbage_collectable`, `test_menu_actions_carry_their_label` (all 65
> registered labels: an action exists for each, text is `&`-escaped, triggering routes each to
> `_open_menu_tab` with its own label), `test_menu_action_opens_its_tab` (end-to-end) and
> `test_tab_context_menu_pins_tab`; the close-button rewiring is covered by the existing
> `test_tabs_movable_renamable_and_close_buttons`. Mutation-checked: reinstating the lambda fails the
> gc test with three live windows; hard-coding a label in `_on_menu_tab_action` fails both menu tests.
>
> **The rest of `gui/` still has ~55 `self`-capturing lambdas of this family.** Most are now rescued
> by L106's page deletion and `weak_slot` sweep; the ones that are **not** are
> `tabs/database_explorer.py:105-117` (emitters are parentless `WorkerRunner` QObjects held as tab
> attributes, so page deletion never reaches them) and the never-deleted context menus in
> `widgets/variable_panel.py:198,215`, `widgets/notes_wall.py:179`, `tabs/events.py:305-313`,
> `widgets/header_bar.py:209` — every right-click permanently adds a menu plus actions and pins the
> panel. Separately, `widgets/hover.py:59,60` is the same class of bug in another framework:
> matplotlib's `CallbackRegistry` holds plain lambdas **strongly** while weakref'ing bound methods.

`gui/app.py:423`, `:436`, and ~30 sibling call sites in `_build_menus`

```python
act = QAction(menu_icon(label), label.replace("&", "&&"), self)
act.triggered.connect(lambda _checked, lab=label: self._open_menu_tab(lab))
```

The lambda captures `self`; the `QAction` holds the lambda on the C++ side, where Python's cyclic
collector cannot see it; and the `QAction` is parented to the window. That closes a pin the collector
cannot break, and it is the **sole** reason a `MainWindow` survives — see the L105 correction, where
stubbing `_build_menus` frees 4 of 4 windows even with L105's pre-fix strong reference in place.

Same shape as CLAUDE.md's existing "never connect a lambda to a process-wide singleton signal" rule,
one level in: there the lambda outlives the receiver, here it outlives the *sender's owner*. The
neighbouring `_act(text, self._open_file)` calls are fine, because PySide6 holds only a **weak**
reference to a connected bound method — which is exactly the fix shape here:
`act.setData(label)` + `connect(self._on_menu_tab_action)`, reading the label back off `sender()`.

Consequence is L105's, undiminished: every leaked window stays subscribed to `theme.manager`,
`metadata_store.manager`, `site.manager`, `events.manager` and `db.manager`, so each emit fans out
into all of them (`theme.manager.apply()`: 2.15 s behind one window, 21 s behind thirty). Harmless in
the shipped single-window app; it is the test suite and any embed-diive-in-a-bigger-app scenario that
pay.

# Round 6 — found during the GUI performance work (2026-09-24)

**[x] L152. A multi-panel plot tab re-enables *Update plot* right after its own render**

`gui/tabs/plotting.py:683-692`, `gui/widgets/plot_settings.py:1569`

`_render` disables the button (`self.update_btn.setEnabled(False)`, "a render applies the current
settings"), then, for each panel, re-applies that panel's saved settings with
`self.settings.apply_state(...)` and finally re-applies the active panel's. `apply_state` sets the
widgets through `set_widget_value` without blocking their signals, so whenever a panel's saved
values differ from what the controls showed, the controls emit, `settings.changed` fires, and
`_mark_dirty` enables the button again. The user then sees *Update plot* active although nothing is
pending, and clicking it re-renders for no change.

Read, not reproduced: it needs a multi-panel tab (time series, diel cycle or cumulative stacked)
whose panels carry different settings. Fix shape: block the settings panel's signals (or a
re-entrancy flag checked by `_mark_dirty`) while `_render` re-applies panel state, and disable the
button after that loop rather than before it. Spotted by a review agent during the GUI performance
work (see `devnotes/GUI_PERFORMANCE.md`).

Fixed (`6daf1710`): `_load_panel_state` in `gui/tabs/plotting.py` loads a panel snapshot with the
settings panel's signals blocked. `_render` uses it for each panel and for the active panel
afterwards, and so does `_on_pill_changed`, which had the same effect when switching panels. Test
`test_multi_panel_render_leaves_update_disabled` in `test_gui.py` (fails without the fix).

# Round 7 — meteoscreening review (2026-09-25)

Review of `StepwiseMeteoScreeningDb` (`preprocessing/qaqc/meteoscreening.py`), the code it calls
and `notebooks/DatabaseInfluxStepwiseMeteoScreening.ipynb`, done before calling the workflow
production ready. Every finding below was **[reproduced]** with a scratch script, and all were fixed
on 2026-09-25 unless marked open. Tests added in `test_meteoscreening.py`, `test_resampling.py`,
`test_time.py` and `test_outlierdetection.py`.

| ID | Tier | Finding | Where | Status |
|---|---|---|---|---|
| L153 | S1 | Resampling data that already have the target resolution returned the screening's MIDDLE timestamps, so 30-min data would be uploaded half a period early | `core/times/resampling.py` | [x] |
| L154 | S1 | Mixed resolutions: back-filled coarse records were summed once per fine slot, so `agg='sum'` gave e.g. 30 mm instead of 3 mm per 30 min | `meteoscreening.py` `resample()` | [x] |
| L155 | S2 | `detect_freq_groups` left records next to a timestamp gap without a group, and `_filter_data` dropped them without a message (one missing 10-min record also removed both neighbours) | `core/times/times.py` | [x], dropped records are now reported |
| L156 | S2 | Corrections applied before `finalize_outlier_detection()` were discarded, and outlier tests never saw corrected data | `meteoscreening.py` | [x] |
| L157 | S2 | Resampling dropped rejected edge intervals, so the pre-upload delete (first to last uploaded row) left older screened values at the edges of the period | `core/times/resampling.py` | [x], edge intervals kept as NaN |
| L158 | S2 | Notebook: Run All screened with example settings (LOF, trim low, absolute limits for air temperature) and then uploaded with delete; trim low removed 51% of a test month | notebook | [x], examples commented out |
| L159 | S4 | Manual removal dates matched the internal MIDDLE timestamps, while users see END timestamps from the database; a single END timestamp removed nothing | `meteoscreening.py` | [x], dates are END |
| L160 | S4 | `daytime_accept_qcf_below`/`nighttime_accept_qcf_below` had no effect (no SW_IN_POT passed to `FlagQCF`) | `meteoscreening.py` | [x] |
| L161 | S4 | Tags that are missing in part of the downloaded tables were uploaded as the text `"nan"` | `meteoscreening.py` `_extract_tags` | [x] |
| L162 | S3 | GUI stepwise screening, Local SD with day/night: passed `n_sd=[day, night]` lists, which `LocalSD` rejects since v0.91.0 (TypeError) | `gui/widgets/stepwise_method_params.py` | [x], old saved projects still load |
| L163 | S3 | `fields` given as a string was split into characters | `meteoscreening.py` | [x] |
| L164 | S3 | LOF automatic `n_neighbors = len/200` was 0 below 200 records | stepwise LOF wrapper | [x] |
| L165 | S5 | A second `finalize_outlier_detection()` left the first run's QCF columns in `data_detailed` | `meteoscreening.py` | [x] |
| L166 | S5 | `addflag()` twice added the same flag twice | `stepwiseoutlierdetection.py` | [x], now a warning |
| L167 | S5 | `__init__` added a `FREQ_AUTO_SEC` column to the caller's DataFrames | `meteoscreening.py` | [x] |
| L168 | S5 | LocalSD/zScore wrappers typed `n_sd`/`winsize` as lists and did not pass the per-period overrides through; correction plots could not be switched off | `meteoscreening.py`, `stepwiseoutlierdetection.py` | [x] |
| L169 | S4 | With a day/night split, `FlagQCF`'s QCF evolution report combined a subset with the full-length day/night series, which cleared the index frequency of frames sharing that index (pandas 3); `resample()` then failed with "Irregular timestamps". The flux chain passes SW_IN_POT to `FlagQCF` too, not verified whether it was affected | `preprocessing/qaqc/qcf.py` | [x] |
| L170 | S4 | `correction_setto_value` dates referred to the internal MIDDLE timestamps, so END dates from the database were off by half a period | `meteoscreening.py` | [x], dates are END |
| L171 | S3 | `Hampel` raised a `TypeError` for a whole-number nighttime threshold combined with a decimal daytime one (e.g. `n_sigma_daytime=5.5, n_sigma_nighttime=4`) | `outlier_detection/hampel.py` | [x] |
| L172 | S4 | `setto_value`: a bare date matched only midnight and a bare-date range stopped at midnight of the end day, against its docstring | `corrections/setto.py` | [x], now label slicing as in `ManualRemoval` |
| L173 | S4 | The nine outlier classes are documented on RTD as functions (`@ConsoleOutputDecorator` returns a function), so their `__init__` docstrings, incl. the argument lists and the `remove_dates` format, do not appear; "See `__init__()`" on `TrimLow`, `LocalOutlierFactor` and `zScoreRolling` points to nothing. The class docstrings now carry examples | `core/utils/prints.py` decorator | [x], decorator removed: it only printed `running <name> ...` and ignored `verbose=` |
| L174 | S4 | LOF with a fixed `contamination` flags that fraction again on every pass, so the wrapper default `repeat=True` removed 448 of 576 synthetic records. The notebook and the docstring examples use `repeat=False` | `meteoscreening.py`, `stepwiseoutlierdetection.py` | [x], LOF wrappers and the GUI stepwise LOF default to `repeat=False` |
| L175 | S4 | `StepwiseMeteoScreeningDb.flag_outliers_hampel_test` defaults to `window_length=13` records, while `StepwiseOutlierDetection` and `Hampel` default to 624 (13 days of 30-min data); probably meant as 13 days. The notebook passes its own window | `meteoscreening.py` | [x] (`005d5f1b`), default `'13D'` (user decision 2026-10-16): 13 days at any resolution, also per resolution period of mixed downloads. Test `test_default_window_is_13_days` in `test_meteoscreening.py` |
| L176 | S2 | The pre-upload delete did not filter on `site`, so in a bucket shared by several sites an upload deleted that variable for all of them in the period | `core/io/db/influx/influxio.py` | [x] |
| L177 | S2 | Mixed resolutions: manual removal (and `correction_setto_value`) of a coarse record removes only one of its back-filled fine copies, so the value still enters the aggregate (1 of 10 slots for a 10-min record in 1-min data). | `meteoscreening.py` `_end_dates_to_middle` | [x], coarse records are no longer copied onto the fine grid (each record sits at its END slot only) |
| L178 | S2 | Mixed resolutions: difference-based tests see the back-filled copies as zero differences, so Hampel with `use_differencing=True` rejected 294 of 2880 slots of clean 10-min data with the notebook settings. A design issue of back-filling, not of Hampel | `meteoscreening.py` `_harmonize_timeresolution` | [x], same redesign as L177; resampling is time-weighted by record duration |
| L179 | S2 | After the L177 redesign, time-span windows spanned 10x in the coarse part of mixed data, and Hampel with differencing and increments z-score never tested coarse records | `meteoscreening.py` | [x], rolling and difference tests run per resolution period |
| L180 | S2 | Records off the finest resolution's grid (15 min after 10 min) were dropped without a message | `meteoscreening.py` | [x], grid step is the common divisor of resolutions and offsets; timestamp jitter is guarded (L186) |
| L181 | S4 | An overlapping resolution change counted more than 100 % coverage in resampling | `meteoscreening.py` `resample` | [x] |
| L182 | S4 | Re-running finalize with looser thresholds did not restore records removed by a stricter run | `meteoscreening.py` | [x] |
| L183 | S3 | `resample('1D')` raised `TypeError: Day < Minute` (pandas 3) | `meteoscreening.py` `resample` | [x] |
| L184 | S5 | Manual removal and `correction_setto_value` dates that match no record were silent | `meteoscreening.py` | [x], warns |
| L185 | S4 | QCF reports counted the empty slots between coarse records as missing records (45 % "missing" for one missing record) | `qaqc/qcf.py`, `meteoscreening.py` | [x], rows with NaN in the missing-values flag (and, since L190, a NaN value) are not records; a missing coarse record counts once |
| L186 | S2 | The common-divisor grid (L180) had no guard: three records 1 s late shrank it to a 1 s grid (millions of rows, MemoryError at 1 ms) | `meteoscreening.py` `_grid_seconds` | [x], raises when off-phase records shrink the grid below 1 s or above 20 slots per record |
| L187 | S2 | A correction after finalize rebased the detector onto the masked series, so later tests skipped removed records and a looser re-finalize restored them untested | `meteoscreening.py` `_set_corrected` | [x] |
| L188 | S5 | Per-period warnings (short period, untested records) never printed with default arguments | `meteoscreening.py` | [x] |
| L189 | S4 | Resolution periods of 2 records got flag 0 though nothing was tested; periods of 1 record NaN | `meteoscreening.py` | [x], fewer than 3 records stay untested with a warning |
| L190 | S4 | `FlagQCF` treated a row with a measured value but NaN missing-values flag as "not a record", so a hard-flagged spike passed | `qaqc/qcf.py` | [x], a row is "not a record" only if its value is NaN too |
| L191 | S5 | Tiny irregular input where frequency detection keeps no record crashed with an unrelated error (HEAD: `ValueError: min() iterable argument is empty`) | `meteoscreening.py` | [x], clear `ValueError` |
| L192 | S1 | GUI Meteo screening tab kept TIMESTAMP_END while potrad, the day/night split and the zero-offset correction expect MIDDLE: on 30-min data 6 of 144 records got the wrong day/night class, SW_IN_POT off by up to 54 W m-2 (single resolution too) | `gui/tabs/meteo_screening.py` | [x], the tab runs through `StepwiseMeteoScreeningDb` and uses the project's UTC offset (the only offset in the GUI) |
| L193 | S2 | GUI Meteo screening tab, mixed resolutions: records dropped by the majority-resolution grid, the coarse period lost at resampling, unweighted means, coarse spikes skipped by Hampel with differencing, empty slots counted in the QCF and filled by the zero-offset correction | `gui/tabs/meteo_screening.py`, `_screening_base.py` | [x], as L192 |
| L194 | S3 | GUI Meteo screening tab: a download without a majority resolution raised inside a slot; the tab kept the previous field's data and status | `gui/tabs/meteo_screening.py:188` | [x], as L192 |
| L195 | S5 | GUI screening tabs: absolute limits missing from the step picker | `gui/widgets/stepwise_method_params.py` | [x] |
| L196 | S2 | GUI screening tabs: saved correction rows were lost on project restore; `CorrectionsPanel.set_state` stored the rows, then `set_measurement` rebuilt the panel and overwrote them with defaults | `gui/widgets/corrections_panel.py` | [x] |
| L197 | S4 | GUI Meteo screening tab: Copy Python wrote a plain `StepwiseOutlierDetection` script instead of the `StepwiseMeteoScreeningDb` workflow | `gui/tabs/meteo_screening.py` | [x], library codegen `meteoscreening_to_code` |
| L198 | S4 | GUI Meteo screening tab: site coordinates were fixed when the download was loaded; later changes in Project settings had no effect | `gui/tabs/meteo_screening.py` | [x] |
| L199 | S2 | Hampel with `use_differencing=True, repeat=True`: a spike on a record whose neighbour is missing (first/last record, or next to a gap) is never tested, so it stays; its neighbour's double difference is about -spike and is flagged, and in the next iteration the following record pairs with the spike and is flagged too. The cascade runs to the next gap or the series end: 698-1436 of ~1440 records rejected on smooth 30-min TA with one +30 spike; a 3-day 10-min meteo screening kept 4 of 432 records. No cascade seen on the bundled flux data (noisier double differences). Affects the library, so the meteo screening notebook, `run_chain` L3.2 and the GUI Hampel, Stepwise and Meteo screening tabs | `preprocessing/outlier_detection/hampel.py` `_flagtests` | [x] (`82b0e449`), differences stay inside gap-free runs; a record at a run edge is tested against the linear extrapolation from its next two records (same noise as the central difference) |
| L200 | S4 | Time helpers shifted indexes by a nanosecond `Timedelta` (f95562dd, the pandas 3 Day-offset fix), so a microsecond index came back in nanoseconds: `convert_series_timestamp_to_middle`, `insert_timestamp` and the same-resolution path of `resample_series_to_freq`, and with them `StepwiseMeteoScreeningDb`. Unreleased; 33 tests in `test_meteoscreening_workflow.py` failed | `core/times/times.py`, `core/times/resampling.py` | [x] (`509c9292`), `freq_as_timedelta` returns the step in the index's unit where exact |

Notes: the notebook statements on the increments z-score (it does not compare across gaps) and on
`finalize_outlier_detection()` (it does not raise without tests) were wrong and are corrected.
`remove_nighttime_zero_offset` setting missing nighttime records to zero is deliberate and was
left unchanged.

# Round 8 — partitioning and MDS parity (2026-09-29 to 2026-10-17)

Found by comparing the four NEE partitioning ports and `FluxMDS` with native ONEFlux 1.3.7 and
REddyProc 1.3.4 runs on CH-DAV 2016/2019 and CH-LAE 2017-2019, and from 2026-10-17 also on
FLUXNET v1.3 sites (L214-L218). The harnesses live outside the repo in `diive-data/references/`
(`oneflux_parity`, `reddyproc_parity`, `mds_parity_oneflux`, `mds_parity_reddyproc`).

| ID | Tier | Finding | Where | Status |
|---|---|---|---|---|
| L201 | S2 | Nighttime REddyProc port capped E0 at 350 K, copied from the `grepl('Tair', TempVar)` branch of `sRegrE0fromShortTerm`. That branch never runs: `sMRFluxPartition` passes the temperature column as `FP_Temp_NEW`, so REddyProc always uses `MaxE0 = 450` (checked in native R with other column names; `parsE0Regression = list(MaxE0 = ...)` cannot override it). CH-DAV 2016: E0 231 instead of 281, annual GPP -1.3%; 2015 and the 10-year record moved too. Found by the REddyProc parity harness | `flux/partitioning/nighttime_reddyproc.py` | [x] (`0de38590`), bound 450; E0 fit is now an R `nls` port, results match native REddyProc to ~1e-15 |
| L202 | S4 | Daytime REddyProc port: `sdE0_smooth` lacked the GP variance factor. mlegp's nugget is the absolute variance `sdE0^2 * scale * sig2`; the port used `sdE0^2 * scale`, so the smoothed E0 SD was 50-84% too low. RECO/GPP were not affected (no bootstrap) | `flux/partitioning/daytime_reddyproc.py` | [x] (`b7522dc7`), with the mlegp optimizer ported (SFMT seed 0, nmmin + lbfgs); results match native REddyProc to ~1e-5 |
| L203 | S3 | Daytime REddyProc port: when the first window has fewer than 10 valid nighttime records, REddyProc starts the RRef series with the first finite `RRefFit` (the nighttime nls fit's RRef), because `fillNAForward(..., firstValue = E0Smooth$RRef[...])` partially matches `$RRef` to `RRefFit`; the port took the first estimated RRef. CH-LAE 2017: 4.25 vs 13.86 in windows 1-2 (latent there, no daytime data); CH-DAV 2016 without nighttime NEE on 1-10 Jan: RECO off by 0.5, GPP by 2.3, one extra LRC window. Found by the REddyProc parity harness (CH-LAE) | `flux/partitioning/daytime_reddyproc.py` | [x] (`654f9eee`), `_fit_rref_windows` takes the merged RRefFit; that case now matches to 1e-3 |
| L204 | S2 | Daytime ONEFlux port: a window with exactly 11 measured daytime records (enough to enter, one short of the 12 HLRC_LloydVPD needs) was skipped. ONEFlux's `nlinlts2` returns its default result there (parameters -9999, zero covariance, not None), so the window is not broken: k = -9999 sends the cascade on to HLRC_Lloyd. CH-LAE (17-20 % measured NEE): 1-6 windows a year lost, annual daytime GPP +1.5 %, RECO +9 % (2018). Found by the ONEFlux parity harness (CH-LAE) | `flux/partitioning/daytime_oneflux.py` `_nlinlts2` | [x] (`b76dd542`), returns ONEFlux's default result |
| L205 | S4 | Daytime ONEFlux port: the RMSEs of the three beta starting guesses were compared in float64; ONEFlux keeps them in a float32 table, where near-equal fits tie and the first guess wins. Changed parameters in 2 windows of CH-DAV 2016 (RECO/GPP up to 2.4e-4, until now put down to interpolation) and 1 of CH-LAE 2019, whose alpha was then carried to the next window (GPP up to 8e-3) | `flux/partitioning/daytime_oneflux.py` `_estimate_parasets` | [x] (`b76dd542`), float32 table; all fits and windows now match on CH-DAV 2016/2019 and CH-LAE 2017-2019 |
| L206 | S4 | Daytime ONEFlux port: a singular fit (`_BrokenWindow`) skips that window. ONEFlux's pipeline instead appends the window's 12-day night range (day_begin2, day_end2] to the site's error file and reruns the year with measured NEE there removed (`PipelineNEEPartitionDT.run`, `library.remove_errored_entries`), which changes up to ~6 neighbouring windows and the NEE uncertainty; the error file is shared by all u* percentiles of a year. The `_BrokenWindow` docstring says the two are the same. Not seen in any parity run (no singular fit occurred) | `flux/partitioning/daytime_oneflux.py` `_BrokenWindow`, `_estimate_parasets` | [x] (`5950f112`), user decision: match ONEFlux. ONEFlux rule: a fit is broken when `leastsq` returns no covariance (`cov_x` None: not converged after the 20x retry, `daytime.py:1146/1238/1344/1417/1493/1578/1645`); the exception carries `'{site}_{year}_{prod},{day_begin2:.0f},{day_end2:.0f}'` (`daytime.py:78`), which `PipelineNEEPartitionDT.run` appends to `11_nee_partition_dt_{site}.txt` and reruns (`wrappers.py:1689-1707`; the final pass reruns every year/percentile with the complete file). `remove_errored_entries` (`library.py:1030-1085`, called at `daytime.py:219`) sets NEE missing (nee, qcnee, nee_fqc, nee_fqcok) for julday in (begin, end] for every line of that site-year-product: cumulative, per year, shared by all percentiles of the product; the whole `flux_part_gl2010` reruns, so `uncert_via_gapFill` is recomputed; no rerun limit (each range empties its own window, so it ends). Only the pipeline does this; `runoneflux.py partition_dt` just fails. diive: `_partition_one_year` reruns the year with measured NEE removed in each range. Harness scenario `broken_window` (CH-DAV 2016, 2 broken fits, ranges (176, 188] and (240, 252] on both sides, 122/122 windows, all parameters identical); the harness replicates the pipeline loop with ONEFlux's own functions. All other runs byte-identical. Test in `test_partitioning_daytime_oneflux.py`. Not reproduced: ranges added by other u* percentiles of the same year (done since, see L211) |
| L207 | S1 | `FluxMDS` diurnal-cycle method (method 3) followed ONEFlux's Python `daytime.uncert_via_gapFill` instead of the C `gf_mds` the module claims to port. It matched the time of day on the clock hour, so a gap just after midnight lost the records before midnight (C takes them by record position), and its last stage grew the window by 3.5 days a side (14, 21, ... days) where C grows by 3 (13, 19, ...). Also summed with `np.mean` (pairwise) instead of in time order, 1e-15 off. CH-LAE 2019 NEE: 284 gaps with other samples, r 0.99963 (the "r ~ 0.9997" of the v0.91.0 changelog), annual NEE -112.21 vs -113.35 gC m-2; with extra long gaps -1.06 vs -4.17. Found by the gf_mds parity harness (`diive-data/references/mds_parity_oneflux`) | `gapfilling/similarity.py` `mds_gapfill_cascade` | [x] (`fa430eb3`), `edge='trim'` now follows gf_mds in full (positional diurnal samples, C window sequence, sequential sums); `'clip'` (daytime uncertainty) unchanged, byte-identical output. 65 parity runs bitwise identical; 3 tests in `test_uncertainty.py`. Follow-up: gf_mds's diurnal windows grow until they cover the record, so on a multi-year record a window of 1000+ days overflowed the `method*1000 + window` flag; `mds_granular_flag` now caps the window at 999 ("999+"). |
| L208 | S4 | `FluxMDS(vpd_in_kpa=False)` scaled hPa VPD to kPa and compared with 0.5 kPa; ONEFlux compares hPa with 5 hPa. At exactly 5 hPa apart the two disagree (5.154 - 0.154 = 5.0, not < 5; 0.5154 - 0.0154 = 0.49999999999999994 < 0.5), so such records entered the fill. 1-2 gaps per site-year, up to 0.34 W m-2 (CH-LAE 2018 H) | `gapfilling/mds.py` `run` | [x] (`fa430eb3`), the tolerance is scaled to hPa instead of the data; test in `test_gapfilling.py` |
| L209 | S4 | `FluxMDS` cannot reproduce how ONEFlux's `nee_proc` calls `gf_mds()`: it passes the gap-filled meteo drivers with their QC flags and `qc_gf_threshold = 0` (`nee_proc/src/dataset.c:4932`), so only measured driver values serve as look-up samples, while the record being filled compares against its own gap-filled value. FluxMDS has one column per driver: measured drivers leave such gaps to later methods, gap-filled drivers also admit gap-filled samples. CH-LAE 2017/2018/2019 NEE: 148/119/667 gaps differ, annual NEE 275.64/-40.10/-123.34 (nee_proc) vs 280.40/-36.71/-113.35 gC m-2 (measured drivers) or 279.63/-38.84/-114.56 (gap-filled drivers). H/LE are not affected (`energy_proc` clears the driver QC). Harness scenario `qc_pipeline` | `gapfilling/mds.py`, `gapfilling/similarity.py` | [x] (`fa430eb3`, `eed71d72`, `9b2a4f17`), opt-in `FluxMDS(swin_qc=, ta_qc=, vpd_qc=)` (QC > 0 is no sample, missing QC is; methods 1/2 only), cascade `sample_ok`, passed through `run_level41_mds`, `FluxConfig.mds_*_qc`, `run_chain` and codegen; qc_pipeline bitwise on CH-DAV 2016/2019 and CH-LAE 2017-2019; default unchanged. GUI: optional per-driver QC flag combos (default "(none)") in the MDS tab (`gui/tabs/gapfilling_mds.py`) and the flux chain's L4.1 (`gui/tabs/fluxchain.py`), shared helper `gui/widgets/driver_qc.py`; Copy Python and project save/restore include them, older projects restore to none |
| L210 | S4 | No REddyProc mode in `FluxMDS`. REddyProc 1.3.4 `sMDSGapFill` uses the same method and tolerances as ONEFlux `gf_mds` but four different fixed rules, so FluxMDS (a gf_mds port) matches it in only 90-94 % of NEE and 61-77 % of H/LE gap values (annual NEE within 6 gC m-2). With these four rules switched, REddyProc and FluxMDS agree to 2e-13 in all 46 runs of `diive-data/references/mds_parity_reddyproc/` (`emulate.py` proves the list is complete). How to add it (e.g. `rules='oneflux'|'reddyproc'` on `mds_gapfill_cascade` for `edge='trim'`, passed through `FluxMDS`, `run_level41_mds`, `FluxConfig`, codegen and the GUI): (1) look-up offsets +/-W*nperday inclusive instead of +/-(W*nperday-1) (`EddyGapfilling.R:158-161` vs `common.c:2484-2504, 2582`, diive `similarity.py:275-283`); (2) last look-up window +/-70 days instead of 77 (`EddyGapfilling.R:627, 631` vs `common.c:2935-2936`); (3) after the look-up stages, diurnal-cycle stages at +/-7, 14, ..., 210 days instead of 3, 6, 9, ... (`EddyGapfilling.R:635` vs `common.c:2937-2941`); (4) leave every gap longer than 60 days unfilled, wherever it is (`sFillInit`, `EddyGapfilling.R:85-96`; `fill_marginal_gaps=False` only covers leading/trailing gaps). Also note, untested: REddyProc applies the SW_IN clamp only when the column name contains 'Rg' (else a fixed 50 W m-2), and its Vekuri23 option uses the plain mean at night. Validate against the harness's REddyProc `default` runs | `gapfilling/similarity.py`, `gapfilling/mds.py` | [x] (`e2f4d1c6`, `3402ff99`), reopened 2026-10-17 (user decision): `FluxMDS(mode='reddyproc')`, cascade `rules='reddyproc'` (the four rules above), plain mean, record kept in its own sample. ONEFlux stays the reference: `mode='diive'` (default) builds on ONEFlux's rules, `mode='oneflux'` is bitwise ONEFlux. Harness variant `reddyproc` in `mds_parity_reddyproc/`: all 46 runs agree with REddyProc's default run in every gap value (max 1.7e-13, R long-double mean), annual sums equal, incl. the `gap70` runs (60-day rule). Tests in `test_gapfilling.py` (window ends, 60-day rule) |
| L211 | S4 | Broken daytime ONEFlux fits (L206) remove NEE only in the series being partitioned. ONEFlux keys its error file by `site_year_product` without the u* percentile, so a range removed in one percentile run is removed in all runs of that year (`library.py:1030-1085`, `pipeline/wrappers.py:1689-1707`). To reproduce it: `DaytimePartitioningOneFlux` takes extra day ranges to remove and reports the ranges it removed; `run_level42_daytime_oneflux` runs all USTAR scenarios of a year, collects the ranges, and reruns every scenario with the union until nothing new breaks (ONEFlux's loop). `run_chain`, codegen and the GUI flux chain tab go through `run_level42_daytime_oneflux`; the standalone partitioning tab (one series) is unaffected. Verify with a multi-scenario `broken_window` case in `oneflux_parity/` (ONEFlux ~3 min per percentile run). Only equals FLUXNET when the u* scenarios equal ONEFlux's percentile set. No fit broke in real data so far (CH-DAV 2016/2019, CH-LAE 2017-2019). Estimated ~2 h | `flux/partitioning/daytime_oneflux.py`, `flux/postprocessingchain/levels/level42.py` | [x] (`51748e0e`, `566481d7`). ONEFlux rule as implemented, per year: sweep the series in order. At a broken fit, add the window's night range and retry the same series (during the search ONEFlux keeps the outputs already written, so it resumes at the percentile that broke). After a sweep with a break, sweep again until one runs clean (ONEFlux's final pass with the complete file). "Reruns every scenario with the union" above is loose: a range found in one series is removed before the later series run, so the order decides which ranges are found. New function `partition_nee_daytime_oneflux_scenarios` (also `dv.flux`) instead of extra arguments on the class, which gained `removed_days` (`{year: [(begin, end), ...]}`). `run_level42_daytime_oneflux` (so `run_chain`) uses it. CUT/VUT: one L3.3 run is one product (constant or variable thresholds, earlier scenarios replaced), so all scenarios share every range. Unchanged output when no fit breaks. 5 tests in `test_partitioning_daytime_oneflux.py`, 1 class in `test_postprocessingchain.py`, mutation-checked. Harness scenario `broken_window_multi` (three CH-DAV 2016 percentile series, a range found in a later percentile must reach an earlier one) run 2026-10-16: both sides remove (240, 252] (found in 26.25) and (176, 188] (found in 73.75, applied to 26.25 and 50), same order. All daytime parameters identical in all three percentiles (122/132/122 windows), RECO/GPP within 3e-6, annual sums equal. It checks the sharing, not the discovery order |
| L212 | S4 | `examples/gapfilling/gapfill_comparison.py` passed `VPD_f`, which is in hPa in the bundled data, with `vpd_tol=0.5` and the default `vpd_in_kpa=True`, so MDS compared VPD within 0.5 hPa instead of 5 hPa and fell back to SWIN-only or the diurnal cycle more often. Found by the agent updating the examples for the MDS modes (2026-10-17) | `examples/gapfilling/gapfill_comparison.py` | [x] (`8054537f`), `vpd_in_kpa=False`; example runs |
| L213 | S3 | VPD unit errors in examples, the same kind as L212. (1) CH-LAE `VPD_T1_47_1_gfXG` from `load_exampledata_parquet_lae_level1_30MIN()` is in kPa (mean 0.29, max 2.81), but `examples/COOKBOOK.md` section 5, `flux/postprocessingchain/postprocessingchain_runchain.py` (~92-99) and `postprocessingchain_partitioning.py` (~58-72) divide it by 10 as if it were hPa, so MDS, the ML features and partitioning get VPD 10x too small. `postprocessingchain_composable.py` treats it as kPa in step 7c but says "hPa here" and passes `vpd_in_kpa=False` at L4.2 (~496-513). `FluxPostProcessingChain.ipynb` is correct. (2) CH-DAV `VPD_f` from `load_exampledata_parquet()` is in hPa (mean 3.2, max 32), but `flux/partitioning/partitioning_daytime_oneflux.py:65`, `partitioning_daytime_reddyproc.py:63` and `partitioning_comparison.py:67,75` pass it with the default `vpd_in_kpa=True` (comments say kPa), so the ports multiply it by 10 again. (3) `examples/flux/README.rst` (~109) passes `vpdcol='VPD_f'` to `RandomUncertaintyPAS20` without `vpd_in_kpa=False`. Fixing changes example results and the agreement numbers quoted in `examples/CATALOG.md` (e.g. "GPP r~0.96"), which need a re-run. Found by the stale-info pass over the examples (2026-10-17), units checked against the data | examples (see finding) | [x] (`3d2976d4`), CH-LAE VPD used as kPa (no division by 10, composable L4.2 without `vpd_in_kpa=False`), CH-DAV `VPD_f` passed with `vpd_in_kpa=False` in the three daytime partitioning examples and the `RandomUncertaintyPAS20` snippet. Daytime REddyProc GPP vs `GPP_DT_CUT_REF` r 0.970 -> 0.971 (CATALOG said 0.96, now 0.97) |
| L214 | S3 | Nighttime ONEFlux port at polar day and polar night: ONEFlux's `sunrs` returns NaN sunrise/sunset there, `compu`/`nomi` store the daylight flag as missing, so those records are never night. diive computes `(hr > sunrise) & (hr < sunset)`, which is False for NaN, so they count as night. FI-Var (67.75 N) 2024: 1046 extra night records (767 in December), E0 144.5 vs 124.9, RECO/GPP up to 2.0 umol m-2 s-1, annual GPP 591.6 vs 582.8 gC m-2; 2023: 322 extra records, RREF differs, max 0.81. Found by the oneflux_parity harness on FLUXNET v1.3 sites (2026-10-17); an in-memory patch (`experiments/polar_night_check.py`) restores parity | `flux/partitioning/nighttime_oneflux.py` `_partition_one_year` (~line 351) | [x] (`6b1cdf9b`, wiring `0cc8f3d6`), `sun_defined` mask: records without sunrise/sunset are never night. oneflux_parity: all 28 runs (CH-DAV, CH-LAE scenarios, 12 new site-years) match ONEFlux, previously matching runs unchanged |
| L215 | S2 | Daytime ONEFlux port, window with no measured night record: ONEFlux's `library.newselif` keeps record 0 when a selection is empty (`condition[0] = True`), so the window gets one night record, takes E0 from the previous window and uses the gap-filled `nee_f` of the year's first record as the Rref starting guess. diive selects nothing, the starting guess is NaN and the window is not fitted. FI-Var 2024 (10 June windows, polar day): 97 vs 107 windows; FI-Hyy 2024 (windows centred 21 and 23 July): annual DT GPP 1242.2 vs 1224.6; DE-Hai 2020 (window centred 21 July): annual DT GPP 1278.6 vs 1123.3 gC m-2, RECO/GPP up to 36 umol m-2 s-1. The port never receives gap-filled NEE, so the fix needs it (or at least its first value) as an input, and `run_level42_daytime_oneflux` would read it from L4.1. Found by oneflux_parity (2026-10-17); in-memory patch `experiments/daytime_port_gaps.py` restores parity | `flux/partitioning/daytime_oneflux.py` `_estimate_parasets` | [x] (`6b1cdf9b`, wiring `0cc8f3d6`), optional `nee_f` on `DaytimePartitioningOneFlux` (record-0 fallback with the year's first gap-filled NEE as Rref start), warning when a window has no night record and `nee_f` is missing; L4.2 passes the L4.1 gap-filled NEE (`gapfill_method`). oneflux_parity: all 28 runs (CH-DAV, CH-LAE scenarios, 12 new site-years) match ONEFlux, previously matching runs unchanged |
| L216 | S4 | Daytime ONEFlux port, E0 for a window with 10 or fewer night records: ONEFlux sets `lloydtemp_e0 = params_ok[4, i_ok-1]` but then uses the leftover local `e0`/`e0_se` of the last window that ran LloydTemp, which differs from the last accepted window when that LloydTemp window was rejected. diive uses `params_ok[i_ok-1]`. GF-Guy 2024: window of days 286-290 fits E0 282.6 and is rejected; ONEFlux uses 282.6 for the next two windows, diive 57.0; RECO/GPP up to 1.3 umol m-2 s-1, annual DT GPP 3172.0 vs 3175.4. A ONEFlux bug to reproduce (faithful port). Found by oneflux_parity (2026-10-17), same patch script | `flux/partitioning/daytime_oneflux.py` `_estimate_parasets` (~lines 495-528) | [x] (`6b1cdf9b`, wiring `0cc8f3d6`), `e0`/`e0_se` keep the last LloydTemp window's values in the E0set branch. oneflux_parity: all 28 runs (CH-DAV, CH-LAE scenarios, 12 new site-years) match ONEFlux, previously matching runs unchanged |
| L217 | S4 | Daytime REddyProc port: the stated tolerance ("mostly <1e-4, up to 0.02 in single half-hours, annual sums 0.001 %") is too tight for windows with few records. The known last-bit differences (R-on-Windows x87 `exp()` in the nighttime E0 fits, the GP smoother's last bit) get amplified there: FI-Hyy 2023 E0_w48 differs by 2.5e-5 relative and flips window 89 (17 records, REddyProc rejects with code 1005, diive accepts): RECO up to 3.2 umol m-2 s-1, annual RECO +1.72 %; AU-GWW 2023 window 71 (10 records) takes the alpha-fixed refit branch in diive only: annual RECO +2.06 %; FI-Hyy 2024 +0.09 %. Injecting REddyProc's E0 restores agreement to <=1.5e-5. Not a diive bug (CLAUDE.md: don't chase x87 exp). Nighttime bitwise everywhere. Found by reddyproc_parity on six FLUXNET sites (2026-10-17) | `flux/partitioning/daytime_reddyproc.py` | [-] won't fix (R x87 arithmetic). Tolerance text widened in CLAUDE.md and the `DaytimePartitioningReddyProc` docstring (`b0578184`) |
| L218 | S3 | Daytime ONEFlux port partitioned hourly data at their own resolution, documented as a deliberate deviation. ONEFlux duplicates an hourly year onto a half-hourly grid before `flux_part_gl2010` (`partition/library.py:1264-1287` `create_data_structures`: `numpy.repeat(..., 2)`, the first copy 30 min earlier, the 00:00 record's first copy paired with 23:30 of the previous day) and keeps the first copies for the hourly output (`pipeline/wrappers.py:1953-1960` `check_cleanup_dt`, `[::2]`). On the same hourly inputs the old port had 1-12 windows more or fewer, GPP off by up to 26 umol m-2 s-1 per record and annual DT GPP off by -1.2 % to +7.8 % (US-Ha1, US-MMS). Nighttime ONEFlux does not duplicate and was already bitwise. Found when the user asked for identical hourly results (2026-10-17) | `flux/partitioning/daytime_oneflux.py` `_run_shared` | [x] (`e17fae78`), hourly input is put on ONEFlux's grid (copies at END - 30 min and END, nperday 48) and the first copies kept; oneflux_parity: US-Ha1 2023/2024, US-MMS 2022/2023 (first real broken fit, same range both sides) and CH-DAV 2016 hourly match to float32 rounding, all 31 earlier runs byte-identical |
| L219 | S3 | Plotting bugs: `plotfuncs.has_twin` reads `ax.fig`, which does not exist (AttributeError; should be `ax.figure`, verified); `ScatterXY.plot` calls `plt.tight_layout()`, which targets the wrong figure in the GUI (CLAUDE.md rule, verified); `CompoundExtremesPlot.plot(legend=False)` still draws a legend; `HeatmapDateTime`/`HeatmapYearMonth.plot(ax_orientation=...)` mislabels the axes when it differs from the constructor value; `AleCurve.plot` takes a flat `title` kwarg instead of FormatStyle. Reported by the stale-docs pass of 2026-10-17 (docstrings were fixed, the code was left alone) | `core/plotting/plotfuncs.py`, `scatter.py`, `compound_extremes.py`, `heatmap_*.py`, ALE plot | [x] (`fa008e5d`), all five verified: `ax.figure` in `has_twin`; `ScatterXY` drops `plt.tight_layout()` (the real symptom was a 'layout changed to tight' warning on its constrained figure); `CompoundExtremesPlot` honours `legend=False` and `show_legend`; heatmap `plot()` raises on an orientation that differs from the constructor; `AleCurve.plot` takes `format_style` and raises on `title=`. Tests `TestL219PlottingFixes` (test_plots.py), `TestAleCurvePlotFormatStyle` |
| L220 | S3 | Analysis bugs: decoupling `saveplot` together with `ax` raises NameError; `BinFitterCP.showplot` raises UnboundLocalError with `n_bins_x=0` and `show_unbinned_data=False`, and its bin scatter ignores `bins_y_agg`; histogram method `'uniques'` puts the two largest values in one bin. Reported by the stale-docs pass of 2026-10-17 (docstrings were fixed, the code was left alone), not yet verified | `analysis/decoupling.py`, `fits/fitter.py`, histogram | [x] (`7e28c9e6`), all three verified: decoupling uses `ax.figure` when saving; `BinFitterCP.showplot` initialises `line_xy` and plots `bins_y_agg`; histogram `'uniques'` adds a final edge so the largest value has its own bin. `timelag_analysis.analyze_gas` now expects one bin per distinct lag, keeps at least two bins when trimming fringes and raises a clear error for fewer than 2 distinct lags (time-lag example result unchanged). Tests in test_analyses.py, test_fits.py, test_histogram.py, test_timelag.py |
| L221 | S4 | Input mutation and verbosity: `dv.times.resample_to_monthly_agg_matrix` renames an unnamed input series in place; `io.binary.get_encoded_value_series` writes 0 into the caller's series at NaN positions (and is exported on `dv` but not from `io.binary`); `times.vectorize_timestamps` calls `info(...)` without `verbose=` (CLAUDE.md rule). Reported by the stale-docs pass of 2026-10-17 (docstrings were fixed, the code was left alone), not yet verified | `core/times/resampling.py`, `io/binary/extract.py`, `core/times/times.py` | [x] (`7e05d0bc`), both mutations removed (tests in test_resampling.py and new test_binary.py), `get_encoded_value_series` exported from `diive.io.binary`, `vectorize_timestamps` passes `verbose` |
| L222 | S4 | The RH offset correction description (`qaqc/measurements.py`, a GUI-visible `CorrectionSpec` string) says the daily mean of values above 100 % is removed. The code removes that mean minus 100, interpolated across days. Reported by the stale-docs pass of 2026-10-17 (docstrings were fixed, the code was left alone), not yet verified | `qaqc/measurements.py` | [x] (`7e05d0bc`), description rewritten from the code |
| L223 | S4 | Stale private examples and runtime text: `gapfilling/longterm.py` `_example_longterm_*` pass feature-engineering kwargs that now reach the regressor; `core/dfun/frames._example_convert_matrix_to_longform` calls `dv.resample_to_monthly_agg_matrix` (real name `dv.times.resample_to_monthly_agg_matrix`); `__main__`/example blocks in `core/io/filereader.py`, `core/io/files.py` and `gapfilling/longterm.py` use personal local paths; `core/ml/common.trainmodel` prints the old "short scattered gaps" framing (contradicts CLAUDE.md); a commented-out block in `corrections/offsetcorrection.py` writes PNGs to a personal Desktop path. Reported by the stale-docs pass of 2026-10-17 (docstrings were fixed, the code was left alone) | listed files | [x] (`a6805bac`), stale private examples and `__main__` blocks with personal paths removed (longterm.py, filereader.py, files.py, io/formats/meteo.py), frames example and trainmodel text fixed, dead Desktop-path block removed; also two GUI `test_size` tooltips with the old framing. No personal identifiers left in diive/ |
| L224 | S4 | Example site coordinates: the chain examples and the chain notebook load CH-LAE data but pass 47.41887 / 8.491318 (CH-HON), labelled CH-LAE in some places (real CH-LAE 47.478333 is used in the self-heating examples); several CH-DAV examples use latitude 47.286417 (one comment says CH-DAV), while CH-DAV is 46.815. Fixing changes example results (potential radiation, day/night, partitioning). Reported by the stale-docs pass of 2026-10-17 (docstrings were fixed, the code was left alone); needs a user decision | examples/, notebooks/FluxPostProcessingChain.ipynb | [x] (`767c3fb4`), coordinates from the FLUXNET v1.3 BIF files: CH-LAE 47.478333 / 8.364389, CH-DAV 46.81533 / 9.85591. 47.286417 / 7.733750 were CH-OE2. Fixed in 13 examples, COOKBOOK and the chain notebook; changed examples run |
| L225 | S4 | Left over from fixing L219-L224: tests/test_outlierdetection.py, test_createvar.py, test_analyses.py and test_timestamp_shifts.py load CH-DAV data with CH-OE2 coordinates (47.286417 / 7.733750) next to hard-coded expected numbers; `examples/flux/lowres/flux_hqflux.py` loads CH-CHA data with wrong coordinates labelled CH-DAV (no CH-Cha BIF at hand); standalone `CompoundExtremesPlot` and `dielcycle.py` call `self.fig.tight_layout()` on a constrained figure (layout warning, as L219 #2); `Ale2DResult.plot` and `DriverAnalysis.plot_shap`/`plot_lagged`/`plot_scale_resolved`/`plot_convergence` still take a flat `title`; `MeasurementOffsetFromReplicate._find_best_offset` calls `detail()` without `verbose`; `io/formats/fluxnet.py` `_example_format_eddypro_fluxnet_file_for_upload` uses `F:\TMP` paths; `timelag_analysis` can still hit numpy's gradient error when the histogram range filter keeps one bin | listed files | [x] (`fa008e5d`, `7e28c9e6`, `7e05d0bc`, `a6805bac`, `767c3fb4`), all fixed: the CH-DAV tests use the CH-DAV BIF coordinates (46.81533 / 9.85591; expected counts and sums updated after a plausibility check, e.g. annual SW_IN_POT +0.72 % for the 0.47 deg shift south), test_timestamp_shifts uses synthetic OE2 curves and stays; flux_hqflux uses the CH-CHA tower (47.210222 / 8.410444, Swiss FluxNet site page); the chain renaming test uses the CH-LAE BIF coordinates; CompoundExtremesPlot and DielCycle no longer call tight_layout on their constrained figure; Ale2DResult.plot and DriverAnalysis plot_importance/plot_lagged/plot_scale_resolved/plot_convergence take format_style and reject a flat title; MeasurementOffsetFromReplicate and WindDirOffset take verbose; the fluxnet.py private example with F:\TMP paths is removed; the time-lag histogram range filter keeps all bins with a warning when it would leave fewer than 2. Tests added for each |

# Round 9 — meteoscreening notebook production check (2026-10-18)

Review of `notebooks/DatabaseInfluxStepwiseMeteoScreening.ipynb` and the code it calls, without
database access. The notebook ran end to end through a fake `InfluxIO` subclass (real
`download`/`upload_singlevar`/`delete` code and the real influxdb-client serializer, only the
network replaced) in 14 synthetic CH-HON scenarios for March 2026: TA 10-min, 1-min and mixed,
several fields, a field without data, gaps, SW_IN, RH > 100 %, precipitation with `'sum'`, and the
CET->CEST switch. Each scenario ran as-is and with every commented-out step switched on. No cell
raised. What held: resampled values equal an independent time-weighted aggregate of the raw
records, END labels, UTC conversion both ways, the delete predicate (site, measurement, varname,
data version) and its range, NaN rows not written, the round trip returning the screened values,
multi-field isolation, caller frames left unmodified, the skip-outlier-detection path, and all 29
docs anchors. The repro scripts are kept outside the repo.

| ID | Tier | Finding | Where | Status |
|---|---|---|---|---|
| L226 | S1 | Hampel with `use_differencing=True, repeat=True` cascades into good data. The gap-free runs are computed once from the input (deliberate since L199, so a spike cluster cannot shelter itself), but records rejected by earlier iterations are dropped before differencing, so the next iteration differences across the new hole with uneven spacing. On a diurnal ramp that no longer cancels. Notebook settings (`'7D'`, 5.5, day/night): 7 bad 10-min TA records -> 134 rejected (~22 h); a +2 degC step in 1-min TA -> 1469 rejected; clean 10-min SW_IN -> all 2152 daytime records rejected (uploaded monthly mean -4.0 W m-2 vs 131.5 raw, only the night offset left); clear-sky SW_IN: 107 rejected in pass 1, 4452 of 4464 after 82 iterations. Single passes with freshly computed runs reject only 4 on the 7-record case, but then 3 of the 7 bad records stay (the sheltering L199 avoided), so the fix needs a design choice. Library bug: also `run_chain` L3.2 and the GUI Hampel, Stepwise and Meteo screening tabs | `preprocessing/outlier_detection/hampel.py` `_input_segments` / `_flagtests` (`:182`, `:301`) | [x] (`8e8943aa`), runs are recomputed every iteration from the current series, so a removed record ends a run like an input gap and edge records use the one-sided extrapolation; one or two records left between two such holes are compared with the line across them. Input gaps are never bridged. Blocks of 3-4 bad values are removed, in blocks of 5+ only the outer ones (documented in the class docstring). repeat=False bit-identical. Repros: 134 -> 4, step 1469 -> 2, clear-sky SW_IN 4452 -> 107. `test_outlierdetection` double-diff case 227 -> 223. Tests: `tests/test_hampel_cascade.py` |
| L227 | S2 | `InfluxIO.upload_singlevar` deletes synchronously, then writes through the batching `WriteApi` without an `error_callback`. Batch errors (400 field-type conflict, 5xx or timeouts after the retries) are only logged, and `success("Upload finished.")` prints inside the `with` block, before the batch is flushed. Result: the period is deleted, nothing is written, the method returns normally. `max_close_wait` stays at the default 300 s while one HTTP request may take 999 s (`connection.py`), so a slow write is force-closed the same way. Fix: `write_options=SYNCHRONOUS` (or an error callback that raises), success only after the write, and a written-points check | `core/io/db/influx/influxio.py:159-177` | [x] (`03b35c9a`), synchronous writes in chunks of 5000, a failed write raises RuntimeError naming the deleted period, success only after the write. `get_client` retries connection errors, 429 and 5xx (WritesRetry, POST included) |
| L228 | S1 | Notebook Run All runs five outlier tests with fixed settings (cells 40-53: Hampel, z-score, rolling z-score, local SD, increments z-score), then finalizes and uploads with delete-before-upload. Cells 2 and 32 say Run All does not change data. True for clean TA and RH with Gaussian noise, false otherwise: SW_IN loses all daytime data (L226); precipitation loses all rain to the z-score with `repeat=True` (239.3 mm -> 0.0 mm, 274 of 274 rain records; 53 removed even with `repeat=False`); TA with t(3) noise loses 22 of 4464 records; each Hampel spike also costs both neighbours (6 spikes -> 12 more records, 2 half-hours NaN; `tests/test_meteoscreening_workflow.py` uses `n_sigma=28` for that reason). Either comment out the tests too or say Run All screens with these settings and which variables they do not suit | notebook cells 2, 32, 40-53 | [x] (`deec2a7a`), notebook v14: all outlier tests commented out, each with a note on the variables it does not suit |
| L229 | S2 | Committed flags are applied only by `finalize_outlier_detection()`. `resample()` reads `_series_hires_cleaned`, which only finalize changes, so tests + `addflag()` without finalize give an unscreened result, still tagged `data_version='meteoscreening_diive'` (a 60 degC spike averaged into a 30.2 degC half-hour), with no warning. Finalize likewise ignores a test that ran but was not committed. `finalize_outlier_detection()` without `start_outlier_detection()` raises a bare `KeyError: '<field>'` | `preprocessing/qaqc/meteoscreening.py` `resample` (`:1447`), `finalize_outlier_detection` (`:1557`) | [x] (`4c57fdfd`), `resample()` warns about flags added since the last finalize (a warning, not an error: resample also runs legitimately without tests), finalize warns about an uncommitted test, finalize without start raises RuntimeError |
| L230 | S1 | `start_outlier_detection()` after a finalize (a notebook re-run of the detection section) keeps the old flag columns: `detect_new_columns` keeps flags already in `data_detailed`. A test dropped in round 2 still removes its records via QCF; re-running the same test with other settings makes finalize raise "identified as duplicate, but is not identical"; and the new detector starts from the QCF-filtered series (`:288`), so records removed in round 1 are never tested again, against the finalize docstring | `preprocessing/qaqc/meteoscreening.py:288`, `:1557-1560` | [x] (`4c57fdfd`), a new round drops the previous flag columns and starts from the corrected, not QCF-filtered series |
| L231 | S4 | A correction after finalize brings back records the QCF removed, until the next finalize: `correction_setto_value` over a removed record restores it, and `correction_remove_nighttime_zero_offset` returns a QCF-rejected night record as 0.0, which `resample()` then uses. Only empty grid slots are re-masked (`_set_corrected`). The `set_corrections` docstring says removed records stay removed. Zeroing *missing* night records stays deliberate (Round 7 note) | `preprocessing/qaqc/meteoscreening.py:997-1008`, `:1141-1154`, `:1270-1273` | [x] (`4c57fdfd`), `_set_corrected` re-masks records with QCF = 2 that had a value in the download |
| L232 | S4 | The notebook's upload check (cells 97-99) checks only the frequency. It passes a half-period shift (:15/:45 stamps still give 30min), an END/START mislabel, and stale values at the edges (L233). After a failed write (L227) the re-download is empty and the loop prints nothing, no FAILED line. Compare `check_detailed[v][v]` with `mscr.resampled_detailed[v][v].dropna()` on the index, and the point counts | notebook cells 97-99 | [x] (`deec2a7a`), cell 99 compares stamps, count and values with `resampled_detailed` and prints FAILED for a variable missing after upload |
| L233 | S4 | The delete range is the first to last stamp of the uploaded frame, not START-STOP. When the raw data end before STOP (gap at the end of the period), old screened values after the last uploaded stamp survive (scenario: raw missing 03-31 23:10 to 04-01 00:00, old values at 23:30 and 00:00 kept and returned by the round trip). Cell 95 says existing screened data are overwritten. Values uploaded before the L153 fix (half a period early) just before the first new stamp survive the same way when a month is re-screened | `core/io/db/influx/influxio.py:129-145`, notebook cell 95 | [x] (`03b35c9a`, `deec2a7a`), `upload_singlevar(delete_start=, delete_stop=)` (both ends included, stamps outside raise), the notebook passes START/STOP |
| L234 | S4 | `InfluxIO.download` merges several tables of one variable (different tag sets) with `combine_first`, so the table Influx returns first wins at shared timestamps; the comment at `:305` says the last entry is kept (repro: `gain="1"` 5.0 and `gain="1.02"` 6.0 at the same stamps -> 5.0). The download has no site filter: in a bucket shared by sites, two sites with the same varname merge into one series, `_extract_tags` joins the site tag to `'ch-hon,ch-oth'`, the one-site check passes, and the delete matches nothing. The notebook uses `{SITE}_raw`, so only the first part can reach it | `core/io/db/influx/influxio.py:305`, `:339-343`; `preprocessing/qaqc/meteoscreening.py:1705-1718` | [x] (`03b35c9a`), the table that starts later wins (then tag order), a warning lists conflicting stamps and tags, a comma-joined site tag is rejected before the delete. No site filter added to the download (buckets are per site) (Round 14: broken with the real influxdb-client, see L299) |
| L235 | S4 | `resample(agg='sum')` returns partial sums for partly covered periods (1-min data, 15 of 30 minutes -> 1.5 instead of 3.0). For 10-min data the "fewer than three slots, one is enough" rule overrides `mincounts_perc=.5`, so one record of three passes as a 30-min sum. The same 10-min records give NaN when the download also holds 1-min data (finer grid), so the result depends on the other resolutions. Documented, but it underestimates precipitation silently | `preprocessing/qaqc/meteoscreening.py:1466-1476` | [x] (`4c57fdfd`), coverage in seconds of the kept records, the one-record rule only for 'mean'. Single-resolution means bit-identical in 432 comparisons, except data that hold no complete target period |
| L236 | S4 | Window time spans are not "one week at any data resolution" (notebook cells 32, 40, 46, 49). `LocalSD` converts `'7D'` to records on the full series and rolls that count over the day-only or night-only subset: in January the window covers 16-20 days (day) and 10-13 days (night). Hampel and zScoreRolling roll over the series with missing records dropped, so their windows stretch across gaps | `preprocessing/outlier_detection/localsd.py:178`, `:343-357`; `hampel.py:301`; `zscore.py:347` | [x] (`8e8943aa`, `deec2a7a`), docs only: Hampel, zScoreRolling and LocalSD docstrings and the notebook text say what the window covers. Behaviour unchanged |
| L237 | S4 | Notebook text and defaults: (1) the offset comment "(CET, winter time)" invites 2 in summer; the code uses one fixed offset everywhere (download, potrad, upload), so for loggers on CET all year 1 is right across 29 Mar, and a summer value of 2 shifts START/STOP and typed dates by 1 h and leaves a 1 h gap/overlap between runs; (2) cell 65 "run it before corrections" is only needed before resampling; (3) QCF=1 never occurs in this workflow (all tests give 0/2); (4) `mincounts_perc` is not explained and differs: notebook 0.5, library and codegen 0.25, GUI 0.9; (5) GUI Hampel window default is 624 records (13 days only at 30 min, 10 h on 1-min data), library `'13D'`; GUI day/night off, library on; (6) header still v13 (27 Sep) after the 17 Oct edit; cell 6 keeps commented personal/institutional `DIRCONF` paths | notebook cells 3, 5, 6, 65; `gui/tabs/meteo_screening.py:150`; `gui/widgets/stepwise_method_params.py:106` | [x] (`deec2a7a`), notebook text fixed (offset, finalize order, QCF values, mincounts_perc, header, paths). GUI defaults left on purpose: the Hampel window spinbox takes integers and is shared with L3.2/Stepwise (tooltip extended), day/night stays off because without a site the GUI has (0, 0), mincounts 0.9 was set in 262a8910. MANUAL notes added |
| L238 | S5 | An all-NaN frame (every record rejected) deletes the period, writes 0 points and prints "Upload finished." without a warning. An empty frame raises a bare `IndexError` at `var_df.index[0]` | `core/io/db/influx/influxio.py:130` | [x] (`03b35c9a`), empty frame raises ValueError before the delete, all-NaN frame warns that nothing was written |
| L239 | S1 | Hampel with `use_differencing=True` on shortwave radiation: the rolling median and MAD run on the whole series (deliberate, CLAUDE.md day/night convention) and only the threshold differs per period. In a 7D window the near-constant night double differences dominate the MAD, so the band is far too narrow for daytime. Clean cloudy 10-min SW_IN loses 1276 of 2152 daytime records with `repeat=False` (the same daytime records tested alone lose 2). Found while fixing L226. The notebook now tells users to raise `n_sigma_daytime` for radiation. Options: per-period MAD for Hampel (breaks the convention's "no-op" statement), or a documented higher daytime default for radiation | `preprocessing/outlier_detection/hampel.py` `_flagtests` | [x] (`8044131c`, `707e37ad`), checked against ONEFlux `qc_auto/src/spike.c` (`set_spikes`): ONEFlux computes median and MAD of the double differences per period (night pass, then day pass, other period blanked), in fixed 624-record blocks, z = 5.5 for removal. diive now does the same per period inside its rolling window (same span, other period blanked); global mode unchanged. Unlike ONEFlux, transition records are not counted in both periods: tested, that rejected 111 of 124 dawn/dusk records of SW_IN against the near-zero night MAD (ONEFlux runs this test only on NEE/H/LE). Night keeps the 20 W m-2 potential-radiation rule (user decision), so radiation still loses a few sunrise/sunset records counted as night (synthetic SW_IN: 90 per month). Before -> after: synthetic cloudy 10-min SW_IN daytime rejections 1625 -> 0 (repeat=True 2130 -> 0), real 1-min SW_IN 824 -> 110, CH-DAV 2022 LE_f 597 -> 239, NEE, Tair, RH within a few records. Two expected values in `test_outlierdetection` changed (92 -> 95 rejected, all planted spikes; 223 -> 225). Tests: `TestDayNightStatistics` |

# Round 10 — meteoscreening notebook, second production check (2026-10-18)

Second review after the Round 9 fixes (`8e8943aa`..`d3618420`), again without database access:
73 notebook runs through the fake `InfluxIO` (round-1 scenarios plus re-screening an uploaded
month, an injected write failure, cells run out of order, '1h'/'1D' targets, tag changes,
offsets 0 and 2, spike clusters), an adversarial review of the five fix commits against HEAD~5,
a review of corrections, analysis, reports and codegen, and a user-view review of notebook v14.
What held: resampled values against an independent computation (max diff 4e-15), upload frames,
delete range = [START, STOP], re-screening removes all old values in that range, a failed write
raises and cell 99 says FAILED, the L229-L231 fixes, single-resolution means identical to HEAD~5,
Hampel speed (one year of 1-min data 2.0 s), reports counting records, plots under Agg, the
generated code reproducing the object's result, all 30 docs anchors.

| ID | Tier | Finding | Where | Status |
|---|---|---|---|---|
| L240 | S1 | Regression from the L226 fix: with `repeat=True` a run of one or two records between a removal hole and a series end or an input gap is never tested (the island line test needs kept records of the same input run on both sides). Blocks of 3-4 bad values next to an end or gap keep their middle values, where HEAD~5 removed them, against the class docstring. In the stepwise chain every record an earlier test removed is an input gap for Hampel, so this hits the notebook path: absolute limits then Hampel '7D' 5.5 keeps a 24.5 degC spike (neighbours ~9.5) that HEAD~5 removed | `preprocessing/outlier_detection/hampel.py:333` | [x] (`8044131c`), after the first pass a run of 1-2 records (or 3 at a series end or input gap) with kept records of its input run on one side only is compared with the line through the nearest two records on that side (they must belong to a run of 3+). Input gaps are never crossed. h3 sweep: 96 cases with bad records left -> 0, same good records lost. L226 repros unchanged, repeat=False bit-identical. Side effects in the class docstring: 1-3 records between a level shift and a gap within 4 records go too, a few more sunrise/sunset records on clear-sky SW_IN with random gaps |
| L241 | S1 | A stale resample is uploaded without warning. `finalize_outlier_detection()`, corrections and `start_outlier_detection()` leave `_resampled_detailed` as it was, so going back after cell 91 (e.g. remove a spike, addflag, finalize) and then running the upload sends the old values, spike included. Cell 99 prints PASSED because it compares with `resampled_detailed`, not with the current screened data | `preprocessing/qaqc/meteoscreening.py` (`_resampled_detailed`), notebook cells 91, 96, 99 | [x] (`6842f115`), `_invalidate_resampled()` on start, finalize and every correction; `resampled_detailed` and `showplot_resampled` then raise until `resample()` runs again. The notebook upload stops before any delete |
| L242 | S2 | START/STOP on the period boundary. Cell 5 says START is included, which invites `'2026-03-01 00:00:00'`. Stamps are END, so the record ending at 00:00 belongs to February, it gets resampled into a 03-01 00:00 value, and the delete [START, STOP] removes February's stored value there (1-min: lost, 1 of 30 records; 10-min: replaced by a 1-of-3 mean; '1D': February's last day lost). Cell 99 then reports a false FAILED (the check reads [START, STOP), the upload wrote STOP). A STOP that is not on a `RESAMPLING_FREQ` boundary makes the upload raise "timestamps outside the delete range" (fails safe, undocumented). The `:01` seconds in the template are the only guard and nothing explains them | notebook cells 5, 6, 95, 96, 99; `core/io/db/influx/influxio.py` `upload_singlevar` | [x] (`707e37ad`), notebook v15: cells 5/6 explain the boundary + 1 s rule, cell 9 raises unless START and STOP are a RESAMPLING_FREQ boundary + 1 s, cell 98 reads the delete range |
| L243 | S2 | Run All on a month that was already screened replaces the screened values with unscreened data (all tests are commented out since v14, the upload deletes [START, STOP] first), and cell 99 prints PASSED. Nothing in the settings stops the upload | notebook cells 2, 96 | [x] (`707e37ad`), `UPLOAD = False` by default. The refusal of variables without an outlier test or changed record (`UPLOAD_UNSCREENED`) was removed again in v16 (`4d1f48fb`): a variable that needs no outlier removal is screened too, and the `UPLOAD` switch is enough (user decision) |
| L244 | S1 | Nighttime zero offset at sites in polar day: `potrad` sets the minutes vacated by the solar-noon shift to 0 (faithful ONEFlux `shift`), so one 1- or 10-min record per day near midnight has SW_IN_POT = 0 and counts as night. The correction zeroes it and uses its real value (17-19 W m-2) as that day's offset: 68.35 N, June, 10-min data -> daily mean 15-17 W m-2 too low. 30-min data not affected. The fix belongs in the correction's night detection, not in `potrad` | `variables/radiation.py:150`; `preprocessing/corrections/offsetcorrection.py:253`, `:268`, `:277` | [x] (`1327ae47`), `_midnight_shift_zeros`: a short night run at midnight with daytime on both sides counts as day, so it is not zeroed and gives no offset. A day without night now gets offset 0 (30-min polar-day data gave all NaN). potrad unchanged. 168 of 210 runs bit-identical, the 42 others are polar-day runs. Repro: daily error -15 W m-2 -> +2 (the sensor offset) |
| L245 | S4 | The upload retries (L227) stop 180 s after the client is created: `WritesRetry` fixes `retry_timeout = now + max_retry_time` in its constructor and `new()` copies it, and `get_client` builds one client per upload. A 5xx or connection error later than 3 min into an upload, or a write that hits the 999 s read timeout, raises at once (loudly). The `get_client` docstring says "retried up to 5 times" | `core/io/db/influx/connection.py:32` | [x] (`cbd8cc72`), `PerRequestWritesRetry` starts each request's deadline at its first failure, `max_retry_time` 5 * (999 + 30) s |
| L246 | S4 | A correction after finalize on a record missing in the download (QCF = 2 from the missing-values flag) depends on call order: zero offset or `setto_value` before finalize -> NaN, after finalize -> 0.0 (or the set value) and resample uses it, after a further finalize -> NaN again. The L231 comment calls zeroing missing night records deliberate. The class never zeroes records absent from the download at all (empty grid slots stay empty since 80e63b26), so the comment is also imprecise | `preprocessing/qaqc/meteoscreening.py:1022-1029` | [x] (`6842f115`), every QCF = 2 record stays NaN after a correction, comment fixed |
| L247 | S4 | RH offset correction: the daily offset is interpolated and then `ffill().bfill()`, so one foggy day (2 h at 103 %) lowers every record of all days in the run by 3.0, including days with no value above 100. The result depends on the download window. Not documented | `preprocessing/corrections/offsetcorrection.py:166` | [x] (`1327ae47`), docs only: `ffill().bfill()` dates from the function's first commit (3918d0a6) and fits sensor drift, the docstring now says one foggy day lowers all days and the result depends on the period screened |
| L248 | S4 | `correction_setto_value` silently ignores entries `flag_manualremoval_test` rejects: a `pd.Timestamp` entry sets 0 records without warning (ManualRemoval raises TypeError), and a 3-element list is used unconverted as a MIDDLE range (END 12:00 skipped, 12:10-13:00 set) | `preprocessing/qaqc/meteoscreening.py:680` (`_end_dates_to_middle`); `preprocessing/corrections/setto.py:111-115` | [x] (`6842f115`), `_date_spec_bounds` checks setto dates with the ManualRemoval messages, also in `set_corrections` before anything is undone |
| L249 | S4 | `correction_set_exact_value_to_missing` uses exact float equality: float32 0.1 shows as `0.1` in cell 84's `value_counts`, but `values=[0.1]` sets 0 records. 0 and -9999 match. Whether real data arrive as float32 is not checked | `preprocessing/corrections/setto.py:48` | [x] (`1327ae47`), `np.isclose(rtol=1e-6, atol=0)`, 0 matches only 0 |
| L250 | S4 | Notebook v14 text and checks: (1) cell 90 says kept records "must cover" `mincounts_perc`, but 10-min means pass with 1 of 3 records at 0.5 (documented one-record rule); (2) cell 32 says the example settings suit clean air temperature, but trim low (`lower_limit=10`) rejects 52 % and LOF 45 valid records; (3) the per-test notes miss LOF on precipitation (44 rain records, 29 % of the rain) and z-score with day/night on SW_IN (dawn/dusk records counted as night: 39 at 10-min, 250 at 1-min); (4) cell 3 "any offset gives correct results" holds only for sub-daily `RESAMPLING_FREQ`; (5) "for loggers on CET all year" misleads, the raw data in the database are UTC already; (6) a field with every record rejected gets "FAILED ... not in the database after upload" in cell 99, which reads like a write failure; (7) cell 93 prints a false FAILED for '1D' (`DetectFrequency` gives '24h', `to_offset('24h') != to_offset('1D')`) | notebook cells 3, 32, 42, 54, 90, 93, 97, 99 | [x] (`707e37ad`), notebook v15 text and cells 93/97/99 fixed as listed |
| L251 | S5 | On mixed grids the zero offset and `analysis_potential_radiation_correlation` evaluate `potrad` at the grid slot (END - grid/2, 1-min mean), not at the record's own middle and period, as `_potential_radiation` already does for the QCF: two coarse sunset records (8.7 and 11.6 W m-2) are zeroed, consistent coarse days correlate at 0.99963 instead of 1.0 | `preprocessing/qaqc/meteoscreening.py:1210`, `:1406` | [x] (`1327ae47`, `6842f115`), record-correct potential radiation via the new `swin_pot` parameter and `_potential_radiation(utc_offset=)`; single-resolution data unchanged |
| L252 | S5 | After finalize every correction prints its report twice (the second, quiet call at `:1177`), the second time counting records the QCF removed. `info()` in `setto.py` is called without `verbose=`, so `verbose=0` does not silence it (CLAUDE.md verbose rule) | `preprocessing/qaqc/meteoscreening.py:1177`; `preprocessing/corrections/setto.py:66`, `:162` | [x] (`1327ae47`, `6842f115`), the quiet second call runs with global verbosity silent, setto functions take and pass `verbose` |
| L253 | S5 | `InfluxIO` with an incomplete config folder: an empty YAML in `filegroups/` raises AttributeError (`config.py:69`), a missing `units.yaml`/`dirs.yaml` raises FileNotFoundError although download and upload do not use them; an empty `dbconf.yaml` would raise a TypeError in `get_client` (read, not run) | `core/io/db/influx/config.py:69`, `connection.py` | [x] (`cbd8cc72`), `read_dbconf()` names missing values, empty filegroup files raise a ValueError naming the file, units.yaml/dirs.yaml optional |
| L254 | S5 | Pathological input: when frequency detection labels records after isolated gaps as 1200 or 2400 s (30 % of 10-min stamps missing), the new 'mean' coverage rule with `mincounts_perc=1` keeps a half-hour holding one 10-min record (HEAD~5: NaN), and `_covered_seconds` counts 1200 s for it | `preprocessing/qaqc/meteoscreening.py` `resample`, `_covered_seconds` | [x] (`8b79e17e`), fixed in `detect_freq_groups` (pass 4, `_join_resolution_periods`): a run of 12+ records with one resolution is a resolution period, every other record joins the coarsest neighbouring period that its own two spacings and the stretch back to that period are whole multiples of. Random holes (10-50 % of 10-min records) now give one 600 s group with no record dropped (before: up to 751 of 2251 records unassigned and runs labelled 1200-3000 s); 30 mixed 10-min/1-min cases with holes: 16 records wrong, all at the change itself (before 11580, 7461 of them unassigned). Bundled datasets unchanged, CH-LAE NEE with its gaps: 2627 unassigned -> 0. A genuine resolution lasting fewer than 12 records now joins its neighbours (documented). `DetectFrequency` does not use this function |

# Round 11 — meteoscreening, third production check (2026-10-18)

Third review after the Round 10 fixes (`8044131c`..`23639913`), without database access: 58
notebook v15 runs on the fake `InfluxIO` (a year of 10-min data, a month of 1-min data, two fields
at different resolutions, month boundaries, offsets 1/-5/5.5, cells run twice or out of order),
an adversarial review of the Round 10 commits against their parents, 1340 random cases of
`StepwiseMeteoScreeningDb` checked against independent reference code, and a review of the GUI
meteo screening tab and Copy Python. What held: resampled values against an independent
computation (max diff 1e-13), upload frames, delete range = [START, STOP], neighbouring-month
values surviving, round trips, re-run cells, every record at its own END slot and empty slots NaN
through every step, records_count and QCF reports, caller frames untouched, restart and
re-finalize equal to a fresh object, the stale-resample guard after successful resamples, the
per-request retries, Copy Python reproducing the GUI result exactly. No cell over 60 s (a year of
10-min data: 19-36 s per run, LOF on precipitation 32-55 s).

| ID | Tier | Finding | Where | Status |
|---|---|---|---|---|
| L255 | S2 | Hampel with day/night statistics (L239) exposes an old sign mismatch: for a smooth curve the central double difference is +curvature, the one-sided edge test and the extend-the-line test of L240 give -curvature. With the shared median near 0 it did not matter. With a daytime median of its own (about +curvature) every run-edge record is tested against a band shifted the wrong way, and `repeat=True` removes the next record from both ends of each clear day: clean 30-min clear-sky SW_IN (CH-DAV, noise 0.5 W m-2, window 624, no spikes) loses 2337 daytime records over 10 iterations, 14 of 18 on 2023-01-15. With the sign of the non-central d flipped: 571 daytime, one iteration (the first and last daytime record of each day remain). 10-min data or noise >= 2 W m-2 do not cascade. Affects library, chain L3.2, GUI | `preprocessing/outlier_detection/hampel.py:343`, `:371`, `:436` | [x] (`88dec0c9`), every non-central test carries the curvature sign of the central test (edge test factor -1, extend-the-line factor negative, bands swap where the factor is negative), and with day/night on a double difference uses records of one period only (runs split at the day/night change, as ONEFlux). Clear-sky 30-min SW_IN repeat=True: 3169 (2337 daytime, 18 iterations) -> 239 (0 daytime). 60 planted spikes incl. 30 on the first/last daytime record all caught. L226/L240 repros unchanged. `test_outlierdetection` double-diff case 225 -> 220. Tests: `TestClearSkyRunEdges` |
| L256 | S1 | GUI only: the default Hampel step (shared by the Meteo screening and Stepwise tabs and the chain L3.2) is 624 records with day/night off. Since L239 day/night on is what keeps daytime radiation: on a month of cloudy 10-min SW_IN the default step removes 2665 of 2806 daytime records (monthly mean 27 vs 280 W m-2), day/night on removes 2. Day/night stayed off in L237 because the GUI uses (0, 0) without a configured site. The day/night checkbox has no tooltip on the per-period statistics | `gui/widgets/stepwise_method_params.py:107`, `:119` | [x] (`67ec2da2`), GUI only: a new Hampel step separates day and night when the project site is configured, off otherwise; saved steps keep their setting; tooltip on the per-period statistics |
| L257 | S1 | `resample()` bins on TIMESTAMP_MIDDLE with left-closed bins, so a record whose END lies less than grid/2 after a period boundary goes into the previous period, against the docstring rule "END in (T - period, T]": 10-min data at :03/:13 to 30min put END 00:33 into the period labelled 00:30, values and labels shift. 53 of 900 random cases, all matching a reference binned on END - grid/2. Aligned data and 1-min grids are not affected. Fix: resample on the END index with `closed='right', label='right'` | `preprocessing/qaqc/meteoscreening.py:1597-1599` | [x] (`d9deabe3`), records binned on END, (T - P, T]; aligned data bit-identical (320 means), sums equal after the L268 rounding |
| L258 | S3 | `resample()` raises "Could not detect timestamp frequency" when the result has exactly one label (`TimestampSanitizer` on a one-row series): 6 x 10-min records to '1h', one day to '1D'. 224 crashes in 88 random cases | `preprocessing/qaqc/meteoscreening.py:1623` | [x] (`d9deabe3`), TimestampSanitizer skipped for a one-label result |
| L259 | S4 | `set_corrections` rolls back only partly on an unreadable date: `_date_spec_bounds` checks the shape of each entry, not whether the date parses. `setto_max` 14, then `set_corrections([setto_min 15.5, setto_value '2024-07-02 1O:00'])` raises a pandas TypeError after undoing `setto_max` and applying `setto_min`. The GUI resets with `set_corrections([])` and is protected | `preprocessing/qaqc/meteoscreening.py:1414-1458` | [x] (`d9deabe3`), `set_corrections` saves corrected, pre-QCF and detector series and restores them on any exception |
| L260 | S4 | A `resample()` that fails for one field leaves the others at the new frequency: 1-min field A and 10-min field B, `resample('30min')` then `resample('5min')` raises on B, and `resampled_detailed` returns A at 5 min and B at 30 min without error (`tags['A']['freq']` is '5min'). A failed resample also does not mark the previous result stale | `preprocessing/qaqc/meteoscreening.py:1637` | [x] (`d9deabe3`), all fields computed first, then stored together; any exception marks the previous result stale |
| L261 | S4 | Notebook: the upload does not stop when the resampled frequency differs from `RESAMPLING_FREQ`. After an extra `resample('1h')`, cell 93 prints FAILED, but cell 96 deletes the 1488 stored 30-min values and writes 744 hourly values tagged `freq=1h`, and cell 99 prints PASSED (it compares with `resampled_detailed`) | notebook cells 93, 96, 99 | [x] (`4d1f48fb`), notebook v16: the upload cell raises before any delete when a field's resampled freq differs from RESAMPLING_FREQ (compared as durations) |
| L262 | S1 | A manual removal is lost when the record was NaN at test time and a correction later restores its value: `correction_set_exact_value_to_missing([-9999])`, manual removal of that END, `addflag`, `set_corrections([])`, finalize -> the -9999 survives. `FlagBase.nan_flag_at_missing` gives NaN instead of 2 at NaN records | `core/base/flagbase.py:201` | [x] (`d9deabe3`), `flag_manualremoval_test` sets 2 on every named record that is a row of the download, even with a NaN value; empty slots stay NaN. flagbase.py unchanged |
| L263 | S4 | The overlap coverage rule does not match the docstring: `_covered_seconds` uses min(resolution, END - previous END), so when the fine records inside a coarse record's period have gaps it undercounts (union 6 min, literal reading 9 min, code 3 min, mean 21.05 vs 31.8). 6 random cases, only at overlapping transitions | `preprocessing/qaqc/meteoscreening.py:1240` | [x] (`d9deabe3`), a record covers its period minus the union of earlier records' periods inside it; docstrings state the rule; non-overlapping data unchanged |
| L264 | S4 | Whether a correction fills a record that is NaN in the download depends on whether `flag_missingvals_test` ran: finalize adds the missing-values flag only for mixed resolutions (`_not_a_record().any()`). Single resolution without that test: the zero offset gives missing night records 0 with QCF 0 and `setto_value` writes its value; with the test or mixed resolutions they stay NaN. The L246 comment says they always end NaN. Round 7 calls zeroing missing night records deliberate | `preprocessing/qaqc/meteoscreening.py:1067`, finalize | [x] (`d9deabe3`), docs only: comment and docstrings state that a record missing in the download stays NaN after corrections only when the missing-values flag is in the QCF |
| L265 | S2 | `detect_freq_groups` pass 4 (L254): a genuine coarse block shorter than 12 records joins the fine period (11 ten-minute records between 1-min periods get 60 s, before 600 s), so `resample('30min')` gives NaN for its three periods (coverage counts 1 min per record). In holey 1-min data passes 2-3 extend runs across gaps, so spurious 120 s periods still occur (one year, 50 % missing: 79 records), and 25 valid records of a 2-month download are dropped as "not a used time resolution" | `core/times/times.py:506`, `:625` | [x] (`1436ac35`), runs end at any difference that is not a whole multiple of their resolution; a run of 3-11 records is a period unless holes in the nearest 12+ period could produce it (needs `_min_period_records(m)`: 12 at m=2 ... 4 at m>=30). 11 x 10-min between 1-min: 600 s again; one year of holey 1-min: 0 spurious 120 s records (was 79); 0 records dropped (was 25); L254 results kept, bundled datasets identical |
| L266 | S4 | `_midnight_shift_zeros` (L244) edge cases: where solar noon is late (lon -156/utc -9, lon -30/utc 0, lon -110/utc -6) a run mixing the midnight zeros with a real night stays nighttime, up to 96 records per year (10-min) are forced to 0 although the sun is up (up to 11 W m-2) and feed that day's offset. The "+1 record" tolerance makes up to 31 real-night records per year (hourly) count as daytime | `preprocessing/corrections/offsetcorrection.py` `_midnight_shift_zeros` | [x] (`c49da937`), `_midnight_shift_zeros` checks each night record: adds the sun's curve from the neighbouring day for the vacated minutes of its potrad window, daytime if that reaches 0.001. 0 wrong records over 14 sites x 4 resolutions (old: up to 1040). Mid-latitude and tropical sites bit-identical |
| L267 | S5 | `set_exact_values_to_missing` with `None`, `'-9999'` or `pd.NA` in `values` now raises TypeError/DTypePromotionError (L249 `np.isclose`). The old code matched nothing silently | `preprocessing/corrections/setto.py` | [x] (`c49da937`), non-list values or non-numeric entries (None, pd.NA, strings, bool) raise a ValueError before anything changes |
| L268 | S5 | Precipitation sums carry float noise into the database: 0.1 mm tipping-bucket values give 30-min sums like 1.2000000000000002 (29 of 1488 half-hours). Totals are exact | `preprocessing/qaqc/meteoscreening.py` `resample` | [x] (`d9deabe3`), sums rounded to 12 significant digits, means unchanged |
| L269 | S4 | GUI only: set-to-value dates are END timestamps, but the plot x-axis is TIMESTAMP_MIDDLE (the record ending 10:10 is drawn at 10:05). Typing 10:05 sets 0 records, the library warning goes to the console only, the tooltip does not say END | `gui/widgets/corrections_panel.py:160` | [x] (`67ec2da2`), GUI only: END in placeholder and tooltip, library warnings during set_corrections shown in the status line |
| L270 | S4 | GUI only: with no enabled steps, Run outliers enables "Add resampled to dataset", so unscreened data are added with provenance "Imported from InfluxDB & screened" (an 80 degC spike survives as a 33.3 degC half-hour). The `raw` pill (download data_version) shows even after real screening | `gui/tabs/meteo_screening.py:525` | [x] (`67ec2da2`), GUI only: Add needs a run, the pill shows the processed data version. A 'not screened' label was tried and reverted: a variable that looks fine and needs no outlier removal is screened too (user decision) |
| L271 | S5 | GUI only: the editable resolution combo resamples on every keystroke (typing `1h` ran `resample` 4 times) and leaves "Resampling failed: Invalid frequency: 1" in the status while Add is enabled | `gui/tabs/meteo_screening.py:162-164` | [x] (`67ec2da2`), GUI only: resolution debounced (250 ms), Add flushes it, stale error cleared |
| L272 | S5 | GUI only: self-capturing lambdas on child-widget signals (CLAUDE.md rule): `corrections_panel.py:105,146,155,163,166,172`, `sub_tabs.py:94`. No real leak found (parents collect them, rows are deleted with `deleteLater`) | `gui/widgets/corrections_panel.py`, `gui/widgets/sub_tabs.py` | [x] (`67ec2da2`), GUI only: `_emit_changed` and `weak_slot` instead of the lambdas; a GC test catches the old code |
| L273 | S5 | GUI only, suspected (read, not run): Copy Python passes the current project UTC offset, while the start/stop dates are in the offset the data were downloaded in, so a changed offset fetches a shifted window. Copy Python is disabled when only corrections are set (`_code_provider` returns None without enabled steps) | `gui/tabs/meteo_screening.py:481` | [x] (`67ec2da2`), GUI only: Copy Python uses the download offset for download and class, and works with corrections only |

# Round 12 — meteoscreening, fourth production check and performance (2026-10-18)

Fourth review after the Round 11 fixes (`88dec0c9`..`6ac91be6`), without database access: an
adversarial review of the Round 11 commits, 4000 new random cases plus the 219 earlier failure
seeds (all pass) with five injected mutants caught, a timestamp trace extended to mixed
resolutions and off-phase stamps (91/91 and 51/51 checks pass), 122 notebook v16 runs on the
fake `InfluxIO` (109 verify PASSED, the rest the expected refusals or failures), a GUI pass with
Copy Python reproducing GUI and library exactly, and a profile of the whole flow. What held:
records at their own END slot and empty slots NaN through every step, records_count and QCF
counts, resample against an END-binned reference (35316 resamples), no mutation, manual removal
including NaN records, removed records stay removed, restart and re-finalize, stale guard,
set_corrections rollback, `_covered_seconds` against a brute-force union (300 cases with 4
resolutions), END binning, one-label results, sums without float noise, upload frames, delete
range, round trips. Computation is fast (0.7-1.2 s per month), the notebook's plots take 5-6 s.

| ID | Tier | Finding | Where | Status |
|---|---|---|---|---|
| L274 | S1 | Regression from L255: with day/night on, runs are split at the day/night change, so a day or night run of 1-2 records is never tested (the line tests use the same split `_segment`). Such runs come from one missing record next to the change and from short polar-edge days and nights. 47.3 N, 30-min, the 2nd daytime record of each day missing and +300 W m-2 on the 1st: 0 of 45 spikes caught (before: 45). 68 N summer, +400 on nights of <= 2 records: 0 of 40 (before 18). The parameter docstring says the record next to the change is compared with the extrapolation from its own period | `preprocessing/outlier_detection/hampel.py` `_runs`, `_double_differences` | [x] (`84cc8b2c`), with day/night on: one record with a change on one side and one missing record on the other is compared with the line through the nearest two records of its own period beyond the gap (they must be in a run of 3+, no change inside the gap); a run of 1-2 records with a change on both sides gets the central difference across the change. A run of two between a change and a gap, or next to a longer gap or a series end, stays untested: every test tried there rejected 15-95 % of good clear-sky records. Dawn-gap spikes 0 -> 45/45, 68 N short nights 0 -> 16/40 (pre-L255 18). Earlier repros unchanged, global mode identical. Tests: `TestShortRunsNextToTheChange` |
| L275 | S4 | The L255 sign fix also changes global Hampel (`separate_day_night=False`): 63 of 976 flags differ in a repeat=True case with 60 spikes and 200 NaN. Arguably correct, but L255 and the CHANGELOG mention only the day/night mode | `preprocessing/outlier_detection/hampel.py:376`, `:418`; CHANGELOG | [x] (`84cc8b2c`), Hampel docstrings say the curvature-sign rule applies in both modes; CHANGELOG entry |
| L276 | S4 | GUI only: with the site configured, a new Hampel step starts with day/night on (L256), `_toggle_dn` seeds the per-period spins with 5.5 once, and later edits of "n sigma (global)" never reach them (global 3 -> runs with 5.5/5.5). `load({'n_sigma': 3, 'separate_day_night': True})` without per-period values also gives 5.5 (before: 3) | `gui/widgets/stepwise_method_params.py:140`, `:160` | [x] (`62984bd5`), GUI only: daytime/nighttime n sigma follow the global value until edited, load() falls back to the global value, saved per-period values load unchanged |
| L277 | S4 | GUI only, suspected (read): after the project offset changes, the GUI run uses the project offset and Copy Python the download offset (L273), so the script no longer reproduces the GUI result. The status line warns to send the field again | `gui/tabs/meteo_screening.py:414-425`, `:552-556` | [x] (`62984bd5`), GUI only: run, corrections and Copy Python all use the offset the data were downloaded in (project offset without staged data); an offset-only change keeps results and adds the 'send the field again' warning |
| L278 | S5 | Small leftovers: `_round_sums` uses significant digits, so cancellation noise stays (0.1+0.2-0.3 -> 5.55e-17, mixed-sign sums only); the `_zero_offset_swin_pot` docstring still says the margins are needed for the midnight zeros (no longer since L266); without `period_min` on mixed grids `_midnight_shift_zeros` takes a record's period as the spacing to its nearer neighbour (exact-horizon cases only) | `preprocessing/qaqc/meteoscreening.py` `_round_sums`, `_zero_offset_swin_pot`; `preprocessing/corrections/offsetcorrection.py` | [x] (`096d9289`, `4d8c9ecf`), `_round_sums` rounds to 12 significant digits of each period's sum of absolute values (0.3-0.1-0.2 -> 0.0); `_zero_offset_swin_pot` margins dropped and docstring fixed; new optional `swin_pot_period_sec` in the zero offset, passed as FREQ_AUTO_SEC on mixed grids (Utqiagvik check: the last 10-min record before a 1-min block now matches the 10-min data alone) |
| L279 | S2 | A time resolution with no more than 0.2 % of the records is dropped (`_validate_n_grouprecords`, since ac2e7668). Genuine short blocks go too: 6 or 11 ten-minute records in a month of 1-min data are dropped with one warning, two half-hours become NaN and the upload deletes the stored values there (cell 99 PASSED); a 3-day 10-min block in a year of 1-min data loses all 432 records. Neither the notebook nor the class docstring mentions the rule. Related, without warning: 3 ten-minute records are fewer than `_min_period_records(10) = 6` and count as 1-min records with holes (documented only in times.py). Needs a decision: e.g. drop only odd resolutions (no clean multiple or divisor of a neighbouring period) and keep clean blocks of >= 3 records | `preprocessing/qaqc/meteoscreening.py:2043`; `core/times/times.py:513` | [x] (`4d8c9ecf`), user decision: `_used_records` replaces the 0.2 % rule. A run of 12+ records is kept whatever its resolution; a shorter run is kept if its resolution is a whole multiple or divisor of the nearest period before or after it (runs of 1-2 records are kept and left untested by the rolling and difference tests); odd resolutions are dropped, each run with a warning. 6/11 ten-minute records in a month of 1-min data and a 3-day 10-min block in a year of 1-min data are kept with values. A run of 12+ odd records would be kept. (Correction, Round 13: the grid guard only fires for phase shifts, so such runs and short fine divisor runs blow up the grid, see L285) |
| L280 | S4 | Hampel with day/night counts twilight records with potential radiation < 20 W m-2 as night, so in radiation they are judged against the night statistics: a year of 10-min SW_IN with `n_sigma_daytime=20` removes 391 records, 212 with potential radiation 0-20 W m-2 and real values of 8-10 W m-2 plus their night neighbours. Notebook cell 39 gives no such caveat (cell 42 does for the z-score), and the GUI tooltip says day/night "keeps daytime radiation" (variable advice, see the no-variable-advice rule) | notebook cell 39; `gui/widgets/stepwise_method_params.py` tooltip | [x] (`62984bd5`, `13e50243`), notebook v17 cell 39 twilight note; GUI tooltip and MANUAL describe the mechanics instead of a radiation claim |
| L281 | S5 | GUI only: after a failed correction a later successful one leaves "Correction failed: ..." in the status (`_screening_base.py:711`, `meteo_screening.py:513`); typing `45min` then `D` resamples daily but says "Resampled to 45min" (`meteo_screening.py:579`); 1h on a 30-min dataset says "does not overlap the working dataset" although the ranges overlap (the hourly MIDDLE stamps miss the dataset's grid, `meteo_screening.py:653`) | `gui/tabs/_screening_base.py`, `gui/tabs/meteo_screening.py` | [x] (`62984bd5`), GUI only: 'Corrections applied.' replaces a stale failure, the status reports the frequency actually used, the Add refusal names a grid mismatch |
| L282 | S1 | On a grid with an odd number of seconds `pd.Timedelta(index.freq) / 2` truncates in pandas 3 (unit 's': 5 s / 2 = 2 s), so `_end_dates_to_middle` puts each END 0.5 s early: a single END date matches nothing (with a false "no record has that END" warning), `correction_setto_value` changes 0 records, a minute range shifts one record later (`['02:00','02:03']` removes 02:01-02:04) without warning. Happens with 5-second data or 1-min then 10-min data at :35 s (5 s grid). Same `/ 2` at `:1134` and `:1696` without a visible effect for whole-second ENDs. Library and GUI | `preprocessing/qaqc/meteoscreening.py:727`, `:1134`, `:1696` | [x] (`4d8c9ecf`), `_half_step()` halves in ns, used in `_end_dates_to_middle`, `_resolution_periods` and `resample`. 5-second data and 1-min/10-min at :35 s: a single END matches its record, ranges no longer shift, setto_value hits 1 record |
| L283 | S4 | `detect_freq_groups` pass 2 does not follow its documented tie rule (own averaging period wins): a neighbour in a run scores 3, a lone one 2. One 2MIN record missing two places before a 30MIN block gives the last 2MIN record 1800 s (weighted 4 min instead of 2, 30-min mean 18.57 instead of 15.0); the last record of an off-phase 3 x 5MIN block gets 120 s. 13 of 3924 random cases | `core/times/times.py` `detect_freq_groups` (`_score`, `in_run`) | [x] (`e60d2b71`), pass 2 follows the own-period tie rule, except a lone pass-1 neighbour loses to a run when its group is a whole multiple of the run's (a single record between missing records, handled by pass 3); the unreachable 'whole multiple' score removed. Repro: 1800 -> 120 s, 120 -> 300 s. L254/L265 checks unchanged, 3000 random cases: wrong records 5541 -> 5505 |
| L284 | S5 | Performance (all prototypes bit-identical in 5 scenarios, 382 tests pass with them): P1 `_check_units`/`_check_fields` iterate the Arrow string column in Python (`nunique` instead, -0.45 s on a year of 1-min data); P3 `FlagQCF._calculate_flagsums` and P2 `FlagBase.repeat` build masked frames (`np.where` sums, -0.55 s and -0.15 s); P7 `_midnight_shift_zeros` evaluates the daily rpot for every night record at each minute (only vacated ones, -0.9 s on 6+6 months mixed); P4 potrad computed 8 times per flow (small LRU around `_oneflux_window_mean`, -0.64 s, moderate risk); P8 cache `_resolution_periods` (and `_not_a_record`, `_covered_seconds`) per field (-0.35 s); P9 `report_qcf_flags` re-filters per column (-0.25 s). Year of 1-min data 8.8 -> 6.0 s, year of 10-min 1.45 -> 0.74 s. Rejected: positional setflag, searchsorted in Hampel, numba rolling medians. Simplifications: `_init_flagsdf` unused, `rejected_freqs`/`cumulative_counts` unused, commented-out lines (`:204`, `:215`, `:1978`), `_harmonize_timeresolution` now only sorts and names, `np.unique(ends - ends[0])` not needed, `flagbase.py:146` TODO block, double flag copy in `StepwiseOutlierDetection.addflag`. Prototypes in the round-4 scratchpad | `preprocessing/qaqc/meteoscreening.py`, `qcf.py`, `core/base/flagbase.py`, `corrections/offsetcorrection.py`, `variables/radiation.py` | [x] (`53e3191a`, `096d9289`, `4d8c9ecf`), P1-P4, P7-P9 and the simplifications in; all bit-identical in 5 scenarios. Totals: year of 10-min 1.45 -> about 0.7 s, year of 1-min 8.8 -> about 6.5 s (shared machine). potrad cache: 4 entries, lock, key = index dtype/length/blake2b hash + coordinates/offset/period, copies returned, indexes under 1000 records not cached. `_harmonize_timeresolution` renamed `_sort_records`. Tests: `tests/test_perf_equivalence.py` |

# Round 13 — meteoscreening, fifth production check and plot performance (2026-10-18)

Fifth review after the Round 12 fixes (`84cc8b2c`..`3891e625`), without database access: an
adversarial review of the Round 12 commits against `6ac91be6`, 2000 random cases plus 540
targeted ones and all earlier failure seeds (pass), new mutants for `_used_records` and
`_half_step` (caught), timestamp traces incl. 5-second data and a 3-day 10-min block inside 1-min
data (50/50, 90/90, 50/50, 56/56 pass), 164 notebook v17 runs on the fake `InfluxIO`, a GUI pass
(Copy Python equals GUI and library, offset rule, threshold following, save/load), and a profile
of the notebook plots. What held: everything listed in Round 12, the potrad cache (tz, units,
mutation, coordinates), the period caches after every step and deepcopy, `_round_sums`,
`_half_step` with tz and sub-second grids, `sum_flag_value`, the Hampel short-run tests on clean
data, precipitation sums with mixed signs. Plotting dominates the notebook time (all previews of a
1-min month 12.7 s, computation 0.7 s).

| ID | Tier | Finding | Where | Status |
|---|---|---|---|---|
| L285 | S3 | Regression from L279: `_used_records` keeps a short run when its resolution divides the neighbouring period's, and a 12+ run whatever its resolution, but the grid guard in `_grid_seconds` (finer than 1 s or > 20 slots per record) only fires for phase shifts (`step < common`). So a few fine records blow up the grid: 4 records at 1 s in two months of 10-min data -> 1 s grid, 2.68M rows per month, peak 3.4 GB (old: dropped, 230 MB); 3 one-minute records in a year of 10-min data -> 10x rows; 15 records at 7 s in a week of 1-min data -> 60x (a year about 31M rows). The L279 closing note claiming the guard stops this is wrong | `preprocessing/qaqc/meteoscreening.py` `_used_records`, `_grid_seconds:1980` | [x] (`0c309402`), `_grid_bound_drops` adds the kept resolutions by covered time, longest first, and drops a resolution (all its runs, also 12+) that would push the grid past 20 slots per record, with a warning naming the records and the grid it would need; `_slots_per_record` counts slots over each record's own period (missing records not counted); the phase guard uses the same measure. burst5 3435 MB / 5.9 s -> 229 MB / 0.1 s, odd12 604741 -> 10080 rows. 3 one-minute records in a year of 10-min data stay (about 10 slots per record, 2 s, 352 MB); a 3-day 1-min block in a year of 30-min data needs about 24 and is dropped with a warning |
| L286 | S2 | 1-5 ten-minute records inside 1-min data are labelled 60 s (`detect_freq_groups`, `_min_period_records(10) = 6`), kept as 1-min records and weighted 1 min each: the half-hours hold a wrong mean (1 record: 10.476 instead of 13.33) or NaN (2-5 records), the upload deletes the stored values there, cell 99 PASSED. 6+ records are correct. The docstrings mention neither the lost nor the mis-weighted half-hours | `core/times/times.py` `_min_period_records`; `preprocessing/qaqc/meteoscreening.py` | [x] (`ddbf60d1`), `_coarse_blocks`/`_min_block_records` at the start of pass 4: k records at spacing g = m*r on the g-grid with at least two finer records on each side form a block when the chance that random holes leave the pattern, (1-p)^(k+5) * p^(k(m-1)) maximised over p and divided by m, stays below 0.25^12: 4 records at m=5, 3 at m=6-9, 2 at m>=10; below m=5 the old rule. A single record stays fine (one outage of m-1 records explains it). short.py n=2-5: 600 s and correct half-hours. 20-seed sweeps: 1-min and 10-min data with 10-50 % holes 0 wrong before and after |
| L287 | S4 | A lone stamp at :30 s in 1-min data is kept (FREQ_AUTO_SEC 30, and the next record too, weighted 30 s), halves the grid to 30 s (triggers L288) and enters the mean (12:30 = 10.75 instead of 10.0). The class docstring says odd transitional records are dropped with a warning (7 s, 41 s, 7 min stamps are) | `preprocessing/qaqc/meteoscreening.py` `_used_records`; `core/times/times.py` | [x] (`0c309402`), a short run finer than its neighbouring period is kept only with 3+ records, otherwise dropped as a stray timestamp with a warning; half.py: 1-min grid, 12:30 = 10.0, heatmap works |
| L288 | S3 | Heatmaps crash on grids under 1 minute: `freq_minutes = int(nanos/1e9/60)` is 0, then `% freq_minutes` raises ZeroDivisionError. Notebook cells 72 (QCF heatmaps) and 91 (`showplot_resampled`) fail for 5-second data, for 1-min data with one :30 s stamp, and for 1-min/10-min data at :35 s, so Run All stops before resample and upload. The GUI wraps the call | `core/plotting/heatmap_datetime.py:218-228` | [x] (`5975e54b`), tick interval worked out in integer ns; 5 s and 30 s grids get 3 h ticks, grids of 1 min and up unchanged |
| L289 | S4 | Trade-off of the L283 tie fix (design limit): a 15-min block with holes, then 12 thirty-minute records with one missing: the boundary records now correctly get 15 min, which shortens the 30-min run to 10 records, below `_min_period_records(2) = 12`, so pass 4 labels all 12 thirty-minute records 900 s (old: 2 wrong). The same weakness already existed with a complete 15-min block. 3000 random cases: new right where old wrong 59, new wrong where old right 11 | `core/times/times.py` `_score`, pass 4 | [x] (`ddbf60d1`), `_continue_runs`: unassigned records continuing a run count towards its length when their spacings are whole multiples of its resolution and each is exactly one resolution from a neighbour. dfg2 case C 12 -> 0 wrong, case A 12 -> 1 (one genuinely ambiguous record). 3000 random cases: 275 better, 55 worse (short m=2-3 runs, design limit of `_min_period_records`), wrong records 8685 -> 7264 |
| L290 | S3 | The potrad cache key holds lat/lon as given, so a 0-d numpy array (`np.array(47.3)`) raises `TypeError: unhashable type` for indexes of 1000+ records (old: worked) | `variables/radiation.py:186` | [x] (`6a51dff3`), `_key_part` keys numpy arrays by dtype, shape and bytes, unhashable keys skip the cache |
| L291 | S3 | An empty download raises `ValueError: Length of values (1) does not match length of index (0)` from `detect_freq_groups` instead of the documented "too few regular records" error | `core/times/times.py` (`prev_d = np.concatenate([[0], diffs])`) | [x] (`ddbf60d1`), fewer than 2 records give an all-NaN FREQ_AUTO_SEC |
| L292 | S5 | GUI only, suspected (read): after an offset-only change the "send the field again" warning is appended; if the project offset is set back to the download offset, the early return never removes it | `gui/tabs/meteo_screening.py:438-443` | [x] (`8d531220`), GUI only: confirmed; `_with_tz_warning` removes an offset warning that no longer applies |
| L293 | S4 | GUI only: Add to dataset refuses only when no timestamp aligns, so partly aligned results get through: 10 min on a 30-min dataset puts the 10-min mean at :15 (18.9069 instead of the half-hour mean 18.9098), and the status says the other records "fall outside its range", which is false (they are off the grid); 30 min on a 10-min dataset is added as a sparse column without a note | `gui/tabs/meteo_screening.py` `_add_to_dataset` | [x] (`8d531220`), GUI only: Add refuses results outside the range, finer than the dataset or off its grid (hint to resample); coarser on-grid results are added with a note; outside-range counts reported correctly |
| L294 | S4 | Correction previews in mixed data plot the grid series with its empty slots (`quickplot`), so the coarse part shows separate markers without a line, unlike the other plots that use `_display_lines` | `preprocessing/qaqc/meteoscreening.py:1271` | [x] (`0c309402`), mixed data: corrections run without their own plot and a before/after quickplot is drawn from `_display_lines`; single-resolution previews pixel-identical |
| L295 | S5 | Note, outside meteoscreening: `potrad` (ONEFlux `get_rpot` port) gives 0 when daylight crosses local midnight (78.2 N, lon 15, utc_offset 4 on 21 June: 0 from 00:15 to 02:45 in polar day; 47.4 N 8.5 E at UTC-5 in June: 23:00-24:00 counts as night). Only where solar noon is 3 h or more from 12:00 at high latitude. Parity-protected: check against ONEFlux before any change | `variables/radiation.py` | [-] note only: faithful ONEFlux `get_rpot` port, to be checked against ONEFlux before any change (user decision: leave as a note) |
| L296 | S5 | Plot performance (prototypes in the round-5 scratchpad, timings min of 3, machine shared): (1) legend `loc='best'` scores every Line2D vertex about 10 times per draw; a fast path for lines with non-decreasing display x (p6) gives correction preview on a 1-min year 7.2 -> 3.8 s, defaultplot 3.8 -> 1.5 s, pixel-identical, copies one more private matplotlib method (same caveat as `_ArrayOffsetsLegend`); (2) `aggregated_as_hires` (`core/dfun/frames.py:265`) imports `diive.gapfilling` (963 modules) on every call although zero offset and RH offset never interpolate (p1, -0.7 s on the first correction, identical); (3) day/night previews draw nine NaN-padded columns (p2, dropna, pixel-identical, small); combined b all previews 10.0 -> 9.0 s, c 44.3 -> 35.5 s, all figures pixel-identical. Output-changing options: (5) Hampel, zScore, AbsoluteLimits and LOF draw `defaultplot` and then a day/night figure that repeats its panels (LocalSD and TrimLow skip it), skipping it halves those previews (p5, one figure fewer); (6) mixed data draw one preview per resolution period, one combined preview would halve that (estimate). Options (5) and (6) declined by the user: the previews stay as they are. Rejected: one marker per pixel (pixels change), positions in Hampel and a custom BaseIndexer (no gain), numba/bottleneck medians (new dependency). Simplifications: identical loops in `showplot_orig`/`showplot_cleaned`/`showplot_outlier_detection_cleaned` and the three `report_*`; a `_run_global` helper for the global-test wrappers; `showplot_resampled` repeats chrome calls; `start_outlier_detection` copies the frame with tag columns several times; repeated `flag_*` boilerplate in `stepwiseoutlierdetection.py`; the progressive-QCF loop twice in `qcf.py`; commented blocks in `flagbase.py` and `timeseries.py:213-245` | `core/plotting/plotfuncs.py:369`, `core/dfun/frames.py:265`, `core/base/flagbase.py:303`, outlier classes, `preprocessing/qaqc/meteoscreening.py`, `qcf.py` | [x] (`5975e54b`, `6a51dff3`, `0c309402`), pixel-identical speedups in: legend fast path for monotone long lines in `_ArrayOffsetsLegend` (handles NaN gaps the prototype got wrong), lazy gapfilling import in `aggregated_as_hires`, dropna day/night previews; 1-min year all previews 86.6 -> 72.4 s (loaded machine). Simplifications in meteoscreening (`_plot_records`, `_report_qcf`, `_run_global`, field-only copy), qcf (`_perc`, `_progressive_qcf`), stepwise (`_run_test`, `_showplot`), flagbase and timeseries commented code; flags, series and 561 report lines identical. Options (5) and (6) declined |

# Round 14 — meteoscreening, major-bug hunt (2026-10-18)

Sixth review, focused on major bugs, after the Round 13 fixes (`ddbf60d1`..`cab81077`): an
adversarial review of the Round 13 commits against `3891e625`, a fresh-eyes review of the whole
workflow with real-world logger patterns (and, new, the real influxdb-client CSV parser instead of
the fake one-table-per-series store), 2160 random cases with realistic outage, drift and
program-change patterns plus all earlier seeds and 18 mutants (caught), and a database-safety run
of notebook v17 that diffs every stored point before and after (a fixed fake store that overwrites
like InfluxDB). What held: a normal Run All (once or twice, any offset, write failures, tag
changes, reject-all) never touched a point outside this variable's meteoscreening_diive values in
[START, STOP]; the legend fast path (400 random cases, 0 mismatches against matplotlib); the
Round 13 refactors (identical results); `_coarse_blocks`/`_continue_runs` on 1200 random
downloads; all timestamp traces (50/50, 90/90, 50/50, 56/56); a year of 1-min data in 2.8 s and
798 MB.

| ID | Tier | Finding | Where | Status |
|---|---|---|---|---|
| L297 | S2 | The L285 grid bound is relative (20 slots per record), so whether a genuine fine block survives depends on the download length: a year of 30-min data with 5 days of 1-min data drops all 7200 1-min records with a warning and 240 half-hours become NaN (the upload then deletes the stored values there), while the same 5 days in a 1-month download are kept; 2 years of 30-min with 10 days of 1-min, and a year of hourly data with 10 days of 1-min, the same. The old code kept them at 58-114 MB and under 1 s. Fix: an absolute bound on grid rows (or memory), applying the slot rule only above it | `preprocessing/qaqc/meteoscreening.py:86` `_grid_bound_drops`, `_used_records` | [x] (`96efb56b`), absolute bound `_MAX_GRID_ROWS = 2_000_000` (measured about 0.6 GB and 1.5 s per million rows for the full flow; a 1-min grid for 3.8 years): the main resolution is always kept, a further one is dropped only if the grid over the kept span would exceed it, with a warning naming records, grid and rows. Extra rule: a resolution that is no multiple or divisor of the grid is also dropped above 20 slots per record (else a '13D' Hampel window raises on a 7 s grid). Year of 30-min + 5 days of 1-min: kept (527k rows, 335 MB, 0.6 s); 2 years + 10 days kept; 1 s over a month of 10-min still dropped |
| L298 | S1 | Notebook: the upload cell does not check that `TIMEZONE_OFFSET_TO_UTC_HOURS`, `START` and `STOP` are the values the data were downloaded with. Changing the offset after the download and running only cell 96 stores every value 1 h off, overwrites February's last half-hour and leaves old values at the month end; widening STOP (or START) deletes a whole neighbouring month (2191 April points) and writes nothing there. Cells 98/99 read back with the same changed settings and print PASSED. Fix: keep the download settings (cell 18) and compare them in cell 96 before anything is deleted (`mscr.utc_offset` already holds the offset) | notebook cells 18, 96, 98, 99 | [x] (`7fdc451b`), notebook v18: cell 18 stores DOWNLOAD_SETTINGS (site, measurement, fields, start, stop, offset), cell 22 updates the fields after dropping empty ones, cell 96 raises before any delete when a setting or `mscr.utc_offset` differs, cell 98 reads back with the stored settings. The four damage scenarios leave the database unchanged |
| L299 | S1 | Broken fix of L234: the real `influxdb-client` `query_data_frame` puts all tables with the same schema into one DataFrame (a new frame starts only when the annotation header changes), so two tag sets of one field (gain '1' and '1.02') arrive as one "table". `download` sorts it unstably and drops duplicate stamps with `keep='last'`, so old and new values are kept at random row by row, and the merge rule (later-starting table wins) and its conflict warning never run. Real parser repro: after 15 March 5.1 x1240 and 5.0 x1209, uploaded 30-min values {5.0, 5.033, 5.067, 5.1}, tag `gain='1,1.02'`, no warning. The fake store used in earlier rounds returned one frame per series | `core/io/db/influx/influxio.py:316-324`, `:362-367`, `:395-403` | [x] (`19a504b9`), `download` splits every returned frame by its Flux `table` column (or tag set) before sorting and deduplication (`_split_series`), stable sort; the merge rule and its warning now run. Real-parser repro: after 15 March all 5.1 with the conflict warning, 30-min values {5.1: 816}. Tests `TestInfluxRealParser` use the real parser and serializer |
| L300 | S3 | Raw data without some tags (e.g. no `gain`/`offset`) can be screened but not uploaded: download keeps only the tag columns present, the tags are copied as they are, and `upload_singlevar` refuses ("Data do not contain required tag columns: ['gain', 'offset']") after the whole screening. Nothing is deleted. Whether such raw data exist is not confirmed | `core/io/db/influx/influxio.py:146-148`, `:384`; `preprocessing/qaqc/meteoscreening.py:2094-2108`, `:1749-1753` | [x] (`19a504b9`), upload requires only site, varname and data_version (`_REQUIRED_TAGS`); a missing or NaN `gain` is written as '1.0' and `offset` as '0.0' (`_TAG_DEFAULTS`, user decision: unscaled data; first '1'/'0', switched (`81c91013`) after a read-only check of all 10 raw buckets found offset always '0.0' and gain mostly '1.0'), other absent tag columns are left out by the serializer. Delete predicate unchanged |
| L301 | S2 | Regular outage patterns lose almost all records: when spacings alternate (2 of every 4, 3 of every 5 records missing) pass 1 never assigns a resolution and pass 4 returns early without a 12-record run, so `_used_records` drops the records: a whole download raises "0 record(s) left ... too few regular records", a partly affected one keeps only a few coarser runs (1895 records, 16 kept, 1879 dropped with one warning). The docstring mentions only "90 % missing" | `core/times/times.py` `detect_freq_groups` (pass 1, pass 4) | [x] (`16ac166e`), `_regular_outages` after pass 3: an unassigned record gets its own-period spacing g when its other spacing is a whole multiple of g and it sits in a stretch of 24+ spacings that are all multiples of g (0.5^24, as 0.25^12). 1-of-3, 2-of-4, 3-of-5 outages keep all records; outage_partial 16 -> 1895 of 1895 kept. 1-of-2 and 2-of-3 stay coarser (equal spacing, indistinguishable) |
| L302 | S2 | L286 residual: 2-5 ten-minute records next to a gap (reboot) or at the start/end of a download are still labelled 60 s (`_coarse_blocks` needs two finer records on each side), without a warning: half-hours NaN (upload deletes the stored values) or biased (10.48 instead of about 13.3). The class docstring still says "3-5 coarse records" and does not mention the effect | `core/times/times.py` `_coarse_blocks` | [x] (`16ac166e`, `96efb56b`), `_coarse_blocks` also next to a gap and at the data edges, thresholds from `_min_block_records(m, context)`: at m=10, 2 records between finer ones or with a gap after, 3 with a gap before or at the end, 4 at the start. Smaller edge blocks stay fine (documented in the class docstring) |
| L303 | S4 | Design gap: `resample(agg='mean')` averages angles linearly, so wind direction around north gives wrong means (10-min values +-8 deg around north: 75 % of the 30-min means between 45 and 315 deg). Nothing warns. Relevant only if wind direction goes through this workflow | `preprocessing/qaqc/meteoscreening.py` `resample` | [x] (`96efb56b`, `7fdc451b`), docs only: resample docstring and notebook note that 'mean' is arithmetic, angles need a circular mean (user decision, no implementation) |
| L304 | S5 | Minor: a stray stamp also drops the genuine record after it (detection labels it the same, with a warning); the class docstring says each dropped run is named, but runs beyond 20 and unassigned records beyond 5 are only counted; `_join_resolution_periods` returns before the block rule with fewer than 12 records although the docstring says blocks still apply; no test catches a sensor stuck at a constant value (Hampel leaves MAD = 0 records unflagged by design) | `core/times/times.py`; `preprocessing/qaqc/meteoscreening.py` | [x] (`16ac166e`, `96efb56b`, `7fdc451b`), a stray stamp no longer drops its neighbour (pass 2: a lone neighbour at half the run's resolution loses when the run goes on beyond it); the block rule runs before the < 12-record return; the class docstring says the first 20 runs are named and the rest counted; notebook note on stuck sensors |

# Round 15 — meteoscreening, second major-bug hunt (2026-10-18)

Seventh review, major bugs only, after the Round 14 fixes (`19a504b9`..`0c3bd4c2`): an adversarial
review of the Round 14 commits against `cab81077`, a fresh-eyes review with an InfluxDB-like store
answering every query through the real influxdb-client CSV parser (new header only when the schema
changes, same series key and time overwrite, field types per shard), 2200 random cases (1653
through the real download path) plus all earlier seeds and 23 mutant kinds (caught), and 78
database-safety notebook runs through the real parser with point-by-point diffs. What held: the
L299 split by Flux table (multi-field frames included), the gain/offset defaults (no duplicate
series, the delete predicate ignores these tags, old points without them are replaced), month
after month runs (each run only touches its own month and variable), names that contain each
other, two measurements, failed writes and re-runs, changed settings refused, us/ns index units,
serializer timestamps, all timestamp traces (50/50, 90/90, 50/50, 56/56, new 44/44 with outages
and a 1-min block in a year of 30-min data through the real client), long downloads (max init
1.07 s). Detection keeps producing edge cases from spacing alone; the raw data carry a `freq` tag
that could settle most of them (see L309).

| ID | Tier | Finding | Where | Status |
|---|---|---|---|---|
| L305 | S2 | The L297 absolute bound drops a resolution even when it does not make the grid finer: the row check also runs when `new_step == step`, so when the main finer resolution alone needs more than 2M rows every other resolution is dropped without saving a row (2 years of 10-min then 3 years of 1-min: all 105264 10-min records dropped; 4 years of 1-min with one day of 10-min: the 144 10-min records dropped; one year of 10-s with a week of 1-min: the 1-min records dropped). Their half-hours become NaN and an upload deletes the stored values there. Fix: apply the row limit only when `new_step < step`. Also document that a fine resolution that does shrink the grid past the limit is dropped by download length | `preprocessing/qaqc/meteoscreening.py:128-131` `_grid_bound_drops` | [x] (`e0cf5c1a`), the row limit applies only when `new_step < step`; g1_gridbound cases A, B, C keep every record. Docstrings say a finer resolution that would push the grid past the limit is dropped depending on the download length |
| L306 | S3 | A field with only a few records in the period blocks the upload of every field: with 1-2 records cell 30 raises "0 record(s) left" for the whole `mscr`; with 3 records in one half-hour, or a sensor installed on the last day with `RESAMPLING_FREQ='1D'`, the resample has one label and `showplot_resampled` (heatmap, `meteoscreening.py:605`) and cell 93 (`DetectFrequency`) raise. Cell 22 drops fields with no data, not fields with too little | `preprocessing/qaqc/meteoscreening.py:605`, `:2042`; notebook cells 22, 30, 91, 93 | [x] (`e0cf5c1a`, `6eaf62df`), a field with fewer than 2 records is left out with a warning (`_TooFewRecordsError`, raise only if no field is left); `showplot_resampled` skips the heatmap for a one-label result; notebook v19 cell 93 compares the resample tag freq as a duration and cell 30 removes dropped fields from FIELDS and the stored settings |
| L307 | S3 | A raw field stored as InfluxDB integer arrives as int64 (real parser, `long`); without gaps the grid keeps int64, and `correction_setto_max_threshold(2.5)` or `correction_setto_value(value=3.7)` raises `TypeError: Invalid value '2.5' for dtype 'int64'` (pandas 3). Everything else matches the float run. Whether raw buckets hold integer fields is not confirmed | `preprocessing/corrections/setto.py:132`, `:134`, `:199` | [x] (`d2ebfb06`), `_fits_value` turns an integer series into float64 only for a non-integer value; whole numbers keep int64, float series bit-identical |
| L308 | S1 | Residual of L298: cell 18 rewrites DOWNLOAD_SETTINGS on every run and cell 96 compares only against it, so re-running the download with a wider START or STOP but not the screening (cells 30+) uploads the old screening with the new delete range: February (2046 points) or 1-15 April (1694 points) deleted and not replaced, cell 99 PASSED. A narrower re-download is caught by the outside-range check. The check also does not compare `mscr.site` with SITE (old `mscr` uploaded into another site's bucket after a failed cell 30 and a manual upload). Fix: snapshot the settings when the screening is built (cell 30) and compare against that, incl. site and fields | notebook cells 18, 30, 96 | [x] (`6eaf62df`), notebook v19: cell 30 stores SCREENED_SETTINGS (download settings plus mscr site/fields/offset); cell 96 refuses unless current settings, DOWNLOAD_SETTINGS, SCREENED_SETTINGS, the live mscr and the resampled fields agree. All re-download and changed-setting workflows stop with the database unchanged |
| L309 | S2 | Detection edge cases, regular outage pairs: 10-min records with every 3rd and every 4th record missing (or keep 2 and 5 of every 5) get no 10-min period of their own (`_regular_outages` needs the longer spacing to be a multiple of the shorter, `_continue_runs` exact spacing) and join a 1-min period in the same download: all 720 labelled 60 s, all 480 of their half-hours NaN, no warning. Without a finer period they lose 2/3 of the records with a warning, or raise "0 record(s) left". 74 of 151 tested pattern pairs lose more than 5 % of their records (single contiguous patterns are fine). Design note: the raw points carry a `freq` tag with their logging resolution; using it when present and consistent would settle most spacing ambiguities | `core/times/times.py` `_join_resolution_periods`, `_regular_outages` | [x] (`df1bd666`, `e0cf5c1a`), `_regular_outages` uses the gcd of a record's spacings over a 24-spacing stretch (or both spacings <= 6g with 12+ such records), neighbours with coarser common divisors get g, `_fill_outage_gaps` counts the records in between towards the run. Pattern pairs losing > 5 %: 74 -> 0 of 151; repro_join_fine 0 NaN half-hours. Trade-off (documented): long stretches that only show multiples of a coarser step get that step; the freq-tag warning (user decision: detection wins, mismatches listed) flags them |
| L310 | S2 | The last coarse record before a finer block gets the finer resolution when the record before it is missing (pass 2 falls back to its only pass-1 neighbour): 30-min data with one missing record, then 1-min data: the last 30-min half-hour is NaN; 10-min data: the record is weighted 60 s. About 40 occurrences in 387 random mixed cases. Not in the class docstring's list of known mislabels | `core/times/times.py` pass 2 | [x] (`df1bd666`), `_keep_coarse_edge`: a record keeps the resolution of the period on its own side when its own spacing is a multiple of it and the spacings back to that period stay on its grid. repro_lastcoarse 60 -> 1800 / 600 s, no NaN half-hour |
| L311 | S4 | Smaller: a tag that is NaN for every kept record becomes `''` in `_extract_tags` and the serializer writes `gain=nan` (the gain/offset defaults catch only missing or NaN values); after merging tables with and without gain the uploaded gain shows only `'1.02'`; a 10-s block in a year of 10-min data needs 3.15M rows and is dropped (documented, the same download-length dependence one resolution finer) | `preprocessing/qaqc/meteoscreening.py:2136-2138` `_extract_tags`; `core/io/db/influx/influxio.py` upload | [x] (`e0cf5c1a`), `_extract_tags` leaves out tags that are NaN for every kept record (no more `gain=nan`); NaN gain/offset count as '1'/'0' when joining (e.g. '1,1.02') |

# Round 16 — stale-info review (2026-10-20)

Six agents checked texts against the code. These are the code issues they found.

| ID | Tier | Finding | Where | Status |
|---|---|---|---|---|
| L312 | S2 | A failed VM97 drop-out test was a soft flag, so the QCF kept the record: `flags_vm97_eddypro_fluxnetfile_tests` decides hard vs soft from the flag name (`'_HF_' in c`), and position 3 was named `..._VM97_DROPOUT_TEST` without `_HF_`. The code comment, the docstring, `VM97_SUBTESTS` in level2.py and EddyPro (drop-out is a hard flag) all disagree with that. The existing test only used a code with position 3 at 0. | `preprocessing/qaqc/eddyproflags.py` | [x] (`7701dbaa`), renamed to `..._VM97_DROPOUT_HF_TEST`, so EddyPro 1 becomes 2. Test `test_qaqc.py::TestEddyProFlags::test_vm97_dropout_is_hard_flag`. Results change: with the L2 default `dropout=True`, records failing the drop-out test are now rejected. Not changed: the bundled CH-CHA example parquet and two Workbench notebooks still carry the old column name (precomputed output) |
| L313 | S4 | A partitioning tab restored from a project kept a `site.manager.changed` subscription after its widgets were deleted, so a later site change called into a deleted `QDoubleSpinBox` (swallowed by Qt in the app, an order-dependent error in the tests: `-k "restores_old_partitioning or potrad_tab_uses"`). Cause: shap stores each failed optional import (`cv2`) with its exception, and the traceback kept every frame running at the first `import shap` alive, including `_open_menu_tab` and its `tab` local. So the first tab opening the ML stack was never freed, in the app too. | `core/ml/common.py`, `analysis/driveranalysis/driveranalysis.py` (shap imports) | [x] (`447d35f3`), shap is imported through `core/ml/shap_import.py::import_shap`, which drops the stored tracebacks. Test `test_imports.py::TestShapImport` |

# Round 17 — pre-release review for v0.92.0 (2026-10-20)

Three independent reviews (library, GUI, I/O and release), merged and checked again with scripts against the current code and the v0.91.2 sources.

| ID | Tier | Finding | Where | Status |
|---|---|---|---|---|
| L314 | S2 | Loading drops records that are not on the time grid, without a message. `TimestampSanitizer` regularizes with `continuous_timestamp_freq`, which starts the grid at the first timestamp and reindexes, so every record off that grid is lost, and `get_status()` reports `rows_removed: 0`. One year of 30-min END data with one extra first record at 00:00:01 keeps 1 of 17521 values. 480 records with 10 of them 1 s late keep 470. 1440 10-min records followed by 600 1-min records keep 1500 of 2040. This reaches `dv.load_parquet`, `ReadFileType`, `MultiDataFileReader` and GUI File > Open. In the GUI it also loses data when a project is reopened: "Add to current data" with a 10-min file on 30-min data gives 18191 rows (1008 `TA_10MIN` values) in memory, and 17519 rows (336 values) after save and reopen. The app reopens the last project at start, and the next save makes the loss permanent. Pre-existing (same code in v0.91.2). L180 fixed this for meteoscreening only. Library and GUI. Fix: start the grid on the detected frequency, count records off the grid and warn (or raise), and report them in `rows_removed`. Reload project data without regularizing so the saved frame comes back unchanged, and warn in "Add to current data" when the time resolutions differ | `core/times/times.py:1981-1995` `continuous_timestamp_freq`, `:305-308`, `core/io/project.py:104` `load_project`, `gui/app.py` `_add_dataset` | [x] fixed: the grid follows the position most records share, off-grid records are counted (`rows_removed_off_grid`) and announced, and projects load without regularizing (`data_freq` in the manifest). Tests `TestSanitizerOffGridRecords`, `test_project.py`. Incomplete: regression L329, same loss in L330 and L331 |
| L315 | S3 | Regression since v0.91.2: `TimeSeries.plot()` raises `OverflowError: cannot convert float infinity to integer` when the series contains +inf or -inf, because the new stats lines take `log10` of the largest absolute value. Reaches `TimeSeries(series).plot()` without `ax` (stats on by default), `StepwiseOutlierDetection.showplot_orig` and `showplot_cleaned`, and the meteoscreening line plots. The GUI passes `ax` (stats off) and is not affected. v0.91.2 plots the same series. Library. Fix: compute the stats from finite values only | `core/plotting/timeseries.py:79` `_stats_lines` | [x] fixed: the stats line leaves out ±inf and counts it. Tests in `test_timeseries_plot.py` |
| L316 | S3 | `AbsoluteLimits` with `separate_day_night=True` and `repeat=True` never stops. `_flagtests_daytime_nighttime` tests `self.series`, not the filtered series, so every pass finds the same outliers and `FlagBase.repeat` loops forever while `iteration_flags_df` grows. On NEE 2022 of the example data every pass flags the same 110 records. The library default is `repeat=False`, but the GUI "Absolute limits" tab has "Repeat until no more outliers" ticked by default and calls `.run(repeat=True)`, so with day/night ticked the worker never finishes. The stepwise and chain wrappers pass `repeat=False`. Pre-existing. Library (opt-in) and GUI. Fix: test the filtered series in `_flagtests_daytime_nighttime` (and in `_flagtests_global`, which has the same pattern but always runs once) | `preprocessing/outlier_detection/absolutelimits.py:240` | [x] fixed: both flag tests use `filteredseries`. Tests `TestRepeatStops`, `test_gui_outlier_defaults.py` |
| L317 | S1 | `LocalOutlierFactor.calc()` defaults to `repeat=True`, and with a numeric `contamination` each pass flags that fraction of the remaining records again until most are gone. `LocalOutlierFactor(series=NEE 2022).calc()` rejects 4814 of 6108 values (79 %), one pass rejects 62. The GUI "Local outlier factor" tab starts with contamination 0.01, Auto off and Repeat on, so its default run does the same. L174 fixed only the stepwise wrappers. Pre-existing. Library and GUI. Fix: default `repeat=False` in `LocalOutlierFactor.calc` and turn Repeat off (or set `supports_repeat = False`) in the LOF tab. This changes results and needs a CHANGELOG entry | `preprocessing/outlier_detection/lof.py:198`, `gui/tabs/outliers_lof.py`, `gui/tabs/_outlier_base.py:237` | [x] fixed: LOF `calc(repeat=False)` by default, GUI LOF tab starts with Repeat unticked (`repeat_default`). Results with default settings change |
| L318 | S1 | GUI only. The flux post-processing chain tab takes latitude and longitude from its own fields (defaults 47.42 and 8.49), never from Project settings, while its UTC offset now comes from Project settings. With a site at 61.85 N, 24.29 E and UTC+2 the chain runs with 47.42, 8.49 and UTC+2. Potential radiation and the day/night split are then wrong, and with them the daytime and nighttime QCF acceptance, the nighttime u* filtering and the L3.2 Hampel day/night split. Copy Python reproduces the wrong coordinates. MANUAL.md (Project settings) says the flux chain reuses the project coordinates. `_on_project_offset_changed` only changes the summary text and leaves the level Add buttons enabled for results computed with the old offset. Pre-existing (the coordinates were hard-coded in v0.91.2 too). Fix: fill `site_lat` and `site_lon` from `site.manager` when the tab is built and when the site changes, as the partitioning tab does, and disable the Add buttons after a project settings change until the chain runs again | `gui/tabs/fluxchain.py:355-358`, `:1325-1327`, `:1617` | [x] fixed: latitude and longitude are read-only copies of Project settings, the tab refuses to run without a site, Add is disabled while results use older settings. Test `test_flux_chain_tab_uses_project_settings` |
| L319 | S1 | GUI only. The Stepwise screening tab runs steps with `separate_day_night=True` at latitude 0, longitude 0 when Project settings has no site (`_coords` returns 0 and 0), with no message. The outlier and correction tabs refuse to run in that case. A new Hampel step has day/night off when no site is set, so this needs a step with day/night switched on by hand or from a saved chain. Checked in the code, not run in the GUI. Pre-existing. Fix: refuse the run with the same message as the outlier tabs when an enabled step separates day and night and the site is not set | `gui/tabs/_screening_base.py:674-678` `_coords`, `:744` `_run` | [x] fixed: `_run` refuses when an enabled step needs the site (`_step_needs_site`) and none is set. Tests in `test_gui_tab_fixes.py` |
| L320 | S3 | Monthly, weekly and yearly data cannot be loaded. `DetectFrequency._run` turns each detected frequency into a duration with `pd.Timedelta(f'1{freq}')`: monthly `'MS'` becomes `'ms'` (milliseconds), so regularizing would build a millisecond grid (MemoryError), and `'ME'`, `'W'` and `'YS'` raise ValueError. Reaches `TimestampSanitizer`, `load_parquet` and the file readers. Pre-existing. Library and GUI (File > Open). Fix: keep non-fixed frequencies as they are before the Timedelta step, or reject them with a clear message | `core/times/times.py:374-392` | [-] not supported for now (user decision 2026-10-20): records must be daily or finer. Planned in `devnotes/TODO.md`. Also `resample_series_to_freq` to `'MS'` or `'ME'` raises (`core/times/resampling.py:161`, round 18) |
| L321 | S3 | One file with a single data record stops a whole multi-file read. `TimestampSanitizer` raises RuntimeError "Could not detect timestamp frequency" (one timestamp defines no interval), although the filetype states the frequency, and `MultiDataFileReader` skips only `EmptyDataError`. With EDDYPRO-FLUXNET-CSV-30MIN a 2-record file reads, a 1-record file fails, and both files together fail. Pre-existing. Library and GUI (opening several files). Fix: use the filetype frequency for a file with one record, or skip that file with a warning | `core/io/filereader.py:317-325`, `core/times/times.py` `DetectFrequency` | [x] fixed in ab59e491: `TimestampSanitizer` takes `nominal_freq` (the filetype frequency) for a single record, detection method `nominal_single_record`. Without `nominal_freq` it still raises. Test `test_single_record_file` |
| L322 | S4 | `nominal_freq` (and the filetype `FREQUENCY`) is compared with the detected frequency as text. Hourly data with `nominal_freq='1h'` or `'60min'` fail ("detected frequency 'h' does not match"), and daily data are detected as `'24h'`, so `'D'` and `'1D'` fail too. The `TimestampSanitizer` docstring lists `'1h'` as a valid value. The bundled filetypes use `'h'`, `'min'`, `'30min'`, `'10s'` and `'50ms'` and are not affected. Pre-existing. Library. Fix: compare `to_offset(a).nanos == to_offset(b).nanos` | `core/times/times.py:294-302` | [x] fixed: frequencies are compared as durations (`_same_step`), old uppercase aliases such as '1H' are accepted. Test `TestNominalFreqSpelling` |
| L323 | S4 | Units in `metadata_df` belong to the wrong variable. `DataFileReader._get_metadata` takes each unit by column position after the timestamp columns were removed from the data, so the units after a timestamp column move by one or two places. EDDYPRO-FULL-OUTPUT: `DOY` gets `[yyyy-mm-dd]` and `daytime` gets `[HH:MM]`. TOA5: `RECORD` gets `TS` and `DNTP_iDL_BOX1_0_1` gets `RN`. The GUI does not use these units. Pre-existing. Library. Fix: look up each unit by column name | `core/io/filereader.py:557-558` | [x] fixed: units are looked up by column name. Test `TestMetadataUnits` |
| L324 | S2 | GUI only. Closing the window, opening a project, opening a file or loading the example data drops unsaved work without asking. `closeEvent`, `_open_project`, `_open_file` and `_load_example` have no check for unsaved changes. Pre-existing. Fix: keep a flag for unsaved changes (set by changes to the data or the tabs, cleared on save) and ask before discarding | `gui/app.py` `closeEvent`, `_open_project`, `_open_file`, `_load_example` | [x] fixed: MainWindow tracks unsaved changes (`*` in the title) and asks Save / Don't save / Cancel before close, open project, open file (replace) and load example. Settings inside tabs are not tracked. Tests in `test_gui.py` |
| L325 | S4 | GUI only, new in this release. The NEE partitioning tab guesses the optional gap-filled NEE (`nee_f`, used by daytime ONEFlux) on its own, not from the measured NEE pick. A project saved with the old "Daytime partitioning (ONEFlux)" tab has no `nee_f`, so it reopens with, for example, `nee=NEE_CUT_REF_orig` and `nee_f=NEE_CUT_16_f`. This changes results only in daytime windows without measured nighttime NEE (L215). Fix: set `nee_f` to "(none)" when an old tab is migrated, and derive the default `nee_f` from the measured NEE name | `gui/app.py:70-90` `_MERGED_MENU_TABS`, `gui/widgets/column_picker.py` `_auto_pick`, `gui/tabs/partitioning.py:71` | [x] fixed: migrated old daytime ONEFlux tabs get `nee_f` set to "(none)", saved controls take priority. Tests in `test_gui.py` |
| L326 | S4 | `FluxMDS` needs a regular index without missing rows but does not check it. With CH-DAV 2021, dropping half of the rows where NEE is missing changes 4880 filled values (up to 7.7 µmol m-2 s-1) in `mode='oneflux'`. Pre-existing. Library. Fix: check for a regular index at the start and raise a clear error (the parity paths stay unchanged) | `gapfilling/mds.py` `FluxMDS` | [x] fixed: `FluxMDS` regularizes an index without freq (`_regular_grid`) or raises when no frequency is detected. Regular input bit-identical in all three modes. Parity harnesses not run (diive-data not on this machine). Tests in `test_gapfilling.py`. Earlier note: Reachable from the GUI after reopening a project with missing timestamps, see L332 |
| L327 | S5 | `core/plotting/cumulative.py` imports `DataFrame` from `pandas.core.interchange.dataframe_protocol`, a private pandas path, for a type hint. It also names the interchange protocol class, not `pandas.DataFrame`. Fix: `from pandas import DataFrame` | `core/plotting/cumulative.py:17` | [x] fixed in 63d2db27: `from pandas import DataFrame, Series` |
| L328 | S5 | Release metadata: `CITATION.cff` gave version 0.91.3 (never tagged) and `date-released: 2026-09-24`. The publish workflow checks the tag against `pyproject.toml` and `diive/__init__.py`, not against `CITATION.cff` | `CITATION.cff:9`, `:13`, `.github/workflows/publish.yml` | [ ] version set to 0.93.0 (uncommitted). Still open: set `date-released` at release, and optionally add `CITATION.cff` to the version check |

# Round 18: second pre-release review for v0.92.0 (2026-10-20)

Three more independent reviews (flux chain and gap-filling, GUI, preprocessing and I/O) after the L314-L318 fixes, merged and checked again with scripts against the current code and the v0.91.2 sources.

| ID | Tier | Finding | Where | Status |
|---|---|---|---|---|
| L329 | S2 | Regression from the L314 fix. `_grid_start` takes the grid position from wall-clock times but builds the grid in absolute time from the first record. With time-zone-aware data and a time step that does not divide 1 h evenly (2h, 3h, 6h, 12h), the position after the daylight saving change can win, and then every record is off the grid and removed (with a warning). One year of 3-h Europe/Zurich data keeps 0 of 2913 values (v0.91.2: 2913), and 2h, 6h and 12h also keep 0. 30-min and 1-h data are not affected. Also pre-existing: daily data are detected as `24h`, so the wall-clock rule never applies to them, and 400 days of time-zone-aware daily data keep 183 values (same in v0.91.2). Library and GUI (File > Open). Fix: compute the position on the absolute index, and use wall-clock time only for daily and calendar frequencies, with the grid then built in wall-clock time too | `core/times/times.py:1958-1976` `_grid_start`, `:1979` `_regularize` | [x] fixed for 2h to 12h steps: the grid position is measured in absolute time. The daily part is [-] won't fix: every timestamp of a dataset must use the same UTC offset, data whose offset changes within the dataset are not supported. Test `test_tz_aware_across_dst_keeps_all_records` |
| L330 | S2 | The L314 bug remains in every outlier detector. `FlagBase.__init__` gives a series without a frequency one with `asfreq(DetectFrequency(...))`, which starts the grid at the first record and drops every record off that grid without a message. `zScore` on 1440 30-min records plus one first record at 00:00:01 keeps 1 of 1441 values, tests nothing and returns a flag that is NaN everywhere. `Hampel` on 480 records with 10 of them 1 s late loses those 10. Pre-existing. Library and GUI (outlier tabs on a reopened project with a gapped or mixed index). Fix: regularize with `_regularize` (or `TimestampSanitizer(regularize=True)`), so off-grid records are counted and announced | `core/base/flagbase.py:72-75` | [x] fixed: `FlagBase` uses `continuous_timestamp_freq`, off-grid records are announced. Test `TestOffGridRecords` |
| L331 | S2 | Screening and feature steps remove records of a second time resolution. `StepwiseOutlierDetection`, `FeatureEngineer` and the heatmaps run `TimestampSanitizer`, which regularizes and removes records off the detected grid. Since the L314 fix, projects keep data with mixed time resolutions when reopened (v0.91.2 dropped those records at reopen). `StepwiseOutlierDetection` on a year of 30-min data with December at 10 min returns a cleaned series that is NaN at 2974 of 20494 valid records, and in the GUI the only sign is a warning in the Log. Pre-existing in the library, now reachable from every reopened mixed-resolution project. Library and GUI. Fix: warn or refuse on an irregular index in these steps, or regularize once in "Add to current data" | `preprocessing/outlier_detection/stepwiseoutlierdetection.py:542`, `core/ml/feature_engineer.py:534`, `core/plotting/heatmap_base.py:150`, `gui/tabs/_screening_base.py:799` | [x] fixed (user decision: one resolution per dataset): Add to current data refuses another resolution or other time steps, merged data go on one regular grid, a mixed project logs one warning on open. The check lives in the library (`core/times/times.py::common_time_grid`). Tests in `test_gui.py`, `TestCommonTimeGrid` |
| L332 | S3 | The flux post-processing chain fails at Level 3.2 on data with missing timestamps. `init_flux_data` does not check that the index is regular, L2 and L3.1 pass, and then `StepwiseOutlierDetection` regularizes the series and `finalize_level('L3.2')` raises RuntimeError ("10 timestamp(s) only in level_df") when 10 rows are dropped from the CH-LAE example data. In the GUI this is a regression for reopened projects: "Add to current data" with a time gap between the two datasets gives an index with missing timestamps, which v0.91.2 regularized at reopen and the current version keeps. The same path reaches L326 (MDS on such an index). Library and GUI. Fix: regularize in `init_flux_data` with `continuous_timestamp_freq`, or refuse an irregular index with a clear message | `flux/postprocessingchain/levels/_init.py`, `levels/_qcf.py:54`, `gui/app.py:1339` `_add_dataset` | [x] fixed: `init_flux_data` regularizes an index without freq once, or raises a clear error. Test `TestInitIrregularIndex` |
| L333 | S3 | GUI only. The Overview freezes when it selects a text column. It selects every newly added column that is not a flag, and a text column becomes a categorical axis with one category per record, drawn on the GUI thread. Variables > Add timestamp column with the default text format adds such a column. Drawing takes 0.7 s for 300 records and 2.2 s for 1000, and one year did not finish in 600 s. Pre-existing (since v0.91.0). Fix: skip non-numeric columns in the auto-selection and in `_render_figure`, and show "not numeric" instead | `gui/tabs/overview.py:821-822`, `:1136` `_draw_panel` | [x] fixed: the Overview skips columns that are not numeric when it selects automatically, and shows a note instead of plots. Test `test_gui_overview_nonnumeric.py` |
| L334 | S2 | GUI only. A new variable with the name of an existing column replaces that column without asking. A name typed in Combine variables (`NEE_CUT_REF_f`) replaced the measured column and set its origin to "derived". From the code, default output names do the same, for example `SW_IN_POT` from Potential radiation when the data already have it. Add timestamp column already asks. Pre-existing. Fix: ask before overwriting in `_add_features` | `gui/app.py:1063` `_add_features`, `gui/tabs/combine_variables.py:569`, `:585`, `gui/tabs/_derived_variable_base.py:370`, `:395` | [x] fixed: `_add_features` asks before replacing existing columns, Cancel changes nothing. Open detail: after Cancel a tab's status line still says Added |
| L335 | S1 | GUI only. Events with the same name share one `EVENT_*` flag column, and only the last event is marked, because the event sync keeps the flags in a dict keyed by the flag name. Two events named "Harvest" (May and August) give 0 marked records in May and 48 in August. One name for a recurring event, such as a harvest every year, is the normal way to use events. Pre-existing. Fix: combine the flags of events with the same name (logical OR), or refuse duplicate names | `gui/app.py:1191-1194` | [x] fixed: `_sync_event_columns` combines the flags of events that share a column name |
| L336 | S4 | GUI only. Data > Reset to all variables does not clear the picks in the Select variables tab. When the project is saved and reopened, `restore_state` calls `_confirm()` and applies the old subset again ("3 of 37"), although the project has no subset. Pre-existing. Fix: do not confirm on restore, or clear the picks on reset | `gui/tabs/variable_selector.py:120` `restore_state` | [x] fixed: `restore_state` shows the picks without applying them, and Reset to all variables clears the picks of open Select variables tabs. Tests in `test_gui_tab_fixes.py` |
| L337 | S2 | GUI only. After a variable is deleted, the Metadata explorer rebuild calls `store.get()` on the deleted name, which creates a new entry for it. Renaming another variable to that name then raises ValueError in `store.rename` after `_full_data` was already renamed. The data are not pushed, the tabs keep the old name, and the error is not shown. Pre-existing. Fix: read the store without creating entries, and rename the store before the frame (or roll the frame back) | `gui/tabs/metadata_explorer.py:177`, `:188`, `gui/app.py:1295-1299` | [x] fixed: the Metadata explorer uses `peek`, rename updates the store before the data and drops leftover records. Tests in `test_gui.py` |
| L338 | S4 | GUI only. The Time series, Scatter XY and Heatmap date/time tabs reset their selected variables on every data push, so adding any column in another tab discards the plot setup. Pre-existing. Fix: keep the selection and panel settings for names that still exist | `gui/tabs/plotting.py:410` `on_data_loaded` | [x] fixed for the 15 plot tabs: `_keep_selection` keeps what still exists. The two 3D surface tabs fixed too in 0ea79ed1: `Surface3DTab._default_variable` keeps the shown variable, `SurfaceXYZTab.on_data_loaded` keeps each X/Y/Z role while its column exists. Test `test_gui_plot_selection.py` |
| L339 | S1 | `WindDirOffset` rotates every year by `offset_start` when the reference histogram is empty or has no variance. All correlations are then NaN, and `iloc[0]` picks the first candidate offset. With a reference year that is not in the data, every year gets -20° (the `offset_start`) and wind directions change by up to 340°, with only numpy RuntimeWarnings. Pre-existing. Library. Fix: raise when the reference is empty, and return NaN with a warning when all correlations are NaN | `preprocessing/corrections/offsetcorrection.py:674-676` `_find_yearly_offsets` | [x] fixed: empty reference raises, a year with only NaN correlations gets NaN offset and a warning and stays uncorrected. Tests in `test_corrections.py` |
| L340 | S1 | `MeasurementOffsetFromReplicate` returns `offset_start` when the measured and the replicate series do not overlap. `abs_diff.sum()` is 0 for every candidate, so the first one wins, and with the default `offset_start=-100` the whole series is shifted by -100 without a message. With a range of -5 to 5 and an all-NaN replicate the offset is -5. Pre-existing. Library. Fix: `sum(min_count=1)`, and raise when no candidate has a finite score | `preprocessing/corrections/offsetcorrection.py:103-114` | [x] fixed: raises when measurement and replicate never overlap, sums use `min_count=1`. Tests in `test_corrections.py` |
| L341 | S1 | `TimeSince` with only one limit set fills the other with the series maximum or minimum, and with `include_lim=False` the strict comparison then leaves out the extreme value itself. `TimeSince(prec, lower_lim=0, include_lim=False)` on PREC [0, 0, 1.2, 0, 0, 0.3, 0, 0] gives 1, 2, 3, 4, 5, 0, 1, 2: the counter does not reset at the largest rain event. Pre-existing. Library. Fix: skip the comparison for a limit that is None (or use ±inf) | `variables/temporal.py:331-363` | [x] fixed: a missing limit is ±inf. Test `TestTimeSinceOpenLimits` |
| L342 | S3 | Files with `;` or tab as delimiter cannot be read. `DataFileReader` calls `parse_header` and `get_len_data` without the delimiter, so the header is not split and reading fails with `KeyError: 'TIMESTAMP_END'`. The built-in filetypes all use `,` and are not affected. Pre-existing. Library (custom filetypes). Fix: pass the delimiter (and the compression) to both functions | `core/io/filereader.py:507-519`, `core/dfun/frames.py` `parse_header`, `get_len_data` | [x] fixed: `parse_header` and `get_len_data` get the file's delimiter and compression. Test `TestDelimiter` |
| L343 | S3 | Two timestamp columns given by position cannot be read. `_parse_timestamp_index` drops each column inside the loop, so with `timestamp_idx_col=[0, 1]` the second position points at the wrong column. All timestamps become NaT and reading stops with "Data is empty after cleaning". Column names work. Pre-existing. Library. Fix: turn positions into names before the loop | `core/io/filereader.py:657-668` `_parse_timestamp_index` | [x] fixed: positions are turned into names before the loop. Test `TestTimestampColumnsByPosition` |
| L344 | S3 | `HeatmapDateTime` and `CumulativeYear` raise "Index contains duplicate entries, cannot reshape" for time-zone-aware data across the autumn daylight saving change, where the repeated hour gives duplicate wall-clock times. Pre-existing. Library, and GUI plot tabs for time-zone-aware data. Fix: pivot on wall-clock time with an aggregation, or convert to a fixed offset first | `core/plotting/heatmap_datetime.py`, `core/plotting/cumulative.py` `CumulativeYear` | [-] won't fix: every timestamp of a dataset must use the same UTC offset, data whose offset changes within the dataset are not supported |
| L345 | S3 | `DetectTimestampShifts.fft_phase_shift` fails on hourly data: `pd.to_timedelta('h')` raises "unit abbreviation w/o a number". Pre-existing. Library. Fix: `pd.to_timedelta(to_offset(freq))` | `preprocessing/qaqc/detect_timestamp_shifts.py:144` | [x] fixed: the sampling interval goes through `freq_as_timedelta`. Tests in `test_timestamp_shifts.py` |
| L346 | S3 | `DetectTimestampShifts.noon_shift` fails when one whole day is NaN, because pandas 3 `groupby().idxmax()` raises on an all-NaN group. Pre-existing. Library. Fix: drop NaN before grouping | `preprocessing/qaqc/detect_timestamp_shifts.py:344-345` | [x] fixed: empty days are left out before `idxmax`. Tests in `test_timestamp_shifts.py` |
| L347 | S4 | The docs say that the setting for H and LE, `thresholds=[0]` with `CUT_NONE`, flags nothing, but the USTAR test rejects every record without a USTAR value (`ustar >= 0` is False for NaN). This claim is in the `run_level33_constant_ustar` docstring, `docs/faq.rst` and CLAUDE.md, and the `FluxConfig` example uses the setting for H. The effect depends on how often USTAR is missing while H or LE is measured (not measured here). Pre-existing since v0.91.0 (rejection of missing USTAR, 7673af7e). Library and GUI. Fix: decide first, then either skip the USTAR test for threshold 0 or change the docs to say that records without USTAR are removed | `flux/lowres/ustarthreshold.py:162-164`, `flux/postprocessingchain/levels/level33.py:114`, `:141`, `container.py:112`, `:188`, `docs/faq.rst:558` | [x] fixed (user decision: code, not docs): a threshold of 0 or below rejects nothing, also records without USTAR. Results for H/LE change. Test `TestUstarNoneKeepsMissingUstar` |
| L348 | S5 | `remove_rows_nat` selects the remaining rows by label (`df.loc[df.index[~no_date]]`), so a timestamp that occurs k times comes back k² times. With one NaT and one duplicated timestamp in four rows it returns 5 rows instead of 3, and `get_status()` then reports 3 removed duplicates instead of 1. The next step removes the copies, so the data are not affected. Pre-existing. Library. Fix: `df[~no_date]` | `core/times/times.py:1203` `remove_rows_nat` | [x] fixed: `remove_rows_nat` selects by position. Test `TestRemovedRowCounts` |
| L349 | S5 | `linear_interpolation` builds a mask for each gap in a loop, so the run time grows with gaps times records: 5.3 s for 5 years of 30-min data with 20 % random gaps, 13 s for 10 years. Pre-existing. Library. Fix: build the mask from run lengths in one vectorized step | `gapfilling/interpolate.py:143` | [x] fixed: one vectorized mask for all fillable gaps, identical results (10 years 30-min: 14.9 s to 0.023 s). Test `test_linear_interpolation_edge_cases_match_reference` |
| L350 | S4 | `_level42_kwarg_lines` leaves out every key set to None, so `gapfill_method=None` (daytime ONEFlux without gap-filled NEE) is dropped and the generated script runs with the default `'mds'`. The GUI never sets it to None. Checked in the code. Pre-existing. Library. Fix: write None when it differs from the default | `flux/postprocessingchain/codegen.py:364-374` | [x] fixed: kwargs are compared with the real signature defaults, None is written when the default differs. Test `test_level42_to_code_writes_none_when_default_differs` |
| L351 | S3 | Regression from L172 (after v0.91.2): `setto_value` selects dates by label slicing, which raises KeyError on an unsorted DatetimeIndex when a range end is not an existing timestamp. v0.91.2 used masks and returned the corrected series. The diive loaders sort the index, so this needs a frame built by hand. Library. Fix: sort a copy first, or use masks | `preprocessing/corrections/setto.py:145`, `:147` | [x] fixed: label slices are taken on a sorted copy and mapped back by position. Tests in `test_corrections.py` |
| L352 | S4 | `load_parquet_many` merges files with `combine_first` and does not regularize the result, so files with a time gap between them give an index with missing timestamps and no frequency (two files four days apart: 96 rows, `freq` None). The GUI opens several parquet files this way, and the index then leads to L332 and L326. Pre-existing. Library and GUI (File > Open with several parquet files). Fix: regularize the merged frame | `core/io/files.py:186-214` | [x] fixed: `load_parquet_many` regularizes a merged index without freq. Test `TestLoadParquetMany` |
| L353 | S3 | `CumulativeYear` raises on ±inf ("Axis limits cannot be NaN or Inf") and on an all-NaN series (IndexError). Reviewer C also reports `HistogramPlot` and `RidgeLinePlot` raising on ±inf (not checked again). Pre-existing. Library and GUI plot tabs. Fix: drop non-finite values before plotting, and show an empty plot with a message when nothing is left | `core/plotting/cumulative.py`, `core/plotting/histogram.py`, `core/plotting/ridgeline.py` | [x] fixed for CumulativeYear, HistogramPlot and RidgeLinePlot (`drop_infinite`, `no_values_note`). The other five fixed too in 63d2db27: Cumulative, ScatterXY, ShiftedDistributionPlot, HeatmapXYZ and TreeRingPlot leave out infinite values (as gaps where dropping would shift the grid) and show "no finite values" when nothing is left. Test `TestL353NonFiniteValues` |
| L354 | S3 | `LocalOutlierFactor` raises a scikit-learn ValueError on an all-NaN series ("Found array with 0 sample(s)"). Reviewer C also reports the error when a daytime or nighttime period has fewer records than `n_neighbors`, which did not reproduce with 12 records at dusk and `n_neighbors=20`. Pre-existing. Library and GUI (LOF tab). Fix: skip with a warning when there are too few records | `preprocessing/outlier_detection/lof.py` | [x] fixed: with n_neighbors values or fewer (overall or per period) LOF leaves the part untested and warns. Test `TestLOFTooFewValues` |
| L355 | S5 | GUI only. Select records by condition calls `float()` on the minimum and maximum of the condition column, which raises TypeError for a datetime column. Qt swallows the error and the limits stay unchanged. Checked in the code. Pre-existing. Fix: offer only numeric columns as condition | `gui/tabs/select_records.py:356` | [x] fixed: only numeric, non-boolean columns are offered as the condition. Tests in `test_gui_tab_fixes.py` |
| L356 | S3 | The Overview kept a reference to the main window's set of created columns, which the main window grows in place. After the first added column, every later new column counted as already known and was never selected automatically. Found while fixing L333. GUI only, pre-existing. | `gui/tabs/overview.py` (`on_data_loaded`) | [x] fixed: the Overview keeps a copy of the set. Test `test_gui_overview_nonnumeric.py` |

# Round 19: USTAR threshold detection parity (2026-10-21)

Found while porting the ONEFlux change point method, checking the moving point method against the
compiled ONEFlux `ustar_mp` and porting REddyProc's USTAR estimation. The harnesses live outside the
repo in `diive-data/references/ustar_parity/` (`mp/`, `cp/`, `reddyproc/`). Results: MP bitwise in
21 cases, CP equal to the 8 digits ONEFlux writes in all 1000 bootstrap values of 10 site-years
(6 more site-years fail as in ONEFlux), REddyProc bitwise at every stage in 4 cases. `[-]` in this
round mostly means "reproduced on purpose": the ports copy the reference software, including these
behaviours. Do not "fix" them in the ONEFlux or REddyProc modes.

ONEFlux behaviour (moving point, `ustar_mp` 1.3.7):

| ID | Tier | Finding | Where | Status |
|---|---|---|---|---|
| L357 | S4 | The Windows build of ONEFlux draws bootstrap rows with `rand() / (RAND_MAX / max + 1)`, and `RAND_MAX` is 32767 there, so it can only draw rows 0-16383 of a 17520-row year. Records from about 8 December on never enter a bootstrap draw. A Linux build draws from all rows (`common.c:738-741`) | `flux/lowres/ustar_mp_detection.py` (bootstrap) | [-] not reproduced: diive draws from all rows, as ONEFlux on Linux. The harness feeds the draws from a file |
| L358 | S4 | Bootstrap seasons are cut by row position, not by date. In a leap year the February end adds 1 row instead of 48 (`main.c:1018-1019`), so each season boundary sits 47 rows (about one day) early and the last 47 records of the year count to the first season (`main.c:1014-1038`, `bootstrapping.c:173-180`) | `flux/lowres/ustar_mp_detection.py` | [-] reproduced on purpose |
| L359 | S4 | Once the main run or one bootstrap draw collapses to one big season, all later draws of that year stay collapsed: `ustar.c:509-533` overwrite the global `seasons_group_count` | `flux/lowres/ustar_mp_detection.py` | [-] reproduced on purpose. Harness case `SYN_sticky` |
| L360 | S4 | One failed bootstrap draw (fewer than 140 night records) makes ONEFlux stop the bootstrap and write no percentiles for the year (`bootstrapping.c:194-201`), so nee_proc gets no MP thresholds for that year | `flux/lowres/ustar_mp_detection.py`, `ustar_detection.py` | [-] reproduced on purpose: the draw is NaN, `bootstrap_dropped_` is set and `UstarThresholdDetection` drops the year's MP values. Harness case `SYN_fail` |
| L361 | S5 | `qsort` is not stable, so the C runtime decides the order of equal TA or USTAR values and with it the order of the NEE sums. A glibc (Linux) build can differ in the last bits | `flux/lowres/_ustar_mp_kernels.py` | [-] reproduced on purpose: diive ports the Microsoft UCRT `qsort` of the reference build, checked on 276 tie-heavy arrays (`mp/qsort_check/`) |
| L362 | S5 | With `-seasons_group_allow_duplicates`, a month in two season groups copies its rows twice into the `rows` buffer, which is sized for the year's rows, so the copy can write past its end (`main.c:1014-1038`) | `flux/lowres/ustar_mp_detection.py` (`season_groups`) | [-] not reproduced: diive refuses duplicate months, as ONEFlux does by default (`parser.c:175`) |
| L363 | S5 | ONEFlux reads its input from the yearly files of `qc_auto`, written with C `%g` (6 significant digits, `qc_auto main.c:2255`). Without the same rounding a few records fall into another class | `flux/lowres/ustar_detection.py` `_qc_auto_text` | [-] reproduced on purpose |
| L364 | S5 | nee_proc reports a CUT only for records of at least 3 years (`dataset.c:5103`) | `flux/lowres/ustar_detection.py` | [-] not reproduced: diive reports the CUT for any number of years and says so in a detail message |
| L365 | S4 | ONEFlux also reports a REF threshold, chosen afterwards by model efficiency over 40 gap-filled versions of NEE | `flux/lowres/ustar_detection.py` | [x] fixed in 79669076: `flux/lowres/ustar_reference.py` (`select_ustar_reference`) ports `nee_proc` `get_reference` and `create_nee_matrix_for_ref` (dataset.c:714-1140) and the DD/WW/MM/YY aggregation; chain: `run_level33_ustar_detection(reference=True)` + `run_level41_ustar_reference`, `FluxConfig(ustar_reference=True)`. Harness `ustar_parity/ref/` (compiled nee_proc): on nee_proc's own 40 versions the REF at HH/DD/WW/MM/YY, all 1600 model efficiency entries and all 40 scores per matrix are bitwise equal in 9 case/type combinations (CH-Lae 2017-2019, with long gaps, hourly, single year; CH-Dav 2019-2024); diive's own `FluxMDS(mode='oneflux')` versions after nee_proc's u* filter equal nee_proc's matrix bitwise (values and QC). Tests `test_ustar_reference.py` |

ONEFlux behaviour (change point, `ustar_cp` 1.3.7):

| ID | Tier | Finding | Where | Status |
|---|---|---|---|---|
| L366 | S4 | The ONEFlux code differs from Barr et al. (2013): 4 seasons of equal record counts instead of moving windows, 4 to 8 temperature strata per season, 100 draws, a 10 % minimum success rate and only the 2-parameter model. The 3-parameter model is computed and discarded (`launch.m:316-323`) | `flux/lowres/ustar_cp_detection.py` | [-] reproduced on purpose: the port follows the code, not the paper |
| L367 | S3 | The bootstrap runs only when a year has at least 4000 night records with NEE, USTAR (0 to 4) and TA (4 seasons x 4 strata x 50 bins x 5 records). All CH-Dav years 2019-2024 stay below it, so ICOS lists `USTAR_CP_METHOD, SUCCESS_RUN, 0` for every year and its CH-Dav thresholds come from the moving point method alone | `flux/lowres/ustar_cp_detection.py` | [-] reproduced on purpose: `failures_` gives "Too few selected change points: 0/400" |
| L368 | S4 | The bootstrap draws from MATLAB's default random stream, never seeded. `launch.m` runs all files of a folder in one session, so the stream continues from year to year and the CP thresholds of a year depend on the years run before it | `flux/lowres/ustar_detection.py`, `_ustar_cp_numerics.py` | [-] reproduced on purpose with `random_state='oneflux'` (sequential over the years) |
| L369 | S4 | `launch.m` derives the records per day from the row count (`mod(n, 365)`, then `mod(n, 364)`), so an incomplete year breaks it | `flux/lowres/ustar_cp_detection.py` | [-] reproduced: the class requires one full year (ValueError otherwise), and `UstarThresholdDetection` pads each year to its full grid |
| L370 | S5 | The least squares fits use a centred closed form instead of MATLAB's QR, so they agree to rounding, not bitwise | `flux/lowres/_ustar_cp_core.py` | [-] won't fix: all 1000 values equal ONEFlux to the 8 digits it writes |
| L371 | S5 | CP parity is checked for half-hourly data only. Hourly data are untested (`december_flags`) | `flux/lowres/_ustar_cp_core.py` | [x] fixed in 82d8725d: no code change needed. 9 hourly site-years (CH-LAE-L1 2016-2024 averaged to hourly, harness `ustar_parity/cp/`, cases `*_hourly`) all pass ONEFlux, and both ONEFlux runs agree. Row 8040 (t = 336 + 1.3e-11) is a valid night record in 8 of them. With the millisecond rounding of `datevec` the port equals all 900 values to 8 digits, without it only 374 (the draws without row 8040, plus 0 to 2 per year). So MATLAB R2018a `datevec` rounds, as the port assumed. Docstring updated, test `test_december_boundary_hourly` added |

REddyProc behaviour (1.3.4, `EddyUStarFilterDP.R`, cited as DP):

| ID | Tier | Finding | Where | Status |
|---|---|---|---|---|
| L372 | S4 | A year with fewer than 3000 night records is estimated from its pooled records (DP:212-213, 288-331), which makes its value jump. CH-Dav 2020 has 2995: 0.394 instead of the seasonal maximum 0.252, above its own 95 % quantile (0.383) | `flux/lowres/ustar_reddyproc_detection.py` | [-] reproduced on purpose |
| L373 | S4 | In the bootstrap a season's year is the year of the midpoint between its first and last record in the resample (DP:112 via DP:1337), so a season crossing the year boundary changes year at random: 50 of 199 resamples in CH-LAE 2016-2017, 131 of 199 in CH-Dav 2020-2024 | `flux/lowres/ustar_reddyproc_detection.py` | [-] reproduced on purpose |
| L374 | S4 | Year values depend on the other years in the input: December of year Y belongs to Y+1 when Y+1 is in the input, else to Y. CH-LAE 2016: 0.396 alone, 0.267 inside 2016-2017 | `flux/lowres/ustar_reddyproc_detection.py` `season_factor_month` | [-] reproduced on purpose |
| L375 | S5 | The check that a resample kept the years of the original reads `res$uStarTh$year`, a column that does not exist (DP:1348), so it always passes and year values are taken by position | `flux/lowres/ustar_reddyproc_detection.py` | [-] reproduced on purpose |
| L376 | S5 | With the non-default `isOmitNoThresholdBins = FALSE`, REddyProc returns the second-to-last u* class. The change point option (`isUsingCPTSeveralT`) needs the R package `segmented` | `flux/lowres/ustar_reddyproc_detection.py` | [-] neither is ported |
| L377 | S5 | `.binWithEqualValuesBalanced` stops R with an error when no TA value changes after the nominal start of a temperature class (DP:992-996) | `flux/lowres/ustar_reddyproc_detection.py` | [-] reproduced: diive raises ValueError. Not met in the parity cases |

Earlier diive deviations from ONEFlux (moving point and the chain's detection):

| ID | Tier | Finding | Where | Status |
|---|---|---|---|---|
| L378 | S1 | `UstarBootstrapThresholds`, used by the chain's Level 3.3 detection, bootstrapped a 3-year block of data per year and used the moving point method only. ONEFlux bootstraps each year on its own data and pools the thresholds of the neighbouring years (VUT) or of all years (CUT), from MP and CP. CH-Dav 2019-2024 CUT p50: 0.354 with the old code, 0.302 with `mode='oneflux'`, 0.298 published by ICOS (ONEFlux). Higher thresholds remove more nighttime fluxes | `flux/lowres/ustar_bootstrap.py`, `flux/postprocessingchain/levels/level33.py` | [x] fixed in 8d0c0c0a, 622b82f4: the chain uses `UstarThresholdDetection`, `UstarBootstrapThresholds` is deprecated (FutureWarning) |
| L379 | S4 | The percentiles were computed with linear interpolation (`np.percentile`). ONEFlux nee_proc takes the nearest rank (`common.c::get_percentile`) | `flux/lowres/ustar_bootstrap.py` | [x] fixed in 622b82f4: `oneflux_percentile` in `ustar_detection.py` |
| L380 | S3 | The moving point record minimum differed from ONEFlux: diive required 3000 records with NEE, TA, USTAR and SW_IN all present and raised otherwise. ONEFlux counts night plus day records (day includes records without SW_IN), pools all seasons into one when there are fewer than 3000 but more than 160 night records, and fails only below that or below 140 night records (`ustar.c:500-535`, `main.c:991,1093`) | `flux/lowres/ustar_mp_detection.py` | [x] fixed in 1fd64302. Tests `test_ustar_mp.py::TestOneFluxRecordRules` |
| L381 | S4 | Moving point bootstrap seasons were cut by month, not by row position (L358), failed draws were skipped instead of dropping the year's bootstrap (L360), a collapse to one big season was not sticky (L359), and ties were ordered by a stable sort instead of the UCRT `qsort` (L361) | `flux/lowres/ustar_mp_detection.py` | [x] fixed in 1fd64302. Tests `test_ustar_mp.py::TestOneFluxBootstrap`, harness `ustar_parity/mp/` (21 cases bitwise) |
| L382 | S4 | `UstarVekuriThresholdDetection` is not a published method. It is loosely based on the FMI `ustar_threshold` package and does not reproduce it | `flux/lowres/ustar_vekuri_detection.py` | [x] fixed in 622b82f4: deprecated (FutureWarning), `mode='reddyproc'` covers the 95 % plateau idea. Its example was removed |
| L383 | S5 | The `UstarMovingPointDetection` docstring points to `examples/flux/lowres/flux_ustar_mp_detection.py`, which was replaced by `flux_ustar_detection.py`, and its "See Also" names the deprecated `UstarBootstrapThresholds` | `flux/lowres/ustar_mp_detection.py:180-183` | [x] fixed in 1fd64302: points to the new examples and `UstarThresholdDetection` |
| L384 | S5 | `UstarThresholdDetection` documents `verbose` as "0 = silent, 1 = progress" and passes it to `info(..., verbose=self.verbose)`. In `core/utils/console.py` level 1 is VERBOSE_ERROR, so `verbose=1` prints no progress, and `run_level33_ustar_detection` passes `int(verbose)` (True -> 1). `info(msg, verbose=True)` and `verbose=2` print. Found while running `examples/flux/lowres/flux_ustar_detection.py` | `flux/lowres/ustar_detection.py` (`run`, `_run_oneflux`), `flux/postprocessingchain/levels/level33.py` | [x] fixed in 8d0c0c0a, 622b82f4: Level 3.3 passes `verbose` as given (True = progress), the docstring says 2 or True = progress |
| L385 | S4 | Test-harness crash (2026-10-22 check): `pytest tests/test_gui.py -k "test_flux_chain_tab_level31 or test_flux_chain_tab_level32 or test_meteo_screening_tab_state_round_trip"` aborts every time. The first fault is SIGABRT on the main thread inside `QApplication.processEvents()` (`_wait_for_worker`) while the meteo screening worker thread prints through Rich into pytest's capture file (`rich.console.is_terminal`, `tempfile.func_wrapper`). The pyarrow access violations come after it. It needs pytest's default fd capture: it passes with `-s`, `--capture=sys`, a `gc.collect()` after each test, a Python `qInstallMessageHandler`, or even a `gc.callbacks` tracer. Not the cause: numba (crashes with `NUMBA_DISABLE_JIT=1`), the arrow memory pool, the offscreen font warning (crashes with `QT_QPA_FONTDIR`), garbage collection in the worker thread (none happens). The two flux chain tests leave unreferenced `FluxChainTab` instances behind. The whole `test_gui.py` (245) and the full suite pass, and the app runs without pytest's capture, so no user-facing effect is known. Root cause not pinned (no native stack). Possible test hygiene: an autouse fixture in `test_gui.py` that runs `gc.collect()` and `processEvents()` after each test | `tests/test_gui.py` (`_wait_for_worker`, flux chain tests), `gui/widgets/worker.py` | [x] fixed in 7b7fd64b: autouse fixture `_collect_leftover_tabs` in `test_gui.py` runs `processEvents()` and `gc.collect()` after each test (the selection passes 3 of 3 runs) |
| L386 | S5 | `nee_proc -no_rand_unc` crashes (access violation, exit 0xC0000005) after the daily REF selection, also in the released 1.3.7 build (CH-Lae 2017-2019: the last files written are the daily model efficiency matrices). The exact crash point was not pinned. The ONEFlux pipeline never passes the option | ONEFlux `nee_proc/src/dataset.c` | [-] not a diive issue; the REF harness runs without the option |
| L387 | S4 | REF at YY when only one year has values: any missing or removed record makes its day, and so its year, missing in all versions. With one valid year the variance is 0, the model efficiencies are NaN and -inf, no score beats the first, and ONEFlux reports 1.25 as yearly REF (CH-Lae 2017-2019 with long gaps, VUT and CUT) | `flux/lowres/ustar_reference.py` | [-] reproduced on purpose: same NaN and -inf entries as the C |
| L388 | S5 | The removal of long low-quality gaps before the REF selection counts records: 720 and 240 also for hourly data, where they mean 30 and 10 days (`main.c:57-59`). Its counters start at `mef_max_gap + 1` at the first and last record whatever their quality, and the last record is never removed (dataset.c:779-847) | `flux/lowres/ustar_reference.py` (`oneflux_ref_mask`) | [-] reproduced on purpose. Tests `TestMask` |
| L389 | S5 | ONEFlux selects CUT REF only for 3 or more years (no CUT below). diive selects it for any number of years and applies the single-year rule (yearly REF = monthly REF, dataset.c:1266) to CUT too | `flux/lowres/ustar_reference.py` | [-] diive extension, documented |
| L390 | S4 | With `FluxConfig(ustar_reference=True)` the chain has 43 u* scenarios, and every enabled L4.1 method and L4.2 variant runs once per scenario: RF, XGBoost and the partitioning become very slow. `run_chain` warns. A way to run the slow methods on selected scenarios (e.g. the requested percentiles and REF) is missing | `flux/postprocessingchain/run_chain.py`, `levels/level41.py`, `levels/level42.py` | [x] fixed in 79669076: `scenarios=` on `run_level41_rf/xgb` and every `run_level42_*`. The default (`levels/_shared.py::select_scenarios`) leaves out the 40 REF versions, so with REF on the slow steps run on the requested percentiles plus the REF scenario (if `run_level41_ustar_reference` ran first, as in `run_chain`). The `run_chain` warning is gone |
| L391 | S5 | ONEFlux also selects REF for GPP and RECO (partitioning of all 40 versions). diive ports the NEE REF only, and L4.2 partitions every scenario, not the REF series under its own label | `flux/postprocessingchain/levels/level42.py` | [x] fixed in 5128d5e3. ONEFlux step `ure` (v1.021) ported: `select_partitioning_reference` (REF per HH/DD/WW/MM/YY with nee_proc's model efficiency, reused, plus ure's own missing-value rules, and the USTAR50, MEAN, SE and 05-95 values of the FLUXNET `GPP_NT_VUT_*` variables) and `oneflux_ure_cleanup` (`prepare_ure` check_cleanup_nt/dt). Chain: `run_level42_ustar_reference(data, method=, mode=, drivers)` partitions the 40 REF versions and the USTAR50 scenario in a scratch container (the variant's own L4.2 results stay), adds `GPP_<tag>_CUT_REF` / `RECO_<tag>_CUT_REF` (or VUT), stores `levels.partitioning_reference[variant]`. Re-running MDS or the NEE REF clears it, as does the L2-L3.3 cascade. `FluxConfig(partition_reference=True)`, codegen `level42_cfg['ustar_reference']`. Parity: `ustar_parity/ure/`, compiled ure on the same inputs (diive's partitioning of nee_proc's 41 versions, CH-Lae 2017-2019 NT+DT, gaps, hourly, 2019, stress): REF, versions used, model efficiency, scores and all table values bitwise in all 22 product/type/method combinations, cleanup bitwise to ONEFlux's code. Tests in `tests/test_ustar_reference.py` (`TestUreRefMatrix`, `TestSelectPartitioningReference`, `TestUreCleanup`, `TestLevel42UstarReference`) and `tests/test_flux_codegen.py`. Open parts: L395-L398 |
| L392 | S5 | The GUI flux chain tab has no controls for given thresholds by percentile, REF (`reference=True`, `run_level41_ustar_reference`) or REF output; its constant thresholds still run through `run_level33_constant_ustar` (same flags; the generated script uses the new form) | `gui/tabs/fluxchain.py` | [x] fixed in ff3dc918. L3.3 mode "Given thresholds" takes percentile + value rows and runs `run_level33_ustar_detection(thresholds={p: v})` (labels `CUT_16/50/84`, same flags). Detection keeps CUT / VUT ("Thresholds" selector) in run-all and per level. "Add REF (ONEFlux)" passes `reference=True`. L4.1 then runs MDS and `run_level41_ustar_reference`, shows scenario, percentile, threshold and REF per time resolution, and adds `CUT_REF` with the other gap-filled columns. With REF on, L4.1 runs MDS, then the REF, then RF / XGBoost, which take the library default `scenarios=None` (L390): the main scenarios and the REF scenario only. The generated script uses the same order. Saved states keep the `[value, label]` pairs: free labels from older projects (`CUT_NONE`) still run as constant thresholds. Tests in `tests/test_gui.py` (`level33_given_thresholds`, `level33_old_constant_state`, `level33_reference`, `level33_vut`) |
| L393 | S4 | CH-Dav 2019-2024: ICOS published (ETC L2 AUXNEE, ONEFlux) HH REF CUT 31.25 and VUT 41.25, diive selects 51.25 (CUT) and 53.75 (VUT). Only a plausibility check: the inputs differ (ICOS NEE and drivers before its own QC, u* thresholds from ICOS's MP runs, ICOS gap-filling inputs), and diive's u* filter keeps the first record after a low-u* period (L74). The selection itself is bitwise to nee_proc on identical gap-filled versions (5 cases, `ustar_parity/ref/`), so the difference must come from the inputs or the filter. To investigate later: rebuild ICOS's nee_proc inputs as closely as possible (FLUXNET_HH_L2 variables, AUXNEE thresholds), run the compiled nee_proc and diive on them, and see which step moves the REF | `flux/lowres/ustar_reference.py`, `ustar_parity/ref/`, `ustar_parity/cp/ICOSETC_CH-Dav_FLUXNET_AUXNEE_L2.csv` | [-] won't fix (2026-10-24): not a diive defect. Compiled nee_proc on the same input picks the same REF (51.25 CUT, 53.75 VUT), and diive matches it bitwise. The difference to ICOS comes from different L2 data, thresholds and drivers. The parity target is ONEFlux on identical numbers, not the ICOS product |
| L394 | S4 | GUI flux chain tab: the MDS TA auto-pick in `on_data_loaded` matches "TA" as a substring, so on the CH-LAE level 1 data it picks `FC_STAGE1` ("STAGE" contains "TA"). Found by the L392 work, which sets TA explicitly in its test | `gui/tabs/fluxchain.py` (`on_data_loaded`) | [x] fixed: the needle must start a name part (`_TA` in `_` + name), test in `test_flux_chain_tab_level31` |
| L395 | S5 | The ONEFlux pipeline passes the NEE REF long-gap files to `ure` swapped: `-y_filter` (VUT) gets nee_proc's `_mef_filter_c.txt` and `-c_filter` (CUT) its `_mef_filter_y.txt` (`oneflux/pipeline/wrappers.py:2196-2199`). nee_proc writes no CUT file for fewer than 3 years, so there the VUT GPP/RECO REF is selected without the filter. Also, with 3 or more years `ure` takes the start of week 52 for VUT from the CUT USTAR50 version (loop counter, ure `dataset.c:2250`). The chain holds one threshold type, so `run_level42_ustar_reference` uses the gaps and the USTAR50 of its own type. The library reproduces both when given (`mask=`, `ust50_week=`, as the parity harness does) | `flux/postprocessingchain/levels/level42.py` (`run_level42_ustar_reference`), `flux/lowres/ustar_reference.py` | [-] chain deviation, documented in the docstring and the FAQ. Changes the REF only where the two types' long gaps differ, and the weekly values only when USTAR50 misses a day in week 51 |
| L396 | S5 | `ure` quirks, reproduced on purpose: (a) no QC filter of its own; before each selection periods missing in all versions go, a version with fewer than `(int)(0.9f * n_max)` values is left out, at least 10 versions must remain, then every period with a missing value goes (`create_matrix_for_ref`, dataset.c:316-589). (b) The yearly REF = monthly REF rule applies to VUT only and when one row is left after (a) (dataset.c:1008), so a CUT with one complete year gets NaN scores and 1.25, while nee_proc applies its rule when the site has one year (L387). diive also selects CUT for fewer than 3 years (as L389) and applies the rule there. (c) Week 52 starts at day 351 plus the number of valid days of the last aggregated version (USTAR50) in week 51 (dataset.c:2250), so it can overlap week 51. (d) The 7 percentiles take position `ROUND(p/100*n)` in float, need more than 10 valid versions, and below 30 only 25/50/75 are given. SE = SD / sqrt(40) whatever the number of valid versions (dataset.c:1052-1083). (e) No failure on an invalid best score (nee_proc fails, dataset.c:1103). (f) `prepare_ure` nighttime cleaning: a missing RECO is -9999 and so below -100, which also removes GPP (`wrappers.py:1858-1890`). (g) The long-gap filter blanks the 40 versions in the output, so the HH REF, MEAN, SE and percentiles are missing in those gaps, while nee_proc exports the unmasked NEE. (h) A model efficiency entry that happens to lie in (-10000, -9999] counts as missing (`IS_INVALID_VALUE`) and is left out of the score sum (CH-Lae 2017-2019 NT GPP CUT YY: -9999.46); diive reports it as NaN in `model_efficiency` | `flux/lowres/ustar_reference.py` (`select_partitioning_reference`, `oneflux_ure_cleanup`) | [-] reproduced on purpose. Tests `TestUreRefMatrix`, `TestSelectPartitioningReference`, `TestUreCleanup`, harness case `CH-Lae_2017-2019_stress` |
| L397 | S4 | ONEFlux's FLUXNET product step (`site_data_product.py`, `VARIABLES_DONOT_GAPFILL_LONG_*` in `variables_codes.py`, new in 2025) sets NEE, GPP and RECO REF/USTAR50/MEAN and percentile values to -9999 in long gaps found from the NEE QC (`..._QC` variables). diive does not port this step: its REF series keep the values `ure` and nee_proc write | `flux/postprocessingchain/levels/level42.py`, `level41.py` | [x] fixed in c5137c24. `diive/gapfilling/longgaps.py`: `oneflux_long_gap_mask` (bitwise to `get_indices_to_filter`, edge rules included, test `tests/test_long_gaps.py`) and `oneflux_long_gap_periods` (`generate_agg_timestamp_mask`). `FluxMDS(fill_long_gaps=None)`: None = removed for `mode='oneflux'`, filled for 'diive'/'reddyproc'. New: `long_gap_mask_`, `get_qc()`, `full=True` accessors. Chain: `run_level41_mds(fill_long_gaps=)`, `FluxConfig.mds_fill_long_gaps`, codegen. The NEE REF selection and L4.2 partitioning read the full fill from the MDS instances (as nee_proc and ure), the output columns are masked: GPP/RECO by the NEE scenario's mask, the GPP/RECO REF tables per resolution by the REF/USTAR50/percentile QC (new `nee_percentile_qc`), MEAN by the union. Deviations: CUT_16/50/84 scenario columns are masked by their own MDS QC (ONEFlux's NEE_CUT_16 is a percentile across the 40 versions), stable sort for ties, mask on the data's own grid (equal to ONEFlux for full years only). Parity tests and the harnesses `mds_parity_oneflux`, `mds_parity_reddyproc`, `ustar_parity/ref`, `mds_vekuri_validation` pass `fill_long_gaps=True` (mds_parity_oneflux 70 runs still bitwise). GUI: 'Fill long gaps' in the MDS tab and flux chain L4.1 |
| L398 | S5 | The GUI flux chain tab has no control for the GPP/RECO REF (`run_level42_ustar_reference`). It would need: a checkbox next to "Add REF (ONEFlux)" in the L4.2 panel (enabled when the NEE REF ran), a run that calls the step for the selected variant with the panel's drivers in the worker, a table of the REF percentile per product and time resolution (as the L4.1 REF table), the `GPP_<tag>_CUT_REF` / `RECO_<tag>_CUT_REF` columns in the output list, `level42_cfg['ustar_reference']` in the generated script (codegen renders it already) and in the saved state | `gui/tabs/fluxchain.py` | [x] fixed in 382a6398. The flux chain tab got a full Level 4.2 stage (method/mode, drivers from `partitioning_inputs`, NEE source, worker run, rail, result plot, Copy Python via `level42_to_code`, saved state) and 'Add GPP / RECO REF (ONEFlux)', enabled when the NEE REF is configured (L3.3 REF + MDS), so run-all and Copy Python can include it. Tests `test_flux_chain_tab_level42_controls`, `test_flux_chain_tab_level42_reference`, `test_flux_chain_tab_level41_mds_fill_long_gaps` |
| L399 | S3 | GUI tests: native heap corruption (0xc0000374, faulthandler 'Garbage-collecting') when one gc pass frees two `MdsGapFillingTab`s, one with data loaded. Surfaced by the L385 fixture `_collect_leftover_tabs` (gc.collect after each test): `pytest tests/test_gui.py -k gapfilling_mds_tab` crashes from 7b7fd64b on, passes at 7b7fd64b^. Standalone repro without pytest. Layout sensitive (which on_data_loaded steps run changes whether it fires), not pymalloc (`PYTHONMALLOC=debug` silent). `MdsResultsPanel`/`GapFillResultsPanel._reset_layout` replaced their QScrollArea host with `setWidget` (CLAUDE.md gotcha), changed to takeWidget + deleteLater, but the repro still crashes | `gui/tabs/gapfilling_mds.py`, `tests/test_gui.py` `_collect_leftover_tabs` | [x] fixed in f3bd93bf. Cause: `addLayout`/`insertLayout` into an attached layout makes PySide wrap every `QWidgetItem`/`QSpacerItem` of the added layout. When gc clears such a wrapper first, shiboken's tp_clear hands the C++ item to Python, which deletes it while its layout still lists it, and the layout deletes it again (native stack: `SbkDeallocWrapper` -> `~QBoxLayout` -> `QBoxLayoutItem` delete -> free). Order dependent, so it looked random. Fix: `DiiveTab.__del__` deletes a Python-owned root widget with `Shiboken.delete` (finalizers run before tp_clear), so the tree goes once through Qt. Users are not affected in normal use (closed tabs are deleted explicitly). Test `test_dropped_tab_widgets_go_before_gc_clears_them` |
| L400 | S3 | Daytime REddyProc partitioning raises `ZeroDivisionError` in `_lbfgs` (`step = 1.0 / math.sqrt(_vecdot(d, d))`) when the gradient at the start is zero, e.g. one month of the example data in `run_level42_ustar_reference(method='daytime', mode='reddyproc')`. mlegp's bundled liblbfgs (`src/lbfgs.c:284`) has no 'already minimized' check, so C gets inf and goes on. Fix: reproduce the IEEE behaviour of the C code (and check what mlegp then returns) against native REddyProc on the same data | `flux/partitioning/daytime_reddyproc.py` `_lbfgs` | [x] fixed in d23c0466: a zero start gradient gives step inf, as in C, so the line search clamps to max_step, tries the same point and stops with LBFGSERR_MAXIMUMSTEP (mlegp keeps the simplex estimate). Checked against native mlegp on the 15 distinct inputs of that REF run: fit within 1e-12, nugget within 3e-11 (8 of them bitwise), prediction SE within 4e-6 (sqrt of rounding noise where the true value is near 0). Runs that worked before never took this path, so parity is unchanged. Test `test_gp_smoother_zero_start_gradient` |


# Round 20: flux chain methods review (2026-10-25)

A panel of three reviewers and an editor reviewed the CH-LAE IRGA72 flux chain notebook (diive's
composable chain, 2025 test run) for EC methods and statistics. These are its findings in diive;
the site-specific ones stay in the dataset repo.

| ID | Tier | Finding | Where | Status |
|---|---|---|---|---|
| L401 | S1 | XGBoost early stopping watched the held-out test set: `trainmodel` passed it as the last `eval_set`, so the number of trees was chosen on it and the test scores were optimistic | `core/ml/common.py` `_fitmodel` | [x] fixed in 4860b4be: early stopping always watches 10 % of the training data. Test `test_xgboost_early_stopping_ignores_the_test_set_and_refits_on_all_records` |
| L402 | S1 | `fillgaps` did not refit ("No new model is built here"), so the gaps were filled by the model trained on 75 % of the records, against the `XGBoostTS` docstring ("Train on all complete data") | `core/ml/common.py` `fillgaps` | [x] fixed in 4860b4be: `_final_model` fits on all complete records, with the early-stopping tree count. Same test |
| L403 | S2 | The Hampel window counted the records present, so it reached across long gaps (an 86-day manual removal, a 3-week outage) and mixed data weeks apart | `preprocessing/outlier_detection/hampel.py` `_rolling_median_mad` | [x] fixed in 4810a158: time-based window on a regular index, identical flags on complete data in one pass; with `repeat=True` removed records no longer widen it either (example-data tests 92 -> 93 and 220 -> 222 flags). Tests `TestHampelWindowSpan` |
| L404 | S4 | With `reduce_features=True` each USTAR scenario selected its own features (58 / 36 / 53 in the 2025 test), so the scenario spread mixed the threshold with the selection | `flux/postprocessingchain/levels/level41.py` `_run_level41_ml` | [x] fixed in 4860b4be: `shared_features=True` (default) fits all scenarios on the union. Tests `TestLevel41SharedFeatures` |
| L405 | S4 | The day/night split of the outlier tests was fixed at 20 W m-2 (`create_daytime_nighttime_flags`), independent of the chain's `nighttime_threshold` | `preprocessing/outlier_detection/common.py` and the 7 tests using it, `stepwiseoutlierdetection.py`, `levels/level32.py` | [x] fixed in 4810a158: `nighttime_threshold` passed through. Test `test_nighttime_threshold_reaches_the_test` |
| L406 | S2 | `nighttime_uncertainty` took MAX with `skipna=False`, so a night without `FC_RANDUNC_HF` got no sigma and was silently not tested | `flux/postprocessingchain/levels/level32.py` | [x] fixed in 4810a158: MAX falls back to the available one, the table counts records without sigma. Test `test_nighttime_uncertainty_falls_back_where_fs_is_missing` |
| L408 | S2 | The Hampel filter on values judged a record against all records of its period in the window, so on fluxes the daily cycle set the band: a sunrise NEE of -86 umol m-2 s-1 at 17 W m-2 (CH-LAE 2025-07-19 05:15) lay inside the daytime band of -96 to +73, and the double-difference test leaves it untested (run of two between the day/night change and a gap). Strict in winter, weak on summer days | `preprocessing/outlier_detection/hampel.py` | [-] `by_time_of_day=True` of `Hampel` (4810a158) removed this record. Removed again on 2026-12-22 in 6165239e: no custom test on the flux. Approaches of Vitale et al. (2020) and FluxIT are for later (TODO 11.5) |
| L409 | S2 | Level 3.1 added the single-point storage term unscreened: on CH-LAE 2025 `SC_SINGLE` spans -114 to +131 umol m-2 s-1, and records with abs(SC) > 10 were 1.4 % of the valid records but about 14 % of the Hampel removals, so storage spikes cost good flux records | `flux/lowres/storage_correction.py`, `levels/level31.py` | [x] fixed in 8255c61e: `screen_storage_term=True` (Hampel on the double differences, one pass, runs of up to 3 replaced, with one record on either side, by the mean of that block so the storage sum is kept, flag 2). Replacing a run by its own mean left single-record runs unchanged (158 of 500 in 2025); the block with neighbours fixes that. A first version filled removed values with the rolling median and repeated the filter: it filled whole noisy days with one value and shifted the 2025 storage sum from +2.3 to -5.7 gC m-2. Check: `plot_screening()`. Tests `TestStorageScreening` |
| L407 | S5 | `NegativeNighttime`: `verbose=True` printed nothing (`detail()` is debug level); `_expected_noise` called its sum "the most the test can bias a total by", but with gap-filling the bias is sum(sigma phi(a)), larger by sum(p R), and the estimate assumes Gaussian noise (EC errors are closer to Laplace, about 5x the tail at z = 3). PAS20 was described as "the whole random error" | `preprocessing/outlier_detection/negativenight.py`, `levels/level32.py` | [x] fixed in 4810a158: `info()`, docstrings, new `expected_noise['bias']`. Test `test_expected_bias_once_gaps_are_filled` |


# Round 21: review of 7014bf8f..HEAD (2026-10-28)

Six read-only reviewers (flux chain reports, chain levels and storage, outlier tests, GUI core,
GUI tabs, library) over the 51 commits after `7014bf8f`, each finding with a repro in the session
scratchpad (`review/<area>/`). Findings that two or three reviewers reported on their own are
merged into one entry.

| ID | Tier | Finding | Where | Status |
|---|---|---|---|---|
| L410 | S2 | Reports treat MDS as leave-one-out in every mode. Only `mode='diive'` leaves the record out, so in 'oneflux' and 'reddyproc' the "same held-out records" MDS scores are in-sample and favour MDS, and the note "MDS predicts each measured record without using it" is wrong there (one record +100 moved its own MDS prediction 12.40 -> 20.73 in oneflux mode, unchanged in diive mode). Two reviewers | `flux/postprocessingchain/reports.py` `_same_record_skill` (~889-928), notes ~350-357, ~938 | [x] fixed in 0bdfa5ce: `_mds_mode`. Outside mode='diive' the same-record scores are left out with a note, the score notes follow the mode. Tests `TestReportsOnefluxMds` |
| L411 | S2 | Sums and cumulatives skip records the gap-filler left missing (`mode='oneflux'` long gaps by default, REddyProc gaps over 60 days) and show them as complete: MDS 2024 with 9,695 NaN shown as a full annual sum, comparison "difference" 174.8 while sum XGB minus sum MDS is 301.5, subtitle "both methods fill the same gaps" wrong. `container.plot_cumulative_comparison` already warns, the new reports do not. Two reviewers | `reports.py` `report_annual_sums`, `report_gapfilling_comparison`, `plot_gapfilling_comparison`, `plot_gapfilled_cumulative` | [x] fixed in 0bdfa5ce: unfilled records marked `**` and counted per year (`sums.attrs['unfilled']`), the comparison sums only records both methods filled (difference = b - a) with unfilled counts, plots mark incomplete lines. Tests `TestReportsOnefluxMds` |
| L412 | S2 | The blocked tree-count CV (`n_estimators_cv`) sees held-out test records: it runs on one yearly model's `train_df`, which holds test records of the other yearly models and scenarios (77-94 % of the middle years' test records), and without `random_state` the step re-splits the data, so 708 of 963 final test records were in the selection pool. The docstrings say the test records stay unseen. With the default unseeded split, XGBoost test scores also change between identical runs (CUT_16 R² 0.845 vs 0.92). Three reviewers | `flux/postprocessingchain/levels/level41.py` `_set_n_estimators_from_blocked_cv` (~389-418), `run_level41_xgb` docstring | [x] fixed in 8d0b5118: long-term models draw test records once per instance (per timestamp, `test_records_`, default `random_state=42`), all yearly models and scenarios share them (`test_records=`), the CV folds are seeded. 0 test records in any CV pool, identical runs give identical scores. Tests `tests/test_tree_selection.py` |
| L413 | S2 | A concentration spike (+X then -X in `SC_SINGLE`) is never screened: the double-difference Hampel also flags both neighbours, the flagged run is 4 records, longer than `max_run=3`, so the run stays as measured (+60/-60 kept). A single spike gives a block of 5 records, not the documented 3 | `flux/lowres/storage_correction.py` `_screen_storage_term` (~342-347), docs and CHANGELOG text | [x] fixed in 6f1f6437: the run-length rule judges the core of each flagged run (ends are neighbours of the double difference), a +X/-X pair is spread over 4 records, a single spike over 3. `report()` prints spikes and replaced values separately. Tests `tests/test_storage_screening.py` |
| L414 | S2 | `analyze_highest_quality_flux`: the automatic Hampel window `count/100` counts valid records but since L403 is applied as a time span on the full grid, so on sparse high-quality data it is about 3x shorter (example data 32 % coverage: 78 flags instead of 50). The docstring still says "robust to sparse periods" | `flux/lowres/hqflux.py:217`, `hampel.py` | [x] fixed in 357b3237: automatic window = 1 % of the regular time grid (at least 13). Test `TestHighestQualityFluxWindow` |
| L415 | S2 | `NegativeNighttime` tests nothing, silently, when the uncertainty is on another timestamp convention: StepwiseOutlierDetection moves an END index to the middle, a column of the same `dfin` (END) then matches no timestamp and every night gets flag 0 | `preprocessing/outlier_detection/stepwiseoutlierdetection.py:338`, `negativenight.py:81` | [x] fixed in 357b3237: the uncertainty (Series or a `dfin` column name) goes through the same timestamp handling, and a warning when most valid nights have none. Tests in `tests/test_outlierdetection.py` |
| L416 | S2 | GUI only. After a failed run-all, re-running L4.1 keeps the old L4.2: `_run` sets `_l41_data = None` before the worker, `_level_base(5)` then falls back to `_data`, which still holds L4.2, and the next L4.2 run or "Add to dataset" sends GPP/RECO of the old gap-filling. `_l41_data` is also assigned from the worker thread | `gui/tabs/fluxchain.py` `_run` (~2080), ~1968, `_level_base` (~2115) | [x] fixed in 3e02ce36: `_l41_data` is set on the GUI thread only after a successful run, a failed run leaves the tab state. Test `test_flux_chain_tab_level42_failed_run_all_keeps_l41_base` |
| L417 | S3 | GUI only. "Add GPP / RECO REF" can be ticked while the gap-filled NEE comes from rf or xgb, which did not fill the 40 REF versions: nighttime fails after the main partitioning and a run-all discards the whole chain. Daytime ONEFlux runs the 40 versions without `nee_f` (no L215 fallback), with the library warning hidden by `verbose=0` | `gui/tabs/fluxchain.py` `_l42_ref_allowed` (~1535), `_l42_problem` (~1579), `_level42_plan` (~2174), `level42.py` `_available_nee_f` | [x] fixed in 3e02ce36: the REF needs gap-filled NEE from mds for variants that read it, with a note why, the REF step runs with verbose=1, and `run_level42_ustar_reference` rejects a method that did not fill all versions. Tests `test_flux_chain_tab_level42_ref_needs_mds_nee`, `TestLevel42UstarReference.test_needs_mds_filled_versions` |
| L418 | S3 | The L321 fix crashes for a one-record file with a daily `nominal_freq` under pandas 3: `pd.Timedelta(to_offset('D'))` raises (`Day` is no longer a fixed step). '24h' works | `core/times/times.py:293` | [x] fixed in d9e01109: the single-record freq comes from `_step_ns(_lenient_freq(...))`. Test `TestSingleRecordNominalFreq` |
| L419 | S3 | GUI only, older than the range. Hover over the Spectrogram raises ValueError on every mouse move: `_mesh_grid` assumes cell-edge coordinates, a gouraud mesh has one vertex per value | `gui/widgets/hover.py` `_mesh_grid` (~402-413) | [x] fixed in d9e01109: `_mesh_grid` treats same-shape coordinates as vertices (`_vertex_bounds`). Tests in `tests/test_gui_perf_lists.py` |
| L420 | S3 | Time-of-day Hampel (`by_time_of_day=True`) raises on an all-NaN series (`pd.date_range` with NaT). The default mode returns NaN flags | `outlier_detection/hampel.py:607` | [x] fixed in 357b3237: NaN median and MAD for an empty series. Test `test_all_nan_series`. The option does not exist any more (L408) |
| L421 | S3 | `NegativeNighttime(showplot=True)` raises "Axis limits cannot be NaN or Inf" when no night has an uncertainty (all-NaN or misaligned, L415) | `negativenight.py:176-183`, 222 | [x] fixed in 357b3237: a note figure instead. Test `test_plot_without_any_uncertainty` |
| L422 | S4 | With `reference=True` the reports skip the `CUT_REF`/`VUT_REF` series and show all 40 helper scenarios (`plot_gapfilling_input` 86 heatmaps on a 189 x 12 in figure, 47 cumulative panels), and the "middle scenario" default is CUT_84 by list position (`len // 2` of CUT_16/50/84/REF), also for the tree selection | `reports.py` ~219-231, ~696-711, ~1031, ~1384, `level41.py:400` | [x] fixed in e73cdc72 ([#437](https://github.com/holukas/diive/issues/437)): reports and the container's heatmap and cumulative plots leave out the REF helper versions (`_shared.reference_helpers`) and name the REF scenario `CUT_REF (CUT_xxxx)` (`scenario_name`). The middle scenario is the one nearest the 50th percentile (`middle_scenario`), also for the tree selection. Test in `test_reference_step` |
| L423 | S4 | Records the new tests cannot judge get flag 0 ("tested, passed"): time-of-day Hampel windows with fewer than `min_records` values (a window of 3 days or less tests nothing, silently), and `NegativeNighttime` nights without an uncertainty | `hampel.py:626-631`, `negativenight.py:113` | [-] partly: flags stay 0 for untested records (FlagBase semantics, a NaN flag would change every test). A time-of-day window that can never hold `min_records` now raises, and Hampel and NegativeNighttime count and report the untested records (verbose). The time-of-day option does not exist any more (L408) |
| L424 | S4 | `nighttime_uncertainty`: POOLED uses the chain's `NIGHTTIME` (measured SW_IN when `swin_col` is given), the test uses potential radiation (189 of 6108 records differ), and POOLED is the rolling median of deviations from each record's own rolling median, not the documented 1.4826 x MAD in ±15 days (ratio 0.88-1.10) | `flux/postprocessingchain/levels/level32.py` ~122-127 | [x] fixed in 2b3f442c ([#435](https://github.com/holukas/diive/issues/435)): POOLED and the table use the test's night (potential radiation, the detector's `nighttime_threshold`), and POOLED is 1.4826 x MAD of the night values within ±`pooled_days` days, ends included (`_pooled_spread`). Test `test_pooled_night_spread_is_not_widened_by_a_few_bad_values` checks four records |
| L425 | S4 | GUI only. Daytime ONEFlux accepts a "Gap-filled NEE from" method that did not run (the check covers nighttime only). The library then drops `nee_f` with only a console warning | `gui/tabs/fluxchain.py` `_l42_problem` (~1579-1589) | [x] fixed in 3e02ce36: every variant that reads gap-filled NEE is checked against the methods that ran. Test `test_flux_chain_tab_level42_daytime_gapfill_must_have_run` |
| L426 | S5 | GUI only, regression from L338. The X/Y/Z surface tab seeds a role that lost its column from `numeric[:3]` by position, so it can repeat a kept role (X='b', Y lost, Y becomes 'b') | `gui/tabs/surfacexyz.py:92-103` | [x] fixed in 4559bf98: a role that lost its column takes the first numeric column no kept role holds. Test `test_surfacexyz_lost_role_does_not_repeat_a_kept_role` |
| L427 | S5 | Fast KDE: the binned-grid cost model caps the sample reach by the grid, so a grid much narrower than the data skips the `_NODES` guard (20k samples, sd 1000, bw 100: 39 s and 891 MB instead of < 1 s). The binned path also assumes an evenly spaced grid without checking (geomspace: relative error 0.95) | `core/plotting/kde.py` ~57-71 | [x] fixed in 1c25f5e5 ([#438](https://github.com/holukas/diive/issues/438)): the cost guard counts the nodes of the samples within reach too (`_binned_size`), and points off an even grid take the direct sum. Tests `test_gaussian_kde_on_grid_narrower_than_the_data_is_fast` and two new cases in `test_gaussian_kde_on_grid_matches_the_direct_sum` |
| L428 | S5 | Scatter edge-free polygons exceed the stated 9/255 bound when the edge is wide relative to the marker or antialiasing is off: up to 19 levels at 300 dpi with the default 1 pt edge and tiny markers, up to 164-253 with a 1.5 pt edge, 225 with `antialiased=False` | `core/plotting/scatter.py` ~340-359, CHANGELOG wording | [x] fixed in 52743a04: the edge-free polygon is Agg's stroke outline (offset sides plus the round-join arc points of `calc_arc`, `_round_join_outline`), not the circle scaled out. Edges wider than the marker diameter and `antialiased=False` keep the stroke. Worst case over 72-600 dpi, 0.5-5 pt edges, s 0.5-400: 8 levels (was 254), stroke path identical. Speed unchanged. Bound now 8 in docstring and CHANGELOG. New cases in `test_scatter_coloured_image_matches_drawing_every_marker` (bound 12 -> 8) |
| L429 | S5 | Smaller library items: `dv.io`, `dv.core`, `dv.configs` are no longer attributes after `import diive` (lazy init). `tree_selection` passes `test_size`/`below_zero` to `xgb.cv` (one warning per fold). Storage `report()` counts block neighbours as spikes (5 vs 3). The new storage options are missing from `FluxConfig`. Each L4.2 variant follows its own long-gap mask rule and `SE_GPP_DT_OF` is not masked. An even Hampel window count shifts the time window by one record (L403 "identical on complete data" holds for odd counts) | `__init__.py`, `gapfilling/tree_selection.py`, `storage_correction.py:298`, `FluxConfig`, `level42.py`, `hampel.py:584` | [ ] partly fixed in 8d0b5118, 6f1f6437: `tree_selection` no longer passes `test_size`/`below_zero` (L412 round), the storage `report()` counts spikes and replaced values separately (L413 round). Open: lazy `dv.io` attributes, `FluxConfig` storage options, L4.2 mask rules, even Hampel window |
| L430 | S5 | Smaller report and plot items: RF and XGBoost lines nearly the same blue in `plot_cumulative_comparison`. Model overview note hard-codes "75 / 25 %". `plot_feature_ranks_per_year` always calls `plt.show()`. Hour axis of `plot_gapfilling_comparison` assumes half-hourly middle timestamps. Feature colours depend on which features survived. "half-hours" wording on hourly data. Outlier overview names (`OUTLIER_MANUAL` shows "Manual", "Zscorerolling", a 0-removal Missing entry). Hampel docstring "up to 20 W m-2". `NegativeNighttime` integer `level_window` counts night records only | `reports.py`, `container.py:1148`, `flagbase.py:63-76`, `hampel.py:182`, `negativenight.py:122` | [ ] partly fixed in 29bb7816: `plot_cumulative_comparison` uses each method's hue (`METHOD_COLORS`), the model overview note gives the split used, `plot_feature_ranks_per_year` takes `showplot`. Tests in `TestModelOverview`. Open: hour axis of `plot_gapfilling_comparison`, feature colours, 'half-hours' wording, outlier overview names, Hampel docstring, `NegativeNighttime` integer `level_window` |
| L431 | S5 | GUI only. The L4.2 preview cumulative uses `fillna(0)` (long gaps drawn flat), has no unit and is computed in the GUI. The GUI copies `_VARIANT_DRIVERS` and the `fill_long_gaps` default rule instead of calling library helpers. The background pre-import can raise `_DeadlockError` for an import outside `_open_menu_tab` (3 of 32 synthetic runs, no current path), and `closeEvent` waits for it before the discard question | `gui/tabs/fluxchain.py` ~2518, ~205, ~1361, `gapfilling_mds.py:455`, `gui/app.py` `_preimport`, `closeEvent` | [ ] |
| L432 | S3 | Daytime ONEFlux partitioning gives `GPP_DT_OF` = NaN on night records of windows with a large VPD parameter `k`: in Stage C `_gpp_vpd` runs on float32 drivers, `exp(-k * (VPD - VPD0))` underflows to 0 and with `SW_IN` = 0 the light response is 0/0 (CH-LAE CUT_84 2007, window of 17 May: alpha 0.113, beta 45.1, k 28.3, seven night half-hours). ONEFlux `gpp_vpd` has the same formula, so the port reproduces ONEFlux. `SE_GPP_DT_OF` and RECO are not affected | `flux/partitioning/daytime_oneflux.py` `_gpp_vpd`, `_compute_flux` | [x] fixed in 627e3c4e ([#446](https://github.com/holukas/diive/issues/446)), in the new `mode='diive'` only: `DaytimePartitioningDiive` (`*_DT_DV`) sets GPP to 0 where `rg == 0` and the denominator is 0 (`zero_dark_gpp`). `mode='oneflux'` keeps ONEFlux's NaN, bit for bit. Tests `TestDaytimeDiiveDarkGpp` (issue numbers, unchanged non-0/0 values, Stage C interpolation, class equals ONEFlux wherever ONEFlux gives a number) |
| L433 | S5 | The docstring example of `Progress` uses `years` without defining it, so its docstring test fails (since 3ef013d1; found during the partitioning `mode='diive'` work) | `core/utils/console.py:263` | [x] fixed in b1ff3f0f: the sample defines `years` and leaves `verbose` to the caller's level. `tests/test_docstring_examples.py` passes |

Checked and found sound (summary): long-gap masks and the full fill for REF and L4.2, ure masks,
hourly chains, level purity and the rerun cascade, storage edge cases, the time-of-day Hampel
median/MAD, L405 wiring, NegativeNighttime formulas, flag values and the new plots' figure
handling, the canvas relayout and hidden-tab logic, `DiiveTab.__del__`, the event and card
caches, Overview tick and legend memos, hover blits, variable list ordering (400 random steps),
theme skips, `_ViewCroppedMesh` and `_ViewMemoDateLocator` (pixel-identical), image heatmaps,
`diel_cycle` and `rank_drivers` equivalence, fast KDE values, lazy imports, the L401/L402 refit
and the L400 lbfgs step.


# Round 22: full review, three reviewers and a consolidator (2026-11-17)

Three read-only reviewers (A, B, C) reviewed `indev` at `a06b0ea6` independently, each in a different reading order. A started from the chain levels and the library, B from the code added since Round 21, C from the GUI tabs and `core/times`. A fourth reviewer (D) checked every finding against the code. D re-ran 30 of the repro scripts (`review/<A,B,C,D>/` in the session scratchpad), dropped what did not hold, and merged findings that more than one reviewer reported. The reviewers went deep on the code written after Round 21: flux footprint (FFP library, plot, GUI tab), wet-night gap-filling, NegativeNights and the storage options. They also covered the chain levels, the L4.1 runner, project I/O, several GUI tabs (flux chain, seasonal trend, partitioning, uncertainty) and import times. Not reviewed this round: `core/times/times.py` (beyond the DOY functions), `meteoscreening.py`, `analysis/driveranalysis/`, the numerics of the partitioning, u* and reference ports (by design), `io/db`, `io/binary`, most of `core/plotting`, and the GUI Overview, plotting, screening, stepwise, meteo screening, surface3d and theme code.

| ID | Tier | Finding | Where | Status |
|---|---|---|---|---|
| L434 | S1 | Seasonal trend tab: the yearly mean for the anomaly bars averages whatever records a year holds. There is no coverage check, so a partial first year or an outage shows up as a climate anomaly. Example `Tair_f`, reference 2013-2022: the 2021 anomaly is -0.77 degC complete and +1.35 degC with Jan-Mar missing (coverage 0.75), so the sign flips. The generated script does the same. [reproduced] C | `gui/tabs/seasonaltrend.py:229`, `analysis/seasonaltrend.py:411` | [x] fixed in b7700cd7 ([#449](https://github.com/holukas/diive/issues/449)): `dv.times.resample_to_yearly_mean` (day-weighted mean of the monthly means, years with a month below `min_month_coverage` left out, `attrs['coverage']`). The tab and `seasonal_trend_to_code` use it, the tab has a **Min. month coverage** box (default 50 %), the plot title names the years left out and the Years card counts them. Tests `TestResampleToYearlyMean`, `test_seasonal_trend_anomalies_leave_out_partial_years` |
| L435 | S1 | Wet-night fill: the monthly Rref is an unbounded least-squares fit, `sum(f*NEE)/sum(f*f)`, while the yearly fit is bounded at Rref >= 0. In a month of near-zero dry-night NEE (snow, noise) it goes negative, and every wet-night gap of that month is filled with uptake. Synthetic data (winter NEE 0.1 +- 2): 49 of 1,275 model fills negative, min -0.091. C found no month below 30 % of the yearly Rref on CH-DAV 2013-2022, so this is rare and small on real forest data. Partly confirmed: the mechanism holds, the impact is low. [reproduced] B (C checked) | `gapfilling/wetnight.py:160-166` `_fill_wet_nights` | [x] fixed in 5bab7254 ([#451](https://github.com/holukas/diive/issues/451)): the monthly Rref is used only if > 0, else the yearly value. Test `test_month_with_negative_reference_respiration_uses_the_yearly_value` |
| L436 | S1 | FFP climatology: with `nx` and `ny` given and no `domain` or `dx`, `dy` is computed from `nx`, so `_contour_levels` integrates with the wrong cell area. nx=500, ny=200: the grid spacing is 10 m but dy is 4 m, the cumulative sum reaches 0.4, and 5 of 8 contours are None ("edge of grid") while the others sit at wrong levels. The GUI is not affected (ny = nx). Partly confirmed: the explicit `float(nx)` was there from the first commit (c080e2b5), which states bitwise parity with FFP v1.42, so it is likely the reference's own line. The reference source and `footprint_parity` are not on this machine. The module docstring's list of deliberate deviations does not mention it. [reproduced] B | `flux/lowres/footprint.py:563` `_resolve_domain` | [x] fixed in 96e2fbf9 ([#452](https://github.com/holukas/diive/issues/452)): v1.42 has the same line (`calc_footprint_FFP_climatology.py:205`, `/ float(nx)`). `dy` now comes from `ny`, listed as a deliberate deviation in the module docstring and the CHANGELOG. Test `test_cell_height_from_ny` (same result as with the domain given). Parity harness unchanged (no case has nx != ny without a domain) |
| L437 | S2 | Re-run cascade misses the wet-night fill: `_ADDITIVE_TRACKED_KEYS` lists `L4.1_mds/rf/xgb/ref` but not `L4.1_xgbwn`. A re-run of L2..L3.3 empties `levels.level41_xgbwn` but keeps the `*_gfXGWN` and flag columns in `fpc_df` and in `added_columns`, so `merged_df()` exports fills from the old thresholds. [reproduced] A | `flux/postprocessingchain/levels/_rerun.py:83` | [x] fixed in 5bab7254 ([#451](https://github.com/holukas/diive/issues/451)): `'L4.1_xgbwn'` added. No registry; instead `test_every_additive_level_is_reset_and_its_columns_tracked` fails when a `level41_*`/`level42_*` field has no reset or tracked key |
| L438 | S2 | GUI only. The flux chain tab treats every data push as a new dataset: `on_data_loaded` sets `_data`/`_l41_data` to None and `_reached` to -1, and re-seeds every column combo. Its own "Add to dataset" pushes, so after "Add L3.1" the run is gone, later Add buttons are disabled and every picked driver is back to its auto-pick (MDS VPD `CO2_NR` -> `VPD_T1_47_1_gfXG`). The same happens on any push from another tab. The existing test connects `featuresCreated` to a lambda, so the round trip is untested. [reproduced] C | `gui/tabs/fluxchain.py:1789-1851` `on_data_loaded`, `_add_level` ~2670 | [x] fixed in bcc55c6f: `on_data_loaded` keeps `_data`/`_l41_data`/`_reached` and the rail when the push has the previous index and all previous columns with equal values (`_only_columns_added`, the case after the tab's own Add, which also returns the unchanged storage column). Any other push drops the results as before and says so in the status line (simpler than a stale state, which every Add/run path would have to check). Every column combo keeps its pick while the column exists (`_reseed_combo`), the L2 test columns too while the flux column is the same, and the L4.1 feature picks. Not handled (as before): a push during a run, whose result is still adopted when it finishes. Test: `test_flux_chain_tab_add_keeps_run_and_picks` (fails on the old code). Also: L3.1 lists the input storage term (`SC_SINGLE`) in `added_columns`, so "Add L3.1" asked to replace it, and with changed values could overwrite it. `_level_output_columns` now leaves out every column of `data.full_df` (asserted in the same test and in `test_flux_chain_tab_add_level_results`) |
| L439 | S2 | `zScoreIncrements` never flags a record next to a missing record. Rejection needs all three increments flagged (sum == 6), and at a gap, a series end or an earlier removal at least two are NaN, so the record keeps flag 0. NEE Jun-Aug 2022: 584 of 2,060 valid records (28 %) sit next to a gap. +80 spike inside a run: flag 2. Right after a gap: flag 0. The L199 blind spot, fixed for Hampel, is still open in this test. [reproduced] A | `preprocessing/outlier_detection/incremental.py:97-146`, `core/dfun/stats.py:551` | [x] fixed in a896bde6. `_run_edge_test`: a record at a run edge is compared with the next two records of its run (as Hampel L199) and rejected when four z-tests exceed the threshold: the one available increment, the distance to the linear extrapolation from the run (stands in for the missing increment), their sum, and the distance to the second record. The z-scores reuse the statistics of the three inner increment series, so inner flags are bitwise unchanged within an iteration (checked with `repeat=False` on NEE Jun-Aug and full 2022, LE Jun-Aug). The one-increment rule and the extrapolation alone both flag a clean edge record whose neighbour is the spike. The fourth test prevents that. Records in runs of one or two stay untested, keep flag 0 and are counted (`_untested`, warning with `verbose`). NEE Jun-Aug 2022, `repeat=True`: 2 -> 5 flagged, 300 untested. Full 2022: 5 -> 16. Of the 3 new Jun-Aug flags one is a clear spike, two look like real steps at the edge of a short run (a step at an edge looks like a spike from one side, docstring says so). Tests: `test_zscore_increments_spike_at_run_edge`, `test_zscore_increments_clean_record_at_run_edge_kept`, `test_zscore_increments_short_runs_counted_untested` |
| L440 | S2 | `NegativeNights` tests nothing, silently, when the uncertainty is on other timestamps: `reindex` gives NaN sigma, no night is tested, and all flags are 0 with no warning (the default `verbose=False` prints nothing). `NegativeNighttime` warns in the same case since L415 ("290 of 290 ... no uncertainty"). It is safe inside `StepwiseOutlierDetection` (`_like_series`), unsafe in direct use via `dv.outliers`. Uncertainty shifted 15 min: 29 records removed when aligned, 0 nights tested when shifted. [reproduced] A | `preprocessing/outlier_detection/negativenights.py:102`, `_night_table` | [x] fixed in 56891b33 ([#453](https://github.com/holukas/diive/issues/453)): `_warn_untested` counts nights with at least `min_records` values but no uncertainty. More than half: a warning whatever `verbose` is (timestamp convention), otherwise their number with `verbose=True`. The `uncertainty` docstring states the timestamp matching. Tests `test_warns_when_most_nights_have_no_uncertainty`, `test_counts_nights_without_uncertainty` |
| L441 | S3 | The chain fails on a `TIMESTAMP_END` (or START) index. `make_level32_detector` moves the index to MIDDLE, so `run_level32` raises "level_df index does not match data.fpc_df index, 1488 timestamp(s) only in level_df". Before that, `nighttime_uncertainty` reindexes `full_df` onto MIDDLE, so FS, PAS20 and MAX are all NaN and only POOLED is left (301 of 301 nights). Read only: `potrad` expects MIDDLE, so DAYTIME/NIGHTTIME are half a period late on END data. L4.2 accepts any convention, so the chain is meant to take such data. Confirmed (example data July 2021, 1488 records): crash and NaN columns reproduced for END and START (FS/PAS20/MAX 0 values, MIDDLE 403/345/403), and the day/night shift: DAYTIME differs in 30 records (END) and 32 (START), SW_IN_POT by up to 57 W m-2. [reproduced] A | `flux/postprocessingchain/levels/_init.py:175-205`, `level32.py:113-128`, `:227-235`, `_qcf.py:58` | [x] fixed in 4050253e. `init_flux_data` shifts a START or END index to `TIMESTAMP_MIDDLE` (`convert_series_timestamp_to_middle`, on the copy, after the grid is made regular) and says so with `info`. Any other index name is taken as MIDDLE and kept, as before. Outputs carry MIDDLE (nothing in the chain or reports needs the input convention; `format_timestamp` adds START/END columns), stated in the docstring and the FAQ. END and START input now give the same uncertainty, day/night flags and L3.2 series as MIDDLE. MIDDLE input bitwise unchanged against HEAD through L4.1 MDS (`run_chain`, `fpc_df` and `full_df`), END input bitwise equal to MIDDLE. Tests `TestInitTimestampConvention` (`test_start_and_end_index_run_like_middle`, `test_end_index_with_missing_timestamps`, `test_index_with_other_name_is_taken_as_middle`), the first two fail on the old code |
| L442 | S3 | `init_flux_data(swin_col=...)`, the documented measured-SW_IN option for day/night, sets `meta.swinpot_col` to a column that exists only in `full_df`. FlagQCF then raises at Level 2: KeyError "Column 'SW_IN_1_1_1' not found in DataFrame". No test passes `swin_col` to `init_flux_data`. [reproduced] A | `flux/postprocessingchain/levels/_init.py:208-211`, `_qcf.py:71-79`, `preprocessing/qaqc/qcf.py:179` | [x] fixed in 4a416484: `init_flux_data` copies the `swin_col` column into `fpc_df`, where FlagQCF reads it at every level, as it reads SW_IN_POT. No mirror needed, the column is already in `full_df`. Library only, the GUI does not pass `swin_col` to init. The default path (no `swin_col`) is unchanged. The L3.2 outlier tests still split day and night by potential radiation from lat/lon. Test `test_measured_swin_drives_day_night_through_l33` (L2 to L3.3, QCF night = SW_IN < threshold). Superseded by [#460](https://github.com/holukas/diive/issues/460): `swin_col` removed, one `NIGHTTIME` flag (`SW_IN_POT` < threshold) for the QCF and the L3.2 tests; test now `test_one_night_flag_through_l33` |
| L443 | S3 | `save_project` is not atomic: it overwrites `data.parquet` first and serialises the manifest afterwards. A failure in between (non-JSON extras value, disk full, kill) leaves new data under the old manifest. Second save with a numpy int64 in extras raises "Object of type int64 is not JSON serializable", and the reload gives v2 data with the v1 name, metadata and extras, and `data_freq` None. The GUI saves into the open project folder. Partly confirmed: the JSON path reproduced, the crash path read only. [reproduced] A, C | `core/io/project.py:67-98` | [x] fixed in 50a94a50: `save_project` builds the manifest JSON first (a value JSON cannot store raises `TypeError` "Project not saved, nothing was written", no silent conversion), writes data, manifest and marker to `mkstemp` files in the folder with fsync, then `os.replace`s data, manifest, marker, and removes the temp files on any failure. The marker comes last, so a failed first save leaves no project. Not atomic: the window between the data and manifest replaces (docstring). The L99 helper (`gui/config.py::save_config`) did not fit: GUI module, swallows errors, one fixed target. GUI shows the error (checked with a scratch test). Tests `test_failed_save_non_json_extras_keeps_previous_project`, `test_failed_data_write_keeps_previous_project`, `test_failed_first_save_leaves_no_project` (fail on the old code), `test_second_save_replaces_project_without_temp_files` (tests/test_project.py) |
| L444 | S3 | Wet-night fill: a `RuntimeError` from the yearly `curve_fit` (no convergence) is not caught, so it aborts `run_level41_xgb_wetnight` and `run_chain` after all XGBoost training. A year with too few dry nights already falls back to the XGBoost fill with a warning. Read only. B | `gapfilling/wetnight.py:139-143` `_fit_year` | [x] fixed in 5bab7254 ([#451](https://github.com/holukas/diive/issues/451)): caught, warned, the year keeps the XGBoost fill. Test `test_year_whose_fit_fails_keeps_xgboost` |
| L445 | S3 | **Perf (library)**, memory. L3.3 hands FlagQCF the whole growing `fpc_df` once per USTAR scenario. FlagQCF deep-copies it (`self.df`, `_flags_df`) and the instances stay in `levels.level33_qcf`. One year, `reference=True` (43 scenarios): 2.4 s, the 43 FlagQCF objects hold 1,225 MB for a 48 MB `fpc_df`. It scales with rows: about 12 GB for 10 years (extrapolated), so it can crash. Gain: 1.2 GB -> a few MB per year, about 2.4 s -> < 1 s. Effort: M. [reproduced] A | `flux/postprocessingchain/levels/level33.py:234-297`, `_qcf.py:71-94`, `preprocessing/qaqc/qcf.py:182`, `:217`, `:309-322` | [x] fixed in b52b31ff ([#450](https://github.com/holukas/diive/issues/450)): `finalize_level` passes FlagQCF only the columns it reads (`FlagQCF.input_columns`, the `identify_flagcols` selection plus target and potential radiation) and adds the results to `fpc_df` itself. One year, 43 scenarios: held 1,225 -> 187 MB (the remaining ~4 MB per scenario are its own flags, sums and QCF series), peak 1,350 -> 195 MB, 2.6 -> 2.1 s. `fpc_df`, all level flags, filtered series and the report text bitwise identical. Tests `test_input_columns_give_the_same_result_as_the_full_frame`, `test_level_qcf_keeps_only_the_columns_it_reads` |
| L446 | S4 | GUI only. Footprint tab: an invalid contour list calls `_on_failed` but does not cancel the `LatestRunner`. The run for the previous values then lands with the current sequence number and draws the old footprint over the error ("Peak at 80 m ..." while the field says "10, abc"). [reproduced] B, C | `gui/tabs/footprint.py:286-298` `_request` | [x] fixed in 08d8f8c7 ([#452](https://github.com/holukas/diive/issues/452)): `_request` cancels the `LatestRunner` before showing the input error. GUI test `test_footprint_tab` |
| L447 | S4 | FFP `_normalize_rs` divides the whole list by 100 when its maximum is >= 1. A list that contains 1.0 (fractions) or the GUI input "10, 50, 100" (the tab already divides by 100) becomes [0.001, 0.005, 0.01] without a warning. `rs=1` alone and [10, 50, 100] are handled. [reproduced] B | `flux/lowres/footprint.py:495-509`, `gui/tabs/footprint.py:282` | [x] fixed in 96e2fbf9, 08d8f8c7 ([#452](https://github.com/holukas/diive/issues/452)): a list counts as percent only when a value is above 1, so 1.0 is dropped with the "> 90 %" warning, and a list left empty gives None. The GUI rejects contours outside 0 < r <= 90. Tests `test_rs_list_with_100_percent`, `test_footprint_tab` |
| L448 | S4 | `doy_mean_cumulative` averages, at each DOY_TIME, only the years that have a value. (1) The report keeps DOY 366, so on the last day the mean and the +-1 SD band jump to the two leap years (mean -8230.5 -> -4476.0, SD 5613.8 -> 993.0). (2) One NaN record in any year (L411 long gaps) drops that year at that time: mean shifted by 586. (3) `CumulativeYear` drops DOY >= 366, so leap-year legend totals omit 31 Dec (mean -8230.5 vs -8219.3). [reproduced] C | `core/times/times.py:2634-2675`, `flux/postprocessingchain/reports.py:912-927`, `core/plotting/cumulative.py:91-104` | [ ] Fix: forward-fill each year's cumulative before averaging, carry non-leap year-ends into DOY 366 (or end the reference at the last common DOY), compute totals before dropping DOY 366 |
| L449 | S4 | GUI only, same pattern as L431 in another tab. The NEE partitioning tab's cumulative uses `fillna(0).cumsum()` for GPP and RECO separately. The comment says "only over records where both are present", gaps are drawn flat, and the y label has no unit. Read only. C | `gui/tabs/_partitioning_base.py:488-497` | [ ] Fix: with L431, through one library cumulative that reports unfilled records. At least fix the comment |
| L450 | S4 | GUI only. Random and joint uncertainty tabs draw the daily mean flux with a band of the daily mean of the per-record sigma, titled "Flux +- random uncertainty (daily means)". The random error of a daily mean is about sqrt(sum sigma^2)/n, roughly 7x smaller at n = 48. Read only. C | `gui/tabs/uncertainty_randunc.py:356-366`, `gui/tabs/uncertainty_jointunc.py:425-447` | [ ] Fix: propagate in quadrature (library helper next to `randunc_results_cumulatives`) or relabel as "typical half-hourly uncertainty" |
| L451 | S4 | `resample_to_daily_agg` (and `resample_to_monthly_agg_matrix`) group by calendar day of the index as given. `resample_series_to_freq` converts START/END to MIDDLE first, these do not, so with an END index each 23:30-00:00 record falls into the next day. The GUI uses MIDDLE. Read only. B | `core/times/resampling.py:22-98` | [ ] Fix: convert by index name as `resample_series_to_freq` does, or state the MIDDLE requirement |
| L452 | S4 | Long-term gap-filling: `_collect` appends to `_gapfilling_df`, which is set only in `__init__`, so a second `run()`/`fillgaps()` duplicates every record. `gapfilling_df_` (52,608 -> 105,216 rows, non-unique index) and `get_flag()` then disagree with `gapfilled_` (52,608). The chain calls it once. The `initialize_yearly_models` docstring invites a second call. [reproduced] B | `gapfilling/longterm.py:106`, `:394-403` | [ ] Fix: reset `_gapfilling_df` and the score and importance dicts at the start of `fillgaps()` |
| L453 | S4 | GUI only. The flux chain tab pre-selects "NEE" or "FC_orig" as the flux column when present, but `detect_fluxbasevar` knows only FC, FH2O, LE, ET, H, FN2O, FCH4 and raises a bare `KeyError: 'NEE'` on Run. The `if not fluxbasevar` check after the lookup is dead. Partly confirmed: the library KeyError is documented, the GUI default is the defect. A | `gui/tabs/fluxchain.py:1799-1802`, `flux/lowres/common.py:58-60` | [ ] Fix: drop unsupported candidates in the GUI. Library: `.get()` with a message listing the supported names |
| L454 | S4 | **Engineering.** Re-running an L4.1 method keeps the main L4.2 variants (`level42_*` and their GPP/RECO columns) that were built from the previous fill and its long-gap masks. Only the partitioning REF is cleared. After `mode='oneflux'` -> `mode='diive'` the container mixes two MDS runs without a warning. Read only. A (library side of L416) | `flux/postprocessingchain/levels/level41.py:236-238`, `_rerun.py:234` `clear_ustar_reference` | [ ] Fix: record which L4.1 method each L4.2 variant used, and on an L4.1 re-run drop those variants or warn |
| L455 | S4 | **Perf (GUI).** Footprint tab: the display-only controls (profile, range rings, contour labels) and the Highlight spin go through the Debouncer into a full `ffp_footprint` run. Toggle costs: 0.4 s at nx=1000, 3.3 s at 3000, 9.0 s at 5000 (the spin allows 5000, ~0.9 GB arrays, 2.5 GB peak). Each `_render` also blocks the GUI thread 0.7 s, of which 0.37 s is the gouraud mesh (thinning to 200 cells per axis: 0.42 -> 0.18 s). Opening the tab froze 2.0 s in the timing pass. Gain: toggles 0.4-9 s -> about 0.4 s. Effort: S. [reproduced] A, B, C | `gui/tabs/footprint.py:113-118`, `:320-358`, `:198`, `core/plotting/footprint.py:316` | [x] fixed in `08d8f8c7`, `f2f08175`, `49fe93f6` ([#452](https://github.com/holukas/diive/issues/452)): the three display checkboxes call `_render` on the last result, Highlight rebuilds only `FootprintPlot(result, source_area=)` (also when it changed during a run), and nx is capped at 3000 (`08d8f8c7`). In `f2f08175`: `FootprintPlot` leaves out the mesh cells drawn fully transparent (`_drop_transparent`, mesh draw 184 -> 44 ms, pixel-identical in 14 compared images), and the hero band keeps its height from the start, so the open renders the figure once instead of three times. Timing pass (`gui_timing_pass.py "Select variables" "Flux footprint"`): open 1.21 -> 0.34 s freeze, display toggle 0.44 -> 0.25 s, Highlight 0.45 -> 0.26 s (grid 1000), 0.52-0.61 -> 0.33-0.40 s at grid 3000. GUI_PERFORMANCE.md D9. Test: `test_plotting_footprint.py::test_mesh_leaves_out_only_transparent_cells`. Also fixed in `49fe93f6`: the map collapsed in narrow windows (209 px at a 834 px canvas, 52 px and a collapsed layout at the 1000 px minimum window). The subtitle, wider than the map, made constrained layout shrink it (the GUI drops it, the status line shows the same numbers), the colour bar is an inset of the map under constrained layout (it stood apart from the map, also in the gallery's two-map figure), and a canvas narrower than 1.15 times its height shows the map above the profile panels (re-arranged on resize). Map now 400 / 400 / 560 px at 1000 / 1270 / 1600 px windows. Tests: `test_colorbar_follows_map_in_constrained_layout`, `test_gui.py::test_footprint_tab_arrangement_follows_canvas_shape` |
| L456 | S4 | **Perf (library)**, import time. The top level is lazy but the subpackages are not: `diive.gapfilling` 3.5 s (loads `diive.flux.postprocessingchain` through `wetnight.py`'s `lloyd_taylor` import), `diive.flux.lowres.footprint` 3.5 s (its kernel alone 0.14 s), `diive.preprocessing.outlier_detection` 2.7 s (sklearn in `lof.py`, bokeh via `core/plotting/timeseries.py`), `diive.plotting` 2.6 s (`compoundextremes` pulls `diive.analysis` and scipy.stats, plus bokeh and `sklearn.neighbors` in `ridgeline.py`). `core/ml/common.py` imports shap at module level. `core/plotting` importing `analysis` inverts the layering. Gain: about 1-2.5 s per entry point, footprint about 3.4 s. Effort: S-M. [reproduced] A, B, C | `gapfilling/wetnight.py:23`, `gapfilling/__init__.py`, `flux/__init__.py`, `flux/lowres/__init__.py`, `outlier_detection/lof.py:33`, `core/ml/common.py:14-26`, `core/plotting/timeseries.py:17-21`, `ridgeline.py:19`, `compoundextremes.py:17` | [ ] Fix: move `lloyd_taylor` to `core/funcs` (or import it in `_fill_wet_nights`), move `CAT_*` to a leaf module, import bokeh, KernelDensity, LOF and shap inside the functions that use them, PEP 562 for `gapfilling/__init__`. Add budgets to `tests/test_imports.py` |
| L457 | S5 | Re-running a test on a variable whose name contains `_TEST` renames the variable part too: `replace('_TEST', ...)` hits every occurrence, so `CO2_TEST_1` run twice gives `FLAG_CO2_2_TEST_1_OUTLIER_ABSLIM_2_TEST`. [reproduced] B | `preprocessing/outlier_detection/stepwiseoutlierdetection.py:694` `addflag` | [ ] Fix: replace only the final `_TEST` |
| L458 | S5 | `ManualRemoval(verbose=True)` prints nothing: `detail()` without `verbose=` (CLAUDE.md critical rule). B's AST sweep found no other such `detail` call outside `gui/`. B | `preprocessing/outlier_detection/manualremoval.py:196` | [ ] Fix: `verbose=self.verbose` |
| L459 | S5 | `OptimizeParamsTS`: both plot methods test `self._cv_results.size` while `_cv_results` starts as None, so before `optimize()` they raise AttributeError instead of "Run optimize() first". The neg-MSE -> R2 conversion uses the variance of the whole target, not of the CV folds, so the R2 is approximate (the `all() < 0` check is redundant, scoring is always neg-MSE). Read only. A | `core/ml/optimization.py:286`, `:298`, `:511`, `:522` | [ ] Fix: test for None, convert unconditionally and label the R2 approximate |
| L460 | S5 | `TreeRingPlot` calls `subplots_adjust(top=0.92)` on a caller's figure. On the GUI's constrained-layout canvas matplotlib ignores it and warns on every Tree ring render. Partly confirmed: TreeRing only, WindRose is guarded since L127 (`own_fig`). C | `core/plotting/treering.py:352`, `:557` | [ ] Fix: as L127, only for a figure the class created, or when `fig.get_layout_engine() is None` |
| L461 | S5 | Smaller footprint and NegativeNights contract points. (a) `FootprintPlot` silently falls back to the largest contour when `source_area` is not in `rs`, and reads `source_area >= 1` as percent (`1` = 1 %). The hero's "% CONTOUR" shows the contour used, "% ALONG WIND" the requested value. (b) NegativeNights' standard error of the night median assumes independent records. Night NEE errors are autocorrelated, so more nights are removed than the stated 2.3 % at z=2, and the one-sided removal shifts near-zero periods upward. Read only. B | `core/plotting/footprint.py:148-155`, `negativenights.py` docstring | [ ] Fix: warn on the fallback. Add a docstring sentence on autocorrelation (the `systematic` knob) |
| L462 | S5 | **Perf (GUI)**, memory. Context menus from `studio_menu(parent)` run `exec()` and are never deleted, and their actions hold `self`-capturing lambdas. 50 right-clicks leave 50 menus and 400 actions, all re-polished on every theme apply, and one right-click keeps a dropped VariablePanel alive. The window-parented tab menu lives for the session. Named in L147's prose without an ID or status. Gain: no growth per click. Effort: S. [reproduced] B, C | `gui/widgets/variable_panel.py:188-236`, `gui/tabs/events.py:306-314`, `gui/widgets/notes_wall.py:173-179`, `gui/app.py:1139`, `gui/widgets/menu.py:66` | [ ] Fix: `menu.deleteLater()` after `exec()` at each site (or an `ephemeral` option in `studio_menu`), `act.setData()` plus a bound method. Leave `header_bar._more_menu` and the menubar menus (reused) |
| L463 | S5 | **Perf (library)**, memory. Level 2 `FluxQualityFlagsEddyPro` stores `dfin.copy()` of the whole `full_df` in `levels.level2`, though it reads a few columns: 71 MB per year kept for the chain's life (~0.7 GB for 10 years). Gain: 71 MB per year. Effort: S. [reproduced] A | `flux/lowres/quality_flags.py:73`, `levels/level2.py:247` | [ ] Fix: keep only the needed columns (or a reference under copy-on-write) |
| L464 | S5 | **Perf (library).** Offset scans are Python loops that copy and sum the whole series per candidate and append rows with `.loc[len(df)]`. `MeasurementOffsetFromReplicate`, 10 years, 2,000 candidates: 4.6 s, vectorised 0.003 s with the same offset. `WindDirOffset` 10 years: 2.9 s, about 100x with `np.roll` of the yearly histogram (1-degree bins only). Ties between equal sums go to an unstable sort. Gain: 4.6 s -> ms. Effort: S. Measured by A (inline), not re-run. A | `preprocessing/corrections/offsetcorrection.py:96-127`, `:708-728` | [ ] Fix: all candidates at once from sorted differences and a cumsum; build the result frame once; stable tie rule |
| L465 | S5 | **Perf (library).** `percentiles101` makes 101 `quantile` calls and 101 `.loc` setitems: 0.111 s on 175k values, one vectorised `quantile(np.arange(101)/100)` 0.006 s with identical values. Gain: about 18x. Effort: S. [reproduced] C | `analysis/quantiles.py:29-34` | [ ] Fix: one vectorised call, drop the extra sorted copy |
| L466 | S5 | **Engineering**, dead code. `approximate_entropy` is O(N^2) pure Python (n=500: 0.38 s, about 7 min for a year of half-hours) and has no caller in diive, tests, examples or docs. [reproduced] C | `core/dfun/stats.py:285` | [ ] Fix: remove (or vectorise if wanted) |
| L467 | S5 | **Engineering.** Every EddyPro FLUXNET load prints a pandas PerformanceWarning ("highly fragmented"): the timestamp string is built in a temporary column of the wide frame, and `drop()` copies the frame once per timestamp column. [reproduced] A | `core/io/filereader.py:677-681` | [ ] Fix: build the timestamp string from Series, parse it, drop all timestamp columns once |
| L468 | S3 | Follow-up of L439. Tests that use neighbouring records (`zScoreIncrements`, `Hampel`, `LocalSD`, `zScoreRolling`) say nothing when the records mix time resolutions in direct use. `FlagBase` puts them on one grid at the finest resolution, so a coarser record has no neighbours there. 200 x 30MIN then 600 x 10MIN: `zScoreIncrements` leaves 199 records untested and a +80 spike in the 30MIN part keeps flag 0. `StepwiseOutlierDetection` is affected too (it regularises first). `StepwiseMeteoScreeningDb` is not (`_run_per_period`). The suspected L439 follow-up, increments across removed timestamps, does not occur: `FlagBase` turns a removed timestamp into a NaN row first (flags identical to NaN rows). [reproduced] A | `core/base/flagbase.py:94-153` | [x] fixed in bbdda7a6. Warning, no change of results: classes with `uses_neighbours = True` run `detect_freq_groups` on the records with a value and warn when there is more than one resolution. No warning on the 37 bundled columns, flags bitwise unchanged (NEE, LE, Rg, `repeat=True`/`False`, stepwise). Tests: `TestMixedResolutionWarning` (`test_neighbour_tests_warn_on_mixed_resolutions`, `test_no_warning_for_one_resolution_with_gaps`, `test_global_test_does_not_warn`, `test_stepwise_warns_on_regularised_mixed_data`) |
| L469 | S3 | Footprint review 2026-12-01 (reviewers A method, B library, C GUI). `ffp_climatology` counts records with a non-finite `ustar`, `sigmav` or `umean` as valid: `_check_inputs` tests NaN and `<= 0.1`, not inf. `ustar = inf` (umean path) gives `umean / ustar * K = 0`, xstar inf and `f_ci = 0/0`, so the NaN lands in every upwind cell: N=10, `ustar[0] = inf`: n=10, 20,936 of 40,401 cells NaN, all 8 contours None, no warning. `sigmav = inf` or `umean = inf` add zeros and dilute the mean by 1/n (field sum -10 %). `ffp_footprint` raises "All-NaN slice encountered" (ustar inf) and "arange: cannot compute length" (umean inf) instead of a clear ValueError. `h = inf` and `ol = +-inf` are fine. [reproduced] B | `flux/lowres/footprint.py:511-546` `_check_inputs`, `core/funcs/ffp_kernel.py:61-75` | [x] fixed in 9a853178. `_check_inputs` rejects an infinite `zm`, `z0`, `umean`, `sigmav` or `ustar` (record skipped, `ValueError` "must be finite" in `ffp_footprint`). An infinite `h` or `ol` stays valid. Listed in the module docstring. Test: `TestReviewFixes.test_non_finite_inputs` |
| L470 | S3 | GUI only. Footprint tab: switching to Single record does not clear `self._plot`, so the climatology plot stays current until the single result lands. A display toggle or resize in that window draws the climatology map, hero and status in single mode. If the running climatology fails meanwhile, `_on_clim_failed` sets `_clim = None` and the next toggle raises `TypeError: 'NoneType' object does not support item assignment` in `_render_climatology` (`self._clim["plot"] = plot`), swallowed by Qt. Repro: nx 3000, climatology result, all-NaN L column, Calculate, switch to Single record, let the climatology fail, toggle Range rings. [reproduced] C | `gui/tabs/footprint.py:552-565` `_on_mode_changed`, `:795-799`, `:817-820` | [x] fixed in c5c9e152. `_on_mode_changed` sets `_plot = None` in the single branch, and `_render_climatology` returns when `_clim` is None. Test: `test_footprint_tab_review_fixes` |
| L471 | S3 | GUI only. Footprint tab: "Add BLH to dataset" stays enabled after another dataset is loaded. `on_data_loaded` never disables it, so a click emits the BLH of the old data: CH-AWS 2021-07 estimate, then the EddyPro full-output file (2024) loaded: the button is enabled, the series has 0 timestamps in common with the data, and `MainWindow._add_features` (`assign`) adds an all-NaN BLH column with full provenance. The status says "Settings changed", not that the data changed. [reproduced] C | `gui/tabs/footprint.py:801-806`, `:610-648` `on_data_loaded`, `:856-874` `_add_h` | [x] fixed in c5c9e152. A data push with other records (index not equal) drops `_clim["h"]`, disables the button and says "The data changed". A new column on the same records (e.g. after Add BLH) keeps it. Test: `test_footprint_tab_review_fixes` |
| L472 | S4 | FFP crosswind spread jumps at abs(L) = 5000 m. `scale_const` sets `ol = -1E6` for abs(L) > 5000 (OLN), so p_s1 becomes 1.0 where the paper's formula (p. 3699, after Eq. 13, continuous in L) gives 0.55 (stable) or 0.80 (unstable). zm 20, h 1500, sigmav 0.6, u* 0.4, z0 0.15: 80 % contour half-width 129.0 m at L = 4999, 71.3 m at L = 5001 (88.8 -> 71.3 m for -4999 -> -5001), reach unchanged. CH-AWS July: 4 of 1487 records with abs(L) > 5000. The reference v1.42 has the same code (`calc_footprint_FFP.py:188-195`, `_climatology.py:319-326`), so the port is faithful. [reproduced] A | `core/funcs/ffp_kernel.py:38-46` `scale_const` | [-] won't fix, documented. Kept for parity with v1.42: the harness covers it (ol -5000.1, 6000, +-1e5), and only 4 of 1487 CH-AWS records lie there. The module docstring ("Kept as in the reference") states the jump with the numbers. No behaviour change, no test |
| L473 | S4 | FFP climatology with `domain` and a `dx` that does not divide the domain: `nx = int(width / dx)`, the grid comes from `linspace(xmin, xmax, nx + 1)`, but `_contour_levels` integrates with the given `dx`. Domain +-300, dx 7: nx 85, actual spacing 7.0588 m, cumulative too low by 1.69 %, so each contour holds about 1.7 % more than r. Same class as L436, reference behaviour (v1.42 has the same lines), not listed in the module docstring. [reproduced] A | `flux/lowres/footprint.py:601-603` `_resolve_domain` | [x] fixed in 9a853178, a listed deviation like L436. `_grid_spacing`: a `dx`/`dy` that does not divide the domain (given or default) gives the contour levels the spacing `(xmax - xmin) / nx`. A `dx` that divides keeps the given value, so every harness case is unchanged. Test: `test_dx_that_does_not_divide_the_domain` (equal to `nx=85`) |
| L474 | S4 | `ffp_footprint` raises other errors than the documented ValueError: `zm == h` -> `ZeroDivisionError` (the check is `zm > h`), `rs=[]` -> "zero-size array to reduction operation maximum", `rs=[nan, 0.5]` -> "All-NaN slice". `rs=[-0.1, 0.5]` and `rs=[0]` pass silently and give `fr=[None, ...]`. In `ffp_climatology` a record with `zm == h` is valid with a zero footprint and dilutes the mean (1 of 10 records: field max / 1.111). [reproduced] B | `flux/lowres/footprint.py:529`, `:549-565` `_normalize_rs`, `:204-210` | [x] fixed in 9a853178. `zm >= h` is invalid (`ValueError` in `ffp_footprint`, record skipped in the climatology), `_normalize_rs` raises for an empty list and NaN or non-positive values. Listed in the module docstring. Test: `test_zm_equal_h_and_invalid_rs` |
| L475 | S4 | `FootprintPlot.plot` raises "Invalid vmin or vmax" when the field has no positive cell (`LogNorm(0, 0)`). `ffp_climatology` returns such a field with only the contour warning: domain [100, 600, 100, 600] with wind from SW (tower outside the domain), or domain +-5 m with zm 20 (footprint starts farther out): n=10, max 0.0. Also `ffp_footprint(sigmav=inf)` (see L469). [reproduced] B | `core/plotting/footprint.py:341-345`, `flux/lowres/footprint.py:414-429` | [x] fixed in 9a853178. `ffp_climatology` warns "zero in every cell", `FootprintPlot.__init__` raises a `ValueError` with the likely cause (the GUI shows it as message, the single-mode worker now builds the plot inside its `try`). Tests: `test_zero_climatology_warns`, `test_field_without_positive_value` |
| L476 | S4 | Codegen writes values with `!r` and imports numpy only for the variance case, so numpy scalars give scripts that fail: `ffp_footprint_to_code(np.float64(20.), ...)` -> `zm=np.float64(20.0),` -> NameError `np`. Same for `nx=np.int64`, `source_area`, `z0`, `lat` in `site = dict(...)`, and `ol=float('inf')` -> `ol=inf,` (NameError). `ffp_footprint_to_code(rs=0.5)` raises TypeError though `ffp_footprint` takes a scalar `rs`. The GUI passes Python floats and is not affected. All Python-float cases ran bitwise equal to the direct call. [reproduced] B | `flux/lowres/codegen.py:129-150`, `:164`, `:271`, `:303-309` | [x] fixed in c5c9e152. `_num` writes numbers with `float()` and rejects non-finite ones, except `h` and `ol` (`float('inf')`). `nx`/`n_jobs` with `int()`, a whole `utc_offset` as int, `_rs_arg` takes a single `rs`. Test: `test_numpy_scalars_and_scalar_rs` |
| L477 | S4 | `boundary_layer_height` grows every record by the median time step of the index, not its own step. Not in the docstring, which says the result does not depend on the time step and missing timestamps add no growth. 30-min data with every 3rd record dropped (steps 60/30, median 60 min): each 30-min record grows 60 min, BLH at 12:15 1154 m instead of 993 m (+16 %), maximum 1527 m instead of 1337 m. Read checked: `dt = pd.Series(index).diff().median()`. [reproduced] B | `flux/lowres/boundarylayer.py:361`, `:388-389` | [x] fixed in 634c1008. Other than proposed: each record grows over the smallest step of the index (the resolution of regular data with missing timestamps). The distance to the previous record, or to the nearer neighbour, would let a record between two gaps grow over the gap. Mixed resolutions are not supported (docstring). Regular data unchanged. Test: `test_record_grows_over_the_time_step_of_the_data` |
| L478 | S4 | **Design**, BLH start height. Records with L < 0 outside the daily growth (mostly night) get Eq. B2 = 0.3 u*/abs(f): CH-AWS July neutral mean 505 m, max 1110 m (stable mean 167 m). The growth starts from that height: 9 of 31 days start from a B2 record (L -15 to -190 m), mean start 415 m against 165 m from a B1 record (2021-07-01: 543 m). The paper gives B2 for near-neutral conditions only and nothing for L < 0 at night, so it is a documented choice. Small effect at CH-AWS (h enters via 1 - zm/h, zm 1.03 m), larger at tall towers. Also: L = -inf inside the growth gets NaN (`grow_ok` needs a finite L) instead of keeping the height. [reproduced] A | `flux/lowres/boundarylayer.py:357`, `:375`, `:346` | [x] fixed in 634c1008. Option closest to Appendix B: the paper starts the growth "at sunrise (before the surface heat flux first becomes positive)" from a height diagnosed with B1 to B4. A record with L < 0 already has a positive heat flux, so the growth starts from the last stable (B1, L > 0) height, which includes the neutral limit B2 for large L. Without one, B2 of the first record (as before). L = -inf inside the growth keeps the height (method convective). CH-AWS July 2021: BLH changed in 251 of 1488 records (all daytime, max 461 m), daytime climatology 07-05 to 07-20 at most 0.05 % of its maximum. Tests: `test_growth_starts_from_last_stable_height`, `test_neutral_record_within_growth_keeps_height` |
| L479 | S4 | GUI only. Footprint tab: changes made during a climatology run are not flagged. `_mark_clim_stale` returns while the runner is busy and `_on_clim_done` does not compare. Calculate, then change Use to "Stable (L > 0)" and the start date during the run: the result for all records and the old dates lands with the normal text, no "Settings changed". [reproduced] C | `gui/tabs/footprint.py:605-608`, `:801-810` | [x] fixed in c5c9e152. `_clim_changed` compares the controls with `req` of the shown result. `_on_clim_done` then says "Settings changed during the calculation". `_mark_clim_stale` uses it too, so a debounced single-mode request after Calculate no longer flags an unchanged result, and an undone change shows the summary again. Test: `test_footprint_tab_review_fixes` |
| L480 | S4 | **Perf (GUI).** Footprint tab: switching to climatology mode with a result draws the figure 3 times and blocks about 1 s. `_on_mode_changed` shows the variable list and calls `_rehighlight` in the same call, so the figure is drawn at the old canvas width (1164 px), then again after the canvas shrinks to 910 px (paint with a layout re-solve), then after the `MplCanvas` relayout. 7 `draw_event`s. Other GUI-thread times (3 days, 400/1000 cells): highlight 0.36-0.40 s, label toggle 0.28-0.48 s, mode switch 1.0-1.2 s. Not covered by L455. Measured by C, read checked | `gui/tabs/footprint.py:552-558`, `:846-853` | [x] fixed in c5c9e152. The switch sets hero and status at once (the status line may wrap to more lines) and renders the map on a 0-ms timer after the layout. Switch to climatology mode (3 days, 200 cells): 1 draw at the final size, 0.0 s on the GUI thread (was 7 draw events, the first at 1164 px, 0.78 s). Test: `test_footprint_tab_review_fixes` |
| L481 | S5 | Footprint module docstring: deviations from v1.42 incomplete or wrong. (a) It says the reference "stops with an exception" for NaN input. It does not, mostly: NaN h or wind_dir gives a zero footprint that still counts in n, NaN ustar or sigmav gives 20,430 NaN cells, a NaN ol reuses the previous record's psi_f and scale constant. Only a NaN ol in the first record raises (UnboundLocalError). (b) `smooth_data=False`/`0` turns smoothing off. The reference smooths unless `None` (`_climatology.py:356`, `is not None`). (c) A tuple or array `domain` and a numpy-int `nx` are used. The reference ignores both silently (`isinstance(domain, list)`, `isinstance(nx, int)`, line 170/173): domain (-300, 300, -300, 300) dx 3 -> reference +-1000 m. (d) `ffp_footprint` with both z0 and umean uses z0 and its checks. The reference skips the z0 checks. (e) A rotated footprint with an edge contour crashes the reference (TypeError on None), diive skips it. (f) Paper Eq. 27 gives 20 z0 < zm < 0.8 h, the code (as v1.42) 12.5 z0 and zm <= h. (g) Docstring "A single value above 90 % becomes 90 %": `rs=150` is dropped with a warning, only (0.9, 1] and (90, 100] are clamped. All diive behaviours are the better ones, only the text is off. [reproduced] A, B | `flux/lowres/footprint.py:30-51`, `:154-157` | [x] fixed in 9a853178. Module docstring: (a) rewritten with the reference's behaviour for NaN input, (b) to (e) listed, (f) under "Kept as in the reference", (g) `rs` in `ffp_footprint` corrected. The deviations of L469, L473, L474 and L482 are listed too. Docs only |
| L482 | S5 | `ffp_climatology` grid arguments: a float `nx`/`ny` (`500.0` from arithmetic) is ignored silently and the default 1001 x 1001 grid is used (`numbers.Integral`, reference parity). `nx=0`/`dx=0` -> ZeroDivisionError, negative -> numpy "must be non-negative", `dx=5000` on 2 km -> contourpy TypeError, a NaN in `domain` -> "All-NaN slice", a reversed domain is accepted with negative dx and all contours None without a message. [reproduced] B | `flux/lowres/footprint.py:577-619` `_resolve_domain` | [x] fixed in 9a853178. `_cell_count` takes whole floats, `_cell_size`, the domain checks and `nx >= 1` raise `ValueError`, listed in `Raises` and the module docstring. Test: `test_grid_arguments` |
| L483 | S5 | `ffp_climatology(n_jobs=)`: `-2` (joblib: all cores but one) and `0` run on one worker silently (-2: 10.6 s, serial 9.9 s). `-1` uses all 24 cores and was slower than 7 (4.3 s vs 2.8 s, 1374 records, 401 x 401). Results bitwise equal for all values. [reproduced] B | `flux/lowres/footprint.py:394-398` | [x] fixed in 9a853178. Negative `n_jobs` as in joblib (`cpu_count + 1 + n_jobs`), 0 raises, at most one worker per block of cells. Results unchanged. Test: `test_n_jobs`. The left-open point was re-measured on 2026-12-01 and is won't fix: with a new worker pool, 7 workers and -1 (24) took the same time on 401 x 401 cells (1.5-1.6 s), and on 1001 x 1001 cells with 4000 records -1 was faster (14.4 s vs 20.6 s). With a reused pool -1 was the fastest (0.7-0.8 s vs 1.2 s). The earlier 4.3 s vs 2.8 s most likely compared a new pool with a reused one. Default stays -1. |
| L484 | S5 | `FootprintPlot` smaller points. Repeated `plot(ax=same_ax)` adds a full layer each time (legend entries, labels, a new colour bar, map 0.721 -> 0.58 of the figure width after 4 calls). An `extent` far from the tower makes `_draw_rings` draw thousands of rings: `extent=(1e5, 1e5+100, 1e5, 1e5+100)` 23 s. A zero-span or reversed `extent` -> "cannot convert float NaN to integer" (`_nice_step(0)`). [reproduced] B | `core/plotting/footprint.py:544-551` `_draw_rings` | [x] fixed in 9a853178. `_draw_rings` starts at the first ring that reaches the extent, `plot()` checks `extent` (`ValueError`), and the docstring says that a second `plot()` on the same axes adds a layer. Far extent: at most 10 rings. Test: `test_extent` |
| L485 | S5 | `ffp_input_columns` falls back to case-insensitive matching, so short names collide: a lowercase `h` column (the usual BLH symbol) is picked as `heat_flux`, `l` as `ol`, `ws` as `umean`. `h` is not recognised as BLH (only `BLH`). Also used for the GUI auto-picks. [reproduced] B | `flux/lowres/footprint.py:479-486` | [x] fixed in 9a853178. Case-insensitive matching only for names longer than 2 characters. A lowercase `h` is still not taken as BLH (ambiguous, only `BLH`). Test: `test_input_columns_short_names` |
| L486 | S5 | GUI only. Footprint tab smaller points. (a) Single mode: ticking and then unticking "Estimate h" leaves the estimate in the h box (written with signals blocked, never restored): h 800, L 80, tick, untick -> h 198, also saved in the project. (b) The single-mode latitude spin starts at 47.0 and ignores the Project site settings (47.42 configured). (c) `restore_state` ignores the return of `restore_controls`, so missing saved columns fall to "(none)" silently (other tabs use `unrestored_message`). (d) Data without a DatetimeIndex: the date edits keep the old dates and stay enabled, the run uses all records and Copy Python leaves the dates out. (a), (c) read checked, all [reproduced] C | `gui/tabs/footprint.py:947-956`, `:316`, `:904-921`, `:633-646`, `:705-708` | [x] fixed in c5c9e152. (a) The entered h is kept in `_h_entered` and comes back on untick or L < 0 (unless the box was changed), and the project saves it instead of the estimate. (b) `_show_site` sets the latitude from `site.manager`. (c) `restore_state` shows `unrestored_message`. (d) The date edits are disabled without a DatetimeIndex. Test: `test_footprint_tab_review_fixes` |
| L487 | S5 | `ffp_climatology` says only "No valid footprint was calculated." when every record is rejected, also for a single shared cause (zm <= 12.5 z0, zm > h, all-NaN L). Single mode names the roughness-sublayer rule and `rslayer`. Mostly library, shown by the GUI climatology mode. [reproduced] C | `flux/lowres/footprint.py:368-386` | [x] fixed in 9a853178. `ffp_climatology` counts the reasons and names the most common one in the error and in the warning about skipped records. Test: `test_all_records_rejected_names_the_reason` |
| L488 | S5 | **Engineering**, GUI/library separation. The footprint tab's `_compute_clim_payload` holds the climatology workflow itself (date slice, BLH estimate before the record filter, potrad day/night and L-sign filters, square root of the variance, constant-h expansion), and `ffp_climatology_to_code` / `FFP_RECORD_FILTERS` write the same steps a second time. Only the docstrings tie them together (the snippet reproduces the tab bitwise today). `_DOMAIN_PER_ZM = 100` (domain size rule) is also domain knowledge in the GUI. Read only. C | `gui/tabs/footprint.py:733-793`, `:101`, `flux/lowres/codegen.py` | [x] fixed in c5c9e152. `ffp_climatology_from_data` with `FFPDataClimatology`, `FFP_RECORDS` and `FFP_DOMAIN_PER_ZM` in `footprint.py`, exported in `dv.flux`. The tab's `_compute_clim_payload` calls it with its request, the snippet emits one call of it (`FFP_RECORD_FILTERS` removed, no numpy import). CH-AWS EddyPro example, 5 configurations (h estimated day and night, constant with stable records and variance, column with crop, column with unstable records and `rslayer`): field, n, contours and BLH bitwise equal to the old tab and the old snippet. Tests: `test_climatology_from_data`, `test_climatology_code_gives_the_same_climatology`, `test_footprint_tab_climatology` |
| L489 | S3 | Windows app only. joblib/loky process workers fail in the frozen exe. loky starts its resource tracker as `diive-gui.exe -B -S -I -c "from joblib.externals.loky.backend.resource_tracker import main..."`, which PyInstaller's `freeze_support()` does not divert, so it opens a second full GUI window. Workers start as `--multiprocessing-fork <handle>` without `key=value`, so PyInstaller's `freeze_support()` raises `ValueError: not enough values to unpack`, one "Unhandled exception in script" dialog per worker, and the run ends with `TerminatedWorkerError`. Hits the footprint climatology by default ("All cores", 100 or more records) and u\* detection with `n_jobs` > 1 (flux chain L3.3 and the u\* tab, default 1). [reproduced] on the built 0.93.0 exe and a frozen console probe | `packaging/launch_diive_gui.py`, `flux/lowres/footprint.py:461`, `flux/lowres/ustar_detection.py:296`, `flux/lowres/ustar_bootstrap.py:332` | [x] fixed, uncommitted. When frozen, the entry script runs both loky forms itself before `freeze_support()` (worker via loky's `popen_loky_win32.main` with `parent_pid=os.getppid()`, tracker via `exec`). The worker also gets `os.devnull` as stdout/stderr, because the windowed exe has none and loky's `faulthandler.enable()` then fails. Frozen probe: climatology with `n_jobs=-1` equals the source run with `n_jobs=1`, no helper process left after exit |
| L490 | S3 | GUI only. At 125 %, 150 % or 175 % display scaling the hover tooltip leaves thin white lines and pixels moved by one pixel on all plots, for example on the Overview. Each move puts them in a different position. The Agg buffer stays correct. matplotlib's `FigureCanvasQTAgg.paintEvent` converts the repaint area to the buffer with `rect * dpr`. At a fractional scale the edges are between device pixels, so the buffer copy is too short and Qt draws it half a pixel off. The erase before the copy then shows as white. A full repaint hides the error, the hover blit (a partial repaint) shows it. [reproduced] offscreen with `QT_SCALE_FACTOR` 1.25, 1.5 and 1.75: 11,000 to 16,000 changed pixels after 40 hover moves. None at 1 and 2 | `gui/widgets/mpl_canvas.py` (`_ResizeDeferringCanvas.paintEvent`), `gui/widgets/hover.py` | [x] fixed, uncommitted. At a fractional scale `_paint_on_device_pixels` extends the repaint area to whole device pixels, copies that part of the Agg buffer and draws it exactly on those pixels. At an integer scale matplotlib's own `paintEvent` runs as before. No changed pixel after hover at 1, 1.25, 1.5, 1.75, 2 and 2.5. Test: `test_hover_leaves_no_trace_at_fractional_display_scaling` |
| L491 | S3 | **License.** diive ports code from ONEFlux (BSD-3-Clause-LBNL), the FFP of Kljun et al. (ISC-style), SFMT (BSD-3-Clause), liblbfgs and the Microsoft UCRT `qsort` (both MIT). These licenses require the copyright notice and license text in every copy, source and binary. diive had none of them (no match for 'Lawrence Berkeley' or 'Permission to use, copy, modify'). The GPL (>= 2) ports (REddyProc, mlegp, R, bigleaf) are compatible with GPL-3.0 but also need their copyright notices. The UCRT `qsort` source is MIT since Microsoft released it in the NuGet package Microsoft.Windows.SDK.CRTSource. | `NOTICE.md`, the ported modules (`flux/lowres/`, `flux/partitioning/`, `gapfilling/`, `variables/`, `core/funcs/ffp_kernel.py`), `packaging/diive_gui.spec` | [x] fixed, uncommitted. `NOTICE.md` (picked up by hatchling as a license file, so it is in the sdist and the wheel) has a table of sources and the license texts. Each ported module names its sources in a comment below the module docstring. The spec copies `LICENSE` and `NOTICE.md` into the app. Bundled packages (checked on the build TOC of 2026-12-01): 118 distributions, only 19 with license files in the app, among the missing PySide6/Shiboken6 (LGPL-3, their wheels carry only `LicenseRef-Qt-Commercial.txt`), xgboost (Apache-2.0, no license file in the wheel), pandas, scipy and joblib. Python's `LICENSE.txt` was also missing. Fixed in the spec: after `Analysis` it copies the license files of every distribution of the build into `licenses/<distribution>/`, adds Python's `LICENSE.txt`, and takes the texts in `packaging/licenses/` (LGPL-3.0 with a Qt notice, Apache-2.0) where a wheel has none. It prints every distribution still without a text. Sphinx, sphinx-gallery, sphinxcontrib and alabaster are now excluded: only `matplotlib.sphinxext` imported them. Still in the app and not needed at runtime: ipykernel, debugpy, coverage (they have license texts, so this is only a size item) |

Dropped:

- B8 (MDS block-wise numpy pass, estimated 3-5x). The parity half holds: in a prototype of one meteo pass (`edge='trim'`, plain mean, 15,036 gaps), `np.add.accumulate(np.where(mask, v, 0.0), axis=1)[:, -1]` gave fill, SD and count bitwise equal to the per-gap loop. The speed-up does not: 0.60 s -> 0.55 s (1.1x) for chunk sizes 256-4096. The per-gap cost (~40 us) is array work over the ~670-record window, not Python overhead, and the block form cannot filter non-gap records before the driver tests. The symmetric mean of `mode='diive'` and the `'clip'` path use `np.mean` (pairwise), which a padded layout does not reproduce bit for bit. A's "no cheap win without parity risk" stands.
- C13 for WindRose: guarded by `own_fig` since L127 (TreeRing part kept as L460).
- B5's "the packages import each other, works only by import order": both import orders work (`flux.partitioning` first, `levels.level41` first). The import-time part is kept in L456.
- A14's "R2 conversion only if all scores negative": with neg-MSE scoring always, the check is redundant, not wrong (kept as a note in L459).

Checked and found sound (summary): FFP `_upwind_slices` (at most 2 slices, wrap at north), block order keeping the reference summation, `n_jobs` independence, finite results over wide input ranges, codegen reproducing the tab bitwise. Wet-night flags, rename, year skip and monthly alignment. NegativeNights night labelling, sqrt(pi/2) SE factor, systematic term, `tested` rule and empty-plot path. Storage `_bridge_invalid` keeps the sum. `_gpp_vpd` diive mode changes only the 0/0 cells. VM97 vectorisation gives the same values. Blocked-CV tree selection and the shared test records. PartitioningNEE option checks. LatestRunner/WorkerRunner sequencing, ProcessLatestRunner shutdown. MainWindow writers rebind (pinned tabs stay frozen). No tab leaks over 58 menu tabs. The ML tab keeps picks across pushes. `resample_series_to_freq` middle-timestamp handling, GapFinder, GridAggregator labels, Histogram 'uniques' edges, `keep_daterange`. Every `FluxConfig` field is used in `run_chain`. Speed measured without a cheap parity-safe win: MDS 4 years 3.4 s ('oneflux') and 6.4-7.8 s ('diive'), PAS20 4 years 4.2 s. Tests run by A: test_footprint, test_plotting_footprint, test_qaqc, test_long_gaps, test_wetnight_gapfilling, test_tree_selection, 100 passed.

# Round 23: flux chain CLI work (2026-12-22)

Found while the FluxIT limits were added to Level 3.1 and Level 3.2 (side session, not a review).

| ID | Tier | Finding | Where | Status |
|---|---|---|---|---|
| L492 | S2 | The level store does not save the new Level 3.1 settings `screen_storage_outliers` and `storage_interpolation_limit`. After a load, the run record and the run viewer show the storage outlier screen as off, also when the run used it. [reproduced]: a run with the screen on and a 1 h limit loads as off with 2 h, without the removed and interpolated timestamps | `flux/postprocessingchain/levelstore.py`, `levels/level31.py` | [x] fixed in `04c55d19`. The store saves both settings and the three timestamp lists. A folder saved before the fix still loads, with the screen shown as off: save Level 3.1 again. Test: `test_storage_outlier_screen_settings` |

Found in the full-year trial of the site file workflow (CH-LAE 2024, LI-7200, FC and LE, preset `diive`).

| ID | Tier | Finding | Where | Status |
|---|---|---|---|---|
| L493 | S2 | The preset partitions every flux of a site file, also LE. `[flux.LE]` with `preset = "diive"` runs the nighttime method on LE and writes `GPP_NT_DV_CUT_NONE` and `RECO_NT_DV_CUT_NONE` (all empty at CH-LAE 2024) into `data.parquet`. The summary reports "Annual GPP (MJ m-2)", and `diive fluxchain check` lists the partitioning for LE without a note. No check of the flux column in `prepare_chain` or `level42.py`. [reproduced] | `flux/postprocessingchain/run_chain.py` `_partition_flags`, `levels/level42.py` | [x] fixed in 4240d9d7. `preset_fields` leaves the `partition_*` fields out for a flux that is not CO2 (`is_co2_flux`). A setting of the user for such a flux raises a `ValueError` in `prepare_chain` and in the L4.2 functions. `run --level L4.2` runs the CO2 flux and keeps the others. Test: `test_chain_flux_settings.py::TestPartitioningOnlyCO2` |
| L494 | S3 | **Perf.** `gapfill_rf = true` in a site file is not usable for a full year. `run_chain` passes no `shap_max_rows` and no `max_depth` to `run_level41_rf`, so SHAP explains all rows with fully grown trees. The run was stopped after more than 10 minutes in L4.1 (XGBoost: 19 s for FC and LE). One scenario took 75 s with 200 SHAP rows and 137 s with 400, about 0.3 s per row. The CH-LAE notebooks use `max_depth=15` and `shap_max_rows=5000`. `FluxConfig` has no field for these settings | `flux/postprocessingchain/run_chain.py` L4.1, `core/ml/common.py` SHAP | [x] fixed in b25e9210. `run_chain` passes `max_depth=15` and `shap_max_rows=500` (`_RF_SETTINGS`), no `FluxConfig` field. CH-LAE 2024, CUT_50, 300 SHAP rows, same test gaps: RMSE 6.10 (depth 15), 6.12 (depth 20), 6.12 (no limit), NEE 284, 288, 302 gC m-2. With depth 15, NEE is 279, 274 and 279 for 500, 1000 and 2000 SHAP rows. Level 4.1 with random forest and XGBoost, 3 scenarios, takes 6 min with 500 rows (10 min with 1000), with other work on the computer. SHAP runs on one core. Test: `TestRandomForestLimits` |
| L495 | S2 | **Design.** Level 3.2 of `run_chain` has one Hampel test on double differences. At CH-LAE 2024 it leaves records that are wrong for their time of day, and they move the annual NEE. With the same u* thresholds, the chain keeps 167 records (CUT_50, mean about +14 umol m-2 s-1) that the CH-LAE product removes, most of them with its second Hampel test (values per time of day, 13 days, 5.5 sigma). Annual NEE CUT_50 (XGBoost): 298 gC m-2 with one test, 40 with the second test, 56 with a third test (31 days, 7 sigma), product 55. MDS agrees (281 with one test, product 63). `FluxConfig` has no field for the time-of-day test. One site-year only. [reproduced] | `flux/postprocessingchain/run_chain.py` L3.2, `container.py` `FluxConfig` | [-] A time-of-day test (13 days, 5.5 sigma) changed the annual NEE with the product thresholds, CUT_16 / CUT_50 / CUT_84, to 12 / 46 / 167 gC m-2 (product 22 / 55 / 126, made with the same filter, so no independent proof). Removed again on 2026-12-22 in 6165239e: no custom test on the flux. Approaches of Vitale et al. (2020) and FluxIT are for later (TODO 11.5) |
| L496 | S2 | The storage outlier screen of Level 3.1 ran by default also for LE and H and removed mostly real values. EddyPro data of CH-LAE (2016-2024), CH-DAV (2016-2019), CH-HON (2025), CH-OE2 (2021-2023) and CH-CHA (2005-2024), SSITC 0 and 1, screen per year: the interquartile range test removes 2 to 12 % of the SLE values (June to August 5 to 16 %) and 1 to 3 % of the SH values. Compared with a second sensor at the same height (confirmed: same sign, at least half of the size). SLE at CH-LAE, raw gas analyser: 94 % of the removed values confirmed, also 94 % of the kept values of the same size, 83 to 97 % per year. SLE at CH-DAV, two meteo sensors: 95 and 98 % (kept 94 and 100 %). At CH-LAE, 99 % of the 145 SLE values beyond 100 W m-2 are confirmed. SH at CH-DAV, two meteo sensors: 64 and 65 % (kept 97 and 95 %), and 0 to 14 % of the values beyond 100 W m-2, so about a third of the removed SH values are wrong there. SH at CH-LAE, sonic temperature only (weak check): 57 % (kept 33 %). The mean flux changes by less than 1 %, a changed LE half-hour at CH-LAE by 43 W m-2 (median). FluxIT and RFlux screen only SC. [reproduced] | `flux/lowres/storage_correction.py` `STORAGE_LIMITS`, `levels/level31.py` | [x] fixed in 660a0789. `screen_storage_outliers=None` (new default) screens only FC, `True` also LE and H. Test: `test_fluxit_limits.py` |

Found in the review of the CLI flowchart (CH-LAE 2024, preset `diive`).

| ID | Tier | Finding | Where | Status |
|---|---|---|---|---|
| L497 | S2 | A manual decision on a driver does not reach the columns calculated from it. `init_flux_data` converts the units of the roles before it applies the decisions, and `[input.derived]` columns are calculated even earlier. A decision that removes `VPD_F` (hPa) for 2 days gives 96 missing values in `VPD_F` and none in `VPD_F_kPa`, the column that gap-filling and partitioning read. No warning. [reproduced] | `flux/postprocessingchain/levels/_init.py`, `preprocessing/decisions.py` `DecisionLog.apply` | [x] fixed (52d8523d). `apply(linked=)` also changes the calculated columns, with the converted value for `set_value`. `init_flux_data(derived=)` gets the `[input.derived]` table. Test: `test_chain_flux_settings.py::TestDecisionsOnCalculatedColumns` |
| L498 | S3 | `diive fluxchain check` says "Ready to run" when the storage column (`SC_SINGLE`) is not in the input. The run stops at Level 3.1 with `KeyError: ['SC_SINGLE'] not in index`, after Level 2 is saved. The concentration columns of the storage screening are not checked either. [reproduced] | `flux/postprocessingchain/run_chain.py` `prepare_chain` | [x] fixed (e6d5dfc1). `_storage_column_misses` checks the three columns and names `set_storage_to_zero`. Test: `TestCheckedBeforeTheRun::test_storage_column` |
| L499 | S3 | `diive fluxchain check` says "Ready to run" for LE or H with a preset and without `ustar_thresholds = [0]`. The run detects thresholds and stops at Level 3.3, because an energy flux has no u\* filter. [reproduced] | `flux/postprocessingchain/run_chain.py` `prepare_chain` | [x] fixed (e6d5dfc1). `prepare_chain` reports it with the settings to use (`is_energy_flux`, also used in `level33.py`). Test: `TestCheckedBeforeTheRun::test_ustar_filter_of_energy_fluxes` |

Found by five reviewers who used the command line as different users (CH-AWS, CH-HON 2024-2025,
CH-LAE 2024). More of their points are in `TODO.md` 11.11.

| ID | Tier | Finding | Where | Status |
|---|---|---|---|---|
| L500 | S1 | A run from L3.2 (`--level L3.2`, `r` in `--step`) ignores a new, changed or deleted decision on the flux. The saved start has the old decisions, and `steps.json` stores the new ones as used. CH-AWS, FC removed for 4 days: NEE 21.99 instead of -18.51 gC m-2. [reproduced] | `flux/postprocessingchain/stepwise.py` `open_flux`, `reopen_flux` | [x] fixed (88846c63). The loaded levels get the decisions of the site file (`_with_decisions`), and `save_decisions` writes them to `init.json`. Test: `test_chain_safety.py::TestDecisionsFromLevel32` |
| L501 | S1 | A date such as `03.07.2021` in a decision is read as 7 March. `check` says "Ready to run". [reproduced] | `preprocessing/decisions.py` `_bounds` | [x] fixed (30ce6afc). Only `YYYY-MM-DD` with an optional time is valid. Test: `test_only_iso_dates` |
| L502 | S2 | `check` says "Ready to run" for gap-filling without radiation or VPD, for a flux without values, for swapped coordinates or a wrong UTC offset, for input files that overlap with other values, and for a wrong unit (GPP 134,487 gC m-2 with degC declared as K). [reproduced] | `flux/postprocessingchain/site.py` `plan_site`, `stepwise.py` | [x] fixed (88846c63). `data_problems` stops check and run for the first two (site file runs only, `run_chain` is as before). `WARNING` lines for the coordinates, the night radiation and the overlap. For the unit, `check` only shows the range of the values: the user owns the units. Test: `TestCheckFindsWrongInput` |
| L503 | S2 | The file readers remove records without a readable timestamp and do not say so. The CH-AWS example file has one (`dowemndfus`..., 2021-07-01 07:30). [reproduced] | `core/io/filereader.py` `DataFileReader._read` | [x] fixed (dbe57afd). Warning with the number of records, also in `messages_`. The data are as before |
| L504 | S1 | `run --out FOLDER` replaces `data.parquet` and other files in any folder, also the input file of the run. [reproduced] | `flux/postprocessingchain/site.py` `run_site` | [x] fixed (88846c63). `_check_outdir` stops before anything is read. It also stops for a result folder of another site and for a result file that is open in another program or read-only. Test: `TestUserFiles` |
| L505 | S1 | The "Continue with" hint after `--step` has no `--out` and no `--flux`. The command then replaced the saved levels of the default result folder. The messages of `check_saved` had the same gap. [reproduced] | `site.py` `run_site`, `stepwise.py` `check_saved` | [x] fixed (88846c63). `run_command` makes the command for all messages. `--step` into a folder with later levels gives a warning. Test: `test_step_hint` |
| L506 | S1 | `setup --force` empties a filled-in `decisions.toml`, and the error message recommends `--force`. [reproduced] | `flux/postprocessingchain/sitetemplate.py` | [x] fixed (a23b02fb). An existing `decisions.toml` always stays. Test: `test_setup_keeps_the_decisions` |
| L507 | S2 | A run that fails deletes the saved levels first. `summary`, `diff` and `export` then show the earlier results as if the run was finished. [reproduced] | `stepwise.py` `FluxRun.begin`, `site.py`, `cli.py` | [x] fixed (88846c63). The saved levels go only when the first level is finished. `unfinished.json` marks the folder until the results are written, and each command and the run viewer say so. The error gives the command to continue. Test: `TestUnfinishedRun` |
| L508 | S3 | One column in hPa cannot have both roles `vpd` and `vpd_f`: "the converted column is already in the data". The same for `ta` and `ta_f` in K. [reproduced] | `flux/postprocessingchain/roles.py` `add_role_columns` | [x] fixed (3cbdf1ee). One conversion for all roles of the column. Test: `test_one_column_for_two_roles` |
| L509 | S3 | A folder in place of the site file gives a traceback with "Permission denied". [reproduced] | `site.py` `read_site_file` | [x] fixed (88846c63). A message that names the site file to give. Test: `test_folder_as_site_file` |
| L510 | S3 | The spike test in the run record counts other removed records than the Hampel filter of Level 3.2 (CH-LAE 2024 FC: 378 and 339). It ran on the Level 3.1 series, which still has the records that the absolute limits and the manual removals take out first. [reproduced] | `flux/postprocessingchain/spiketest.py` `spike_test` | [x] fixed. The test leaves out the records that the earlier Level 3.2 tests removed. CH-LAE 2024: 339. Test: `test_same_records_as_level_32` |
| L511 | S3 | The methods text gives "25% of the records" as test records of the ML gap-filling. This is right only for the middle u\* scenario, from which the chain draws them for all scenarios (CH-LAE 2024: 25.0 % for `CUT_50`, 18.4 % for `CUT_16`). [reproduced] | `flux/postprocessingchain/record.py` `_sentences_ml` | [x] fixed. The text names the scenario, and the record has `test_scenario`. Test: `test_one_year_and_more_scenarios` |
| L512 | S4 | The methods text says "trained on the data of that year and its neighbouring years" also for input of one year. [reproduced] | `flux/postprocessingchain/record.py` `_sentences_ml` | [x] fixed. The record has `n_years`. Test: `test_one_year_and_more_scenarios` |
| L513 | S3 | The last EddyPro file of a year can hold the first records of the next year. They become a year of their own in the budget, the report, the u\* note of `check` and the partitioning warnings (CH-HON: 2 records in 2026, "2026: -0.11 *"). [reproduced with CH-AWS moved to December] | `flux/postprocessingchain/budget.py`, `record.py`, `site.py` | [x] fixed. `short_years` finds a first or last year with less than one day of records. `chain_budgets`, the record (scores, fit windows), the figure and the u\* note leave it out, and the results say so. The records stay in the data. The partitioning warnings name the year. Test: `test_run_reporting.py::TestShortYears` |
| L514 | S3 | `changes.txt` compares with the previous run, also if that run stopped earlier. After a changed setting, a run with `--until` and a full run, the setting was missing, and each value of L4.1 and L4.2 was new (53 lines). [reproduced] | `flux/postprocessingchain/site.py` `_write_results` | [x] fixed. `_compare_with` takes the last run in `history/` with all levels of this run. Without one, it leaves out the values of the levels that only one run has. Test: `TestChanges` |
| L515 | S2 | `data.csv` of an export stays in the result folder after a new run, so it has other numbers than `data.parquet`. `export --level` also wrote `data.csv`, and stopped if it was there. [reproduced] | `site.py`, `export.py` | [x] fixed. A run that writes results renames the CSV files of an export to `*_old.csv`. `export --level` writes only the level files. Test: `TestOldCsvFiles` |
| L516 | S3 | A decision on FC was also an input decision for LE. LE then ran from L2, and `--level L3.2` and `--step` with both fluxes stopped with "Settings of L2 changed". [reproduced] | `stepwise.py` `open_flux`, `reopen_flux`, `site.py` `plan_site`, `resultview.py` `check_site` | [x] fixed. `flux_decisions`: a decision on a flux with its own table applies only to that flux, except if another flux uses the column. The run viewer finds the same first level. Test: `TestDecisionsPerFlux` |
| L517 | S4 | The cumulative figure of the gap-filled flux has the title "Cumulative NEE_L3.1". [reproduced] | `reports.py` `plot_gapfilled_cumulative`, `container.py` `plot_cumulative_comparison` | [x] fixed. The title is "Cumulative gap-filled NEE" |
| L518 | S2 | One empty timestamp in a CSV file makes all records unreadable: pandas reads the column as float, so each timestamp ends with `.0`. [reproduced] | `core/io/filereader.py` `_parse_timestamp_index` | [x] fixed. Whole numbers are read as integers. Only the record without a timestamp is removed, with the warning of L503. Test: `TestEmptyTimestamp` |
