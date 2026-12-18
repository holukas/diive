# Parity and speed table: plan

Status 2026-12-02: plan only. Nothing below has been run for this plan. All numbers come from the
harness READMEs and result files in `F:\Sync\luhk_work\dev-data\diive-data\references\`
(short: `refs/`). The harnesses live outside the repo.

Goal: one public table per family that shows how closely each diive port matches its reference
code, and how long each side takes on the same input and the same machine. The table shows the
numbers whichever way they go.

## 1. Ports, harnesses and gaps

Agreement and times are as recorded. "Wall" = `time.perf_counter` or R `Sys.time`/`proc.time`
around the call, data loading outside, unless the row says otherwise. Effort: XS < 1 h, S = half a
day, M = one day, L = more.

| Port (diive) | Reference code and version | Harness | Agreement recorded | Timing recorded | What is missing | Test to run | Effort |
|---|---|---|---|---|---|---|---|
| `FluxMDS(mode='oneflux')` | ONEFlux 1.3.7-rc `gf_mds` 3.0.1, C, compiled with Rtools gcc 14.3 `-O3` | `refs/mds_parity_oneflux/` (`run_parity.py`) | Bitwise in 65 runs (CH-DAV 2016/2019 NEE, LE, CH-LAE 2017-2019 NEE, H, LE, five gap scenarios incl. hourly) | Yes, one run: `gf_mds.exe` wall time through `subprocess` (process start and file I/O included) 0.04-0.19 s, diive `FluxMDS.run()` 0.2-1.6 s | In-process time of the `gf_mds()` call (the harness already patches its copy of `main.c`, a `clock()` around the call fits there). Repeats. Idle machine. diive is about 5-10x slower here | `run_parity.py --all` with a `--reps` option and the C timer | S |
| `FluxMDS` with `swin_qc`/`ta_qc`/`vpd_qc` | ONEFlux 1.3.7-rc `nee_proc` call of `gf_mds` (`gf_mds_nee_proc.exe`) | same, scenario `qc_pipeline` | Bitwise (5 runs, CH-LAE NEE) | As row above | As row above | Included in the `--all` run | with row above |
| `FluxMDS(mode='reddyproc')` | REddyProc 1.3.4 `sMDSGapFill`, R 4.5.3 Windows | `refs/mds_parity_reddyproc/` | Max 1.7e-13 (R long-double mean), annual sums equal, 46 runs incl. `gap70` | Yes, one run, filling only: REddyProc 2.4-9.1 s per variable, FluxMDS 0.4-1.9 s. Unclear whether the diive time is of the `reddyproc` or the `oneflux` variant | Time `mode='reddyproc'` itself. Repeats. R times per variable include the R-side variable loop only, check that diive's scope is the same | `run_parity.py --site dav --year 2016 --scenario natural` and CH-LAE 2018, with repeats | S |
| `FluxMDS(mode='diive')` | No reference code. Vekuri et al. (2023) method. REddyProc's `Vekuri23` option differs (day at 10 not 20 W m-2, plain mean at night) | `refs/mds_vekuri_validation/` (accuracy, not parity) | Not a parity check | No | Not for this table. Mention as "method, no reference code" | none | none |
| `oneflux_long_gap_mask` | ONEFlux `site_data_product.get_indices_to_filter` (Python, 2025) | `tests/test_long_gaps.py` (in repo, reference copied verbatim), blocks also checked in `refs/ustar_parity/ref/` | Bitwise | No | Time is in milliseconds. List agreement only | none | XS |
| `NighttimePartitioningOneFlux` (`*_NT_OF`) | ONEFlux 1.3.7-rc `flux_partition`, Python on NumPy 1.26.4 / SciPy 1.17.1 | `refs/oneflux_parity/` | Bitwise in every record (RECO, GPP, RREF, E0), 36 runs at 10 sites incl. hourly | Yes: in-process wall, both sides, repeats (`--reps`), raw list in `diive_timings.json` / `oneflux_timings.json`, median in `bench_results.json`. CH-DAV 2016 0.07 vs 0.99 s, CH-LAE 2018 0.06 vs 0.84 s | Idle, sequential re-run (FLUXNET-site times came from 4 runs in parallel). Thread settings not recorded. diive runs NumPy 2, ONEFlux NumPy 1 (needed for parity, state it) | `run_parity.py --site dav` and `--site lae --year 2018`, default reps, once with 1 thread and once with default threads | S |
| `DaytimePartitioningOneFlux` (`*_DT_OF`) | ONEFlux 1.3.7-rc `flux_part_gl2010`, Python, NumPy 1.26.4 | same | Every fit bitwise. GPP/RECO max 6.4e-6 (float32 printed differently by the two CSV writers) | Yes, as row above. CH-DAV 2016 6.7 vs 28.5 s, CH-LAE 2018 5.8 vs 26.8 s. `bench_results.json` of an older run: 2.5 vs 12.0 s, so load moved the numbers | As row above. One hourly site (US-Ha1 2024) for hourly scope | Same runs plus `--site ha1 --year 2024` | with row above |
| `*_DT_OF` NEE uncertainty (`mds_gapfill_cascade(edge='clip')`) | ONEFlux 1.3.7-rc `uncert_via_gapFill` (Python) | `refs/oneflux_parity/` `diag_uncert_*.py` | Max diff < 1e-6 (CSV printing, not values) | No (inside the daytime time) | Nothing needed for the table, part of the daytime row | none | none |
| `partition_nee_daytime_oneflux_scenarios` (broken fits shared across u* scenarios, L211) | ONEFlux 1.3.7-rc `partitioning_dt` rerun loop | `refs/oneflux_parity/`, scenario `broken_window_multi` | Same ranges, same order, per-percentile agreement as daytime | One run: ONEFlux about 8 min (8 partitioning runs), diive about 3 min | Not a typical case. Agreement row only, no speed column | none | none |
| `NighttimePartitioningReddyProc` (`*_NT_RP`) | REddyProc 1.3.4 `sMRFluxPartition`, R 4.5.3 Windows | `refs/reddyproc_parity/` | Max 3.6e-15 (R's x87 `exp`), annual sums identical, CH-DAV, CH-LAE, 6 FLUXNET sites | Yes: raw, min, median, max per side in `results/*.json` (`timings_seconds`). CH-LAE 2018, 5 reps, idle: 0.69 vs 0.12 s | Little. One idle re-run on CH-DAV 2016 with the same flags | `run_parity.py --method nt --reps 5 --blas-threads 1` (CH-DAV 2016, CH-LAE 2018) | XS |
| `DaytimePartitioningReddyProc` (`*_DT_RP`) | REddyProc 1.3.4 `sGLFluxPartition` (`nBootUncertainty=0`), mlegp 3.1.9, R 4.5.3 Windows | same | Mostly < 1e-4, up to 0.02 in single half-hours (CH-DAV, CH-LAE). 3 of 12 FLUXNET site-years up to ~3 µmol m-2 s-1 in single half-hours, ~2 % annual RECO (L217, won't fix) | Yes, as row above. CH-LAE 2018, 5 reps: 9.1 vs 7.0 s. CH-DAV: 8.2 vs 3.3-3.7 s | As row above. Both sides are single-threaded (R reference BLAS, diive `threadpool_limits(1)`), say so | `run_parity.py --method dt --reps 5 --blas-threads 1` (same two site-years) | XS |
| `UstarMovingPointDetection` | ONEFlux 1.3.7-rc `ustar_mp`, C (Rtools gcc), patched build reads the drawn rows from a file | `refs/ustar_parity/mp/` | Bitwise in 21 cases (every class, season, annual and bootstrap value) | Yes, `perf_counter`: C 0.1-0.4 s per year with 100 draws (process start, file I/O and reading the draws file included), diive `detect()` 2 ms plus 0.01-0.12 s for 100 draws | Generated folders were deleted (`prep_data.py`, `build_c.py` again). C core time without start-up (clock in the patched build). Time the released build too, it draws itself. numba compile cost on the first call (cold) | `build_c.py`, `prep_data.py`, `run_parity.py` on CH-Dav 2022 and CH-LAE-L1 2019 with the timer | M |
| `UstarChangePointDetection` | ONEFlux 1.3.7-rc `ustar_cp`, compiled MATLAB, MATLAB Runtime R2018a, WSL2 Ubuntu 22.04 | `refs/ustar_parity/cp/` | Equal to the 8 printed digits in all 1000 values of 10 site-years, and 900 hourly values | Yes: `timing.txt` per run (`date +%s%N`, whole process), 8-11 s per successful site-year, about 4 s of it MATLAB Runtime start-up. diive in `run_parity.py` (`perf_counter`), about 0.96 s per year (`evaluation/`, single process) | Inputs deleted (`prep_data.py`). Start-up baseline from a gate-failing site-year, then "core ≈ total − start-up" marked as an estimate. Inputs on `/mnt/f` are slow: copy to the WSL home. Different OS layer (WSL2 vs Windows), state it | `prep_data.py`, `run_oneflux_cp.sh CH-LAE_2017 CH-LAE-L1_2019` plus one gate-failing year, `run_parity.py` | M |
| `UstarReddyProcDetection` | REddyProc 1.3.4 `sEstimateUstarScenarios` (200 samples), R 4.5.3 | `refs/ustar_parity/reddyproc/` | Bitwise at every stage incl. the 199 resamples, 4 cases | R side `proc.time` elapsed: 37-43 s per year. diive 0.21-0.24 s per year with numba compiled (README only, `run_parity.py` has no timer) | diive timer (cold and warm). R runs the bootstrap twice (official and replica), time the official call only. `work/` deleted (about 3 min to regenerate) | `run_parity.py` on `lae-2017` and `dav-2020-2024` | S |
| `UstarThresholdDetection(mode='oneflux')` pooling | ONEFlux pipeline (MP and CP pooled) | covered by the MP and CP rows, `refs/ustar_parity/evaluation/` (runtime of all modes, diive only) | Via MP and CP | diive only | Not a separate parity row | none | none |
| `select_ustar_reference` (NEE REF) | ONEFlux 1.3.7-rc `nee_proc`, C | `refs/ustar_parity/ref/` | Bitwise: REF at HH/DD/WW/MM/YY, every model efficiency entry and score, all 40 gap-filled versions and QC, 9 case/type combinations | Yes: `nee_proc` 2-87 s per case (82 gap-fillings, random uncertainty, outputs). diive selection 0.1-0.4 s per type (+ about 5 s numba compile once per process). 40 `FluxMDS` runs 25-40 s per type for 3 years, 110-160 s for 6 years, all cores | Scope differs. Two rows: (a) full step: `nee_proc` against diive 40 x `FluxMDS` + selection + random uncertainty, single core and all cores. diive is slower here. (b) selection only, reference "n/a" (not separable in `nee_proc` without patching) | `build_c.py`, `prep_data.py`, `run_parity.py` on `CH-Lae_2017-2019` | M |
| `select_partitioning_reference` (GPP/RECO REF) | ONEFlux `ure` 1.021, C | `refs/ustar_parity/ure/` | Bitwise in every value (REF, USTAR50, MEAN, SE, percentiles, 5 resolutions), 22 combinations | Yes: `ure` 4 s for one year, 12-27 s for three (all products, both types, file I/O). diive 0.1-0.4 s per product and type (+ 2 s compile once) | Sum diive over all products and types for the same scope. `ure` includes I/O, say so. Partitioning of the 41 versions is the L4.2 row, not this one | `run_parity.py --skip-oneflux` is not enough (no partitioning time). Run `CH-Lae_2019` (one year) | S |
| `RandomUncertaintyPAS20` methods 1 and 2 | ONEFlux 1.3.7-rc `nee_proc` `randunc.c` (`random_method_1/2`) | none | None. Unit tests of behaviour only | No | New parity check. `nee_proc` already runs in `refs/ustar_parity/ref/` and writes `*_RANDUNC`. Compare per record | New script in `refs/ustar_parity/ref/` | M |
| `joint_uncertainty` | ONEFlux `compute_join` (`nee_proc`, `energy_proc`) | none, unit test of the formula | Formula only | No | Compare `*_JOINTUNC` from the same `nee_proc` run | with row above | XS |
| `potrad` (`SW_IN_POT`) | ONEFlux `get_rpot`, C (`common.c`) | `tests/test_createvar.py` against the FLUXNET2015 CH-Cha `SW_IN_POT` column | Max diff < 2 W m-2 (test bound), no bitwise check | No | Bitwise check against compiled `get_rpot` (several latitudes, leap year, hourly). Speed not interesting | New small C caller in `refs/` | S |
| `ffp_footprint`, `ffp_climatology` | Kljun et al. FFP Python v1.42 (`FFP`, `FFP_climatology`) | `refs/footprint_parity/run_parity.py` | Bitwise, 1434 of 1434 compared arrays on valid input (n_jobs 1 and 4). Listed deviations (nx != ny, dx that does not divide the domain, rs lists) are outside | No | Timing block: `FFP_climatology` vs `ffp_climatology` with `n_jobs=1` and `-1`, 100 / 1488 / 4000 records, grids 401 and 1001, cold and warm worker pool. Single `FFP` vs `ffp_footprint` per record | Add a `--bench` option to `run_parity.py` | S |
| Hampel per ONEFlux `qc_auto` | ONEFlux `qc_auto/src/spike.c` | none | Follows the method, deviates on purpose (L239, L255, L274) | No | Not a port, leave out | none | none |
| `boundary_layer_height` | No reference code (Batchvarova and Gryning 1991, Nieuwstadt 1981, paper only) | `tests/test_boundarylayer.py` (ODE integration, closed-form limits) | Not a parity check | No | List under "no reference code" | none | none |

Left out on purpose: partitioning `mode='diive'` (`*_NT_DV`, `*_DT_DV`, equals ONEFlux except the
documented GPP = 0 case, could get a one-line check later), `UstarBootstrapThresholds` and
`UstarVekuriThresholdDetection` (deprecated).

## 2. Timing method

Same for every harness, in a shared helper outside the repo (`refs/benchmark/bench_common.py`):

1. **Machine.** One machine for every number. Record CPU model, physical and logical cores, RAM,
   OS, power plan, Python, NumPy, SciPy, numba, R, compiler and flags. Nothing else runs: no
   second harness, no build (several recorded times came from parallel runs).
2. **Input.** The harness's own identical input files (already checked bitwise per harness).
3. **What is timed.** The algorithm call only, in-process, on both sides. Loading and writing
   data are outside the timer. Where the reference is a separate program (`gf_mds`, `ustar_mp`,
   `nee_proc`, `ure`, `ustar_cp`), report two numbers: the whole process (start-up and file I/O
   included) and the core call. For C programs add a `clock()` around the core call in the
   harness's patched copy. For the compiled MATLAB `ustar_cp` no patch is possible: subtract the
   start-up time of a run that stops at the data gate and mark the result as an estimate.
4. **Repeats.** One warm-up call, then 5 timed calls in the same process (3 for calls over a
   minute). Report the median and the range. Alternate the sides (reference, diive, reference,
   diive) so drift in clock speed or heat hits both.
5. **Cold and warm.** Warm = median above. Cold = first call in a fresh process, imports
   excluded, numba compile included. numba kernels with `cache=True` compile only once per
   machine: delete the cache (`__pycache__/*.nbi`, `*.nbc`) for a true cold run and say which
   one is shown. The reference gets the same treatment (first call after R or Python start).
6. **Threads.** Main columns single-core: `OMP_NUM_THREADS`, `MKL_NUM_THREADS`,
   `OPENBLAS_NUM_THREADS`, `NUMBA_NUM_THREADS` = 1 and `n_jobs=1` on both sides. A second diive
   column "all cores" only where diive parallelises (footprint climatology, u* detection with
   `n_jobs`, the 40 `FluxMDS` runs of the REF). The references are single-threaded (R reference
   BLAS on Windows, ONEFlux C), state it.
7. **Scope.** Equal scope or no speed-up. Where a reference program does more than the diive
   function (`nee_proc`: 82 gap-fillings plus random uncertainty, `ure`: all products and types),
   time the same work in diive or leave the speed-up empty and say why.
8. **Speed-up.** Reference median / diive median, printed as "4.3x" or "0.2x". Values below 1
   stay in the table. Expected from the recorded numbers: diive slower for `gf_mds` (about
   0.1-0.2x) and for the full REF step of `nee_proc`. Close for `ustar_mp` once start-up is out
   of the C time. Faster for the ONEFlux and REddyProc partitioning (about 1.3-15x) and the
   REddyProc u* detection (over 100x). Unknown for the footprint.
9. **Output.** Every harness writes one JSON per run with machine, versions, commit, settings,
   raw times and agreement. `refs/benchmark/collect.py` reads them and writes the CSV files for
   the docs (section 3).

Different environments that cannot be equalised are stated, not hidden: ONEFlux Python runs on
NumPy 1.26.4 (parity needs it), diive on NumPy 2. `ustar_cp` runs in WSL2. R is x87 on Windows.

## 3. Where to publish

- **Page:** new `docs/validation.md` (MyST, like `flux_postprocessing.md`), title "Validation
  against reference codes". In the `index.rst` toctree after `flux_postprocessing`, and in Quick
  Links. Sections: Gap-filling (MDS), Partitioning, USTAR threshold, REF selection, Footprint,
  Methods without reference code (MDS `mode='diive'`, boundary-layer height), How we measure
  (section 2 in short).
- **Format:** one table per family with the columns implementation, reference and version, test
  data, agreement, diive time, reference time, speed-up, cores. The machine, versions and date
  go in one line above the tables, because every row shares them. "Agreement" in words that
  hold: "bitwise", "max 3.6e-15", "8 printed digits", with the number of site-years.
- **Numbers:** static. Read the Docs cannot run the references. `collect.py` writes
  `docs/validation/*.csv` (one per family, with date, diive version and commit). The page
  renders them with MyST `{csv-table}` and `:file:`. Updating = re-run a harness, run
  `collect.py`, commit the CSV. Build the page once with `.\docs\build_docs.ps1 -NoGallery` (RTD
  fails on warnings).
- **Links:** from the FAQ answers on MDS modes, u* modes and REF, and from the L4.1 MDS and L4.2
  partitioning sections of `flux_postprocessing.md`.
- **README:** two sentences under "Main features" or a short "Validation" line: each port is
  checked against its reference code on the same input, with a link to the page. No speed
  numbers there.

## 4. Tests to run, in order

Each step is a harness run. Commands from the harness READMEs. Several need `uv` (the ONEFlux
environment), R, Rtools or WSL: ask before each.

1. Write `refs/benchmark/bench_common.py` (machine info, thread variables, warm-up, repeats,
   JSON) and use it in the harnesses below.
2. ONEFlux partitioning, NT and DT: CH-DAV 2016, CH-LAE 2018, US-Ha1 2024 (hourly), sequential,
   1 thread and default threads. About 3 min each.
   **Done 2026-12-12** (diive 0.93.0 at 253d7e42, `refs/benchmark/bench_oneflux_partitioning.py`,
   `refs/benchmark/results/20261212_1437_oneflux_partitioning.json`). Warm medians of 5 calls:
   nighttime diive 0.06 s, ONEFlux 0.29-0.44 s (4.8-7.3x). Daytime diive 1.9-2.3 s, ONEFlux
   10.9-11.6 s (5.0-5.8x). Thread count changes nothing (both sides within 2 %). Cold call adds
   about 0.05 s on the diive nighttime side only. Agreement as before: nighttime bitwise, daytime
   max 5.0e-6 (float32 CSV printing). The README's older 6.7 s / 28.5 s came from a loaded machine.
3. REddyProc partitioning, NT and DT: CH-DAV 2016, CH-LAE 2018, `--reps 5 --blas-threads 1`. A
   few minutes each.
   **Done 2026-12-12** (diive 0.93.0 at 06f72eb4, `refs/benchmark/bench_reddyproc_partitioning.py`,
   `refs/benchmark/results/20261212_1825_reddyproc_partitioning.json`, 6 calls, 1 thread and
   default threads). Warm medians of 5 calls: nighttime diive 0.11-0.12 s, REddyProc 0.35 s
   (2.9-3.1x). Daytime diive 2.6-3.4 s, REddyProc 4.3-7.2 s (1.6-2.1x). Thread count changes
   diive by 5 % or less (the daytime port limits BLAS to 1 thread itself), R not at all. Cold call
   adds nothing worth noting on either side. Agreement as before: nighttime max 7.1e-15, daytime
   same windows accepted, parameters within 0.003 %, GPP/RECO max 1.5e-5. The older README
   numbers (REddyProc DT 8.2-9.1 s, diive 3.3-7.0 s) came from a loaded machine.
**Next (proposed 2026-12-12, not started):** step 5 before step 4. It needs only R. Add a repeat
option to the MDS REddyProc harness (`run_reddyproc.R`, `run_diive.py`) and a timing script like
the two partitioning ones. MDS may be the first row where diive is slower. Step 4 needs a C timer
and a rebuild with Rtools.

4. MDS against `gf_mds`: add the C core timer, `run_parity.py --all` with repeats. About 3 min
   plus repeats.
5. MDS against REddyProc: `mode='reddyproc'` timed, CH-DAV 2016 and CH-LAE 2018, natural. About
   1-2 min each.
6. Footprint: `--bench` block, `FFP_climatology` against `ffp_climatology` (1 and all cores).
   Minutes, the reference climatology on 4000 records and 1001 cells is the slow part.
7. u* REddyProc: diive timer, `lae-2017` and `dav-2020-2024`. About 6 min (R bootstrap).
8. u* moving point: rebuild inputs and C, C core timer, CH-Dav 2022 and CH-LAE-L1 2019.
9. u* change point: rebuild inputs, check the MATLAB Runtime in `~/mcr`, two site-years plus
   one gate-failing year.
10. REF (`nee_proc`) and `ure`: `CH-Lae_2017-2019` and `CH-Lae_2019`, scope rows as in the table.
    `nee_proc` up to 87 s, diive 40 x `FluxMDS` minutes. Skip the 3-year daytime partitioning of
    41 versions (18-19 min) unless needed.
11. Parity only, new: random uncertainty and joint uncertainty against `nee_proc` output, then
    `potrad` against compiled `get_rpot`.
12. `collect.py`, then `docs/validation.md` with the CSV tables, docs build without gallery.
