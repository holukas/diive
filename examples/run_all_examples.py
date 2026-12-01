"""
Run all examples in parallel and report results with execution time.

Executes all example scripts in examples/ in parallel and reports
success/failure with detailed error messages and execution times.

Usage:
    python examples/run_all_examples.py

Runs each example with ``MPLBACKEND=Agg`` so matplotlib writes figures without
opening a window. 33 examples call a bare ``plt.show()``. With a window backend
each of them would block until its window is closed, run into the timeout and
count as failed. To watch the plots, set ``MPLBACKEND`` yourself, for example
``MPLBACKEND=QtAgg``. Then someone has to close each window.

Examples are otherwise left to use the machine as they see fit; see
``_child_env`` for why capping their thread count made the suite slower.
"""

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Example files to run (organized by functional domain)
EXAMPLE_FILES = [
    # Visualization
    'visualization/plot_heatmap_datetime_basic.py',
    'visualization/plot_heatmap_advanced.py',
    'visualization/plot_heatmap_xyz_basic.py',
    'visualization/plot_hexbin_basic.py',
    'visualization/plot_hexbin_advanced.py',
    'visualization/plot_cumulative_basic.py',
    'visualization/plot_cumulative_year.py',
    'visualization/plot_waterfall.py',
    'visualization/plot_other_plots.py',
    'visualization/plot_timeseries.py',
    'visualization/plot_timeseries_interactive.py',
    'visualization/plot_timeseries_rangetool.py',
    'visualization/plot_shifted_distribution.py',
    'visualization/plot_dielcycle.py',
    'visualization/plot_histogram_basic.py',
    'visualization/plot_histogram_yearly.py',
    'visualization/plot_ridgeline_basic.py',
    'visualization/plot_ridgeline_advanced.py',
    'visualization/plot_scatter_xy_basic.py',
    'visualization/plot_scatter_xy_colored.py',
    'visualization/plot_treering_temperature.py',
    'visualization/plot_treering_line_temperature.py',
    'visualization/plot_windrose_basic.py',
    'visualization/plot_footprint.py',
    'visualization/plot_compound_extremes.py',
    # Times
    'times/times_timestamp_sanitizer.py',
    'times/times_keep_daterange.py',
    'times/times_resample_daily.py',
    'times/times_frequency_detection.py',
    'times/times_diel_cycles.py',
    'times/times_temporal_matrices.py',
    'times/times_statistics.py',
    # Analysis
    'analysis/analysis_daily_correlation.py',
    'analysis/analysis_driveranalysis.py',
    'analysis/analysis_compound_extremes.py',
    'analysis/analysis_granger.py',
    'analysis/analysis_decoupling.py',
    'analysis/analysis_gapfinder.py',
    'analysis/analysis_gapstats.py',
    'analysis/analysis_gridaggregator.py',
    'analysis/analysis_harmonic.py',
    'analysis/analysis_histogram_distribution.py',
    'analysis/analysis_keep_records_where.py',
    'analysis/analysis_optimumrange.py',
    'analysis/analysis_quantiles.py',
    'analysis/analysis_seasonaltrend.py',
    # Events
    'events/events_event.py',
    # I/O
    'io/io_load_save_parquet.py',
    'io/io_read_single_file_with_datafilereader.py',
    'io/io_read_multiple_files_with_multidatafilereader.py',
    'io/io_read_single_file_with_readfiletype.py',
    'io/io_extract.py',
    # Preprocessing - Corrections
    'preprocessing/corrections/correction_relativehumidity_offset.py',
    'preprocessing/corrections/correction_radiation_offset.py',
    'preprocessing/corrections/correction_measurement_offset_replicate.py',
    'preprocessing/corrections/correction_winddir_offset.py',
    'preprocessing/corrections/correction_set_exact_values_to_missing.py',
    'preprocessing/corrections/correction_setto_value.py',
    'preprocessing/corrections/correction_setto_threshold.py',
    # Preprocessing - Outlier Detection
    'preprocessing/outlier_detection/outlier_absolutelimits.py',
    'preprocessing/outlier_detection/outlier_hampel.py',
    'preprocessing/outlier_detection/outlier_incremental.py',
    'preprocessing/outlier_detection/outlier_localsd.py',
    'preprocessing/outlier_detection/outlier_lof.py',
    'preprocessing/outlier_detection/outlier_manualremoval.py',
    'preprocessing/outlier_detection/outlier_negative_nights.py',
    'preprocessing/outlier_detection/outlier_stepwise.py',
    'preprocessing/outlier_detection/outlier_trim.py',
    'preprocessing/outlier_detection/outlier_zscore.py',
    # Preprocessing - QA/QC
    'preprocessing/qaqc/qc_overall_flag.py',
    'preprocessing/qaqc/qc_eddypro_flags.py',
    'preprocessing/qaqc/qaqc_detect_timestamp_shifts.py',
    # Features
    'features/feature_engineer.py',
    'features/feature_sonic_temp_conversion.py',
    'features/feature_latent_heat.py',
    'features/feature_evapotranspiration.py',
    'features/feature_air.py',
    'features/feature_daynightflag.py',
    'features/feature_laggedvariants.py',
    'features/feature_noise.py',
    'features/feature_potentialradiation.py',
    'features/feature_timesince.py',
    'features/feature_vpd.py',
    # Fits
    'fits/fit_binfittercp.py',
    'fits/fit_fitter.py',
    # Flux - Post-processing chain
    'flux/postprocessingchain/postprocessingchain_level2.py',
    'flux/postprocessingchain/postprocessingchain_runchain.py',
    'flux/postprocessingchain/postprocessingchain_composable.py',
    'flux/postprocessingchain/postprocessingchain_partitioning.py',
    # Flux - Partitioning
    'flux/partitioning/partitioning_nighttime_oneflux.py',
    'flux/partitioning/partitioning_nighttime_reddyproc.py',
    'flux/partitioning/partitioning_daytime_reddyproc.py',
    'flux/partitioning/partitioning_daytime_oneflux.py',
    'flux/partitioning/partitioning_comparison.py',
    # Flux - Low-resolution processing
    'flux/lowres/flux_timelag_analysis.py',
    'flux/lowres/flux_common.py',
    'flux/lowres/flux_hqflux.py',
    'flux/lowres/flux_selfheating.py',
    'flux/lowres/flux_selfheating_production.py',
    'flux/lowres/flux_uncertainty.py',
    'flux/lowres/flux_ustar_detection.py',
    'flux/lowres/flux_ustar_method_comparison.py',
    'flux/lowres/flux_ustar_data_availability.py',
    'flux/lowres/flux_footprint.py',
    # Gap-filling
    'gapfilling/gapfill_interpolate_generous.py',
    'gapfilling/gapfill_interpolate_conservative.py',
    'gapfilling/gapfill_mds.py',
    'gapfilling/gapfill_mds_comparison.py',
    'gapfilling/gapfill_randomforest.py',
    'gapfilling/gapfill_randomforest_longterm.py',
    'gapfilling/gapfill_quickfill.py',
    'gapfilling/gapfill_optimize_randomforest.py',
    'gapfilling/gapfill_xgboost.py',
    'gapfilling/gapfill_xgboost_wetnight.py',
    'gapfilling/gapfill_optimize_xgboost.py',
    'gapfilling/gapfill_comparison.py',
    'gapfilling/gapfill_swin.py',
]

# Examples are submitted in the order listed above, on purpose. Scheduling the
# known-heavy ones first (longest-processing-time first, the usual answer to a
# long tail) measured worse: the heavy examples are the multi-threaded ones, so
# starting a dozen of them together left each with a fraction of the cores and
# they all finished late -- gapfill_swin took 19.78 s when spread out and 144 s
# when front-loaded. Interleaved with the cheap examples they get the machine
# more or less to themselves.
MAX_WORKERS = min(12, os.cpu_count() or 4)  # Number of parallel workers
TIMEOUT = 240  # Seconds per example


def _child_env():
    """Environment for an example: non-interactive plots.

    A caller-set MPLBACKEND wins, so the plots can still be watched on purpose.

    Deliberately does NOT cap the child's thread count. Handing each worker
    ``cpu_count // MAX_WORKERS`` threads looks like the fix for the
    oversubscription of a dozen examples that each pass ``n_jobs=-1``, and it is
    not: measured over the whole suite it was far worse. The examples that ask
    for every core genuinely scale on them (GridSearchCV, XGBoost, the SHAP
    pass), and at two threads each they slowed by 5-9x -- e.g.
    ``gapfill_optimize_xgboost`` 38 s -> 190 s -- which costs more than the
    contention it avoids, because the light examples are dominated by imports
    and leave cores idle anyway. If you revisit this, measure the suite total,
    not one example.
    """
    return {**os.environ, 'MPLBACKEND': os.environ.get('MPLBACKEND', 'Agg')}


def _kill_tree(proc):
    """Kill the example and anything it spawned.

    ``Popen.kill()`` only ends the direct child. Two things routinely sit below
    it: the virtualenv launcher re-execs the real interpreter, and ``n_jobs=-1``
    spawns joblib worker processes. Killing only the top process leaves those
    running at full tilt for the rest of the suite, stealing the CPU that the
    remaining examples are being timed on.
    """
    if sys.platform == 'win32':
        subprocess.run(['taskkill', '/F', '/T', '/PID', str(proc.pid)],
                       capture_output=True)
    else:
        import signal
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    proc.kill()


def _error_tail(error, n_lines=1):
    """Last non-empty lines of a captured traceback -- i.e. the exception itself.

    Reporting the *first* line instead summarised every traceback as
    ``Traceback (most recent call last):``, identical for every failure and
    carrying no information at all. What matters is at the other end.
    """
    lines = [line.rstrip() for line in (error or '').splitlines() if line.strip()]
    return lines[-n_lines:] if lines else ['Unknown error']


def _exit_code_str(returncode):
    """Exit code, plus its hex form when the OS rather than Python ended the run.

    An example that raises exits 1 and leaves a traceback. One the OS takes out
    leaves nothing, and then the code is the only evidence there is: on Windows
    an NTSTATUS (0xC0000005 access violation, 0xC0000017 no memory), elsewhere
    the negated signal number (-9 = SIGKILL, the out-of-memory killer).
    """
    if returncode is None:
        return 'None'
    if sys.platform == 'win32':
        # Windows hands back the raw DWORD, so a crash shows up as a large
        # positive number, not a negative one -- 3221225477, say, which means
        # nothing until it is read as hex.
        if returncode < 0 or returncode > 255:
            return f'{returncode} (0x{returncode & 0xFFFFFFFF:08X})'
        return str(returncode)
    if returncode < 0:
        return f'{returncode} (signal {-returncode})'
    return str(returncode)


def run_example(example_file, examples_dir):
    """Run a single example and return result with timing."""
    start_time = time.time()
    example_path = examples_dir / example_file

    if not example_path.exists():
        return {
            'file': example_file,
            'status': 'skip',
            'error': 'File not found',
            'time': 0.0
        }

    try:
        popen_kwargs = {} if sys.platform == 'win32' else {'start_new_session': True}
        proc = subprocess.Popen(
            [sys.executable, str(example_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            # A byte the locale codec cannot decode used to kill the reader thread
            # outright (UnicodeDecodeError in `_readerthread`), losing that example's
            # entire captured output while the run still reported PASS off the return
            # code. Replace the byte instead: this output is diagnostic, and a mangled
            # character beats a discarded traceback. The child's own encoding is left
            # alone deliberately, so an example printing a genuinely non-cp1252 string
            # still shows up as the Windows console problem it is.
            errors='replace',
            env=_child_env(),
            **popen_kwargs
        )
        try:
            stdout, stderr = proc.communicate(timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            _kill_tree(proc)
            stdout, stderr = proc.communicate()
            raise
        result = subprocess.CompletedProcess(proc.args, proc.returncode, stdout, stderr)
        elapsed = time.time() - start_time

        if result.returncode == 0:
            return {
                'file': example_file,
                'status': 'pass',
                'error': None,
                'time': elapsed
            }
        else:
            error_msg = result.stderr or result.stdout or "Unknown error"
            return {
                'file': example_file,
                'status': 'fail',
                'error': error_msg,
                'returncode': result.returncode,
                'time': elapsed
            }

    except subprocess.TimeoutExpired:
        elapsed = time.time() - start_time
        return {
            'file': example_file,
            'status': 'timeout',
            'error': f'Timeout (exceeded {TIMEOUT} seconds)',
            'time': elapsed
        }
    except Exception as e:
        elapsed = time.time() - start_time
        return {
            'file': example_file,
            'status': 'error',
            'error': str(e),
            'time': elapsed
        }


def run_all_examples():
    """Run all example files in parallel and report results."""
    examples_dir = Path(__file__).parent
    total_start = time.time()

    print("=" * 80)
    print(f"Running {len(EXAMPLE_FILES)} example files (100+ functions total) in parallel (max {MAX_WORKERS} workers)...")
    print("=" * 80 + "\n")

    results = {'passed': [], 'failed': [], 'skipped': []}
    completed = 0

    # Run examples in parallel
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(run_example, example_file, examples_dir): example_file
            for example_file in EXAMPLE_FILES
        }

        for future in as_completed(futures):
            result = future.result()
            example_file = result['file']
            status = result['status']
            elapsed = result['time']
            completed += 1
            progress = (completed / len(EXAMPLE_FILES)) * 100

            if status == 'pass':
                print(f"[PASS] {example_file:<40} ({elapsed:6.2f}s) [{completed:2d}/{len(EXAMPLE_FILES)} {progress:5.1f}%]")
                results['passed'].append((example_file, elapsed))
            elif status == 'fail':
                print(f"[FAIL] {example_file:<40} ({elapsed:6.2f}s) [{completed:2d}/{len(EXAMPLE_FILES)} {progress:5.1f}%]")
                print(f"       Exit code: {_exit_code_str(result.get('returncode'))}")
                for error_line in _error_tail(result['error']):
                    print(f"       Error: {error_line[:120]}")
                results['failed'].append((example_file, result['error'], elapsed))
            elif status == 'timeout':
                print(f"[TIMEOUT] {example_file:<38} ({elapsed:6.2f}s) [{completed:2d}/{len(EXAMPLE_FILES)} {progress:5.1f}%]")
                results['failed'].append((example_file, result['error'], elapsed))
            elif status == 'error':
                print(f"[ERROR] {example_file:<40} ({elapsed:6.2f}s) [{completed:2d}/{len(EXAMPLE_FILES)} {progress:5.1f}%]")
                error_msg = result['error'][:60]
                print(f"        {error_msg}")
                results['failed'].append((example_file, result['error'], elapsed))
            else:  # skip
                print(f"[SKIP] {example_file:<41} [{completed:2d}/{len(EXAMPLE_FILES)} {progress:5.1f}%]")
                results['skipped'].append(example_file)

    total_elapsed = time.time() - total_start

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"[PASS] Passed: {len(results['passed'])}/{len(EXAMPLE_FILES)}")
    print(f"[FAIL] Failed: {len(results['failed'])}/{len(EXAMPLE_FILES)}")
    if results['skipped']:
        print(f"[SKIP] Skipped: {len(results['skipped'])}/{len(EXAMPLE_FILES)}")

    if results['passed']:
        print("\nPassed examples:")
        total_pass_time = sum(t for _, t in results['passed'])
        for example, elapsed in sorted(results['passed'], key=lambda x: x[1], reverse=True):
            print(f"   {example:<50} {elapsed:6.2f}s")
        print(f"   {'Total (passed)':<50} {total_pass_time:6.2f}s")

    if results['failed']:
        print("\nFailed examples:")
        for example_file, error, elapsed in results['failed']:
            print(f"   {example_file:<50} {elapsed:6.2f}s")
            if error and error != "File not found":
                for error_line in _error_tail(error, n_lines=5):
                    print(f"     {error_line[:160]}")
        print("\nRun individual examples for full error details:")
        for example_file, _, _ in results['failed']:
            print(f"   python examples/{example_file}")

    print(f"\nTotal execution time: {total_elapsed:.2f}s")
    print("=" * 80)

    # Exit with error if any failed
    return 0 if not results['failed'] else 1


if __name__ == '__main__':
    exit_code = run_all_examples()
    sys.exit(exit_code)
