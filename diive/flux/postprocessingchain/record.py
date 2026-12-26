"""
POSTPROCESSINGCHAIN.RECORD: RUN RECORD AND METHODS TEXT
=======================================================

A run record says how a chain result was made: software versions, input file
hashes, site settings, the ``FluxConfig`` and preset, record counts per
level, the quality tests and the records they rejected, the storage and
outlier settings, the u* thresholds, the gap-filling settings with their
random seeds and test scores, the main gap-filling method and the
partitioning variants with their fit windows. :func:`run_record` reads it from a finished :class:`FluxLevelData`, so
it works for ``run_chain`` and for composable pipelines. The record is a
JSON-safe dict. :func:`run_site` writes it to ``record.json`` in the result
folder.

:func:`methods_text` writes a methods paragraph from a record (Level 2 to
Level 4.2), and :func:`references` lists the publications it cites. Every
sentence comes from a record value, so the text describes the run, not the
defaults. :func:`compare_records` lists what changed between two runs, for
example two ``record.json`` files (``diive fluxchain diff``).

Example::

    data = run_chain(data, config)
    record = run_record(data, config=config)
    print(methods_text(record))
    print('\\n'.join(references(record)))
    print(format_changes(compare_records('old.diive', 'new.diive')))

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib.metadata
import inspect
import json
import platform
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from diive.core.utils.paths import file_names, names_in_folder
from diive.flux.postprocessingchain.budget import annual_units, chain_budgets, short_years
from diive.flux.postprocessingchain.levels.level32 import months_outside_limits

RECORD_VERSION = 1

# Packages whose versions can change results.
_PACKAGES = ('diive', 'numpy', 'pandas', 'scipy', 'scikit-learn', 'xgboost', 'statsmodels')

REFERENCES = {
    'barr2013': "Barr, A. G. et al. (2013). Use of change-point detection for friction-velocity "
                "threshold evaluation in eddy-covariance studies. Agricultural and Forest "
                "Meteorology 171-172, 31-45. https://doi.org/10.1016/j.agrformet.2012.11.023",
    'breiman2001': "Breiman, L. (2001). Random forests. Machine Learning 45, 5-32. "
                   "https://doi.org/10.1023/A:1010933404324",
    'chen2016': "Chen, T. and Guestrin, C. (2016). XGBoost: a scalable tree boosting system. "
                "Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge "
                "Discovery and Data Mining, 785-794. https://doi.org/10.1145/2939672.2939785",
    'diive': "Hörtnagl, L. diive. https://doi.org/10.5281/zenodo.10884017",
    'irvin2021': "Irvin, J. et al. (2021). Gap-filling eddy covariance methane fluxes: comparison "
                 "of machine learning model predictions and uncertainties at FLUXNET-CH4 "
                 "wetlands. Agricultural and Forest Meteorology 308-309, 108528. "
                 "https://doi.org/10.1016/j.agrformet.2021.108528",
    'lasslop2010': "Lasslop, G. et al. (2010). Separation of net ecosystem exchange into "
                   "assimilation and respiration using a light response curve approach: critical "
                   "issues and global evaluation. Global Change Biology 16, 187-208. "
                   "https://doi.org/10.1111/j.1365-2486.2009.02041.x",
    'lloyd1994': "Lloyd, J. and Taylor, J. A. (1994). On the temperature dependence of soil "
                 "respiration. Functional Ecology 8, 315-323. https://doi.org/10.2307/2389824",
    'mauder2004': "Mauder, M. and Foken, T. (2004). Documentation and instruction manual of the "
                  "eddy-covariance software package TK2. Volume 26, Universität Bayreuth.",
    'papale2006': "Papale, D. et al. (2006). Towards a standardized processing of Net Ecosystem "
                  "Exchange measured with eddy covariance technique: algorithms and uncertainty "
                  "estimation. Biogeosciences 3, 571-583. https://doi.org/10.5194/bg-3-571-2006",
    'pastorello2020': "Pastorello, G. et al. (2020). The FLUXNET2015 dataset and the ONEFlux "
                      "processing pipeline for eddy covariance data. Scientific Data 7, 225. "
                      "https://doi.org/10.1038/s41597-020-0534-3",
    'reichstein2005': "Reichstein, M. et al. (2005). On the separation of net ecosystem exchange "
                      "into assimilation and ecosystem respiration: review and improved "
                      "algorithm. Global Change Biology 11, 1424-1439. "
                      "https://doi.org/10.1111/j.1365-2486.2005.001002.x",
    'sabbatini2018': "Sabbatini, S. et al. (2018). Eddy covariance raw data processing for CO2 "
                     "and energy fluxes calculation at ICOS ecosystem stations. International "
                     "Agrophysics 32, 495-515. https://doi.org/10.1515/intag-2017-0043",
    'vekuri2023': "Vekuri, H. et al. (2023). A widely-used eddy covariance gap-filling method "
                  "creates systematic bias in carbon balance estimates. Scientific Reports 13, "
                  "1720. https://doi.org/10.1038/s41598-023-28827-2",
    'vickers1997': "Vickers, D. and Mahrt, L. (1997). Quality control and flux sampling problems "
                   "for tower and aircraft data. Journal of Atmospheric and Oceanic Technology 14, "
                   "512-526. https://doi.org/10.1175/1520-0426(1997)014<0512:QCAFSP>2.0.CO;2",
    'wutzler2018': "Wutzler, T. et al. (2018). Basic and extensible post-processing of eddy "
                   "covariance flux data with REddyProc. Biogeosciences 15, 5015-5030. "
                   "https://doi.org/10.5194/bg-15-5015-2018",
}

_CITE = {
    'barr2013': 'Barr et al. 2013', 'breiman2001': 'Breiman 2001',
    'chen2016': 'Chen and Guestrin 2016', 'irvin2021': 'Irvin et al. 2021',
    'lasslop2010': 'Lasslop et al. 2010', 'lloyd1994': 'Lloyd and Taylor 1994',
    'mauder2004': 'Mauder and Foken 2004', 'sabbatini2018': 'Sabbatini et al. 2018',
    'vickers1997': 'Vickers and Mahrt 1997', 'papale2006': 'Papale et al. 2006',
    'pastorello2020': 'Pastorello et al. 2020', 'reichstein2005': 'Reichstein et al. 2005',
    'vekuri2023': 'Vekuri et al. 2023', 'wutzler2018': 'Wutzler et al. 2018',
}


# ------------------------------------------------------------------ record

def _jsonable(value):
    """Convert a value to JSON types: dict keys to str, tuples to lists, NumPy to Python."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def file_sha256(path) -> str:
    """SHA-256 of a file, read in blocks."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _versions() -> dict:
    out = {'python': platform.python_version()}
    for name in _PACKAGES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    if 'diive' not in out:
        from diive import __version__
        out['diive'] = __version__
    return out


def _config_fields(config) -> dict:
    """``fluxcol`` and the FluxConfig fields that differ from the default."""
    from diive.flux.postprocessingchain.codegen import _config_defaults
    defaults = _config_defaults()
    out = {'fluxcol': config.fluxcol}
    for f in dataclasses.fields(config):
        value = getattr(config, f.name)
        if f.name != 'fluxcol' and value != defaults.get(f.name):
            out[f.name] = value
    return _jsonable(out)


def _count(series) -> int | None:
    return None if series is None else int(series.count())


def _time_resolution(index) -> int | None:
    """Median time step in minutes."""
    if len(index) < 2:
        return None
    return int(round(pd.Series(index).diff().median().total_seconds() / 60))


def _test_name(col) -> str:
    """Short name of a Level 2 test flag (``FLAG_L2_FC_SSITC_TEST`` -> ``'SSITC'``)."""
    name = str(col)
    m = re.search(r'_(VM97_[A-Z_]+?_[HS]F|SIGNAL_STRENGTH|SSITC|COMPLETENESS|SCF|MISSING)'
                  r'_TEST$', name)
    return m.group(1) if m else name


def _quality_tests(levels) -> list[str]:
    """Level 2 tests, from the flag names (``FLAG_L2_FC_SSITC_TEST`` -> ``'SSITC'``)."""
    lv = levels.level2
    if lv is None:
        return []
    return [_test_name(col) for col in lv.results.columns if str(col).endswith('_TEST')]


def _period_counts(mask: pd.Series, day, night, name: str) -> dict:
    """``{name: n, name_day: n, name_night: n}``, day and night only if the flags are known."""
    out = {name: int(mask.sum())}
    if isinstance(day, pd.Series):
        out[f'{name}_day'] = int((mask & (day.reindex(mask.index) == 1)).sum())
    if isinstance(night, pd.Series):
        out[f'{name}_night'] = int((mask & (night.reindex(mask.index) == 1)).sum())
    return out


def _quality_rejections(levels) -> dict | None:
    """Records flagged per Level 2 test and rejected by the Level 2 QCF.

    Counts are measured records (a flux value exists), from the flags of the
    Level 2 QCF. ``fail`` is flag 2, ``warn`` flag 1. The missing-values test
    flags only missing records, so it is left out.
    """
    qcf = levels.level2_qcf
    if qcf is None:
        return None
    flags = qcf.flags
    measured = flags[qcf.series_name].notna()
    day, night = qcf.daytime, qcf.nighttime
    tests = {}
    for col in flags.columns:
        name = str(col)
        if not (name.startswith('FLAG_') and name.endswith('_TEST')):
            continue
        short = _test_name(col)
        if short == 'MISSING':
            continue
        flag = flags[col]
        tests[short] = {**_period_counts(measured & (flag == 2), day, night, 'fail'),
                        **_period_counts(measured & (flag == 1), day, night, 'warn')}
    return {**_period_counts(measured, day, night, 'measured'),
            **_period_counts(measured & (qcf.flagqcf == 2), day, night, 'rejected'),
            'tests': tests}


def _storage(levels) -> dict | None:
    lv = levels.level31
    if lv is None:
        return None
    out = {'set_storage_to_zero': bool(lv.set_storage_to_zero), 'storage_col': lv.strgcol,
           'gapfill_storage_term': bool(lv.gapfill_storage_term),
           'screen_storage_term': bool(lv.screen_storage_term),
           'screen_storage_outliers': bool(lv.screen_storage_outliers),
           'concentration_col': lv.concentration_col,
           'concentration_valid': lv.concentration_valid is not None}
    if lv.screen_storage_term:
        out['storage_screening'] = {**lv.storage_screening, 'repeat': lv._screening_repeat,
                                    'max_run': lv._screening_max_run}
    if lv.screen_storage_outliers:
        removed = lv.storage_out_of_range_.union(lv.storage_iqr_outliers_)
        measured = lv.results.index[lv.results[lv.fluxcol].notna()]
        out['storage_outlier_screening'] = dict(lv.storage_outlier_screening)
        out['n_outliers'] = int(measured.isin(removed).sum())
        out['n_interpolated'] = int(measured.isin(lv.storage_interpolated_).sum())
    if lv.concentration_col is not None:
        out['restart_screening'] = dict(lv.restart_screening)
    flag = lv.results.get(lv.flag_isgapfilled) if lv.flag_isgapfilled else None
    counts = flag.value_counts() if flag is not None else pd.Series(dtype=int)
    out.update(n_filled=int(counts.get(1, 0)), n_screened=int(counts.get(2, 0)),
               n_discarded=int(counts.get(3, 0)))
    if flag is not None and lv.results[lv.strgcol].notna().sum() < 3:
        # The rolling median needs 3 values. Without them the storage term is 0.
        out['n_set_to_zero'] = int((flag[lv.results[lv.fluxcol].notna()] > 0).sum())
    return _jsonable(out)


_HAMPEL_KEYS = ('window_length', 'n_sigma', 'n_sigma_daytime', 'n_sigma_nighttime',
                'use_differencing', 'separate_day_night', 'repeat')


def _spike_test(data, config) -> dict | None:
    """Share of synthetic spikes the Level 3.2 Hampel settings find (#462), or None.

    ``spike_test`` with its defaults: spikes of 3 to 10 robust SDs of the double
    differences, 1 % of the records, fixed seed. The record keeps the rates per
    size class and the real records the settings remove.
    """
    from diive.flux.postprocessingchain.spiketest import spike_test
    result = spike_test(data, config=config)
    if not len(result.spikes):
        return None
    return {'n_spikes': len(result.spikes), 'n_found': int(result.spikes['found'].sum()),
            # pandas gives the lowest edge as 2.999
            'by_size': {f"{round(iv.left, 2):g}-{iv.right:g}": row['rate']
                        for iv, row in result.by_size.iterrows() if row['n'] > 0},
            'removed_real': result.removed_real, 'records': result.records}


def _absolute_limits(data) -> dict:
    """Limits of the FluxIT test of Level 3.2 and the records it removed, without those that
    Level 3.1 or an earlier test had already removed."""
    from diive.flux.postprocessingchain.levels.level32 import FLUXIT_FLUX_LIMITS
    sod = data.levels.level32
    present = sod.series_hires_orig.notna()
    n = 0
    for col in sod.flags.columns:
        flagged = sod.flags[col].reindex(present.index) == 2
        if '_OUTLIER_ABSLIM_TEST' in str(col):
            n = int((present & flagged).sum())
            break
        present &= ~flagged
    lo, hi = FLUXIT_FLUX_LIMITS[data.meta.fluxcol]
    return {'fluxcol': data.meta.fluxcol, 'min': lo, 'max': hi, 'n_removed': n}


def _outliers(data, config) -> dict | None:
    levels = data.levels
    sod = levels.level32
    if sod is None:
        return None
    tests = []
    for col in sod.flags.columns:
        m = re.search(r'_(OUTLIER_[A-Z]+|MISSING)_TEST', str(col))
        tests.append(m.group(1) if m else str(col))
    out = {'tests': tests}
    # The detector keeps no settings per test: they are known only for the
    # Hampel step of run_chain, from the FluxConfig. The manual removal test of
    # the decision log and the absolute limits of FluxIT can come before it.
    if config is not None and tests in (['OUTLIER_HAMPEL'], ['OUTLIER_MANUAL', 'OUTLIER_HAMPEL'],
                                        ['OUTLIER_ABSLIM', 'OUTLIER_HAMPEL'],
                                        ['OUTLIER_MANUAL', 'OUTLIER_ABSLIM', 'OUTLIER_HAMPEL']):
        from diive.preprocessing.outlier_detection.stepwiseoutlierdetection import (
            StepwiseOutlierDetection)
        params = inspect.signature(StepwiseOutlierDetection.flag_outliers_hampel_test).parameters
        hampel = {k: params[k].default for k in _HAMPEL_KEYS}
        if config.outlier_window_length is not None:
            hampel['window_length'] = config.outlier_window_length
        hampel['n_sigma_daytime'] = config.outlier_sigma_daytime or hampel['n_sigma']
        hampel['n_sigma_nighttime'] = config.outlier_sigma_nighttime or hampel['n_sigma']
        out['hampel'] = hampel
        if 'OUTLIER_ABSLIM' in tests:
            out['absolute_limits'] = _absolute_limits(data)
        out['spike_test'] = _spike_test(data, config)
    return _jsonable(out)


def _decisions(meta) -> list:
    out = []
    for a in getattr(meta, 'decisions', ()):
        d = {k: v for k, v in dataclasses.asdict(a.decision).items() if v not in (None, '')}
        out.append(_jsonable({**d, 'n_records': a.n_records}))
    return out


def _partitioning(data, config) -> dict:
    levels = data.levels
    method = None
    if config is not None:
        # None in the config means the main method, as run_chain resolves it.
        method = config.partition_gapfill_method or data.main_gapfill_method()
    out = {}
    for variant, instances in levels.level42_variants().items():
        out[variant] = {'scenarios': list(instances),
                        'gapfill_method': method if variant.startswith('nt_') else None}
        ref = levels.partitioning_reference.get(variant)
        if ref is not None:
            out[variant]['reference'] = ref.label
    return _jsonable(out)


def _partitioning_windows(levels) -> dict:
    """Fit windows per Level 4.2 variant, u* scenario and year, with their outcome.

    From the ``window_counts`` of each partitioning backend: ``windows``,
    ``skipped`` (not fitted, for example too few records), ``rejected`` (no
    fit, or the parameters were rejected) and ``accepted``. Nighttime
    variants count the short-term E0 windows, daytime variants the
    light-response windows. For the ONEFlux daytime variants,
    ``removed_days`` lists the day ranges ``(begin, end]`` whose measured NEE
    was removed after a broken fit. An instance without counts (saved by an
    older diive version) gives an empty dict.
    """
    out = {}
    for variant, instances in levels.level42_variants().items():
        scenarios = {}
        for scen, inst in instances.items():
            counts = getattr(inst, '_window_counts', None) or {}
            years = {y: dict(c) for y, c in counts.items()}
            if variant in ('dt_of', 'dt_dv'):
                for y, ranges in inst.removed_days.items():
                    years.setdefault(int(y), {})['removed_days'] = [list(r) for r in ranges]
            scenarios[scen] = years
        out[variant] = scenarios
    return _jsonable(out)


def _ustar(levels) -> dict | None:
    lv = levels.level33
    if lv is None:
        return None
    out = {'nighttime_only': bool(getattr(lv, 'nighttime_only', False))}
    sc = levels.ustar_scenarios
    if sc is not None:
        out.update(source=sc.source, threshold_type=sc.threshold_type,
                   percentiles=dict(sc.percentiles), thresholds=dict(sc.thresholds),
                   main_labels=list(sc.main_labels or sc.percentiles),
                   n_reference_versions=len(sc.reference_labels))
    elif hasattr(lv, 'thresholds'):
        out.update(source='given', threshold_type='constant', percentiles={},
                   thresholds=dict(zip(lv.threshold_labels, lv.thresholds)),
                   main_labels=list(lv.threshold_labels), n_reference_versions=0)
    else:
        out.update(source='given', threshold_type='variable', percentiles={},
                   thresholds={}, main_labels=list(levels.level33_qcf),
                   n_reference_versions=0)
    det = levels.ustar_detection
    if det is not None:
        out['detection'] = {'mode': det.mode, 'n_iter': det.n_iter,
                            'random_state': det.random_state}
    ref = levels.ustar_reference
    if ref is not None:
        out['reference'] = {'label': ref.label, 'scenario': ref.scenario,
                            'percentile': ref.percentile, 'threshold': ref.threshold}
    return _jsonable(out)


def _gapfilling(data) -> dict:
    from diive.flux.postprocessingchain.levels._shared import middle_scenario
    levels, out = data.levels, {}
    for method, instances in levels.level41_methods().items():
        first = next(iter(instances.values()))
        entry = {'scenarios': list(instances)}
        if method == 'mds':
            entry.update(mode=first.mode, fill_long_gaps=first.fill_long_gaps)
        else:
            features = [c for c in first.input_df.columns if c != first.target_col]
            candidates = [c for c in first._input_df_all.columns if c != first.target_col]
            entry.update(random_state=first.kwargs.get('random_state'),
                         test_split=first.test_split, test_size=first.test_size,
                         # The test records are drawn from this scenario, for all scenarios
                         test_scenario=middle_scenario(data, instances),
                         n_years=len(first.results_yearly_),
                         n_features=len(features), n_candidate_features=len(candidates),
                         features=features)
        out[method] = entry
    return _jsonable(out)


def _fallback_records(data) -> dict:
    """Records that the fallback model filled at the main u* scenario, per ML
    method. It uses only the timestamp, for records without one of the drivers."""
    from diive.flux.postprocessingchain.budget import _reference_scenario
    from diive.flux.postprocessingchain.shortnames import _flag_col
    out = {}
    for method, instances in data.levels.level41_methods().items():
        if method == 'mds':
            continue
        scenario = _reference_scenario(data, list(instances))
        n = int((data.fpc_df[_flag_col(instances[scenario])] == 2).sum())
        if n:
            out[method] = {'scenario': scenario, 'n': n}
    return out


def _unfilled(budgets: dict) -> dict:
    """Records without a value in the main sum of each variable of the budget."""
    out = {}
    for var, b in budgets.items():
        m = b.members
        for source, level in (b.main_member or {}).items():
            m = m[m[source] == level]
        out[var] = int(m['unfilled'].sum())
    return out


def _reference_sums(data) -> dict:
    """Annual sums of the REF of GPP and RECO per partitioning variant. ONEFlux
    selects them on their own, so they are not from the scenario of the NEE REF."""
    units = annual_units(data)
    refs = data.levels.partitioning_reference
    if units is None or not refs:
        return {}
    from diive.flux.postprocessingchain.shortnames import short_name_mapping
    names, short = short_name_mapping(data), short_years(data.fpc_df.index)
    out = {}
    for variant, ref in refs.items():
        years = {}
        for product, col in ref.columns.items():
            values = data.fpc_df[col].astype(float) * units[0]
            for year, v in values.groupby(values.index.year).sum(min_count=1).items():
                if year not in short:
                    years.setdefault(str(year), {})[product] = None if pd.isna(v) else round(v, 2)
        out[variant] = {'columns': {p: names[c] for p, c in ref.columns.items()},
                        'units': units[1], 'years': years}
    return out


_SCORE_KEYS = ('r2', 'rmse', 'mae')


def _ml_scores(model) -> dict:
    """Held-out test scores of one long-term ML model, per year and for all years."""
    out = {'years': {}}
    yearly = model.results_yearly_
    for year, scores in model.scores_traintest_.items():
        entry = {k: scores[k] for k in _SCORE_KEYS if k in scores}
        test_df = getattr(yearly.get(year), 'test_df', None)
        if test_df is not None:
            entry['n_test'] = int(test_df[model.target_col].notna().sum())
        out['years'][year] = entry
    if model.test_split == 'gaps':
        # Each test record once, scored by the model of its own year.
        row = model.scores_traintest_by_class_.loc[('all', 'all')]
        out['all'] = {'n_test': int(row['n']), 'rmse': float(row['RMSE']),
                      'mae': float(row['MAE']), 'bias': float(row['bias'])}
    return out


def _gapfilling_scores(levels) -> dict:
    """Held-out test scores per Level 4.1 ML method and u* scenario.

    MDS has no held-out test scores, so it is not in the result.
    """
    out = {}
    for method, instances in levels.level41_methods().items():
        if method == 'mds':
            continue
        first = next(iter(instances.values()))
        out[method] = {'test_split': first.test_split,
                       'scenarios': {s: _ml_scores(m) for s, m in instances.items()}}
    return _jsonable(out)


def _without_years(value, years: set):
    """``value`` without the entries of ``years`` (as text) in its nested dicts."""
    if not isinstance(value, dict) or not years:
        return value
    return {k: _without_years(v, years) for k, v in value.items() if str(k) not in years}


def run_record(data, config=None, preset: str | None = None, inputs=None,
               ustar_from: str | None = None, folder=None, input_format: dict | None = None
               ) -> dict:
    """Record of how a chain result was made, as a JSON-safe dict.

    The record reads the settings from the level objects of ``data``, so it
    describes what ran, also in a composable pipeline without a
    ``FluxConfig``.

    Args:
        data: Result of ``run_chain`` or of the last ``run_level*`` call.
        config: The ``FluxConfig`` of the run (after the preset), if there is
            one. Its non-default fields go into the record.
        preset: Name of the preset the run used, if any.
        inputs: Paths of the input files. Their name, size and SHA-256 go into
            the record, but not the folders of the computer.
        ustar_from: The flux that gave the u* thresholds, for example ``'FC'``
            for a CH4 flux. It goes into ``ustar`` as ``flux``.
        folder: Folder of the site file. An input file in it has its path
            relative to this folder in the record.
        input_format: How the input files were read: the settings of the
            ``[input]`` tables of a site file.

    Returns:
        Dict with the keys ``record_version``, ``created``, ``software``,
        ``inputs``, ``site``, ``roles`` (driver roles of ``init_flux_data``),
        ``preset``, ``config``, ``levels``,
        ``records``, ``quality_tests`` (Level 2), ``quality_rejections``
        (Level 2: measured records, records failed and warned per test and
        records rejected by the QCF, by day and night where the flags allow
        it), ``storage`` (Level 3.1, with the settings and counts of its
        screens),
        ``outliers`` (Level 3.2, with the absolute flux limits of FluxIT when
        ``run_chain`` applied them), ``ustar`` (Level 3.3), ``gapfilling`` (per
        Level 4.1 method), ``gapfilling_scores`` (held-out test scores of the
        ML methods per u* scenario: per year R², RMSE, MAE and the test
        records of the year's model, which are the test records of the year
        and its neighbouring years, and with ``test_split='gaps'`` the RMSE,
        MAE and bias of all years, each test record once. MDS has no
        held-out scores and is not in it), ``gapfill_main`` (the main
        gap-filling method, see
        :meth:`~diive.flux.postprocessingchain.container.FluxLevelData.main_gapfill_method`),
        ``partitioning`` (per Level 4.2 variant), ``partitioning_windows``
        (fit windows per variant, u* scenario and year: skipped, rejected and
        accepted, and the days removed after a broken ONEFlux fit) and
        ``decisions`` (manual decisions of the decision log, with the records
        they changed), ``budget`` (annual sums with their range and the shares per source,
        see :func:`~diive.flux.postprocessingchain.budget.chain_budgets`) and
        ``short_years`` (years with less than one day of records and their
        number of records. The budget, the test scores and the fit windows
        leave them out). A
        level that did not run gives None or an empty value. ``bad_months``
        has the months with many values outside the absolute limits of the flux
        (:func:`~diive.flux.postprocessingchain.levels.level32.months_outside_limits`),
        ``unfilled`` the records without a value in the main sums,
        ``fallback`` the records that the fallback model of an ML method filled,
        and ``reference_sums`` the annual sums of the REF of GPP and RECO.
    """
    inputs = list(inputs or [])
    meta = data.meta
    levels = data.levels
    records = {
        'total': int(len(data.fpc_df)),
        'L2': _count(levels.filteredseries_level2_qcf),
        'L3.1': _count(levels.filteredseries_level31_qcf),
        'L3.2': _count(levels.filteredseries_level32_qcf),
        'L3.3': {k: _count(s) for k, s in levels.filteredseries_level33_qcf.items()},
    }
    ustar = _ustar(levels)
    if ustar is not None and ustar_from:
        ustar['flux'] = ustar_from
    short = short_years(data.fpc_df.index)
    left_out = {str(y) for y in short}
    budgets = chain_budgets(data)
    return {
        'record_version': RECORD_VERSION,
        'created': datetime.now().isoformat(timespec='seconds'),
        'software': _versions(),
        'inputs': [{'path': name, 'bytes': Path(p).stat().st_size, 'sha256': file_sha256(p)}
                   for p, name in zip(inputs, names_in_folder(inputs, folder), strict=True)],
        'input': _jsonable(input_format or {}),
        'site': _jsonable({
            'fluxcol': meta.fluxcol, 'outname': meta.outname, 'lat': meta.site_lat,
            'lon': meta.site_lon, 'utc_offset': meta.utc_offset,
            'nighttime_threshold': meta.nighttime_threshold,
            'daytime_accept_qcf_below': meta.daytime_accept_qcf_below,
            'nighttime_accept_qcf_below': meta.nighttime_accept_qcf_below,
            'time_resolution_minutes': _time_resolution(data.fpc_df.index),
        }),
        'roles': {m.role: {'column': m.column, 'unit': m.unit,
                           **({'chain_column': m.chain_column}
                              if m.chain_column != m.column else {})}
                  for m in getattr(meta, 'roles', ())},
        'preset': preset,
        'config': _config_fields(config) if config is not None else None,
        'levels': list(data.level_ids),
        'records': records,
        'quality_tests': _quality_tests(levels),
        'quality_rejections': _quality_rejections(levels),
        'storage': _storage(levels),
        'outliers': _outliers(data, config),
        'ustar': ustar,
        'gapfilling': _gapfilling(data),
        'gapfilling_scores': _without_years(_gapfilling_scores(levels), left_out),
        'gapfill_main': data.main_gapfill_method(),
        'partitioning': _partitioning(data, config),
        'partitioning_windows': _without_years(_partitioning_windows(levels), left_out),
        'decisions': _decisions(meta),
        'budget': {var: b.to_dict() for var, b in budgets.items()},
        'unfilled': _unfilled(budgets),
        'fallback': _fallback_records(data),
        'reference_sums': _reference_sums(data),
        'short_years': {str(y): n for y, n in short.items()},
        'bad_months': months_outside_limits(data),
    }


# ------------------------------------------------------------ methods text

def _ordinal(p) -> str:
    p = float(p)
    n = f"{p:g}"
    if p != int(p):
        return f"{n}th"
    i = int(p)
    suffix = 'th' if 10 <= i % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(i % 10, 'th')
    return f"{i}{suffix}"


def _join(items: list) -> str:
    items = [str(i) for i in items]
    if len(items) <= 1:
        return ''.join(items)
    return f"{', '.join(items[:-1])} and {items[-1]}"


def _records(n: int) -> str:
    return f"{n} record" if n == 1 else f"{n} records"


def _thr(value) -> str:
    return f"{float(value):.3f}"


def _cite(*keys) -> str:
    return '; '.join(_CITE[k] for k in keys)


_VM97_PARTS = {'SPIKE': 'spikes', 'AMPLITUDE_RESOLUTION': 'amplitude resolution',
               'DROPOUT': 'dropouts', 'ABSOLUTE_LIMITS': 'absolute limits',
               'SKEWKURT': 'skewness and kurtosis', 'DISCONTINUITIES': 'discontinuities'}


def _sentences_quality(tests: list, site: dict) -> list[tuple[str, tuple]]:
    items, keys = [], []
    vm97 = []
    for t in tests:
        if t == 'SSITC':
            items.append(f"steady state and integral turbulence characteristics "
                         f"({_cite('mauder2004')})")
            keys.append('mauder2004')
        elif t == 'COMPLETENESS':
            items.append("completeness of the raw data")
        elif t == 'SCF':
            items.append(f"size of the spectral correction factor ({_cite('sabbatini2018')})")
            keys.append('sabbatini2018')
        elif t == 'SIGNAL_STRENGTH':
            items.append("signal strength of the gas analyser")
        elif t == 'VM97_AOA_HF':
            items.append(f"angle of attack ({_cite('vickers1997')})")
            keys.append('vickers1997')
        elif t == 'VM97_NSHW_HF':
            items.append(f"steadiness of the horizontal wind ({_cite('vickers1997')})")
            keys.append('vickers1997')
        elif t.startswith('VM97_'):
            part = _VM97_PARTS.get(t[5:-3], t[5:-3].lower())
            if part not in vm97:
                vm97.append(part)
    if vm97:
        items.append(f"raw data screening for {_join(vm97)} ({_cite('vickers1997')})")
        keys.append('vickers1997')
    out = []
    if items:
        out.append((f"Each flux record was flagged with quality tests on the "
                    f"{_join(items)}.", tuple(dict.fromkeys(keys))))
    day, night = site['daytime_accept_qcf_below'], site['nighttime_accept_qcf_below']
    limit = (f"below {day}" if day == night
             else f"below {day} in daytime and below {night} at night")
    out.append((f"A record was kept where the combined quality flag (0 best, 2 worst) was "
                f"{limit}.", ()))
    return out


# Units of the fluxes with absolute limits. Their storage terms have the same unit.
_FLUX_UNITS = {'FC': ' umol m-2 s-1', 'LE': ' W m-2', 'H': ' W m-2', 'TAU': ' kg m-1 s-2'}


def _sentences_storage(st: dict, fluxcol=None) -> list[tuple[str, tuple]]:
    if st['set_storage_to_zero']:
        return [("No storage term was added to the flux.", ())]
    if st.get('n_set_to_zero'):
        return [(f"No storage term was added to the flux, because the storage term "
                 f"({st['storage_col']}) had no values.", ())]
    # The single-point storage terms of EddyPro have this name (SC_SINGLE, SH_SINGLE)
    height = (' from measurements at one height' if str(st['storage_col']).endswith('_SINGLE')
              else '')
    out = [(f"The storage term{height} ({st['storage_col']}) was added to the flux.", ())]
    if not st['gapfill_storage_term']:
        out.append(("Records without a storage value were removed.", ()))
    else:
        out.append((f"Missing storage values were filled with a rolling median "
                    f"({_records(st['n_filled'])}).", ()))
    if st.get('screen_storage_outliers'):
        so = st['storage_outlier_screening']
        lo, hi = so['limits']
        out.append((f"Storage values outside {lo:g} to {hi:g}{_FLUX_UNITS.get(fluxcol, '')} or more "
                    f"than {so['iqr_factor']:g} interquartile ranges from the quartiles of their "
                    f"time of day were removed ({_records(st['n_outliers'])}).", ()))
        if st['n_outliers']:
            limit = so['interpolation_limit']
            near = f" where the valid neighbours were at most {limit} apart" if limit else ''
            rest = ('filled with the rolling median' if st['gapfill_storage_term']
                    else 'left missing')
            out.append((f"Removed storage values were interpolated linearly{near} "
                        f"({_records(st['n_interpolated'])}), and else {rest}.", ()))
    if st['screen_storage_term']:
        sc = st['storage_screening']
        out.append((f"Spikes in the storage term were found with a Hampel filter on its double "
                    f"differences ({sc['n_sigma']:g} robust standard deviations, window "
                    f"{sc['window_length']}) and replaced by the mean of their block "
                    f"({_records(st['n_screened'])}).", ()))
    if st['concentration_col']:
        rs = st['restart_screening']
        out.append((f"After gaps in the concentration ({st['concentration_col']}), storage "
                    f"values were discarded until the concentration was again within "
                    f"{rs['n_sigma']:g} robust standard deviations of its median at the same "
                    f"time of day ({_records(st['n_discarded'])}).", ()))
    if st['concentration_valid']:
        out.append(("Concentration readings marked as invalid were treated as missing.", ()))
    return out


_OUTLIER_NAMES = {'OUTLIER_HAMPEL': 'Hampel filter', 'OUTLIER_ZSCORE': 'z-score',
                  'OUTLIER_ZSCOREROLLING': 'rolling z-score',
                  'OUTLIER_INCRZ': 'z-score of the increments', 'OUTLIER_LOCALSD': 'local SD',
                  'OUTLIER_LOF': 'local outlier factor', 'OUTLIER_ABSLIM': 'absolute limits',
                  'OUTLIER_TRIMLOW': 'trimming of low values',
                  'OUTLIER_MANUAL': 'manual removal', 'OUTLIER_NEGNIGHT': 'negative night',
                  'OUTLIER_NEGNIGHTS': 'negative nights', 'MISSING': 'missing values'}


def _sentences_decisions(decisions: list, fluxcol) -> list[tuple[str, tuple]]:
    # Only what was done: see AppliedDecision.has_effect
    decisions = [d for d in decisions if d['n_records'] is not None
                 and (d['n_records'] > 0 or d['action'] != 'remove')]
    flux = [d for d in decisions if d['variable'] == fluxcol]
    other = [d for d in decisions if d['variable'] != fluxcol]
    out = []
    if flux:
        n = sum(d['n_records'] for d in flux)
        verb = 'period of the flux was' if len(flux) == 1 else 'periods of the flux were'
        out.append((f"Before the outlier tests, {len(flux)} {verb} removed by hand "
                    f"({_records(n)} with data). The reason for each is in the decision log.",
                    ()))
    if other:
        counts = {}
        for d in other:
            counts[d['variable']] = counts.get(d['variable'], 0) + 1
        out.append((f"Input variables were changed by hand in {len(other)} "
                    f"period{'s' if len(other) != 1 else ''} "
                    f"({', '.join(f'{v}: {n}' for v, n in counts.items())}). The reason for "
                    f"each is in the decision log.", ()))
    return out


def _sentences_outliers(o: dict, minutes) -> list[tuple[str, tuple]]:
    h = o.get('hampel')
    if h is not None:
        out = []
        al = o.get('absolute_limits')
        if al:
            out.append((f"Records with {al['fluxcol']} (without the storage term) outside "
                        f"{al['min']:g} to {al['max']:g}{_FLUX_UNITS.get(al['fluxcol'], '')} were "
                        f"removed ({_records(al['n_removed'])}).", ()))
        window = h['window_length']
        if isinstance(window, int) and minutes:
            days = window * minutes / 1440
            window = f"{days:g} days" if days == int(days) else f"{window} records"
        elif isinstance(window, int):
            window = f"{window} records"
        day, night = h['n_sigma_daytime'], h['n_sigma_nighttime']
        sigma = (f"{day:g}" if day == night else f"{day:g} (daytime) and {night:g} (nighttime)")
        series = "double differences of the flux" if h['use_differencing'] else "flux"
        period = (", daytime and nighttime records separately"
                  if h['separate_day_night'] else "")
        repeat = ", repeated until no more outliers were found" if h['repeat'] else ""
        out.append((f"Outliers were removed with a Hampel filter on the {series} "
                    f"({_cite('papale2006')}): window {window}, {sigma} robust standard "
                    f"deviations{period}{repeat}.", ('papale2006',)))
        return out
    names = [_OUTLIER_NAMES.get(t, t) for t in o['tests']]
    if not names:
        return []
    return [(f"Outliers were removed with these tests, in this order: {_join(names)}.", ())]


def _sentences_ustar(u: dict) -> list[tuple[str, tuple]]:
    out = []
    if u.get('flux'):
        out.append((f"The u* thresholds are those of the CO2 flux ({u['flux']}) of the site.", ()))
    det = u.get('detection')
    if det is not None:
        mode, n = det['mode'], det['n_iter']
        if mode == 'oneflux':
            out.append((f"The u* threshold was detected per year with the moving point method "
                        f"({_cite('papale2006')}) and the change point method ({_cite('barr2013')}) "
                        f"as in ONEFlux 1.3.7 ({_cite('pastorello2020')}), with {n} bootstrap "
                        f"draws per method and year.",
                        ('papale2006', 'barr2013', 'pastorello2020')))
        elif mode == 'oneflux_mp':
            out.append((f"The u* threshold was detected per year with the moving point method "
                        f"({_cite('papale2006')}) as in ONEFlux 1.3.7 ({_cite('pastorello2020')}), "
                        f"with {n} bootstrap draws per year.", ('papale2006', 'pastorello2020')))
        elif mode == 'oneflux_cp':
            out.append((f"The u* threshold was detected per year with the change point method "
                        f"({_cite('barr2013')}) as in ONEFlux 1.3.7 ({_cite('pastorello2020')}), "
                        f"with {n} bootstrap draws per year.", ('barr2013', 'pastorello2020')))
        elif mode == 'reddyproc':
            out.append((f"The u* threshold was detected per year with the moving point method "
                        f"({_cite('papale2006')}) as in REddyProc 1.3.4 ({_cite('wutzler2018')}), "
                        f"with {n} bootstrap samples per year.", ('papale2006', 'wutzler2018')))
    labels = u['main_labels']
    pct, thr = u['percentiles'], u['thresholds']
    ttype = u['threshold_type']
    given = det is None and not u.get('flux')
    if given and ttype in ('cut', 'vut'):
        out.append(("Given u* thresholds were used.", ()))
    of = '' if det is None else ' of the bootstrap distribution'
    if ttype == 'cut':
        values = _join([_thr(thr[k]) for k in labels])
        out.append((f"A constant u* threshold (CUT) was used for all years, at the "
                    f"{_join([_ordinal(pct[k]) for k in labels])} percentile"
                    f"{'s' if len(labels) > 1 else ''}{of} ({values} m s-1).", ()))
    elif ttype == 'vut':
        mid = min(labels, key=lambda k: abs(pct[k] - 50))
        per_year = ', '.join(f"{y}: {_thr(v)}" for y, v in thr[mid].items())
        out.append((f"A variable u* threshold (VUT) was used, one per year, at the "
                    f"{_join([_ordinal(pct[k]) for k in labels])} percentile"
                    f"{'s' if len(labels) > 1 else ''}{of}. "
                    f"Thresholds at the {_ordinal(pct[mid])} percentile in m s-1: {per_year}.",
                    ()))
    elif ttype == 'constant' and not any(thr[k] for k in labels):
        return out + [("No u* filter was applied (threshold 0).", ())]
    elif ttype == 'constant':
        values = _join([f"{_thr(thr[k])} ({k})" for k in labels])
        out.append((f"Given u* thresholds were used: {values} m s-1.", ()))
    else:
        out.append((f"Given variable u* thresholds were used ({_join(labels)}).", ()))
    period = ("nighttime records (SW_IN below 10 W m-2 or missing)"
              if u['nighttime_only'] else "all records")
    out.append((f"The u* filter was applied to {period}: a record was kept where u* was "
                f"at or above the threshold.", ()))
    ref = u.get('reference')
    if ref is not None:
        out.append((f"The reference scenario ({ref['label']}) was selected by model efficiency "
                    f"among {u['n_reference_versions']} threshold percentiles as in ONEFlux "
                    f"({_cite('pastorello2020')}). For half-hourly data it is the "
                    f"{_ordinal(ref['percentile'])} percentile.", ('pastorello2020',)))
    return out


def _sentences_mds(mds: dict, lead: str) -> list[tuple[str, tuple]]:
    out = []
    mode = mds['mode']
    if mode == 'diive':
        out.append((f"{lead} marginal distribution sampling (MDS, "
                    f"{_cite('reichstein2005')}) with the rules of ONEFlux and, in daytime, "
                    f"the symmetric mean of {_cite('vekuri2023')}.",
                    ('reichstein2005', 'vekuri2023')))
    elif mode == 'oneflux':
        out.append((f"{lead} marginal distribution sampling (MDS, "
                    f"{_cite('reichstein2005')}) as in ONEFlux 1.3.7 "
                    f"({_cite('pastorello2020')}).", ('reichstein2005', 'pastorello2020')))
    else:
        out.append((f"{lead} marginal distribution sampling (MDS, "
                    f"{_cite('reichstein2005')}) as in REddyProc 1.3.4 "
                    f"({_cite('wutzler2018')}).", ('reichstein2005', 'wutzler2018')))
    if not mds['fill_long_gaps']:
        out.append(("Long gaps were left missing in the output, as in the FLUXNET product "
                    "of ONEFlux.", ()))
    return out


def _sentences_gapfilling(g: dict, main: str | None = None) -> list[tuple[str, tuple]]:
    """The main method first ("Gaps were filled with ..."), then the extra
    methods ("For comparison, ..."). Without a main method (older records)
    every method gets the first form."""
    order = ['mds', 'rf', 'xgb', 'xgbwn']
    if main in order:
        order.remove(main)
        order.insert(0, main)
    out = []
    for method in order:
        m = g.get(method)
        if m is None:
            continue
        lead = ("Gaps were filled with" if main is None or method == main
                else "For comparison, gaps were also filled with")
        out += _sentences_mds(m, lead) if method == 'mds' else _sentences_ml(method, m, lead)
    return out


def _sentences_ml(method: str, m: dict, lead: str) -> list[tuple[str, tuple]]:
    names = {'rf': ('random forest', 'breiman2001'), 'xgb': ('XGBoost', 'chen2016'),
             'xgbwn': ('XGBoost', 'chen2016')}
    name, key = names[method]
    trained = ("trained on the data of the year" if m.get('n_years') == 1 else
               "one per year trained on the data of that year and its neighbouring years")
    text = f"{lead} {name} models ({_cite(key)}), {trained}, with {m['n_features']} features"
    n_cand = m.get('n_candidate_features', m['n_features'])
    if n_cand > m['n_features']:
        text += f" selected from {n_cand}"
    keys = (key,)
    if method == 'xgbwn':
        text += (f". Gaps in wet nights were filled from a Lloyd-Taylor respiration model "
                 f"({_cite('lloyd1994')})")
        keys += ('lloyd1994',)
    if m['test_split'] == 'gaps':
        text += (f". The test error was calculated on artificial gaps with the lengths of "
                 f"the real gaps ({_cite('irvin2021')}), {m['test_size']:.0%} of the measured "
                 f"records")
        if len(m.get('scenarios') or []) > 1 and m.get('test_scenario'):
            text += (f" of the u* scenario {m['test_scenario']}, and on the same test records "
                     f"for the other u* scenarios")
        keys += ('irvin2021',)
    else:
        text += f". The test error was calculated on a random {m['test_size']:.0%} of the records"
    if m['random_state'] is not None:
        text += f" (random seed {m['random_state']})"
    return [(text + '.', keys)]


_GAPFILL_NAMES = {'mds': 'MDS', 'rf': 'random forest', 'xgb': 'XGBoost',
                  'xgbwn': 'XGBoost with the wet-night fill'}


def _sentences_partitioning(p: dict) -> list[tuple[str, tuple]]:
    of, rp = ('pastorello2020',), ('wutzler2018',)
    texts = {
        'nt_of': ("nighttime method", 'reichstein2005', "as in ONEFlux 1.3.7", of),
        'nt_dv': ("nighttime method", 'reichstein2005', "as in ONEFlux 1.3.7", of),
        'nt_rp': ("nighttime method", 'reichstein2005', "as in REddyProc 1.3.4", rp),
        'dt_of': ("daytime method", 'lasslop2010', "as in ONEFlux 1.3.7", of),
        'dt_dv': ("daytime method", 'lasslop2010', "as in ONEFlux 1.3.7", of),
        'dt_rp': ("daytime method", 'lasslop2010', "as in REddyProc 1.3.4", rp),
    }
    out = []
    for variant in ('nt_of', 'nt_dv', 'nt_rp', 'dt_of', 'dt_dv', 'dt_rp'):
        v = p.get(variant)
        if v is None:
            continue
        method, key, impl, impl_keys = texts[variant]
        text = (f"NEE was partitioned into GPP and RECO with the {method} ({_cite(key)}) "
                f"{impl} ({_cite(*impl_keys)})")
        if v.get('gapfill_method'):
            text += f", from the NEE gap-filled with {_GAPFILL_NAMES[v['gapfill_method']]}"
        if variant == 'dt_dv':
            text += (", with GPP set to 0 where ONEFlux gives no value because the incoming "
                     "radiation is 0")
        if v.get('reference'):
            text += (f". The reference GPP and RECO ({v['reference']}) were selected among "
                     f"the u* threshold versions as in ONEFlux")
        out.append((text + '.', (key,) + impl_keys))
    return out


def _sentences(record: dict) -> list[tuple[str, tuple]]:
    out = []
    site = record.get('site') or {}
    if 'L2' in (record.get('levels') or []):
        out += _sentences_quality(record.get('quality_tests') or [], site)
    if record.get('storage'):
        out += _sentences_storage(record['storage'], site.get('fluxcol'))
    out += _sentences_decisions(record.get('decisions') or [], site.get('fluxcol'))
    if record.get('outliers'):
        out += _sentences_outliers(record['outliers'], site.get('time_resolution_minutes'))
    if record.get('ustar'):
        out += _sentences_ustar(record['ustar'])
    out += _sentences_gapfilling(record.get('gapfilling') or {}, record.get('gapfill_main'))
    out += _sentences_partitioning(record.get('partitioning') or {})
    if out:
        diive = record['software']['diive']
        out.append((f"The fluxes were processed with diive {diive}.", ('diive',)))
    return out


def methods_text(record: dict) -> str:
    """Methods paragraph for a run record (Level 2 to Level 4.2).

    Args:
        record: Dict from :func:`run_record` (or read back from ``record.json``).

    Returns:
        The paragraph, empty when no level ran.
    """
    return ' '.join(text for text, _ in _sentences(record))


def references(record: dict) -> list[str]:
    """Publications cited by :func:`methods_text`, sorted by first author."""
    keys = {k for _, ks in _sentences(record) for k in ks}
    return sorted(REFERENCES[k] for k in keys)


# -------------------------------------------------------------- comparison

@dataclasses.dataclass(frozen=True)
class RecordChange:
    """One difference between two run records.

    ``flux`` is the name of the flux (``site.fluxcol`` of the record). ``key``
    is the dotted path of the changed value, e.g. ``'config.mds_mode'`` or
    ``'inputs.data/eddypro.csv'``, and ``'record'`` when the flux is in one
    run only. ``old`` and ``new`` are the values in the first and the second
    run, None where the value is missing. A missing ``config.*`` value is the
    ``FluxConfig`` default, because the record keeps only the fields that
    differ from it.
    """
    flux: str
    key: str
    old: object
    new: object


# Values that differ in every run and say nothing about the result.
_IGNORED = {'created', 'record_version'}

# Parts that a record of an older version does not have. That is not a change of the result.
_LATER = {'input', 'bad_months', 'short_years', 'unfilled', 'fallback', 'reference_sums',
          'out_of_date'}


def read_records(source) -> dict:
    """Run records by flux name.

    Args:
        source: A result folder of ``diive fluxchain run`` (``record.json`` in it), a
            ``record.json`` path, a record dict or a ``{flux: record}`` dict.

    Returns:
        ``{flux: record}``.
    """
    if not isinstance(source, dict):
        path = Path(source)
        if path.is_dir():
            path = path / 'record.json'
        source = json.loads(path.read_text(encoding='utf-8'))
    if 'record_version' in source:
        return {source['site']['fluxcol']: source}
    return dict(source)


def _flatten(value, prefix: str = '') -> dict:
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            out.update(_flatten(v, f"{prefix}.{k}" if prefix else str(k)))
        return out
    return {prefix: value}


def _comparable(record: dict) -> dict:
    """Record with the input files keyed by name, so a changed file shows as one
    key. A file in another folder is the same file."""
    record = {k: v for k, v in record.items() if k not in _IGNORED}
    inputs = record.get('inputs') or []
    record['inputs'] = {name: i['sha256'] for i, name
                        in zip(inputs, file_names(i['path'] for i in inputs), strict=True)}
    return record


def compare_records(old, new) -> list[RecordChange]:
    """List what changed between two runs.

    Compares every value of the records: versions, input file hashes, site
    settings, preset, ``FluxConfig`` fields, levels, record counts, quality
    tests and the records they rejected, storage, outlier and u* settings,
    thresholds, seeds, gap-filling with its test scores, and partitioning
    with its fit windows. Fluxes are matched by name. The time a record was
    created is not compared.

    Args:
        old: First run, as for :func:`read_records`.
        new: Second run, as for :func:`read_records`.

    Returns:
        The changes, by flux in the order of the first run, then by key.
    """
    old, new = read_records(old), read_records(new)
    changes = []
    for flux in list(old) + [f for f in new if f not in old]:
        if flux not in new or flux not in old:
            changes.append(RecordChange(flux, 'record', 'present' if flux in old else None,
                                        'present' if flux in new else None))
            continue
        one = {k for k in _LATER if (k in old[flux]) != (k in new[flux])}
        a, b = (_flatten(_comparable({k: v for k, v in r[flux].items() if k not in one}))
                for r in (old, new))
        # A record of an older version has no main sum. That is not a change of the result.
        main = {k for r in (a, b) for k in r if k.startswith('budget.')
                and (k.endswith('.main') or '.main_member.' in k)}
        skip = main if not (main & set(a) and main & set(b)) else set()
        for key in sorted((set(a) | set(b)) - skip):
            if a.get(key) != b.get(key):
                changes.append(RecordChange(flux, key, a.get(key), b.get(key)))
    return changes


def format_changes(changes: list[RecordChange]) -> str:
    """The changes as text, one line per change (``flux  key: old -> new``).

    A missing ``config.*`` value reads ``default``, any other missing value
    ``missing``.
    """
    if not changes:
        return 'No changes.'
    return '\n'.join(f"{c.flux}  {_change_text(c)}" for c in changes)


def _change_text(c: RecordChange) -> str:
    """``key: old -> new``, see :func:`format_changes`."""
    def show(value):
        if value is None:
            return 'default' if c.key.startswith('config.') else 'missing'
        return value if c.key == 'record' else json.dumps(value, ensure_ascii=False)

    return f"{c.key}: {show(c.old)} -> {show(c.new)}"
