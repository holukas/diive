"""
POSTPROCESSINGCHAIN.RECORD: RUN RECORD AND METHODS TEXT
=======================================================

A run record says how a chain result was made: software versions, input file
hashes, site settings, the ``FluxConfig`` and preset, record counts per
level, the u* thresholds and the gap-filling settings with their random
seeds. :func:`run_record` reads it from a finished :class:`FluxLevelData`, so
it works for ``run_chain`` and for composable pipelines. The record is a
JSON-safe dict. :func:`run_site` writes it to ``record.json`` in the result
folder.

:func:`methods_text` writes a methods paragraph from a record (Level 3.3 and
Level 4.1 so far), and :func:`references` lists the publications it cites.
Every sentence comes from a record value, so the text describes the run, not
the defaults.

Example::

    data = run_chain(data, config)
    record = run_record(data, config=config)
    print(methods_text(record))
    print('\\n'.join(references(record)))

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib.metadata
import platform
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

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
    'lloyd1994': "Lloyd, J. and Taylor, J. A. (1994). On the temperature dependence of soil "
                 "respiration. Functional Ecology 8, 315-323. https://doi.org/10.2307/2389824",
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
    'vekuri2023': "Vekuri, H. et al. (2023). A widely-used eddy covariance gap-filling method "
                  "creates systematic bias in carbon balance estimates. Scientific Reports 13, "
                  "1720. https://doi.org/10.1038/s41598-023-28827-2",
    'wutzler2018': "Wutzler, T. et al. (2018). Basic and extensible post-processing of eddy "
                   "covariance flux data with REddyProc. Biogeosciences 15, 5015-5030. "
                   "https://doi.org/10.5194/bg-15-5015-2018",
}

_CITE = {
    'barr2013': 'Barr et al. 2013', 'breiman2001': 'Breiman 2001',
    'chen2016': 'Chen and Guestrin 2016', 'irvin2021': 'Irvin et al. 2021',
    'lloyd1994': 'Lloyd and Taylor 1994', 'papale2006': 'Papale et al. 2006',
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


def _gapfilling(levels) -> dict:
    out = {}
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
                         n_features=len(features), n_candidate_features=len(candidates),
                         features=features)
        out[method] = entry
    return _jsonable(out)


def run_record(data, config=None, preset: str | None = None, inputs=None) -> dict:
    """Record of how a chain result was made, as a JSON-safe dict.

    The record reads the settings from the level objects of ``data``, so it
    describes what ran, also in a composable pipeline without a
    ``FluxConfig``.

    Args:
        data: Result of ``run_chain`` or of the last ``run_level*`` call.
        config: The ``FluxConfig`` of the run (after the preset), if there is
            one. Its non-default fields go into the record.
        preset: Name of the preset the run used, if any.
        inputs: Paths of the input files. Their size and SHA-256 go into the
            record.

    Returns:
        Dict with the keys ``record_version``, ``created``, ``software``,
        ``inputs``, ``site``, ``preset``, ``config``, ``levels``,
        ``records``, ``ustar`` (None before Level 3.3), ``gapfilling``
        (per Level 4.1 method) and ``partitioning`` (scenarios per Level 4.2
        variant).
    """
    meta = data.meta
    levels = data.levels
    records = {
        'total': int(len(data.fpc_df)),
        'L2': _count(levels.filteredseries_level2_qcf),
        'L3.1': _count(levels.filteredseries_level31_qcf),
        'L3.2': _count(levels.filteredseries_level32_qcf),
        'L3.3': {k: _count(s) for k, s in levels.filteredseries_level33_qcf.items()},
    }
    return {
        'record_version': RECORD_VERSION,
        'created': datetime.now().isoformat(timespec='seconds'),
        'software': _versions(),
        'inputs': [{'path': str(p), 'bytes': Path(p).stat().st_size, 'sha256': file_sha256(p)}
                   for p in (inputs or [])],
        'site': _jsonable({
            'fluxcol': meta.fluxcol, 'outname': meta.outname, 'lat': meta.site_lat,
            'lon': meta.site_lon, 'utc_offset': meta.utc_offset,
            'nighttime_threshold': meta.nighttime_threshold,
            'daytime_accept_qcf_below': meta.daytime_accept_qcf_below,
            'nighttime_accept_qcf_below': meta.nighttime_accept_qcf_below,
        }),
        'preset': preset,
        'config': _config_fields(config) if config is not None else None,
        'levels': list(data.level_ids),
        'records': records,
        'ustar': _ustar(levels),
        'gapfilling': _gapfilling(levels),
        'partitioning': _jsonable({v: list(d) for v, d in levels.level42_variants().items()}),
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


def _thr(value) -> str:
    return f"{float(value):.3f}"


def _cite(*keys) -> str:
    return '; '.join(_CITE[k] for k in keys)


def _sentences_ustar(u: dict) -> list[tuple[str, tuple]]:
    out = []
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
    if ttype == 'cut':
        values = _join([_thr(thr[k]) for k in labels])
        out.append((f"A constant u* threshold (CUT) was used for all years, at the "
                    f"{_join([_ordinal(pct[k]) for k in labels])} percentile"
                    f"{'s' if len(labels) > 1 else ''} of the bootstrap distribution "
                    f"({values} m s-1).", ()))
    elif ttype == 'vut':
        mid = labels[len(labels) // 2]
        per_year = ', '.join(f"{y}: {_thr(v)}" for y, v in thr[mid].items())
        out.append((f"A variable u* threshold (VUT) was used, one per year, at the "
                    f"{_join([_ordinal(pct[k]) for k in labels])} percentile"
                    f"{'s' if len(labels) > 1 else ''} of the bootstrap distribution. "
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


def _sentences_gapfilling(g: dict) -> list[tuple[str, tuple]]:
    out = []
    mds = g.get('mds')
    if mds is not None:
        mode = mds['mode']
        if mode == 'diive':
            out.append((f"Gaps were filled with marginal distribution sampling (MDS, "
                        f"{_cite('reichstein2005')}) with the rules of ONEFlux and, in daytime, "
                        f"the symmetric mean of {_cite('vekuri2023')}.",
                        ('reichstein2005', 'vekuri2023')))
        elif mode == 'oneflux':
            out.append((f"Gaps were filled with marginal distribution sampling (MDS, "
                        f"{_cite('reichstein2005')}) as in ONEFlux 1.3.7 "
                        f"({_cite('pastorello2020')}).", ('reichstein2005', 'pastorello2020')))
        else:
            out.append((f"Gaps were filled with marginal distribution sampling (MDS, "
                        f"{_cite('reichstein2005')}) as in REddyProc 1.3.4 "
                        f"({_cite('wutzler2018')}).", ('reichstein2005', 'wutzler2018')))
        if not mds['fill_long_gaps']:
            out.append(("Long gaps were left missing in the output, as in the FLUXNET product "
                        "of ONEFlux.", ()))
    names = {'rf': ('random forest', 'breiman2001'), 'xgb': ('XGBoost', 'chen2016'),
             'xgbwn': ('XGBoost', 'chen2016')}
    for method in ('rf', 'xgb', 'xgbwn'):
        m = g.get(method)
        if m is None:
            continue
        name, key = names[method]
        text = (f"Gaps were filled with {name} models ({_cite(key)}), one per year trained on "
                f"the data of that year and its neighbouring years, with {m['n_features']} "
                f"features")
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
                     f"the real gaps ({_cite('irvin2021')}), {m['test_size']:.0%} of the records")
            keys += ('irvin2021',)
        else:
            text += f". The test error was calculated on a random {m['test_size']:.0%} of the records"
        if m['random_state'] is not None:
            text += f" (random seed {m['random_state']})"
        out.append((text + '.', keys))
    return out


def _sentences(record: dict) -> list[tuple[str, tuple]]:
    out = []
    if record.get('ustar'):
        out += _sentences_ustar(record['ustar'])
    out += _sentences_gapfilling(record.get('gapfilling') or {})
    if out:
        diive = record['software']['diive']
        out.append((f"The fluxes were processed with diive {diive}.", ('diive',)))
    return out


def methods_text(record: dict) -> str:
    """Methods paragraph for a run record (Level 3.3 and Level 4.1).

    Args:
        record: Dict from :func:`run_record` (or read back from ``record.json``).

    Returns:
        The paragraph, empty when the run has neither level.
    """
    return ' '.join(text for text, _ in _sentences(record))


def references(record: dict) -> list[str]:
    """Publications cited by :func:`methods_text`, sorted by first author."""
    keys = {k for _, ks in _sentences(record) for k in ks}
    return sorted(REFERENCES[k] for k in keys)
