"""
SHORT NAMES: FLUXNET-STYLE NAMES FOR THE MAIN CHAIN RESULTS
===========================================================
Exports the main results of the flux post-processing chain with short names
(``NEE``, ``NEE_F``, ``NEE_F_QC``, ``GPP_NT``, ``NEE_F_CUT_REF``, ...)
through a fixed mapping. The long internal names in ``data.fpc_df`` stay as
they are: they record the processing steps.

Naming convention
-----------------
The names follow the FLUXNET2015 / ONEFlux variable list
(``oneflux/metadata/var_info_definitions_hh.txt`` in ONEFlux 1.3.7): the
variable first, then the partitioning method (``NT``, ``DT``), then the u*
scenario (``CUT_REF``, ``VUT_REF``), and ``_QC`` last. ``_F`` marks a
gap-filled series, as in the FLUXNET and AmeriFlux names (``TA_F``,
``H_F_MDS``):

========================== ==================================================
Short name                 Content
========================== ==================================================
``NEE_<scen>``             Measured flux after the last quality level: the
                           Level 3.3 series of the u* scenario, not gap-filled.
``NEE_F_<scen>``           Gap-filled flux of the scenario, from ``method``.
``NEE_F_<scen>_QC``        Gap-filling flag of ``NEE_F_<scen>``, see below.
``NEE_<ref>``              Measured flux of the REF scenario.
``NEE_F_<ref>``            Gap-filled flux of the REF scenario.
``NEE_F_<ref>_QC``         Its gap-filling flag.
``GPP_NT_<scen>``          GPP of the nighttime partitioning of the scenario.
``RECO_NT_<scen>``         RECO of the nighttime partitioning.
``GPP_DT_<scen>``          GPP and RECO of the daytime partitioning, as above
``RECO_DT_<scen>``         (``DT`` in place of ``NT``).
``GPP_NT_<ref>``           REF of GPP and RECO (ONEFlux ``ure``), per
``RECO_NT_<ref>``          partitioning method.
========================== ==================================================

``NEE`` is the output name of the chain (``data.meta.outname``): ``NEE`` for
the CO2 flux ``FC``, else the flux column name (``H``, ``LE``, ``FCH4``,
...), so ``H``, ``H_F`` and ``H_F_QC`` follow the same pattern.
``<scen>`` is the Level 3.3 scenario label (``CUT_16``, ``CUT_50``,
``VUT_84``, ...) and ``<ref>`` the REF label (``CUT_REF`` or ``VUT_REF``).
The label ``CUT_NONE`` (no u* filter, used for H and LE) adds no suffix:
``H``, ``H_F``, ``H_F_QC``. Before Level 3.3 the measured flux of the last
level that ran is exported as ``NEE``.

The 40 versions that ``reference=True`` adds at Level 3.3 only serve the REF
selection and are not exported. Their REF is exported as ``NEE_F_<ref>``.

When two implementations of one partitioning method ran (e.g. nighttime
ONEFlux and nighttime REddyProc), the implementation tag stays in the name:
``GPP_NT_OF_CUT_50`` and ``GPP_NT_RP_CUT_50`` (``OF`` ONEFlux, ``RP``
REddyProc, ``DV`` diive). With one implementation per method the tag is left
out: ``GPP_NT_CUT_50``.

Gap-filling flag ``_F_QC``
--------------------------
``0`` = measured, NaN = not filled (or removed long gap). For MDS the other
values are the FLUXNET QC classes, as ONEFlux writes them (``NEE_VUT_REF_QC``):
``1`` = good quality gap-fill, ``2`` = medium, ``3`` = poor. The long
``FLAG_..._gfMDS_ISFILLED`` column holds a more detailed MDS flag (method
and time window); the export collapses it to these classes. For random
forest and XGBoost the values are those of their ``FLAG_..._ISFILLED``
column: ``1`` = filled by the model with all features, ``2`` = filled by the
fallback model, and ``3`` = wet-night fill (``run_level41_xgb_wetnight``).

.. important::

    In FLUXNET2015, ``NEE_CUT_16`` is the 16th percentile of NEE across the
    40 u* versions, and ``NEE_CUT_USTAR50`` the NEE at the 50th percentile u*
    threshold. Here ``_CUT_16`` is the scenario label of the chain: the flux
    filtered with the 16th percentile u* threshold. diive does not compute
    the FLUXNET percentiles across versions.

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from diive.flux.postprocessingchain.container import FluxLevelData

#: Gap-filling methods of Level 4.1 that can give ``_F``.
GAPFILLING_METHODS = ('mds', 'rf', 'xgb', 'xgbwn')

#: Scenario label that adds no suffix (no u* filter, used for H and LE).
NO_USTAR_LABEL = 'CUT_NONE'

#: Partitioning products exported per variant.
_PRODUCTS = ('GPP', 'RECO')


def short_name_mapping(data: FluxLevelData, method: str | None = None) -> dict[str, str]:
    """Fixed mapping from the long ``fpc_df`` names to the short FLUXNET-style names.

    See the module docstring for the naming convention and the meaning of
    the ``_F_QC`` flag.

    Args:
        data: Chain result after Level 3.3 or later (also after an earlier
            level, then only the measured flux is mapped).
        method: Level 4.1 gap-filling method that gives ``_F``: ``'mds'``,
            ``'rf'``, ``'xgb'`` or ``'xgbwn'``. ``None`` (default): the main
            method of the result (``data.main_gapfill_method()``). The REF scenario
            is selected among the MDS fills. With another method,
            ``NEE_F_CUT_REF`` is that method's fill of the REF scenario, if
            the method ran on it.

    Returns:
        ``{long_name: short_name}`` in export order. ``data.fpc_df`` holds every
        long name.

    Raises:
        ValueError: If ``method`` is unknown or has no results while another
            Level 4.1 method has, or if two long names give the same short
            name.
        RuntimeError: If no level has run, or a long name is not in
            ``data.fpc_df``.

    Example::

        mapping = short_name_mapping(data)
        # {'NEE_L3.1_L3.3_CUT_50_QCF': 'NEE_CUT_50',
        #  'NEE_L3.1_L3.3_CUT_50_QCF_gfMDS': 'NEE_F_CUT_50',
        #  'FLAG_NEE_L3.1_L3.3_CUT_50_QCF_gfMDS_ISFILLED': 'NEE_F_CUT_50_QC', ...}
    """
    return {long: short for long, short, _ in _entries(data, method)}


def short_name_df(data: FluxLevelData, method: str | None = None) -> pd.DataFrame:
    """The main chain results with short FLUXNET-style names.

    Takes the columns of :func:`short_name_mapping` from ``data.fpc_df`` and
    renames them. For MDS the gap-filling flag is collapsed to the FLUXNET QC
    classes 0 to 3 (see the module docstring), all other values are copied
    unchanged. ``data`` is not changed: the long names stay in
    ``data.fpc_df``.

    Args:
        data: Chain result, as for :func:`short_name_mapping`.
        method: Level 4.1 gap-filling method that gives ``_F``. ``None``
            (default): the main method of the result.

    Returns:
        DataFrame with the short names as columns, on the index of
        ``data.fpc_df``.

    Raises:
        ValueError: As :func:`short_name_mapping`.
        RuntimeError: As :func:`short_name_mapping`.

    Example::

        df = short_name_df(data)
        df[['NEE_CUT_50', 'NEE_F_CUT_50', 'NEE_F_CUT_50_QC']]
    """
    out = {}
    for long, short, kind in _entries(data, method):
        series = data.fpc_df[long]
        if kind == 'qc_mds':
            series = _mds_qc(series)
        out[short] = series.rename(short)
    return pd.DataFrame(out, index=data.fpc_df.index)


#: Units of the chain results per flux, as in the EddyPro FLUXNET files.
_UNITS = {'FC': 'umol m-2 s-1', 'LE': 'W m-2', 'H': 'W m-2'}

_PARTS = {'NT': 'nighttime method', 'DT': 'daytime method'}

#: The implementation in the long name of a partitioning result (``GPP_NT_OF_CUT_50``).
_IMPLEMENTATIONS = {'OF': 'ONEFlux', 'RP': 'REddyProc', 'DV': 'diive'}


def results_table(fluxes: dict[str, FluxLevelData]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The main results of one or more fluxes in one table with short names,
    and a description of its columns.

    The columns are those of :func:`short_name_df`. Per flux, the u* scenario of
    the 50th percentile (``CUT_50`` or ``VUT_50``) is first, then the other
    scenarios, then the REF.

    Args:
        fluxes: ``{flux: chain result}``.

    Returns:
        ``(table, columns)``. ``columns`` has one row per column of the table:
        ``column`` (short name), ``flux``, ``unit`` (empty if diive does not
        know it), ``content`` and ``name_in_data`` (the long name).
    """
    from diive.flux.postprocessingchain.record import _GAPFILL_NAMES
    frames, rows = [], []
    for flux, data in fluxes.items():
        frame = short_name_df(data)
        entries = {short: (long, kind) for long, short, kind in _entries(data, None)}
        labels = {short: _scenario_label(short) for short in frame.columns}
        order = list(dict.fromkeys(labels.values()))
        order.sort(key=lambda s: (s.endswith('_REF'), not s.endswith('_50')))  # stable
        names = sorted(frame.columns, key=lambda c: order.index(labels[c]))
        frames.append(frame[names])
        method = data.main_gapfill_method()
        for short in names:
            long, kind = entries[short]
            var, label = data.meta.outname, labels[short]
            scenario = f", u* scenario {label}" if label else ''
            unit = _UNITS.get(flux, '')
            if kind == 'measured':
                text = f"Measured {var} after the quality control{scenario}"
            elif kind == 'gapfilled':
                text = f"Gap-filled {var} ({_GAPFILL_NAMES.get(method, method)}){scenario}"
            elif kind == 'partitioned':
                product, part = short.split('_')[:2]
                tag = _IMPLEMENTATIONS.get(long.split('_')[2])
                text = (f"{product}, {_PARTS.get(part, part)}" + (f" ({tag})" if tag else '')
                        + scenario)
            else:
                filled = ('1 good, 2 medium, 3 poor gap-filling' if kind == 'qc_mds' else
                          '1 filled by the model, 2 by the fallback model, 3 by the wet-night model')
                text, unit = f"Origin of the values: 0 measured, {filled}{scenario}", 'flag'
            rows.append({'column': short, 'flux': flux, 'unit': unit, 'content': text,
                         'name_in_data': long})
    return pd.concat(frames, axis=1), pd.DataFrame(rows)


def _scenario_label(short: str) -> str:
    """The u* scenario in a short name, for example ``'CUT_50'``, or ``''``."""
    found = re.search(r'_((?:CUT|VUT)_[A-Za-z0-9]+)(?:_QC)?$', short)
    return found.group(1) if found else ''


def _suffix(label: str) -> str:
    return '' if label == NO_USTAR_LABEL else f'_{label}'


def _entries(data: FluxLevelData, method: str | None) -> list[tuple[str, str, str]]:
    if method is None:
        # Before Level 4.1 there is no main method, and no _F column to map.
        method = data.main_gapfill_method() or 'mds'
    """``(long, short, kind)`` of every exported column, in export order."""
    if method not in GAPFILLING_METHODS:
        raise ValueError(f"method={method!r} is not a Level 4.1 gap-filling method. "
                         f"Use one of {list(GAPFILLING_METHODS)}.")
    lvl = data.levels
    var = data.meta.outname
    entries: list[tuple[str, str, str]] = []

    filtered = lvl.filteredseries_level33_qcf
    if not filtered:
        if data.filteredseries is None:
            raise RuntimeError("short names need a chain result: no level has run.")
        entries.append((str(data.filteredseries.name), var, 'measured'))
        return _checked(data, entries)

    rec = lvl.ustar_scenarios
    helpers = set(rec.reference_labels) - set(rec.main_labels) if rec is not None else set()
    scenarios = [s for s in filtered if s not in helpers]
    ref = lvl.ustar_reference
    # The REF scenario is exported as REF. If it is also a requested scenario,
    # its measured and machine-learning series are already exported under its
    # own label, and a long name can have only one short name.
    ref_own = ref is not None and ref.scenario not in scenarios

    for s in scenarios:
        entries.append((str(filtered[s].name), f'{var}{_suffix(s)}', 'measured'))
    if ref_own:
        entries.append((str(filtered[ref.scenario].name), f'{var}_{ref.label}', 'measured'))

    methods = lvl.level41_methods()
    if methods:
        if method not in methods:
            raise ValueError(f"No Level 4.1 results of method={method!r}. "
                             f"The chain has: {list(methods)}.")
        gapfilled = data.gapfilled_cols()[method]
        kind = 'qc_mds' if method == 'mds' else 'qc'
        for s in scenarios:
            if s in gapfilled:
                entries += [(gapfilled[s], f'{var}_F{_suffix(s)}', 'gapfilled'),
                            (_flag_col(methods[method][s]), f'{var}_F{_suffix(s)}_QC', kind)]
        if ref is not None:
            if method == 'mds':
                ref_cols = (ref.gapfilled_col, ref.flag_col)
            elif ref_own and ref.scenario in gapfilled:
                ref_cols = (gapfilled[ref.scenario], _flag_col(methods[method][ref.scenario]))
            else:
                ref_cols = None
            if ref_cols is not None:
                entries += [(ref_cols[0], f'{var}_F_{ref.label}', 'gapfilled'),
                            (ref_cols[1], f'{var}_F_{ref.label}_QC', kind)]

    variants = list(dict.fromkeys([*lvl.level42_variants(), *lvl.partitioning_reference]))
    per_method: dict[str, int] = {}
    for v in variants:
        part = v.split('_')[0]
        per_method[part] = per_method.get(part, 0) + 1
    partitioned = data.partitioned_cols() if lvl.has_level42() else {}
    for v in variants:
        part, tag = (x.upper() for x in v.split('_'))
        short_part = f'{part}_{tag}' if per_method[v.split('_')[0]] > 1 else part
        for s in scenarios:
            if s in partitioned.get(v, {}):
                for product in _PRODUCTS:
                    entries.append((f'{product}_{part}_{tag}_{s}',
                                    f'{product}_{short_part}{_suffix(s)}', 'partitioned'))
        pref = lvl.partitioning_reference.get(v)
        if pref is not None:
            for product in _PRODUCTS:
                entries.append((pref.columns[product],
                                f'{product}_{short_part}_{pref.label}', 'partitioned'))
    return _checked(data, entries)


def _flag_col(instance) -> str:
    """The gap-filling flag column of a Level 4.1 instance, as merged into ``fpc_df``."""
    from diive.flux.postprocessingchain.levels.level41 import _extract_gapfilling_flag_col
    col = _extract_gapfilling_flag_col(instance.gapfilling_df_)
    if col is None:
        raise RuntimeError("No unique FLAG_*_ISFILLED column in a Level 4.1 result.")
    return col


def _checked(data: FluxLevelData, entries: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
    """Raise on a short name used twice, a long name used twice or a long name not in fpc_df."""
    shorts: dict[str, list[str]] = {}
    longs: dict[str, list[str]] = {}
    for long, short, _ in entries:
        shorts.setdefault(short, []).append(long)
        longs.setdefault(long, []).append(short)
    clashes = {s: ls for s, ls in shorts.items() if len(ls) > 1}
    if clashes:
        raise ValueError("Short name collision: "
                         + "; ".join(f"{s!r} from {ls}" for s, ls in clashes.items()))
    doubles = {lg: ss for lg, ss in longs.items() if len(ss) > 1}
    if doubles:
        raise ValueError("One long name would get two short names: "
                         + "; ".join(f"{lg!r} -> {ss}" for lg, ss in doubles.items()))
    missing = [long for long in longs if long not in data.fpc_df.columns]
    if missing:
        raise RuntimeError(f"Columns not in data.fpc_df: {missing}")
    return entries


def _mds_qc(flag: pd.Series) -> pd.Series:
    """FLUXNET QC 0-3 from the detailed MDS flag (method * 1000 + time window)."""
    from diive.gapfilling.similarity import mds_quality_from
    f = flag.to_numpy(dtype=float)
    qc = np.full(f.shape, np.nan)
    ok = np.isfinite(f)
    qc[ok] = mds_quality_from(f[ok] // 1000, f[ok] % 1000)
    return pd.Series(qc, index=flag.index, name=flag.name)
