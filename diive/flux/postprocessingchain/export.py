"""
POSTPROCESSINGCHAIN.EXPORT: WRITE THE DATA OF A RESULT FOLDER TO CSV
====================================================================

Write the data of a result folder of ``diive fluxchain run`` to CSV files,
for tools that cannot read Parquet.

Part of the diive library: https://github.com/holukas/diive

:func:`export_csv` writes ``data.csv``, the table of ``data.parquet``: the
input columns and the results of all fluxes and all levels. With
``levels=True`` it also writes one file per flux and saved level,
``chain_<flux>_<level>.csv``. :func:`level_data` gives the table of such a
file.

``data.parquet`` holds all columns that the levels add to the data (flags,
u* scenarios, gap-filled fluxes, partitioning results, REF). The saved
levels in ``chain/<flux>/`` also hold the other values of the level objects
on the timestamps of the data, which ``data.parquet`` does not hold. For
example, the MDS gap-filling saves its predictions, their standard
deviation, the method, the time window and the quality of each record, and
the long-gap mask. A level file gives these values. Their column name is
the place of the value in the level object, for example
``level41_mds/CUT_50/_gapfilling_df/.PREDICTIONS_QUALITY``.

Not written: the tables of the levels that are not on the timestamps of the
data (for example scores per time resolution) and the trained models.

Example::

    from diive.flux.postprocessingchain.export import export_csv
    paths = export_csv('CH-LAE_fluxchain.diive', levels=True)
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from diive.flux.postprocessingchain.levelstore import LEVELS

#: File name of the table of ``data.parquet``.
DATA_CSV = 'data.csv'

#: File names of the main results with short names, and of the units and content
#: of their columns. ``diive fluxchain run`` writes both.
RESULTS_CSV, RESULTS_COLUMNS_CSV = 'results.csv', 'results_columns.csv'

# Encoding of the level store (levelstore.py): hidden columns start with
# '__', a driver added to full_df is saved as '__full__<name>', and a
# reference to a column is ['fpc' | 'full' | 'hidden', name, ...].
_HIDDEN = '__'
_HIDDEN_FULL = '__full__'
_REF_KINDS = ('fpc', 'full', 'hidden')


def level_csv_name(flux: str, level: str) -> str:
    """File name of the level file of one flux and level, ``chain_<flux>_<level>.csv``."""
    return f'chain_{flux}_{level}.csv'


def level_data(folder, level: str) -> pd.DataFrame:
    """The data of one saved level of one flux, as in its level file.

    Args:
        folder: Folder of the flux in the result folder, ``chain/<flux>``.
        level: A saved level, for example ``'L4.1'``.

    Returns:
        The columns that the level added to the data, then the other values
        of the level objects on the timestamps of the data. These columns
        have the place of the value in the level object as their name, for
        example ``level41_mds/CUT_50/_gapfilling_df/.PREDICTIONS``.

    Raises:
        FileNotFoundError: If the level is not saved in ``folder``.
    """
    from diive.core.io.files import load_parquet
    level_folder = Path(folder) / level
    state_file = level_folder / 'state.json'
    if not state_file.is_file():
        raise FileNotFoundError(f"Level {level} is not saved in {folder}.")
    state = json.loads(state_file.read_text(encoding='utf-8'))
    frame = load_parquet(level_folder / 'data.parquet', output_middle_timestamp=False,
                         sanitize_timestamp=False)
    names = _hidden_names(state.get('objects', {}))
    rename, used = {}, set(frame.columns)
    for col in frame.columns:
        col = str(col)
        if not col.startswith(_HIDDEN):
            continue
        if col.startswith(_HIDDEN_FULL):
            name = col[len(_HIDDEN_FULL):]
        else:
            name = names.get(col, col)
        new, n = name, 1
        while new in used:
            n += 1
            new = f'{name} ({n})'
        used.add(new)
        rename[col] = new
    return frame.rename(columns=rename)


def export_csv(result, out=None, levels: bool = False, fluxes=None, level: str | None = None,
               na_rep: str = '', force: bool = False) -> list[Path]:
    """Write the data of a result folder of ``diive fluxchain run`` to CSV files.

    The first column is the timestamp of the data, with its name, for
    example ``TIMESTAMP_MIDDLE`` (data read from EddyPro files) or
    ``TIMESTAMP_END``, as ``YYYY-MM-DD hh:mm:ss``. The values keep their full
    precision: each number is written with all the digits that are
    necessary to read back the same number. In pandas, read the files with
    ``float_precision='round_trip'``: the default parser of pandas can
    change the last digit.

    Args:
        result: The result folder, for example ``CH-LAE_fluxchain.diive``.
        out: Folder for the CSV files. Default None: the result folder.
            diive makes the folder if necessary.
        levels: Also write one file per flux and saved level,
            ``chain_<flux>_<level>.csv`` (see :func:`level_data`).
        fluxes: Names of the fluxes for the level files, for example
            ``['FC']``. Default None: all fluxes. A value sets
            ``levels=True``.
        level: Write the level files of this level only, for example
            ``'L4.1'``, and not ``data.csv``. Default None: all saved levels.
            A value sets ``levels=True``. A flux that did not save this level
            gets no file.
        na_rep: Text for missing values. Default: an empty field. FLUXNET
            files use ``'-9999'``.
        force: Replace CSV files that exist. Default False: if one of the
            files exists, nothing is written.

    Returns:
        The paths of the files written, ``data.csv`` first (not with ``level``).

    Raises:
        FileNotFoundError: If ``result`` is not a folder.
        ValueError: If ``result`` is not a result folder, a flux is not in
            it, or no selected flux saved ``level``.
        FileExistsError: If a file exists and ``force`` is False.
    """
    from diive.core.io.project import load_project
    from diive.flux.postprocessingchain.resultview import read_result
    from diive.flux.postprocessingchain.site import select_fluxes
    info_ = read_result(result)
    levels = levels or fluxes is not None or level is not None
    out = info_.folder if out is None else Path(out)

    jobs = []  # (path, flux folder, level)
    if levels:
        if level is not None and level not in LEVELS:
            raise ValueError(f"Level {level!r} is not valid. Valid: {list(LEVELS)}.")
        names = select_fluxes(fluxes, info_.fluxes, f"{info_.folder}: No flux")
        for name in names:
            flux = info_.fluxes[name]
            for lv in flux.saved:
                if level is None or lv == level:
                    jobs.append((out / level_csv_name(name, lv), flux.folder, lv))
        if level is not None and not jobs:
            raise ValueError(f"No flux {names} saved level {level} in {info_.folder}.")

    paths = ([out / DATA_CSV] if level is None else []) + [path for path, _, _ in jobs]
    existing = [p for p in paths if p.exists()]
    if existing and not force:
        raise FileExistsError(f"These files exist: {', '.join(str(p) for p in existing)}. "
                              f"Nothing was written. Use force=True (--force) to replace them.")
    out.mkdir(parents=True, exist_ok=True)
    if level is None:
        _write_csv(load_project(info_.folder).data, paths[0], na_rep)
    for path, folder, lv in jobs:
        _write_csv(level_data(folder, lv), path, na_rep)
    return paths


def write_results(folder, fluxes: dict) -> None:
    """Write the main results with short names to ``results.csv`` in ``folder``,
    and the unit and content of each column to ``results_columns.csv`` (see
    :func:`~diive.flux.postprocessingchain.shortnames.results_table`).

    Args:
        folder: The result folder.
        fluxes: ``{flux: chain result}``.
    """
    from diive.flux.postprocessingchain.shortnames import results_table
    table, columns = results_table(fluxes)
    _write_csv(table, Path(folder) / RESULTS_CSV, '')
    columns.to_csv(Path(folder) / RESULTS_COLUMNS_CSV, index=False, lineterminator='\n')


def _write_csv(df: pd.DataFrame, path: Path, na_rep: str) -> None:
    # pandas writes each float with the shortest text that reads back as the
    # same number, so the values keep their full precision.
    df.to_csv(path, na_rep=na_rep, index=True, index_label=df.index.name or 'TIMESTAMP',
              date_format='%Y-%m-%d %H:%M:%S', lineterminator='\n')


def _is_ref(o) -> bool:
    return (isinstance(o, list) and len(o) in (2, 3) and o[0] in _REF_KINDS
            and isinstance(o[1], str))


def _is_pairs(o) -> bool:
    return bool(o) and all(isinstance(i, list) and len(i) == 2 and isinstance(i[0], str)
                           and not _is_ref(i) for i in o)


def _label(value) -> str:
    from diive.flux.postprocessingchain.levelstore import _dec
    value = _dec(value)
    return '/'.join(map(str, value)) if isinstance(value, tuple) else str(value)


def _hidden_names(objects) -> dict[str, str]:
    """Readable names of the hidden columns of a level: the place of each
    value in the saved level objects (``state.json``), for example
    ``level41_mds/CUT_50/_gapfilling_df/.PREDICTIONS``. A column used at
    more than one place gets the name of the first place."""
    names: dict[str, str] = {}

    def add(ref, name):
        if ref[0] == 'hidden':
            names.setdefault(ref[1], name)

    def walk(o, path):
        if _is_ref(o):
            add(o, path)
        elif isinstance(o, list):
            if _is_pairs(o):
                for key, value in o:
                    walk(value, f'{path}/{key}')
            else:
                for value in o:
                    walk(value, path)
        elif isinstance(o, dict):
            if '__frame__' in o:  # a frame of a level object, with its column labels
                cols = o.get('columns')
                labels = cols.get('values') if isinstance(cols, dict) else None
                for i, ref in enumerate(o['__frame__']):
                    if _is_ref(ref):
                        label = _label(labels[i]) if labels and i < len(labels) else str(i)
                        add(ref, f'{path}/{label}')
            elif '__series__' in o:
                if _is_ref(o['__series__']):
                    add(o['__series__'], path)
            elif 'ref' in o and _is_ref(o['ref']):  # a series of the level results
                add(o['ref'], path)
            elif 'mask' in o and isinstance(o['mask'], str):  # timestamps as a mask
                add(['hidden', o['mask']], path)
            elif isinstance(o.get('columns'), list):  # a frame of the level results
                for ref in o['columns']:
                    if _is_ref(ref):
                        label = _label(ref[2]) if len(ref) > 2 else ref[1]
                        add(ref, f'{path}/{label}')
            else:
                for key, value in o.items():
                    # 'vars' holds the fields of a saved object: leave it out of the name
                    walk(value, path if key in ('vars', '__object__') else f'{path}/{key}')

    walk(objects, '')
    return {col: name.lstrip('/') for col, name in names.items()}
