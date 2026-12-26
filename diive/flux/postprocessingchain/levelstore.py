"""
POSTPROCESSINGCHAIN.LEVELSTORE: SAVE AND LOAD LEVEL RESULTS
===========================================================

Save the start data and each level result of the flux chain, and load them again.

Part of the diive library: https://github.com/holukas/diive

The chain can then continue later, in another process, with the same numbers
as one full run. Folder layout (one folder per flux)::

    <folder>/
      init.parquet     # full_df after init_flux_data (not if share_start removed it)
      init.json        # FluxMeta, start columns of fpc_df, time step, data hash
      L2/   data.parquet  state.json
      L3.1/ data.parquet  state.json
      L3.2/ data.parquet  state.json
      L3.3/ data.parquet  state.json
      L4.1/ data.parquet  state.json  tables/  models/
      L4.2/ data.parquet  state.json  tables/

``data.parquet`` of a level holds the columns the level added to ``fpc_df``
(``data.added_columns[level]``, for L4.1 and L4.2 the keys of all methods,
such as ``L4.1_mds``) and the hidden columns: values of the level objects
that are not a column of ``fpc_df`` or ``full_df``. A value that occurs more
than once is saved once. Hidden columns start with ``__`` and are not part of
``fpc_df`` after a load. Driver columns added to ``full_df`` after the start
(``add_driver``) are saved as hidden columns of the level that is saved next:
the rebuilt objects of that level see them, so add a driver before the level
runs. Compression is zstd.

The start data can also be in a table outside the folder. ``diive fluxchain
run`` writes the input columns to ``data.parquet`` of the result folder, so
:func:`share_start` removes ``init.parquet`` of each flux after it made sure
that this table gives the same start data. ``init.json`` then holds the path
of the table, relative to the folder of the flux. Move or copy the result
folder as a whole. :func:`keep_start` writes ``init.parquet`` again, before
the table is replaced. ``load_levels`` compares the start data from the table
with the hash in ``init.json``, so other columns can be added to the table.

``state.json`` holds the level, the diive version, the time of the save, the
column lists and the settings and small results of the level objects.
``tables/`` holds the tables of L4.1 and L4.2 objects that are not on the
timestamps of ``fpc_df`` (Parquet), for example scores per time resolution,
and large arrays (NumPy ``.npy``). ``models/`` holds the trained models of
the L4.1 machine-learning gap-fillers, see below.

A load gives the same ``fpc_df``, ``full_df``, ``filteredseries``,
``level_ids``, ``added_columns`` and Series fields of ``LevelResults`` as the
live run. The level objects are built again with their own class, from the
saved columns and settings:

- ``FlagQCF`` (``level2_qcf``, ``level31_qcf``, ``level32_qcf``,
  ``level33_qcf``): calculated again from its saved input columns, so all its
  results are the same as in the live run.
- ``FluxQualityFlagsEddyPro`` (``level2``): settings and ``results``.
- ``FluxStorageCorrectionSinglePointEddyPro`` (``level31``): settings,
  ``results``, the names of the filled storage column and its flag, and the
  timestamps of the screening (``storage_outliers_`` and the others). Not
  restored: the internal ``_bridged`` and ``_outlier_screened`` series, which
  only the run itself uses.
- ``StepwiseOutlierDetection`` (``level32``): settings, input frame, flags,
  cleaned series and last flag. Not restored: ``last_bounds`` (the band of
  the last test, for plots), which is ``(None, None)`` after a load.
- ``FlagMultipleConstantUstarThresholds`` and
  ``FlagMultipleVariableUstarThresholds`` (``level33``): settings, input
  series and ``results``.
- ``UstarThresholdDetection`` (``ustar_detection``): settings, bootstrap
  values, failures and the table of yearly thresholds. Not restored: the
  REddyProc backend (``backend_``), which is None after a load.
- ``UstarScenarios`` (``ustar_scenarios``): all fields.
- ``FluxMDS`` (``level41_mds``): all fields, also the fill with the long
  gaps, the long-gap mask, the predictions and the scores.
- ``LongTermGapFillingRandomForestTS``, ``LongTermGapFillingXGBoostTS`` and
  ``LongTermGapFillingXGBoostWetNightTS`` (``level41_rf``, ``level41_xgb``,
  ``level41_xgbwn``): all fields, also the input and the test records. The
  yearly models are set up again from the input and the test records, so
  their training and test data are the same as in the live run. The results
  of their training (gap-filled data, scores, test predictions, feature
  importances) are restored, and also the trained models: the model of the
  train/test split (``traintest_details_['model']``) and the gap-filling
  model (``model_``) of each year. A loaded model gives exactly the same
  predictions as before the save. Not restored: the evaluation history of
  XGBoost (``evals_result()``).
- ``UstarReference`` (``ustar_reference``): all fields, also the full
  selection result.
- The partitioning instances (``level42_nt_of`` and the others): all fields.
- ``PartitioningReference`` (``partitioning_reference``): all fields except
  ``instances``, the partitioning instances of the 40 REF versions. No other
  part of the chain reads them. Access to them raises a ``RuntimeError``
  that says to run L4.2 again.

Trained models (``models/``):

- XGBoost: the XGBoost model file (``.ubj``), and the model parameters in
  ``state.json``.
- Random forest: a joblib file (``.joblib``, compressed). This is a pickle
  file, and loading a pickle file can run code. Load only result folders
  that you made yourself. ``load_levels`` loads a model file only if its
  SHA-256 is the one in ``state.json``.
- ``state.json`` holds the size and the SHA-256 of each model file. A
  missing or changed model file stops ``load_levels`` with a message that
  says to run L4.1 again.
- There are two models per year and USTAR scenario. A default random
  forest with full-depth trees is large: about 27 MB per model trained on
  one year of half-hourly data. The model of a year trains on the year and
  its neighbour years, so it is larger in a data set of more years. An
  XGBoost model with the default settings is about 0.4 MB.
  ``save_level(..., models=False)`` leaves the models out. Then a call that
  needs a model (``model_``, ``traintest_details_['model']``) raises a
  ``RuntimeError`` that says to run L4.1 again.

Every value of these objects is saved with its type, so a value of a type
this module does not know stops ``save_level`` with an error.

Example::

    data = init_flux_data(df, fluxcol='FC', site_lat=46.6, site_lon=9.8, utc_offset=1)
    save_start(data, 'CH-AWS.diive/chain/FC')
    data = run_level2(data)
    save_level(data, 'L2', 'CH-AWS.diive/chain/FC')

    # Later, in another process
    data = load_levels('CH-AWS.diive/chain/FC')   # all saved levels
    data = run_level31(data)
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from diive.flux.postprocessingchain.container import (
    FluxLevelData,
    FluxMeta,
    LevelResults,
    UstarScenarios,
)

#: Levels that can be saved, in chain order.
LEVELS = ('L2', 'L3.1', 'L3.2', 'L3.3', 'L4.1', 'L4.2')

#: Every level folder. Saving a level deletes the folders of the later levels.
_ALL_LEVELS = LEVELS

#: Level that the chain can skip: L4.2 can run on L3.3 without gap-filling.
_OPTIONAL = 'L4.1'

#: Version 2 adds L4.1 and L4.2. Version 1 folders (L2 to L3.3) load as before.
#: Version 3 adds the trained models of L4.1. Version 2 folders load without them.
#: Version 4 can have the start data in a table outside the folder (share_start).
#: Older folders have init.parquet and load as before.
STORE_VERSION = 4

_DATA = 'data.parquet'
_STATE = 'state.json'
_TABLES = 'tables'
_MODELS = 'models'
_INIT_DATA = 'init.parquet'
_INIT_STATE = 'init.json'
_START_TABLE = 'start_table'
_HIDDEN = '__'

# Storage column name that is not in the data, see _load_level31.
_NO_COLUMN = '__no_storage_column__'


# ------------------------------------------------------------------ public

def save_start(data: FluxLevelData, folder) -> Path:
    """Save the start data of a flux: ``full_df``, ``meta`` and the start columns of ``fpc_df``.

    Call it once after ``init_flux_data``. It deletes the level folders in
    ``folder``, because they belong to the old start data.

    Args:
        data: Container from ``init_flux_data`` (levels that already ran are
            not saved, their columns are left out).
        folder: Folder of the flux. It is made if it does not exist.

    Returns:
        The folder.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    delete_levels(folder, _ALL_LEVELS)
    added = {c for cols in data.added_columns.values() for c in cols}
    start_cols = [c for c in data.fpc_df.columns if c not in added]
    missing = [c for c in start_cols if c not in data.full_df.columns
               or not _same(data.fpc_df[c], data.full_df[c])]
    if missing:
        raise ValueError(f"save_start: the start columns {missing} of fpc_df are not the same "
                         f"in full_df. Save the start right after init_flux_data.")
    _write_parquet(data.full_df, folder / _INIT_DATA)
    state = {
        'store_version': STORE_VERSION,
        'diive_version': _diive_version(),
        'created': datetime.now().isoformat(timespec='seconds'),
        'data_hash': frame_sha256(data.full_df),
        'index': {'name': data.full_df.index.name, 'freq': _freqstr(data.full_df.index)},
        'full_columns': list(data.full_df.columns),
        'fpc_columns': start_cols,
        'meta': _meta_state(data.meta),
    }
    _write_json(state, folder / _INIT_STATE)
    return folder


def share_start(folders, table) -> list[Path]:
    """Remove ``init.parquet`` of the fluxes that find their start data in ``table``.

    ``init.parquet`` is removed only if the table gives exactly the same start
    data: values, dtypes, timestamps, index name and attributes. Else it stays.
    Call :func:`keep_start` for each folder before the table is replaced.

    Args:
        folders: Folders of the fluxes, as written by :func:`save_start`.
        table: Parquet file with the columns of the start data and any others.

    Returns:
        The folders without ``init.parquet`` after the call.
    """
    out, checked = [], {}
    for folder in map(Path, folders):
        path = folder / _INIT_DATA
        init = _read_init(folder)
        if path.is_file():
            key = (init['data_hash'], init['index']['name'])
            if key not in checked:
                checked[key] = _read_table(table, init)
            frame = checked[key]
            if frame is None or not _same_frame_info(frame, pd.read_parquet(path, columns=[])):
                continue
            init[_START_TABLE] = Path(os.path.relpath(table, folder)).as_posix()
            _write_json(init, folder / _INIT_STATE)
            try:
                path.unlink()
            except OSError:  # open in another program: the file is still correct
                continue
        out.append(folder)
    return out


def keep_start(folder, start: pd.DataFrame | None = None) -> None:
    """Write ``init.parquet`` again if :func:`share_start` removed it.

    Args:
        folder: Folder of the flux.
        start: See :func:`load_levels`.

    Raises:
        ValueError: If neither the table nor ``start`` has the start data.
    """
    folder = Path(folder)
    path = folder / _INIT_DATA
    if path.is_file():
        return
    frame = _read_start(folder, _read_init(folder), start)
    tmp = folder / f'{_INIT_DATA}.tmp'
    _write_parquet(frame, tmp)
    os.replace(tmp, path)


def save_decisions(folder, decisions: tuple) -> None:
    """Replace the manual decisions in the saved start of a flux.

    The decisions on the flux itself run at Level 3.2, so they can change
    without a new start.

    Args:
        folder: Folder of the flux.
        decisions: ``meta.decisions`` of the chain that runs now.
    """
    folder = Path(folder)
    init = _read_init(folder)
    meta = dataclasses.replace(_meta_from_state(init['meta']), decisions=tuple(decisions))
    state = _meta_state(meta)
    if state != init['meta']:
        init['meta'] = state
        _write_json(init, folder / _INIT_STATE)


def save_level(data: FluxLevelData, level: str, folder, models: bool = True) -> Path:
    """Save the result of one level.

    The start (:func:`save_start`) and every earlier level that ran must be
    saved in ``folder``. The folders of this level and of every later level
    are deleted first, as a re-run of the level deletes their results.

    Level 4.1 and Level 4.2 are saved as a whole, with all their methods.

    Args:
        data: Container after the level ran.
        level: ``'L2'``, ``'L3.1'``, ``'L3.2'``, ``'L3.3'``, ``'L4.1'`` or
            ``'L4.2'``.
        folder: Folder of the flux.
        models: Save the trained models of the L4.1 machine-learning
            gap-fillers (default True). With False, the models are left out
            and a call that needs one after a load says to run L4.1 again.
            Random forest models are large, see the module docstring.

    Returns:
        The folder of the level.

    Raises:
        ValueError: If the level cannot be saved, did not run, a later level
            also ran, or a level object holds a value of a type this module
            does not know.
        FileNotFoundError: If the start or an earlier level is not saved.
    """
    folder = Path(folder)
    if level not in LEVELS:
        raise ValueError(f"save_level: level {level!r} cannot be saved. Valid: {list(LEVELS)}.")
    if level not in data.level_ids:
        raise ValueError(f"save_level: level {level!r} did not run (levels run: {data.level_ids}).")
    later = [lv for lv in data.level_ids if lv in LEVELS and LEVELS.index(lv) > LEVELS.index(level)]
    if later:
        raise ValueError(f"save_level: data holds the later level(s) {later}. Save level "
                         f"{level!r} right after it ran, before the next level.")
    init = _read_init(folder)
    earlier = [lv for lv in LEVELS[:LEVELS.index(level)] if lv in data.level_ids]
    for lv in earlier:
        if not (folder / lv / _STATE).exists():
            raise FileNotFoundError(f"save_level: level {lv} is not saved in {folder}. "
                                    f"Save the levels in chain order.")
    delete_levels(folder, _ALL_LEVELS[_ALL_LEVELS.index(level):])

    known_full = list(init['full_columns'])
    for lv in earlier:
        known_full += _read_json(folder / lv / _STATE)['full_added']
    full_added = [c for c in data.full_df.columns if c not in set(known_full)]

    hidden: dict = {}
    for c in full_added:
        hidden[f'{_HIDDEN}full__{c}'] = data.full_df[c]
    store = _Store(data.fpc_df, hidden, level, full_df=data.full_df, save_models=models)
    objects = _SAVERS[level](data, store)

    # L4.1 and L4.2 record their columns per method ('L4.1_mds', ...).
    keys = {k: list(v) for k, v in data.added_columns.items()
            if k == level or k.startswith(f'{level}_')}
    cols = list(dict.fromkeys(c for v in keys.values() for c in v))
    frame = pd.concat([data.fpc_df[cols], pd.DataFrame(hidden, index=data.fpc_df.index)], axis=1)
    out = folder / level
    out.mkdir(parents=True)
    _write_parquet(frame, out / _DATA)
    store.write_tables(out / _TABLES)
    model_files = store.write_models(out / _MODELS)
    state = {
        'store_version': STORE_VERSION,
        'level': level,
        'diive_version': _diive_version(),
        'created': datetime.now().isoformat(timespec='seconds'),
        'start_hash': init['data_hash'],
        'level_ids': list(data.level_ids),
        'added_columns': cols,
        'added_keys': keys,
        'fpc_columns': list(data.fpc_df.columns),
        'full_columns': list(data.full_df.columns),
        'full_added': full_added,
        'objects': objects,
        'models': model_files,
    }
    _write_json(state, out / _STATE)
    return out


def saved_levels(folder) -> list[str]:
    """Levels saved in ``folder`` without a gap, in chain order (``[]`` if none).

    L4.1 may be missing before L4.2, if L4.2 ran without gap-filling.
    """
    folder = Path(folder)
    out = []
    for lv in LEVELS:
        if not (folder / lv / _STATE).exists():
            if lv == _OPTIONAL:
                continue
            break
        out.append(lv)
    return out


def load_levels(folder, until: str | None = None,
                verbose: int | bool | None = None,
                start: pd.DataFrame | None = None) -> FluxLevelData:
    """Load the start data and the saved levels of a flux.

    Args:
        folder: Folder of the flux, as written by :func:`save_start` and
            :func:`save_level`.
        until: Last level to load (``'L2'``, ``'L3.1'``, ``'L3.2'``,
            ``'L3.3'``, ``'L4.1'`` or ``'L4.2'``). Default None: every saved
            level. With no saved level the start data is returned, ready for
            ``run_level2``.
        verbose: Verbosity of the console output.
        start: Frame with the columns of the start data, for example
            ``full_df`` after ``init_flux_data``. Used only if the start data
            is in a table outside the folder (:func:`share_start`) and the
            table no longer has it. It must have the saved hash.

    Returns:
        A new ``FluxLevelData``, as after the live run of the last loaded level.

    Raises:
        FileNotFoundError: If the start or a level up to ``until`` is not saved.
        ValueError: If ``until`` is not a level that can be saved, a level
            was saved for other start data or by a newer diive, a model
            file of a level is missing or changed, or the table with the
            start data changed.
    """
    from diive.core.utils.console import info
    folder = Path(folder)
    init = _read_init(folder)
    if until is None:
        levels = saved_levels(folder)
    elif until not in LEVELS:
        raise ValueError(f"load_levels: until={until!r} is not valid. Valid: {list(LEVELS)}.")
    else:
        levels = list(LEVELS[:LEVELS.index(until) + 1])
        # L4.2 without gap-filling has no L4.1 before it.
        if until == 'L4.2' and not (folder / _OPTIONAL / _STATE).exists():
            levels.remove(_OPTIONAL)
    for lv in levels:
        if not (folder / lv / _STATE).exists():
            raise FileNotFoundError(f"load_levels: level {lv} is not saved in {folder}.")
    if levels:
        last = _read_json(folder / levels[-1] / _STATE)
        if last.get('store_version', 1) > STORE_VERSION:
            raise ValueError(f"load_levels: level {levels[-1]} in {folder} was saved by a newer "
                             f"diive ({last.get('diive_version')}). Update diive.")
        # Version 1 states have no level_ids; they hold no optional level.
        missing = [lv for lv in last.get('level_ids', levels) if lv not in levels]
        if missing:
            raise FileNotFoundError(f"load_levels: level {missing[0]} is not saved in {folder}, "
                                    f"but level {levels[-1]} was saved after it.")

    full_df = _read_start(folder, init, start)
    _set_freq(full_df, init['index']['freq'])
    meta = _meta_from_state(init['meta'])
    fpc_df = full_df[init['fpc_columns']].copy()

    states, hidden = {}, {}
    for lv in levels:
        state = _read_json(folder / lv / _STATE)
        if state['start_hash'] != init['data_hash']:
            raise ValueError(f"load_levels: level {lv} in {folder} was saved for other start "
                             f"data. Run the chain again from {lv}.")
        frame = pd.read_parquet(folder / lv / _DATA, engine='pyarrow')
        if not frame.index.equals(full_df.index):
            raise ValueError(f"load_levels: the timestamps of level {lv} differ from the start data.")
        frame.index = full_df.index
        is_hidden = [str(c).startswith(_HIDDEN) for c in frame.columns]
        hidden[lv] = frame.loc[:, is_hidden]
        fpc_df = pd.concat([fpc_df, frame[state['added_columns']]], axis=1)
        fpc_df = fpc_df[state['fpc_columns']]
        if state['full_added']:
            new = {c: hidden[lv][f'{_HIDDEN}full__{c}'].rename(c) for c in state['full_added']}
            full_df = pd.concat([full_df, pd.DataFrame(new, index=full_df.index)], axis=1)
            full_df = full_df[state['full_columns']]
        states[lv] = state
    for lv in levels:
        problems = _model_problems(folder / lv, states[lv])
        if problems:
            raise ValueError(f"load_levels: {problems[0]}. Run {lv} again.")

    levels_obj = LevelResults()
    previous = init
    for lv in levels:
        ctx = _LoadContext(fpc_df=fpc_df, full_df=full_df, hidden=hidden[lv], meta=meta,
                           state=states[lv], previous=previous, folder=folder / lv)
        levels_obj = _quiet(_LOADERS[lv], ctx, levels_obj)
        previous = states[lv]
        info(f"Loaded level {lv} from {folder / lv}", verbose=verbose)

    from diive.flux.postprocessingchain.levels._rerun import _surviving_filteredseries
    return FluxLevelData(
        fpc_df=fpc_df,
        full_df=full_df,
        filteredseries=_surviving_filteredseries(levels_obj, levels),
        meta=meta,
        levels=levels_obj,
        level_ids=list(levels),
        added_columns={k: list(v) for lv in levels
                       for k, v in states[lv].get('added_keys',
                                                  {lv: states[lv]['added_columns']}).items()},
    )


def model_file_problems(folder, levels=None) -> list[tuple[str, str]]:
    """Missing or changed model files of the saved levels in ``folder``.

    ``save_level`` writes the size and the SHA-256 of each model file to the
    ``state.json`` of the level. This function compares them with the files.

    Args:
        folder: Folder of the flux.
        levels: Levels to check. Default None: every saved level.

    Returns:
        ``(level, problem)`` for each missing or changed model file, ``[]``
        if all model files are as saved.
    """
    folder = Path(folder)
    out = []
    for lv in saved_levels(folder) if levels is None else levels:
        if (folder / lv / _STATE).exists():
            state = _read_json(folder / lv / _STATE)
            out += [(lv, p) for p in _model_problems(folder / lv, state)]
    return out


def frame_sha256(df: pd.DataFrame) -> str:
    """SHA-256 of the values, index, column names and dtypes of a frame.

    It does not depend on the file format, so it can tell whether two frames
    hold the same data.
    """
    h = hashlib.sha256()
    h.update(json.dumps([str(c) for c in df.columns]).encode())
    h.update(json.dumps([str(t) for t in df.dtypes]).encode())
    h.update(pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes())
    return h.hexdigest()


# ------------------------------------------------------------------ helpers

def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _model_problems(level_folder: Path, state: dict) -> list[str]:
    """Model files of one saved level that are missing or not as saved."""
    out = []
    for entry in state.get('models', {}).values():
        path = level_folder / _MODELS / entry['file']
        if not path.is_file():
            out.append(f"the model file {path} is missing")
        elif path.stat().st_size != entry['bytes'] or _file_sha256(path) != entry['sha256']:
            out.append(f"the model file {path} changed after the save")
    return out


def _diive_version() -> str:
    from diive import __version__
    return __version__


def _freqstr(index) -> str | None:
    freq = getattr(index, 'freq', None)
    return None if freq is None else freq.freqstr


def _set_freq(df: pd.DataFrame, freq: str | None) -> None:
    # Parquet keeps the index name, not its frequency.
    if freq is not None:
        from pandas.tseries.frequencies import to_offset
        df.index.freq = to_offset(freq)


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    bad = [c for c in df.columns if not isinstance(c, str)]
    if bad:
        raise ValueError(f"Column names must be text to save them, got {bad[:5]}.")
    df.to_parquet(path, engine='pyarrow', compression='zstd')


def _write_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=1, allow_nan=True), encoding='utf-8')


def _read_json(path: Path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _read_init(folder: Path) -> dict:
    path = folder / _INIT_STATE
    if not path.exists():
        raise FileNotFoundError(f"No start data in {folder}. Call save_start first.")
    return _read_json(path)


def _read_table(table, init: dict) -> pd.DataFrame | None:
    """The start data of ``init`` from ``table``, None if the table does not have it."""
    import pyarrow.parquet as pq
    table = Path(table)
    columns = init['full_columns']
    if not table.is_file() or not set(columns) <= set(pq.read_schema(table).names):
        return None
    frame = pd.read_parquet(table, engine='pyarrow', columns=columns)
    return frame if frame_sha256(frame) == init['data_hash'] else None


def _read_start(folder: Path, init: dict, start: pd.DataFrame | None = None) -> pd.DataFrame:
    """``full_df`` of the start: from ``init.parquet``, else from the table of
    :func:`share_start`, else from ``start``."""
    if (folder / _INIT_DATA).is_file():
        return pd.read_parquet(folder / _INIT_DATA, engine='pyarrow')
    if _START_TABLE not in init:
        raise FileNotFoundError(f"The start data {folder / _INIT_DATA} is missing. "
                                f"Run the chain again from L2.")
    table = Path(os.path.normpath(folder / init[_START_TABLE]))
    frame = _read_table(table, init)
    if frame is None and start is not None and set(init['full_columns']) <= set(start.columns):
        start = start[init['full_columns']]
        if frame_sha256(start) == init['data_hash']:
            frame = start.copy()
    if frame is None:
        raise ValueError(f"{table} no longer has the start data of the levels in {folder}: the "
                         f"file is missing, or its input columns changed after the run. Run the "
                         f"chain again.")
    return frame


def _same_frame_info(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    """True if two frames have the same index, index name and attributes."""
    return (a.index.equals(b.index) and a.index.dtype == b.index.dtype
            and a.index.name == b.index.name and a.attrs == b.attrs)


def delete_levels(folder: Path, levels) -> None:
    """Delete the folders of saved levels of a flux."""
    for lv in levels:
        path = folder / lv
        if path.is_dir():
            shutil.rmtree(path)


def _same(a: pd.Series, b: pd.Series) -> bool:
    """True if two series have the same index, dtype and values (NaN equal to NaN)."""
    return a.index.equals(b.index) and a.dtype == b.dtype and a.equals(b)


def _quiet(func, *args):
    """Call ``func`` with the console at error level: the rebuilt classes print set-up text."""
    from diive.core.utils.console import VERBOSE_ERROR, get_verbosity, set_verbosity
    previous = get_verbosity()
    set_verbosity(min(previous, VERBOSE_ERROR))
    try:
        return func(*args)
    finally:
        set_verbosity(previous)


# JSON for values JSON does not keep: tuples, dicts with keys that are not
# text, NumPy scalars and arrays. Floats keep their exact value (repr).

def _enc(value):
    if isinstance(value, tuple):
        return {'__tuple__': [_enc(v) for v in value]}
    if isinstance(value, list):
        return [_enc(v) for v in value]
    if isinstance(value, dict):
        if all(isinstance(k, str) and not k.startswith('__') for k in value):
            return {k: _enc(v) for k, v in value.items()}
        return {'__items__': [[_enc(k), _enc(v)] for k, v in value.items()]}
    if isinstance(value, np.ndarray):
        return {'__array__': [_enc(v) for v in value.tolist()], 'dtype': str(value.dtype)}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"Cannot save a value of type {type(value).__name__}: {value!r}")


def _dec(value):
    if isinstance(value, list):
        return [_dec(v) for v in value]
    if isinstance(value, dict):
        if '__tuple__' in value:
            return tuple(_dec(v) for v in value['__tuple__'])
        if '__items__' in value:
            return {_dec(k): _dec(v) for k, v in value['__items__']}
        if '__array__' in value:
            return np.array(_dec(value['__array__']), dtype=value['dtype'])
        return {k: _dec(v) for k, v in value.items()}
    return value


def _meta_state(meta: FluxMeta) -> dict:
    out = {f.name: getattr(meta, f.name) for f in dataclasses.fields(meta)
           if f.name not in ('roles', 'decisions')}
    out['roles'] = [dataclasses.asdict(r) for r in meta.roles]
    out['decisions'] = [{'decision': dataclasses.asdict(a.decision), 'n_records': a.n_records}
                        for a in meta.decisions]
    return _enc(out)


def _meta_from_state(state: dict) -> FluxMeta:
    state = _dec(state)
    roles, decisions = state.pop('roles'), state.pop('decisions')
    if roles:
        from diive.flux.postprocessingchain.roles import RoleColumn
        roles = [RoleColumn(**r) for r in roles]
    if decisions:
        from diive.preprocessing.decisions import AppliedDecision, Decision
        decisions = [AppliedDecision(decision=Decision(**a['decision']), n_records=a['n_records'])
                     for a in decisions]
    return FluxMeta(**state, roles=tuple(roles), decisions=tuple(decisions))


class _Store:
    """Collects the hidden columns of a level while its objects are saved.

    A frame or series of a level object is saved as references to columns:
    a column of ``fpc_df`` with the same values, else a new hidden column.
    """

    def __init__(self, fpc_df: pd.DataFrame, hidden: dict, level: str,
                 full_df: pd.DataFrame | None = None, save_models: bool = True):
        self.fpc_df = fpc_df
        self.hidden = hidden
        self.level = level
        self.full_df = full_df
        # Tables and arrays of objects (see _pack), written by write_tables.
        self.tables: dict = {}
        self.arrays: dict = {}
        # Hidden columns written by column(), by (name, dtype), to save a value once.
        self._seen: dict = {}
        # Trained models (see _pack_model), written by write_models.
        self.save_models = save_models
        self.models: dict = {}
        self._model_names: dict = {}

    def column(self, s: pd.Series) -> list:
        """Reference to one column on the timestamps of fpc_df: a column of
        ``fpc_df`` or ``full_df`` with the same name and values, a hidden
        column saved before with the same values, else a new hidden column."""
        name = s.name
        if isinstance(name, str):
            for kind, df in (('fpc', self.fpc_df), ('full', self.full_df)):
                if df is not None and name in df.columns and _same(s, df[name]):
                    return [kind, name]
        key = (str(name), str(s.dtype))
        # Parquet reads an object column of numbers back as numbers: keep its dtype.
        dtype = ['object'] if s.dtype == object else []
        for col in self._seen.get(key, ()):
            if _same(s, self.hidden[col]):
                return ['hidden', col] + dtype
        col = f'{_HIDDEN}{self.level}__h{len(self.hidden):05d}'
        while col in self.hidden:
            col += '_'
        self.hidden[col] = s
        self._seen.setdefault(key, []).append(col)
        return ['hidden', col] + dtype

    def table(self, df: pd.DataFrame) -> str:
        name = f't{len(self.tables) + len(self.arrays):05d}'
        self.tables[name] = df
        return name

    def array(self, a: np.ndarray) -> str:
        name = f't{len(self.tables) + len(self.arrays):05d}'
        self.arrays[name] = a
        return name

    def write_tables(self, folder: Path) -> None:
        if not self.tables and not self.arrays:
            return
        folder.mkdir()
        for name, df in self.tables.items():
            df.to_parquet(folder / f'{name}.parquet', engine='pyarrow', compression='zstd')
        for name, a in self.arrays.items():
            np.save(folder / f'{name}.npy', a, allow_pickle=False)

    def model(self, model) -> str:
        """Name of the file of a trained model. A model is saved once."""
        if id(model) not in self._model_names:
            name = f'm{len(self.models):05d}'
            self.models[name] = model
            self._model_names[id(model)] = name
        return self._model_names[id(model)]

    def write_models(self, folder: Path) -> dict:
        """Write the models. Returns file name, size and SHA-256 by model name."""
        out = {}
        if not self.models:
            return out
        folder.mkdir()
        for name, model in self.models.items():
            if type(model).__name__ == 'XGBRegressor':
                path = folder / f'{name}.ubj'
                model.save_model(path)
            else:
                import joblib
                path = folder / f'{name}.joblib'
                joblib.dump(model, path, compress=3)
            out[name] = {'file': path.name, 'class': type(model).__name__,
                         'bytes': path.stat().st_size, 'sha256': _file_sha256(path)}
        return out

    def frame(self, df: pd.DataFrame, key: str) -> dict:
        if not df.index.equals(self.fpc_df.index):
            raise ValueError(f"save_level({self.level}): {key} is not on the timestamps of fpc_df.")
        refs = []
        for i in range(df.shape[1]):
            name = df.columns[i]
            s = df.iloc[:, i]
            if isinstance(name, str) and name in self.fpc_df.columns and _same(s, self.fpc_df[name]):
                refs.append(['fpc', name])
            else:
                col = f'{_HIDDEN}{self.level}__{key}__{i}'
                self.hidden[col] = s
                refs.append(['hidden', col, _enc(name)])
        return {'columns': refs}

    def series(self, s: pd.Series | None, key: str) -> dict | None:
        if s is None:
            return None
        if not s.index.equals(self.fpc_df.index):
            raise ValueError(f"save_level({self.level}): {key} is not on the timestamps of fpc_df.")
        name = s.name
        if isinstance(name, str) and name in self.fpc_df.columns and _same(s, self.fpc_df[name]):
            return {'name': _enc(name), 'ref': ['fpc', name]}
        col = f'{_HIDDEN}{self.level}__{key}'
        self.hidden[col] = s
        return {'name': _enc(name), 'ref': ['hidden', col]}

    def index(self, ix: pd.DatetimeIndex, key: str) -> dict | None:
        """Timestamps that are a part of the fpc_df index, as a hidden mask column."""
        if not len(ix):
            return None
        mask = self.fpc_df.index.isin(ix)
        if int(mask.sum()) != len(ix) or not self.fpc_df.index[mask].equals(ix):
            raise ValueError(f"save_level({self.level}): {key} has timestamps that are not in fpc_df.")
        col = f'{_HIDDEN}{self.level}__{key}'
        self.hidden[col] = pd.Series(mask, index=self.fpc_df.index)
        return {'mask': col}


@dataclasses.dataclass
class _LoadContext:
    fpc_df: pd.DataFrame
    full_df: pd.DataFrame
    hidden: pd.DataFrame
    meta: FluxMeta
    state: dict
    previous: dict
    folder: Path | None = None
    # Indexes built by _index_load, by frequency and name.
    indexes: dict = dataclasses.field(default_factory=dict)
    # Models loaded by model(), by name.
    models: dict = dataclasses.field(default_factory=dict)

    @property
    def objects(self) -> dict:
        return self.state['objects']

    def column(self, ref: list) -> pd.Series:
        kind, col = ref[:2]
        if kind == 'fpc':
            return self.fpc_df[col]
        if kind == 'full':
            return self.full_df[col]
        s = self.hidden[col]
        return s.astype(ref[2]) if len(ref) > 2 and str(s.dtype) != ref[2] else s

    def table(self, name: str) -> pd.DataFrame:
        return pd.read_parquet(self.folder / _TABLES / f'{name}.parquet', engine='pyarrow')

    def array(self, name: str) -> np.ndarray:
        return np.load(self.folder / _TABLES / f'{name}.npy', allow_pickle=False)

    def model(self, name: str):
        """A trained model. load_levels checked its file before, see _model_problems."""
        if name not in self.models:
            entry = self.state['models'][name]
            path = self.folder / _MODELS / entry['file']
            cls = _registered(entry['class'])
            if entry['class'] == 'XGBRegressor':
                model = cls()
                model.load_model(path)
            else:
                import joblib
                model = joblib.load(path)
                if type(model) is not cls:
                    raise ValueError(f"load_levels({self.state['level']}): {path} does not "
                                     f"hold a {entry['class']}.")
            self.models[name] = model
        return self.models[name]

    def full_at_level(self) -> pd.DataFrame:
        """``full_df`` as it was when the level ran."""
        return self.full_df[self.state['full_columns']]

    def fpc_before(self) -> pd.DataFrame:
        """``fpc_df`` as it was before the level ran."""
        return self.fpc_df[self.previous['fpc_columns']]

    def frame(self, ref: dict) -> pd.DataFrame:
        parts = []
        for r in ref['columns']:
            if r[0] == 'fpc':
                parts.append(self.fpc_df[r[1]])
            else:
                parts.append(self.hidden[r[1]].rename(_dec(r[2])))
        return pd.concat(parts, axis=1) if parts else pd.DataFrame(index=self.fpc_df.index)

    def series(self, ref: dict | None) -> pd.Series | None:
        if ref is None:
            return None
        source, col = ref['ref']
        s = self.fpc_df[col] if source == 'fpc' else self.hidden[col]
        return s.rename(_dec(ref['name'])).copy()

    def index(self, ref: dict | None, default):
        if ref is None:
            return default
        return self.fpc_df.index[self.hidden[ref['mask']].to_numpy(dtype=bool)]


def _check_class(obj, cls, field: str, level: str) -> None:
    if obj is not None and type(obj) is not cls:
        raise ValueError(f"save_level({level}): levels.{field} is a {type(obj).__name__}, "
                         f"only {cls.__name__} can be saved.")


# ------------------------------------------------------------------ FlagQCF

def _qcf_state(qcf, store: _Store, key: str, night_col: str) -> dict | None:
    from diive.preprocessing.qaqc import FlagQCF
    if qcf is None:
        return None
    _check_class(qcf, FlagQCF, key, store.level)
    if qcf.swinpot_data is not None:
        raise ValueError(f"save_level({store.level}): {key} uses potential radiation for the "
                         f"night. Only the night flag column of the chain can be saved.")
    night = None
    if qcf.nighttime is not None:
        if night_col not in qcf.df.columns:
            raise ValueError(f"save_level({store.level}): {key} has a night flag that is not "
                             f"the column {night_col!r}.")
        night = night_col
    return {
        'input': store.frame(qcf.df, key),
        'target_col': qcf.series_name,
        'outname': qcf.outname,
        'idstr': qcf.idstr,
        'ustar_scenarios': _enc(qcf.ustar_scenarios),
        'night_col': night,
        'daytime_accept_qcf_below': qcf.daytime_accept_qcf_below,
        'nighttime_accept_qcf_below': qcf.nighttime_accept_qcf_below,
    }


def _qcf_load(state: dict | None, ctx: _LoadContext):
    from diive.preprocessing.qaqc import FlagQCF
    if state is None:
        return None
    qcf = FlagQCF(df=ctx.frame(state['input']), target_col=state['target_col'],
                  outname=state['outname'], idstr=state['idstr'],
                  ustar_scenarios=_dec(state['ustar_scenarios']), night_col=state['night_col'])
    if state['daytime_accept_qcf_below'] is not None:
        qcf.calculate(daytime_accept_qcf_below=state['daytime_accept_qcf_below'],
                      nighttime_accept_qcf_below=state['nighttime_accept_qcf_below'])
    return qcf


# ------------------------------------------------------------------ Level 2

def _save_level2(data: FluxLevelData, store: _Store) -> dict:
    from diive.flux.lowres.quality_flags import FluxQualityFlagsEddyPro
    lv = data.levels
    _check_class(lv.level2, FluxQualityFlagsEddyPro, 'level2', 'L2')
    obj = lv.level2
    return {
        'level2': None if obj is None else {
            'fluxcol': obj.fluxcol, 'fluxbasevar': obj.fluxbasevar, 'idstr': obj.idstr,
            'results': store.frame(obj.results, 'level2_results')},
        'level2_qcf': _qcf_state(lv.level2_qcf, store, 'level2_qcf', data.meta.night_col),
        'filteredseries_level2_qcf': store.series(lv.filteredseries_level2_qcf, 'fs_l2'),
        'filteredseries_hq': store.series(lv.filteredseries_hq, 'fs_hq'),
    }


def _load_level2(ctx: _LoadContext, levels: LevelResults) -> LevelResults:
    s = ctx.objects
    obj = None
    if s['level2'] is not None:
        from diive.flux.lowres.quality_flags import FluxQualityFlagsEddyPro
        o = s['level2']
        obj = FluxQualityFlagsEddyPro(dfin=ctx.full_at_level(), fluxcol=o['fluxcol'],
                                      fluxbasevar=o['fluxbasevar'], idstr=o['idstr'])
        obj._results = ctx.frame(o['results'])
    return dataclasses.replace(
        levels, level2=obj, level2_qcf=_qcf_load(s['level2_qcf'], ctx),
        filteredseries_level2_qcf=ctx.series(s['filteredseries_level2_qcf']),
        filteredseries_hq=ctx.series(s['filteredseries_hq']))


# ------------------------------------------------------------------ Level 3.1

_STORAGE_INDEXES = ('storage_outliers_', 'storage_replaced_', 'storage_restarts_',
                    'storage_discarded_', 'storage_invalid_', 'storage_out_of_range_',
                    'storage_iqr_outliers_', 'storage_interpolated_')


def _save_level31(data: FluxLevelData, store: _Store) -> dict:
    from diive.flux.lowres.storage_correction import FluxStorageCorrectionSinglePointEddyPro
    lv = data.levels
    _check_class(lv.level31, FluxStorageCorrectionSinglePointEddyPro, 'level31', 'L3.1')
    obj = lv.level31
    o = None
    if obj is not None:
        valid = obj.concentration_valid
        o = {
            'fluxcol': obj.fluxcol, 'basevar': obj.basevar, 'idstr': obj.idstr,
            'gapfill_storage_term': obj.gapfill_storage_term,
            'set_storage_to_zero': obj.set_storage_to_zero,
            'strgcol': obj.strgcol, 'flux_corrected_col': obj.flux_corrected_col,
            'screen_storage_term': obj.screen_storage_term,
            'storage_screening': _enc({**obj.storage_screening, 'repeat': obj._screening_repeat,
                                       'max_run': obj._screening_max_run}),
            'screen_storage_outliers': obj.screen_storage_outliers,
            'storage_outlier_screening': _enc(obj.storage_outlier_screening),
            'concentration_col': obj.concentration_col,
            'restart_screening': _enc(obj.restart_screening),
            'concentration_valid': (valid if valid is None or isinstance(valid, str)
                                    else store.series(valid, 'concentration_valid')),
            'gapfilled_strgcol': obj.gapfilled_strgcol,
            'flag_isgapfilled': obj.flag_isgapfilled,
            'results': None if obj._results is None else store.frame(obj.results, 'level31_results'),
            'indexes': {k: store.index(getattr(obj, k), k) for k in _STORAGE_INDEXES},
        }
    return {
        'level31': o,
        'level31_qcf': _qcf_state(lv.level31_qcf, store, 'level31_qcf', data.meta.night_col),
        'flux_corrected_col': lv.flux_corrected_col,
        'filteredseries_level31_qcf': store.series(lv.filteredseries_level31_qcf, 'fs_l31'),
        'filteredseries_hq': store.series(lv.filteredseries_hq, 'fs_hq'),
    }


def _load_level31(ctx: _LoadContext, levels: LevelResults) -> LevelResults:
    s = ctx.objects
    obj = None
    if s['level31'] is not None:
        from diive.flux.lowres.storage_correction import FluxStorageCorrectionSinglePointEddyPro
        o = s['level31']
        valid = o['concentration_valid']
        if isinstance(valid, dict):
            valid = ctx.series(valid)
        # Without a storage term the class sets strgcol to None. A name that is
        # not in the data gives the same result and skips the detection by flux
        # name, which fails for fluxes it does not know.
        strgcol = o['strgcol'] if o['strgcol'] is not None else _NO_COLUMN
        obj = FluxStorageCorrectionSinglePointEddyPro(
            df=ctx.full_at_level(), fluxcol=o['fluxcol'], basevar=o['basevar'],
            gapfill_storage_term=o['gapfill_storage_term'], idstr=o['idstr'],
            set_storage_to_zero=o['set_storage_to_zero'], strgcol=strgcol,
            screen_storage_term=o['screen_storage_term'],
            storage_screening=_dec(o['storage_screening']),
            concentration_col=o['concentration_col'],
            restart_screening=_dec(o['restart_screening']), concentration_valid=valid,
            # Folders saved before these settings were kept do not have them.
            screen_storage_outliers=o.get('screen_storage_outliers', False),
            storage_outlier_screening=_dec(o.get('storage_outlier_screening')))
        obj.strgcol = o['strgcol']
        obj.flux_corrected_col = o['flux_corrected_col']
        obj.gapfilled_strgcol = o['gapfilled_strgcol']
        obj.flag_isgapfilled = o['flag_isgapfilled']
        obj._results = None if o['results'] is None else ctx.frame(o['results'])
        for k in _STORAGE_INDEXES:
            setattr(obj, k, ctx.index(o['indexes'].get(k), getattr(obj, k)))
    return dataclasses.replace(
        levels, level31=obj, level31_qcf=_qcf_load(s['level31_qcf'], ctx),
        flux_corrected_col=s['flux_corrected_col'],
        filteredseries_level31_qcf=ctx.series(s['filteredseries_level31_qcf']),
        filteredseries_hq=ctx.series(s['filteredseries_hq']))


# ------------------------------------------------------------------ Level 3.2

def _save_level32(data: FluxLevelData, store: _Store) -> dict:
    from diive.preprocessing.outlier_detection import StepwiseOutlierDetection
    lv = data.levels
    _check_class(lv.level32, StepwiseOutlierDetection, 'level32', 'L3.2')
    sod = lv.level32
    o = None
    if sod is not None:
        night = None
        if sod.night is not None:
            col = data.meta.night_col
            if col not in sod.dfin.columns or not _same(sod.night, sod.dfin[col]):
                raise ValueError("save_level(L3.2): the detector has a night flag that is not "
                                 f"the column {col!r} of its input.")
            night = col
        flags = sod.flags
        cleaned = sod.series_hires_orig.mask((flags == 2).any(axis=1))
        last = sod._last_flag
        o = {
            'col': sod.col, 'site_lat': sod.site_lat, 'site_lon': sod.site_lon,
            'utc_offset': sod.utc_offset, 'idstr': sod.idstr,
            'output_middle_timestamp': sod.output_middle_timestamp,
            'nighttime_threshold': sod.nighttime_threshold, 'night_col': night,
            'dfin': store.frame(sod.dfin, 'level32_dfin'),
            'flags': store.frame(flags, 'level32_flags'),
            # Saved only when it is not the input with the rejected records
            # removed, e.g. after rebase_series().
            'cleaned': (None if _same(cleaned, sod.series_hires_cleaned)
                        else store.series(sod.series_hires_cleaned, 'level32_cleaned')),
            'last_flag': (store.series(last, 'level32_last_flag')
                          if isinstance(last, pd.Series) and not last.empty else None),
            'last_flag_added': sod._last_flag_added,
        }
    return {
        'level32': o,
        'level32_qcf': _qcf_state(lv.level32_qcf, store, 'level32_qcf', data.meta.night_col),
        'filteredseries_level32_qcf': store.series(lv.filteredseries_level32_qcf, 'fs_l32'),
    }


def _load_level32(ctx: _LoadContext, levels: LevelResults) -> LevelResults:
    s = ctx.objects
    sod = None
    if s['level32'] is not None:
        from diive.preprocessing.outlier_detection import StepwiseOutlierDetection
        o = s['level32']
        sod = StepwiseOutlierDetection(
            dfin=ctx.frame(o['dfin']), col=o['col'], site_lat=o['site_lat'],
            site_lon=o['site_lon'], utc_offset=o['utc_offset'], idstr=o['idstr'],
            output_middle_timestamp=o['output_middle_timestamp'],
            nighttime_threshold=o['nighttime_threshold'], night=o['night_col'])
        flags = ctx.frame(o['flags'])
        if not flags.index.equals(sod._flags.index):
            raise ValueError("load_levels(L3.2): the saved flags do not fit the detector input.")
        flags.index = sod._flags.index
        sod._flags = flags
        cleaned = ctx.series(o['cleaned'])
        sod._series_hires_cleaned = (sod.series_hires_orig.mask((flags == 2).any(axis=1))
                                     if cleaned is None else cleaned)
        if o['last_flag'] is not None:
            sod._last_flag = ctx.series(o['last_flag'])
        sod._last_flag_added = o['last_flag_added']
    return dataclasses.replace(
        levels, level32=sod, level32_qcf=_qcf_load(s['level32_qcf'], ctx),
        filteredseries_level32_qcf=ctx.series(s['filteredseries_level32_qcf']))


# ------------------------------------------------------------------ Level 3.3

def _save_level33(data: FluxLevelData, store: _Store) -> dict:
    from diive.flux.lowres.ustarthreshold import (
        FlagMultipleConstantUstarThresholds,
        FlagMultipleVariableUstarThresholds,
    )
    lv = data.levels
    obj = lv.level33
    o = None
    if obj is not None:
        o = {'idstr': obj.idstr, 'showplot': obj.showplot, 'verbose': _enc(obj.verbose),
             'nighttime_only': obj.nighttime_only,
             'series': store.series(obj.series, 'level33_series'),
             'ustar': store.series(obj.ustar, 'level33_ustar'),
             'swin': store.series(obj.swin, 'level33_swin'),
             'results': store.frame(obj.results, 'level33_results')}
        if type(obj) is FlagMultipleConstantUstarThresholds:
            o.update(kind='constant', thresholds=_enc(obj.thresholds),
                     threshold_labels=_enc(obj.threshold_labels))
        elif type(obj) is FlagMultipleVariableUstarThresholds:
            o.update(kind='variable', threshold_series=[
                [label, store.series(s, f'level33_threshold_{i}')]
                for i, (label, s) in enumerate(obj.threshold_series.items())])
        else:
            raise ValueError(f"save_level(L3.3): levels.level33 is a {type(obj).__name__}, "
                             f"which cannot be saved.")
    return {
        'level33': o,
        'level33_qcf': [[scen, _qcf_state(q, store, f'level33_qcf_{i}', data.meta.night_col)]
                        for i, (scen, q) in enumerate(lv.level33_qcf.items())],
        'filteredseries_level33_qcf': [[scen, store.series(s, f'fs_l33_{i}')] for i, (scen, s)
                                       in enumerate(lv.filteredseries_level33_qcf.items())],
        'filteredseries_level33_hq': [[scen, store.series(s, f'fs_l33hq_{i}')] for i, (scen, s)
                                      in enumerate(lv.filteredseries_level33_hq.items())],
        'ustar_detection': _detection_state(lv.ustar_detection),
        'ustar_scenarios': (None if lv.ustar_scenarios is None
                            else _enc(dataclasses.asdict(lv.ustar_scenarios))),
    }


def _load_level33(ctx: _LoadContext, levels: LevelResults) -> LevelResults:
    s = ctx.objects
    obj = None
    if s['level33'] is not None:
        from diive.flux.lowres.ustarthreshold import (
            FlagMultipleConstantUstarThresholds,
            FlagMultipleVariableUstarThresholds,
        )
        o = s['level33']
        common = dict(series=ctx.series(o['series']), ustar=ctx.series(o['ustar']),
                      showplot=o['showplot'], verbose=_dec(o['verbose']), idstr=o['idstr'],
                      swin=ctx.series(o['swin']), nighttime_only=o['nighttime_only'])
        if o['kind'] == 'constant':
            obj = FlagMultipleConstantUstarThresholds(
                thresholds=_dec(o['thresholds']), threshold_labels=_dec(o['threshold_labels']),
                **common)
        else:
            obj = FlagMultipleVariableUstarThresholds(
                threshold_series={label: ctx.series(ref) for label, ref in o['threshold_series']},
                **common)
        obj._results = ctx.frame(o['results'])
    sc = s['ustar_scenarios']
    return dataclasses.replace(
        levels, level33=obj,
        level33_qcf={scen: _qcf_load(q, ctx) for scen, q in s['level33_qcf']},
        filteredseries_level33_qcf={scen: ctx.series(r) for scen, r in s['filteredseries_level33_qcf']},
        filteredseries_level33_hq={scen: ctx.series(r) for scen, r in s['filteredseries_level33_hq']},
        ustar_detection=_detection_load(s['ustar_detection'], ctx, levels),
        ustar_scenarios=None if sc is None else UstarScenarios(**_dec(sc)))


def _detection_state(det) -> dict | None:
    if det is None:
        return None
    from diive.flux.lowres.ustar_detection import UstarThresholdDetection
    if type(det) is not UstarThresholdDetection:
        raise ValueError(f"save_level(L3.3): levels.ustar_detection is a {type(det).__name__}, "
                         f"only UstarThresholdDetection can be saved.")
    stats = det.annual_stats_
    return {
        'nee_col': det.nee_col, 'ta_col': det.ta_col, 'ustar_col': det.ustar_col,
        'swin_col': det.swin_col, 'mode': det.mode, 'n_iter': det.n_iter,
        'percentiles': _enc(det.percentiles), 'random_state': _enc(det.random_state),
        'n_jobs': det.n_jobs, 'mp_kwargs': _enc(det.mp_kwargs), 'cp_kwargs': _enc(det.cp_kwargs),
        'reddyproc_kwargs': _enc(det.reddyproc_kwargs), 'verbose': _enc(det.verbose),
        'samples_': _enc(det.samples_), 'failures_': _enc(det.failures_),
        'vut_samples_': _enc(det.vut_samples_), 'cut_samples_': _enc(det.cut_samples_),
        'annual_stats_': None if stats is None else {
            'index': _enc(stats.index.tolist()), 'index_name': stats.index.name,
            'index_dtype': str(stats.index.dtype),
            'columns': [[c, _enc(stats[c].to_numpy())] for c in stats.columns]},
    }


def _detection_load(state: dict | None, ctx: _LoadContext, levels: LevelResults):
    if state is None:
        return None
    from diive.flux.lowres.ustar_detection import UstarThresholdDetection
    s = state
    # The input of the detection, as run_level33_ustar_detection builds it.
    df = ctx.full_at_level()[[s['ta_col'], s['swin_col'], s['ustar_col']]].copy()
    df[s['nee_col']] = levels.filteredseries_level32_qcf
    det = UstarThresholdDetection(
        df=df, nee_col=s['nee_col'], ta_col=s['ta_col'], ustar_col=s['ustar_col'],
        swin_col=s['swin_col'], mode=s['mode'], n_iter=s['n_iter'],
        percentiles=_dec(s['percentiles']), random_state=_dec(s['random_state']),
        n_jobs=s['n_jobs'], mp_kwargs=_dec(s['mp_kwargs']), cp_kwargs=_dec(s['cp_kwargs']),
        reddyproc_kwargs=_dec(s['reddyproc_kwargs']), verbose=_dec(s['verbose']))
    det.samples_ = _dec(s['samples_'])
    det.failures_ = _dec(s['failures_'])
    det.vut_samples_ = _dec(s['vut_samples_'])
    det.cut_samples_ = _dec(s['cut_samples_'])
    st = s['annual_stats_']
    if st is not None:
        index = pd.Index(_dec(st['index']), name=st['index_name'], dtype=st['index_dtype'])
        det.annual_stats_ = pd.DataFrame({c: _dec(v) for c, v in st['columns']}, index=index)
    return det


# ------------------------------------------------------------------ Level 4.1 and 4.2
#
# The objects of L4.1 and L4.2 are saved field by field with their types
# (_pack), and built again with their own class (_unpack): series and frames
# on the timestamps of fpc_df as column references, other tables as Parquet
# files, large arrays as .npy files, the rest as JSON.

class NotSaved:
    """Stands for a value that the level store does not save, such as a trained model.

    Any use of it raises a ``RuntimeError`` that says which level to run again.
    """

    def __init__(self, what: str, level: str):
        self._what = what
        self._level = level

    def _fail(self, *args, **kwargs):
        raise RuntimeError(f"{self._what} is not saved with the level results. "
                           f"Run {self._level} again to get it.")

    def __getattr__(self, name):
        if name.startswith('__') or name in ('_what', '_level'):
            raise AttributeError(name)
        self._fail()

    __getitem__ = __iter__ = __len__ = __call__ = __contains__ = _fail

    def __bool__(self) -> bool:
        return True

    def __repr__(self) -> str:
        return f"<not saved: {self._what}>"


#: Classes whose objects can be saved, and their modules. Only these are
#: built again on a load.
_CLASSES = {
    'FluxMDS': 'diive.gapfilling.mds',
    'LongTermGapFillingRandomForestTS': 'diive.gapfilling.longterm',
    'LongTermGapFillingXGBoostTS': 'diive.gapfilling.longterm',
    'LongTermGapFillingXGBoostWetNightTS': 'diive.gapfilling.wetnight',
    'NighttimePartitioningOneFlux': 'diive.flux.partitioning.nighttime_oneflux',
    'NighttimePartitioningDiive': 'diive.flux.partitioning.nighttime_oneflux',
    'NighttimePartitioningReddyProc': 'diive.flux.partitioning.nighttime_reddyproc',
    'DaytimePartitioningReddyProc': 'diive.flux.partitioning.daytime_reddyproc',
    'DaytimePartitioningOneFlux': 'diive.flux.partitioning.daytime_oneflux',
    'DaytimePartitioningDiive': 'diive.flux.partitioning.daytime_oneflux',
    'UstarReference': 'diive.flux.postprocessingchain.container',
    'PartitioningReference': 'diive.flux.postprocessingchain.container',
    'UstarReferenceResult': 'diive.flux.lowres.ustar_reference',
    'PartitioningReferenceResult': 'diive.flux.lowres.ustar_reference',
    'TreeSelection': 'diive.gapfilling.tree_selection',
    'RandomForestRegressor': 'sklearn.ensemble',
    'XGBRegressor': 'xgboost',
}

#: Fields that are not saved, by class: the text of the NotSaved error.
_NOT_SAVED = {
    'PartitioningReference': {'instances': "The partitioning instances of the REF versions"},
}

# Long-term machine-learning gap-fillers: fields built again from the input
# (_yearpools, the yearly models) or saved per yearly model.
_ML_REBUILT = ('_yearpools', '_results_yearly', '_traintest_details')
# Fields of a yearly model that its set-up gives again from the input and the
# test records, and the trained model, which is saved separately (_pack_model).
_YEAR_REBUILT = ('regressor', '_model', 'model_df', 'train_df', 'test_df', '_night', '_test_gaps',
                 '_traintest_details')
_DETAILS_REBUILT = ('train_df', 'test_df', 'model')

# Arrays up to this size go into the JSON, larger ones into .npy files.
_JSON_ARRAY_MAX = 64


def _registered(name: str):
    if name not in _CLASSES:
        raise ValueError(f"load_levels: the class {name!r} cannot be loaded.")
    import importlib
    return getattr(importlib.import_module(_CLASSES[name]), name)


def _is_registered(obj) -> bool:
    name = type(obj).__name__
    return name in _CLASSES and _registered(name) is type(obj)


def _is_longterm(obj) -> bool:
    from diive.gapfilling.longterm import LongTermGapFillingBase
    return isinstance(obj, LongTermGapFillingBase)


def _labels(ix: pd.Index, store: _Store, path: str) -> dict:
    out = {'values': [_pack(v, store, path) for v in ix], 'dtype': str(ix.dtype),
           'names': [_pack(n, store, path) for n in ix.names]}
    if isinstance(ix, pd.MultiIndex):
        out['multi'] = True
    return out


def _labels_load(d: dict, ctx) -> pd.Index:
    values = [_unpack(v, ctx) for v in d['values']]
    names = [_unpack(n, ctx) for n in d['names']]
    if d.get('multi'):
        return pd.MultiIndex.from_tuples(values, names=names)
    return pd.Index(values, dtype=d['dtype'], name=names[0])


def _on_fpc(obj, store: _Store) -> bool:
    return isinstance(obj.index, pd.DatetimeIndex) and obj.index.equals(store.fpc_df.index)


def _index_meta(ix: pd.Index, store: _Store, path: str) -> dict:
    return {'name': _pack(ix.name, store, path), 'freq': _freqstr(ix)}


def _index_load(meta: dict, ctx) -> pd.DatetimeIndex:
    from pandas.tseries.frequencies import to_offset
    key = (meta['freq'], json.dumps(meta['name']))
    cache = ctx.indexes
    if key not in cache:
        freq = to_offset(meta['freq']) if meta['freq'] is not None else None
        cache[key] = pd.DatetimeIndex(ctx.fpc_df.index, freq=freq, name=_unpack(meta['name'], ctx))
    return cache[key]


def _pack_table(obj, store: _Store, path: str) -> dict:
    """A frame, series or index that is not on the timestamps of fpc_df, as a Parquet table."""
    if isinstance(obj, pd.Index):
        kind, df = 'index', pd.DataFrame(index=obj)
    elif isinstance(obj, pd.Series):
        kind, df = 'series', obj.to_frame()
    else:
        kind, df = 'frame', obj
    out = df.copy(deep=False)
    out.attrs = {}
    out.columns = [f'c{i}' for i in range(df.shape[1])]
    out.index = out.index.set_names([f'i{j}' for j in range(df.index.nlevels)])
    desc = {'__table__': store.table(out), 'kind': kind,
            'columns': _labels(df.columns, store, path),
            'index_names': [_pack(n, store, path) for n in df.index.names],
            'freq': _freqstr(df.index) if isinstance(df.index, pd.DatetimeIndex) else None,
            # Parquet reads an object column of numbers back as numbers: keep its dtype.
            'object_columns': [i for i in range(df.shape[1]) if df.dtypes.iloc[i] == np.dtype(object)]}
    if kind == 'series':
        desc['name'] = _pack(obj.name, store, path)
    if kind != 'index' and obj.attrs:
        desc['attrs'] = _pack(dict(obj.attrs), store, f'{path}.attrs')
    return desc


def _table_load(d: dict, ctx):
    from pandas.tseries.frequencies import to_offset
    df = ctx.table(d['__table__'])
    for i in d.get('object_columns', ()):
        df[df.columns[i]] = df.iloc[:, i].astype(object)
    df.columns = _labels_load(d['columns'], ctx)
    df.index = df.index.set_names([_unpack(n, ctx) for n in d['index_names']])
    if d['freq'] is not None:
        df.index = pd.DatetimeIndex(df.index, freq=to_offset(d['freq']))
    if d['kind'] == 'index':
        return df.index
    if d['kind'] == 'series':
        df = df.iloc[:, 0].rename(_unpack(d['name'], ctx))
    df.attrs = _unpack(d.get('attrs', {}), ctx)
    return df


def _pack(value, store: _Store, path: str):
    """``value`` as JSON, with references to columns, tables and arrays in ``store``."""
    if isinstance(value, np.generic):
        if value.dtype.kind in 'mMOV':
            raise ValueError(f"save_level({store.level}): {path} is a NumPy {value.dtype} "
                             f"value, which cannot be saved.")
        return {'__np__': value.item(), 'dtype': str(value.dtype)}
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, tuple):
        return {'__tuple__': [_pack(v, store, f'{path}[{i}]') for i, v in enumerate(value)]}
    if type(value) is list:
        return [_pack(v, store, f'{path}[{i}]') for i, v in enumerate(value)]
    if type(value) is dict:
        if all(type(k) is str and not k.startswith('__') for k in value):
            return {k: _pack(v, store, f'{path}.{k}') for k, v in value.items()}
        return {'__items__': [[_pack(k, store, path), _pack(v, store, f'{path}[{k!r}]')]
                              for k, v in value.items()]}
    if isinstance(value, NotSaved):
        return {'__not_saved__': value._what}
    if isinstance(value, pd.Series):
        if _on_fpc(value, store):
            return {'__series__': store.column(value), 'name': _pack(value.name, store, path),
                    'index': _index_meta(value.index, store, path),
                    'attrs': _pack(dict(value.attrs), store, f'{path}.attrs')}
        return _pack_table(value, store, path)
    if isinstance(value, pd.DataFrame):
        if _on_fpc(value, store):
            return {'__frame__': [store.column(value.iloc[:, i]) for i in range(value.shape[1])],
                    'columns': _labels(value.columns, store, path),
                    'index': _index_meta(value.index, store, path),
                    'attrs': _pack(dict(value.attrs), store, f'{path}.attrs')}
        return _pack_table(value, store, path)
    if isinstance(value, pd.Index):
        return _pack_table(value, store, path)
    if value is pd.NaT:
        return {'__nat__': None}
    if isinstance(value, pd.Timestamp):
        return {'__timestamp__': value.isoformat(), 'tz': None if value.tz is None else str(value.tz)}
    if isinstance(value, pd.Timedelta):
        return {'__timedelta__': value.value}
    if isinstance(value, np.ndarray):
        if value.dtype.kind == 'O':
            return {'__objects__': [_pack(v, store, path) for v in value.ravel().tolist()],
                    'shape': list(value.shape)}
        if value.size <= _JSON_ARRAY_MAX and value.dtype.kind in 'biuf':
            return {'__ndarray__': value.ravel().tolist(), 'dtype': str(value.dtype),
                    'shape': list(value.shape)}
        return {'__npy__': store.array(value)}
    if isinstance(value, type):
        if value.__name__ in _CLASSES and _registered(value.__name__) is value:
            return {'__class__': value.__name__}
        raise ValueError(f"save_level({store.level}): {path} is the class {value.__name__}, "
                         f"which cannot be saved.")
    if not _is_registered(value):
        raise ValueError(f"save_level({store.level}): {path} is a {type(value).__name__}, "
                         f"which cannot be saved.")
    name = type(value).__name__
    skip = _NOT_SAVED.get(name, {})
    if dataclasses.is_dataclass(value):
        return {'__dataclass__': name, 'fields': [
            [f.name, {'__not_saved__': skip[f.name]} if f.name in skip
             else _pack(getattr(value, f.name), store, f'{path}.{f.name}')]
            for f in dataclasses.fields(value)]}
    rebuilt = _ML_REBUILT if _is_longterm(value) else ()
    desc = {'__object__': name, 'vars': [
        [k, _pack(v, store, f'{path}.{k}')] for k, v in vars(value).items() if k not in rebuilt]}
    if rebuilt:
        desc['order'] = list(vars(value))
        desc['years'] = [[_pack(year, store, path), _pack_year(model, store, f'{path}[{year}]')]
                         for year, model in value._results_yearly.items()]
    return desc


def _pack_year(model, store: _Store, path: str) -> dict:
    """A trained yearly model: its results and, with ``store.save_models``, its models."""
    details = model._traintest_details
    out = {'vars': [[k, _pack(v, store, f'{path}.{k}')] for k, v in vars(model).items()
                    if k not in _YEAR_REBUILT],
           'order': list(vars(model)),
           'details_keys': list(details),
           'details': [[k, _pack(v, store, f'{path}.details.{k}')] for k, v in details.items()
                       if k not in _DETAILS_REBUILT]}
    if store.save_models:
        out['model'] = _pack_model(model._model, store, f'{path}._model')
        if 'model' in details:
            # The train/test model is the gap-filling model until fillgaps() runs.
            dm = details['model']
            out['details_model'] = ('model' if dm is model._model
                                    else _pack_model(dm, store, f'{path}.details.model'))
    return out


def _is_fitted(model) -> bool:
    if type(model).__name__ == 'XGBRegressor':
        return hasattr(model, '_Booster')
    return hasattr(model, 'estimators_')


def _pack_model(model, store: _Store, path: str) -> dict:
    """A trained model as a reference to its file in ``models/``."""
    if isinstance(model, NotSaved):
        # Loaded from a folder without models and saved again.
        return _pack(model, store, path)
    name = type(model).__name__
    if name not in ('RandomForestRegressor', 'XGBRegressor') or not _is_registered(model):
        raise ValueError(f"save_level({store.level}): {path} is a {name}, which cannot be saved.")
    if not _is_fitted(model):
        # Not trained: the set-up on load gives the same untrained model.
        return {'__model__': None}
    out = {'__model__': store.model(model)}
    if name == 'XGBRegressor':
        # The XGBoost file keeps the trees, not all parameters of the scikit-learn API.
        out['params'] = _pack(model.get_params(), store, f'{path}.params')
    return out


def _unpack_model(desc: dict, rebuilt, ctx):
    """The model of ``desc`` (from _pack_model). ``rebuilt``: the untrained model of the set-up."""
    if '__not_saved__' in desc:
        return _unpack(desc, ctx)
    if desc['__model__'] is None:
        return rebuilt
    model = ctx.model(desc['__model__'])
    if 'params' in desc:
        model.set_params(**_unpack(desc['params'], ctx))
    return model


def _unpack(value, ctx):
    if isinstance(value, list):
        return [_unpack(v, ctx) for v in value]
    if not isinstance(value, dict):
        return value
    if not value or not next(iter(value)).startswith('__'):
        return {k: _unpack(v, ctx) for k, v in value.items()}
    kind = next(iter(value))
    level = ctx.state['level']
    if kind == '__np__':
        return np.dtype(value['dtype']).type(value['__np__'])
    if kind == '__tuple__':
        return tuple(_unpack(v, ctx) for v in value['__tuple__'])
    if kind == '__items__':
        return {_unpack(k, ctx): _unpack(v, ctx) for k, v in value['__items__']}
    if kind == '__not_saved__':
        return NotSaved(value['__not_saved__'], level)
    if kind == '__series__':
        s = ctx.column(value['__series__']).copy()
        s.index = _index_load(value['index'], ctx)
        s = s.rename(_unpack(value['name'], ctx))
        s.attrs = _unpack(value['attrs'], ctx)
        return s
    if kind == '__frame__':
        parts = [ctx.column(r) for r in value['__frame__']]
        df = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=ctx.fpc_df.index)
        df.columns = _labels_load(value['columns'], ctx)
        df.index = _index_load(value['index'], ctx)
        df.attrs = _unpack(value['attrs'], ctx)
        return df
    if kind == '__table__':
        return _table_load(value, ctx)
    if kind == '__nat__':
        return pd.NaT
    if kind == '__timestamp__':
        ts = pd.Timestamp(value['__timestamp__'])
        return ts if value['tz'] is None else ts.tz_convert(value['tz'])
    if kind == '__timedelta__':
        return pd.Timedelta(value['__timedelta__'])
    if kind == '__objects__':
        out = np.empty(len(value['__objects__']), dtype=object)
        out[:] = [_unpack(v, ctx) for v in value['__objects__']]
        return out.reshape(value['shape'])
    if kind == '__ndarray__':
        return np.array(value['__ndarray__'], dtype=value['dtype']).reshape(value['shape'])
    if kind == '__npy__':
        return ctx.array(value['__npy__'])
    if kind == '__class__':
        return _registered(value['__class__'])
    if kind == '__dataclass__':
        cls = _registered(value['__dataclass__'])
        return cls(**{k: _unpack(v, ctx) for k, v in value['fields']})
    if kind == '__object__':
        cls = _registered(value['__object__'])
        obj = cls.__new__(cls)
        for k, v in value['vars']:
            setattr(obj, k, _unpack(v, ctx))
        if 'years' in value:
            _load_years(obj, value['years'], ctx)
            _reorder(obj, value['order'])
        return obj
    raise ValueError(f"load_levels({level}): unknown saved value {kind!r}.")


def _load_years(obj, years: list, ctx) -> None:
    """Set up the yearly models of a long-term gap-filler again and restore their results."""
    level = ctx.state['level']
    obj._yearpools = None
    obj._results_yearly = {}
    obj._traintest_details = {}
    # The same yearly pools and train/test splits as in the live run: they
    # follow from the input, the test records and the settings.
    obj.create_yearpools()
    obj.initialize_yearly_models()
    if [_unpack(y, ctx) for y, _ in years] != list(obj._results_yearly):
        raise ValueError(f"load_levels({level}): the yearly models of a gap-filler do not fit "
                         f"its saved input.")
    for year, saved in years:
        model = obj._results_yearly[_unpack(year, ctx)]
        untrained = model._model
        for k, v in saved['vars']:
            setattr(model, k, _unpack(v, ctx))
        # Folders saved without models (models=False, or store version 2).
        details_model = model._model = NotSaved("The trained model", level)
        if 'model' in saved:
            model._model = _unpack_model(saved['model'], untrained, ctx)
            dm = saved.get('details_model')
            details_model = (model._model if dm in (None, 'model')
                             else _unpack_model(dm, untrained, ctx))
        details = {k: _unpack(v, ctx) for k, v in saved['details']}
        rebuilt = {'train_df': model.train_df, 'test_df': model.test_df, 'model': details_model}
        model._traintest_details = {k: rebuilt[k] if k in rebuilt else details[k]
                                    for k in saved['details_keys']}
        obj._traintest_details[_unpack(year, ctx)] = model._traintest_details
        _reorder(model, saved['order'])


def _reorder(obj, order: list) -> None:
    """Fields of ``obj`` in the order of the live object."""
    fields = vars(obj)
    obj.__dict__ = {**{k: fields[k] for k in order if k in fields}, **fields}


_LEVEL41_FIELDS = ('level41_mds', 'level41_rf', 'level41_xgb', 'level41_xgbwn',
                   'ustar_reference', 'gapfill_main')
_LEVEL42_FIELDS = ('level42_nt_of', 'level42_nt_rp', 'level42_dt_rp', 'level42_dt_of',
                   'level42_nt_dv', 'level42_dt_dv', 'partitioning_reference',
                   'partition_main')


def _save_fields(fields: tuple):
    def save(data: FluxLevelData, store: _Store) -> dict:
        return {f: _pack(getattr(data.levels, f), store, f'levels.{f}') for f in fields}
    return save


def _load_fields(fields: tuple):
    def load(ctx: _LoadContext, levels: LevelResults) -> LevelResults:
        # A field that an older version did not save keeps its default
        return dataclasses.replace(levels, **{f: _unpack(ctx.objects[f], ctx) for f in fields
                                              if f in ctx.objects})
    return load


_SAVERS = {'L2': _save_level2, 'L3.1': _save_level31, 'L3.2': _save_level32,
           'L3.3': _save_level33, 'L4.1': _save_fields(_LEVEL41_FIELDS),
           'L4.2': _save_fields(_LEVEL42_FIELDS)}
_LOADERS = {'L2': _load_level2, 'L3.1': _load_level31, 'L3.2': _load_level32,
            'L3.3': _load_level33, 'L4.1': _load_fields(_LEVEL41_FIELDS),
            'L4.2': _load_fields(_LEVEL42_FIELDS)}
