"""
POSTPROCESSINGCHAIN.STEPWISE: RUN THE CHAIN LEVEL BY LEVEL FROM A SITE FILE
===========================================================================

Settings per level, saved level results and the checks before a run continues.

Part of the diive library: https://github.com/holukas/diive

``diive fluxchain run`` (:func:`~diive.flux.postprocessingchain.site.run_site`) saves
the chain of each flux in ``<result folder>/chain/<flux>/``. The level store
(:mod:`~diive.flux.postprocessingchain.levelstore`) writes the start data and
one folder per level. This module writes ``steps.json`` next to them::

    chain/FC/
      init.json                  # start data: columns, hash (level store)
      init.parquet               # start data, only if data.parquet does not have it
      L2/, L3.1/, ...            # one folder per saved level (level store)
      steps.json                 # diive version, input hash, settings per level

The input columns are in ``data.parquet`` of the result folder. The start data
of the fluxes comes from there, so the folder holds the input once
(:func:`write_table`).

``steps.json`` holds the diive version, the hash of the input data
(:func:`input_hash`) and, for each saved level, the settings the level used
(:func:`level_settings`) and a hash of the settings of this level and all
earlier levels (:func:`settings_hashes`).

A run finds the first level that must run (:func:`first_level_to_run`) and loads
the saved levels before it. With ``--fresh`` it runs all levels.

A run that starts at a given level (``diive fluxchain run SITE --level L3.2``) also
loads the saved levels before it. First :func:`check_saved` makes sure that the
saved results still fit. It stops with :class:`StaleResultError` if:

- the level before is not saved,
- the saved results were made with another diive version,
- the input data changed,
- the settings of an earlier level changed. The message names the first
  level that changed and its changed settings,
- a model file of a saved level is missing or changed
  (:func:`~diive.flux.postprocessingchain.levelstore.model_file_problems`).

The settings of a level are its ``FluxConfig`` fields
(:func:`~diive.flux.postprocessingchain.run_chain.config_fields_by_level`),
from the config after the preset and the roles, as ``prepare_chain`` gives
it for a run that stops after this level. Level 2 also has the values of
``[site]`` and ``[init]`` (``lat``, ``lon``, ``utc_offset``,
``nighttime_threshold``, ``daytime_accept_qcf_below``,
``nighttime_accept_qcf_below``, ``ustarcol``), the ``roles`` and the
``decisions`` on other variables, because these change the start data of
the chain. Level 3.2 also has the ``decisions`` on the flux, because Level
3.2 removes these periods. The reason, author and date of a decision are
not settings.
"""
from __future__ import annotations

import dataclasses
import errno
import hashlib
import json
import os
import time
import warnings
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from diive.core.utils.paths import expand_home, hide_home
from diive.flux.postprocessingchain.run_chain import (
    CHAIN_LEVELS,
    MissingFieldsError,
    _partition_flags,
    config_fields_by_level,
    main_variant,
    prepare_chain,
)

#: Folder in the result folder for the saved chain, one subfolder per flux.
CHAIN_DIR = 'chain'

#: File in the folder of a flux with the version, input hash and settings per level.
STEPS_FILE = 'steps.json'

STEPS_VERSION = 1

_DECISION_KEYS = ('variable', 'action', 'start', 'end', 'value')


class StaleResultError(ValueError):
    """The saved results do not fit the site file, the input or the diive version."""


class LevelNotInSettingsError(ValueError):
    """The settings of a flux do not run the level that the run starts with."""


#: File in the result folder while a run is not finished.
UNFINISHED_FILE = 'unfinished.json'


#: File in the result folder that a run keeps locked, see :func:`folder_lock`.
LOCK_FILE = 'run.lock'
#: The locked byte. Far after the text, because Windows does not let others read it.
_LOCK_POS = 2 ** 30


def _lock_byte(file) -> bool:
    """Lock ``file`` without waiting. False if another run has the lock. True also
    if the file system has no locks. The system releases the lock when the program ends."""
    try:
        if os.name == 'nt':
            import msvcrt
            file.seek(_LOCK_POS)
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as err:
        return err.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK)
    return True


@contextmanager
def folder_lock(outdir):
    """Only one run at a time in a result folder. Two runs would replace the
    saved levels of each other.

    The folder is made if it does not exist, and removed again if the run
    writes nothing.

    Raises:
        ValueError: Another run uses the folder.
    """
    outdir = Path(outdir)
    made = [p for p in (outdir, *outdir.parents) if not p.exists()]
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / LOCK_FILE
    file = open(path, 'a+', encoding='utf-8')
    try:
        if not _lock_byte(file):
            file.seek(0)
            started = file.read(200).strip()
            raise ValueError(f"Another run uses the result folder {outdir}"
                             + (f" ({started})" if started else '') + ". Wait until it is "
                             "finished, or give another folder with --out.")
        file.seek(0)
        file.truncate()
        file.write(f"started {datetime.now():%Y-%m-%d %H:%M}, process {os.getpid()}\n")
        file.flush()
        try:
            yield
        finally:
            if os.name != 'nt':  # before the lock ends. Windows cannot delete an open file.
                path.unlink(missing_ok=True)
            file.close()
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass  # another run has it open now
            for folder in made:
                try:
                    folder.rmdir()
                except OSError:
                    break  # not empty
    finally:
        file.close()


def run_command(site, outdir=None, fluxes=None) -> str:
    """The ``diive fluxchain run`` command for a site file, to copy into the
    terminal: with ``--out`` for another result folder than the default and
    with ``--flux`` for each flux in ``fluxes``."""
    from diive.flux.postprocessingchain.site import result_folder
    parts = ['diive fluxchain run', _command_path(site.path)]
    if outdir is not None and Path(outdir).resolve() != result_folder(site.path).resolve():
        parts += ['--out', _command_path(outdir)]
    parts += [f"--flux {name}" for name in fluxes or ()]
    return ' '.join(parts)


def _command_path(path) -> str:
    """A path as text for a command: short where possible, in quotes if it has a space."""
    path = Path(path).resolve()
    try:
        rel = os.path.relpath(path)
    except ValueError:  # another drive
        rel = str(path)
    out = str(path) if rel.startswith('..') else rel
    return f'"{out}"' if ' ' in out else out


def next_command(site, runs: dict, outdir, fluxes=None) -> str:
    """The command after a finished run: ``diive fluxchain run`` if the settings
    have more levels than the run, else ``diive fluxchain view``.

    Args:
        site: The :class:`~diive.flux.postprocessingchain.site.SiteFile`.
        runs: ``{flux: FluxRun}`` after the run.
        outdir: Result folder.
        fluxes: The fluxes that the user selected, None for all.
    """
    for run in runs.values():
        try:
            plan = _quiet_prepare(run.data, run.spec.config, None, None)['levels']
        except (ValueError, KeyError):  # a later level needs settings. Its run names them.
            plan = CHAIN_LEVELS
        done = CHAIN_LEVELS.index(run.data.level_ids[-1])
        if any(CHAIN_LEVELS.index(lv) > done for lv in plan):
            return run_command(site, outdir, fluxes)
    return f"diive fluxchain view {_command_path(outdir)}"


def mark_unfinished(outdir, **values) -> None:
    """Write ``unfinished.json`` in the result folder: a run started, and the
    report and the data are not written yet (see :func:`unfinished_message`)."""
    values = {k: hide_home(v) if isinstance(v, str) else v for k, v in values.items()}
    Path(outdir).mkdir(parents=True, exist_ok=True)
    (Path(outdir) / UNFINISHED_FILE).write_text(json.dumps(values, indent=1) + '\n',
                                                encoding='utf-8')


def clear_unfinished(outdir, fluxes) -> None:
    """Remove ``unfinished.json`` after a run of ``fluxes`` wrote its results.
    It stays if the unfinished run had other fluxes too."""
    path = Path(outdir) / UNFINISHED_FILE
    state = _read_unfinished(outdir)
    left = [name for name in (state or {}).get('fluxes') or () if name not in fluxes]
    if left:
        mark_unfinished(outdir, **{**state, 'fluxes': left})
    else:
        path.unlink(missing_ok=True)


def _read_unfinished(outdir) -> dict | None:
    try:
        state = json.loads((Path(outdir) / UNFINISHED_FILE).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    return state if isinstance(state, dict) else None


def unfinished_message(outdir) -> str | None:
    """What to know about a result folder whose last run did not finish, None
    if it finished. The saved levels are then from the last run, but the
    report, the record and ``data.parquet`` are from the run before it."""
    state = _read_unfinished(outdir)
    if state is None:
        return None
    fluxes = ', '.join(state.get('fluxes') or ())
    problem = str(state.get('error') or '').removeprefix(f"{state.get('flux')}: ")
    out = (f"The last run ({state.get('started')}, {fluxes}) did not finish. It stopped at "
           f"{state.get('level')}" + (f" of {state['flux']}" if state.get('flux') else '')
           + (f": {problem}" if problem else '.'))
    if (Path(outdir) / 'record.json').is_file():
        out += (f"\nThe report, the summary and data.parquet show the results of an earlier run "
                f"for {fluxes}.")
    else:
        out += "\nThere is no report and no data.parquet yet."
    return expand_home(
        out + f"\nCorrect the problem, then continue with: {state.get('command')}")


_ROLE_TEXTS = {'ta': 'air temperature', 'sw_in': 'incoming radiation', 'vpd': 'VPD'}


def _role_example(role: str, data) -> str:
    """Example value of a role for the ``[roles]`` table, with a column of the
    data if one has a usual name."""
    from diive.flux.postprocessingchain.roles import CHAIN_UNITS, qualified_matches
    kind = role.removesuffix('_f')
    columns = data.full_df.columns
    measured = next((m for m in data.meta.roles if m.role == kind), None)
    if measured is not None and (kind == 'vpd' or measured.unit != CHAIN_UNITS[kind]):
        return f'{{ column = "{measured.column}", unit = "{measured.unit}" }}'
    if kind == 'vpd':
        found = ['VPD_EP'] if 'VPD_EP' in columns else qualified_matches('VPD', columns)
        return f'{{ column = "{(found or ["VPD_EP"])[0]}", unit = "hPa" }}'
    if measured is not None:
        return f'"{measured.column}"'
    name = kind.upper()
    return f'"{(qualified_matches(name, columns) or [f"{name}_1_1_1"])[0]}"'


def _missing_message(err, flux: str, data) -> str:
    """The missing settings of a ``MissingFieldsError`` as lines to add to the
    site file."""
    from diive.flux.lowres.common import is_co2_flux
    from diive.flux.postprocessingchain.roles import FIELD_ROLES
    values = {'ustar_thresholds': '[0.1]', 'ustar_labels': '["CUT_16", "CUT_50", "CUT_84"]'}
    notes = {'ustar_thresholds': 'in m s-1, with ustar_labels = ["CUT_50"]. For a u* detection, '
                                 'write preset = "diive" and not this line.',
             'ustar_labels': 'one label for each threshold'}
    if not is_co2_flux(flux):  # an energy flux gets its lines from with_ustar_lines
        notes['ustar_thresholds'] = ('in m s-1, the thresholds of the CO2 flux. With a [flux.FC] '
                                     'table, remove the ustar_ lines: the run takes them from FC.')
    roles, lines, other = {}, [], []
    for text in err.missing:
        head, _, reason = text.partition(' (')
        reason = reason.removesuffix(')').replace('=True', ' = true')
        fields = head.split(' / ')
        if all(f in FIELD_ROLES for f in fields):
            for f in fields:
                if not getattr(err.config, f):
                    for role in FIELD_ROLES[f]:
                        roles.setdefault(role, []).append(f)
            continue
        key, _, value = head.partition('=')
        key = key.split(' or ')[0]
        if not hasattr(err.config, key):
            other.append(text)
            continue
        value = (value.lower() if value in ('True', 'False') else value.replace("'", '"')
                 or values.get(key) or (_role_example('ta_f', data) if key == 'wetnight_ta'
                                        else '"COLUMN"'))
        lines.append(f"      {key} = {value}  # {notes.get(key, reason)}")
    out = "settings are missing."
    if roles:
        out += "\n    Add the column(s) of the drivers under [roles], for example:" + ''.join(
            f"\n      {role} = {_role_example(role, data)}  # {_ROLE_TEXTS[role.removesuffix('_f')]}"
            f"{', gap-filled' if role.endswith('_f') else ''}, for {', '.join(roles[role])}"
            for role in ('ta', 'ta_f', 'sw_in', 'sw_in_f', 'vpd_f') if role in roles)
    if lines:
        out += '\n'.join([f"\n    Add to the [flux.{flux}] table, for example:", *lines])
    return out + ''.join(f"\n    {text}" for text in other)


def site_message(err: Exception, flux: str, data=None) -> str:
    """Text of an error of ``prepare_chain`` or ``init_flux_data`` in the words
    of the site file: the lines to add under ``[roles]`` and ``[flux.<flux>]``.

    Args:
        err: The error.
        flux: Name of the ``[flux.*]`` table.
        data: Container from ``init_flux_data``, None if it was not made.
    """
    if isinstance(err, MissingFieldsError) and data is not None:
        return _missing_message(err, flux, data)
    text = str(err.args[0] if isinstance(err, KeyError) and err.args else err)
    for old, new in (
            ("FluxConfig references column(s) not present in data.full_df:",
             "the chain needs columns that are not in the input data:"),
            ("FluxConfig has invalid value(s):", f"values in [flux.{flux}] are not valid:")):
        text = text.replace(old, new)
    return text


def _site_prepare(name: str, data, config, until) -> dict:
    """``prepare_chain`` for a flux of a site file, see :func:`site_message`."""
    from diive.flux.postprocessingchain.ustarshare import for_checks
    try:
        return _quiet_prepare(data, for_checks(config), None, until)
    except (ValueError, KeyError) as err:
        raise (KeyError if isinstance(err, KeyError) else ValueError)(
            f"{name}: {site_message(err, name, data)}") from None


def data_problems(data, prep: dict, config) -> list[str]:
    """Problems of the data that would stop the run at a later level or give
    results that make no sense: a column without any value, or gap-filling
    with only a part of the drivers.

    Args:
        data: Container from ``init_flux_data``.
        prep: Result of ``prepare_chain``.
        config: The ``FluxConfig`` before ``prepare_chain``.

    Returns:
        The problems, empty if there are none.
    """
    c, levels, full = prep['config'], prep['levels'], data.full_df
    out = []
    if not full[data.meta.fluxcol].notna().any():
        out.append(f"the flux column {data.meta.fluxcol} has no values.")
    used = {}
    if 'L3.3' in levels:
        used[data.meta.ustarcol] = 'u*'
        if c.ustar_detection_mode == 'bootstrap':
            used.update({c.ustar_bootstrap_ta_col: 'driver of the u* detection',
                         c.ustar_bootstrap_swin_col: 'driver of the u* detection'})
    ml = 'L4.1' in levels and (c.gapfill_rf or c.gapfill_xgb or c.gapfill_xgb_wetnight)
    if ml:
        used.update({col: 'driver of the gap-filling' for col in c.gapfilling_features or ()})
    if 'L4.1' in levels and c.gapfill_mds:
        used.update({col: 'driver of the gap-filling' for col in (c.mds_swin, c.mds_ta, c.mds_vpd)})
    if prep['partitioning']:
        used.update({col: 'driver of the partitioning' for col in (
            c.partition_ta, c.partition_sw_in, c.partition_ta_f, c.partition_sw_in_f,
            c.partition_vpd_f)})
    out += [f"the column {col} ({what}) has no values." for col, what in used.items()
            if col in full.columns and not full[col].notna().any()]
    if ml and not config.gapfilling_features:
        # The features come from the roles, see config_with_roles
        columns = {m.role for m in data.meta.roles}
        examples = {r: (_ROLE_TEXTS[r.removesuffix('_f')], _role_example(r, data))
                    for r in ('ta_f', 'sw_in_f', 'vpd_f')}
        missing = {r: e for r, e in examples.items() if r not in columns}
        if missing:
            names = ', '.join(f"{what} ({role})" for role, (what, _) in missing.items())
            lines = ''.join(f"\n      {role} = {example}" for role, (_, example) in missing.items())
            features = ', '.join(f'"{f}"' for f in c.gapfilling_features or ())
            out.append(f"the gap-filling has no {names}. Add the gap-filled column(s) under "
                       f"[roles], for example:{lines}\n    To fill the gaps without them, write "
                       f"gapfilling_features = [{features}] in the "
                       f"[flux.{data.meta.fluxcol}] table.")
    return out


def _with_decisions(data, start):
    """``data`` with the manual decisions of ``start``. Saved levels have the
    decisions of the run that saved them, and Level 3.2 applies those on the flux."""
    return dataclasses.replace(
        data, meta=dataclasses.replace(data.meta, decisions=start.meta.decisions))


def chain_folder(outdir, flux: str) -> Path:
    """Folder of the saved chain of one flux in the result folder ``outdir``."""
    return Path(outdir) / CHAIN_DIR / flux


def write_table(outdir, write, starts: dict) -> None:
    """Write ``data.parquet`` of a result folder and take the start data of the
    saved chains from it.

    A chain that finds its start data in the old file gets its own copy first.
    After ``write``, each chain that finds the same start data in the new file
    loses its copy (:func:`~diive.flux.postprocessingchain.levelstore.share_start`).

    Args:
        outdir: Result folder.
        write: Function that writes ``data.parquet``, without arguments.
        starts: ``{flux: full_df}`` of the fluxes in memory, for the case that
            the old file no longer has the start data.
    """
    from diive.core.io.project import DATA_FILE
    from diive.core.utils.console import warn
    from diive.flux.postprocessingchain.levelstore import keep_start, share_start
    folders = []
    for path in sorted((Path(outdir) / CHAIN_DIR).glob('*/init.json')):
        folder = path.parent
        try:
            keep_start(folder, starts.get(folder.name))
        except (ValueError, FileNotFoundError) as err:
            warn(f"{folder.name}: the saved levels cannot be loaded any more. {err}")
        else:
            folders.append(folder)
    write()
    share_start(folders, Path(outdir) / DATA_FILE)


def input_hash(df) -> str:
    """Hash of the input data (``load_site_input``): values, index, names and dtypes."""
    from diive.flux.postprocessingchain.levelstore import frame_sha256
    return frame_sha256(df)


def _diive_version() -> str:
    from diive import __version__
    return __version__


def _plain(value):
    from diive.flux.postprocessingchain.record import _jsonable
    return _jsonable(value)


def _hash(obj) -> str:
    text = json.dumps(obj, sort_keys=True, allow_nan=True, separators=(',', ':'))
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


@contextmanager
def _verbosity(level: int):
    """At most this verbosity and no Python warnings in the block."""
    from diive.core.utils.console import get_verbosity, set_verbosity
    previous = get_verbosity()
    set_verbosity(min(previous, level))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            yield
    finally:
        set_verbosity(previous)


def _quiet_prepare(data, config, preset, until) -> dict:
    """``prepare_chain`` without its console text and warnings."""
    from diive.core.utils.console import VERBOSE_ERROR
    with _verbosity(VERBOSE_ERROR):
        return prepare_chain(data, config, preset=preset, until=until)


def _decision(applied) -> dict:
    return {k: _plain(getattr(applied.decision, k)) for k in _DECISION_KEYS}


def level_settings(data, config, *, preset: str | None = None,
                   until: str | None = None) -> dict[str, dict]:
    """Settings that each level uses, for the levels up to ``until``.

    See the module docstring for what the settings of a level are.

    Args:
        data: Container from ``init_flux_data``. Its ``meta`` gives the
            ``[site]`` and ``[init]`` values, the roles and the decisions.
        config: The ``FluxConfig`` of the flux, as in the site file.
        preset: Optional preset name.
        until: Last level. ``None``: all levels.

    Returns:
        ``{level: {setting: value}}`` with JSON values, in chain order.

    Raises:
        ValueError: A setting of a level up to ``until`` is missing or not valid.
        KeyError: A column that a level up to ``until`` needs is not in the data.
    """
    if until is not None and until not in CHAIN_LEVELS:
        raise ValueError(f"until must be one of {CHAIN_LEVELS} or None, got {until!r}.")
    stop = CHAIN_LEVELS.index(until) if until else len(CHAIN_LEVELS) - 1
    meta = data.meta
    fields = config_fields_by_level()
    decisions = getattr(meta, 'decisions', ())
    out = {}
    for level in CHAIN_LEVELS[:stop + 1]:
        effective = _quiet_prepare(data, config, preset, level)['config']
        s = {f: getattr(effective, f) for f in fields[level]}
        if level == 'L2':
            s.update(lat=meta.site_lat, lon=meta.site_lon, utc_offset=meta.utc_offset,
                     nighttime_threshold=meta.nighttime_threshold,
                     daytime_accept_qcf_below=meta.daytime_accept_qcf_below,
                     nighttime_accept_qcf_below=meta.nighttime_accept_qcf_below,
                     ustarcol=meta.ustarcol,
                     roles=[dataclasses.asdict(m) for m in getattr(meta, 'roles', ())],
                     decisions=[_decision(a) for a in decisions
                                if a.decision.variable != meta.fluxcol])
        elif level == 'L3.2':
            s['decisions'] = [_decision(a) for a in decisions
                              if a.decision.variable == meta.fluxcol]
        elif level == 'L3.3' and effective.ustar_detection_mode == 'bootstrap':
            # An older version also used the records that L2 to L3.2 rejected. With this
            # entry, its saved thresholds are out of date.
            s['ustar_detection_input'] = 'records that L2 to L3.2 kept'
        elif level == 'L4.2' and len(_partition_flags(effective)) > 1:
            s['partition_main'] = main_variant(effective)
        out[level] = _plain(s)
    return out


def _settings(data, config, until: str | None) -> dict[str, dict]:
    """:func:`level_settings`, also for a flux whose u* thresholds are not known
    yet. The text for them then differs from the settings of each saved level."""
    from diive.flux.postprocessingchain.ustarshare import for_checks, is_open
    settings = level_settings(data, for_checks(config), until=until)
    if is_open(config) and 'L3.3' in settings:
        settings['L3.3']['ustar_thresholds'] = 'not known yet'
    return settings


def _with_scenarios(spec, scenarios):
    """``spec`` with the detected u* thresholds of the CO2 flux, if it uses them."""
    from diive.flux.postprocessingchain.ustarshare import detected_thresholds, is_open
    if scenarios is None or not spec.ustar_from or not is_open(spec.config):
        return spec
    return dataclasses.replace(spec, config=detected_thresholds(spec.config, scenarios))


def settings_hashes(settings: dict) -> dict[str, str]:
    """One hash per level, of the settings of the level and of all earlier levels.

    Args:
        settings: ``{level: {setting: value}}``, as :func:`level_settings`
            gives it. A level that is not in it (for example ``'L4.1'`` of a
            run without gap-filling) is left out.

    Returns:
        ``{level: hash}`` in chain order.
    """
    out, upto = {}, []
    for level in CHAIN_LEVELS:
        if level in settings:
            upto.append([level, settings[level]])
            out[level] = _hash(upto)
    return out


def read_steps(folder) -> dict | None:
    """Content of ``steps.json`` in the folder of a flux, None if there is none."""
    path = Path(folder) / STEPS_FILE
    if not path.is_file():
        return None
    try:
        steps = json.loads(path.read_text(encoding='utf-8'))
    except ValueError:
        return None
    return steps if isinstance(steps, dict) and isinstance(steps.get('levels'), dict) else None


def _write_steps(folder: Path, steps: dict, in_report: bool = False) -> None:
    """Write ``steps.json``. Without ``in_report`` it gets a note that the report and
    the record do not have the saved levels yet, see :func:`is_in_report`.

    Raises:
        ValueError: The file cannot be written.
    """
    steps = {k: v for k, v in steps.items() if k != 'in_report'}
    if not in_report:
        steps['in_report'] = False
    path = Path(folder) / STEPS_FILE
    new = path.with_suffix('.tmp')
    for i in range(6):  # a sync program can have the file open for a moment
        try:
            new.write_text(json.dumps(steps, indent=1, allow_nan=True) + '\n', encoding='utf-8')
            os.replace(new, path)
            return
        except OSError as err:
            error = err
            if i < 5:
                time.sleep(0.2)
    try:
        new.unlink(missing_ok=True)
    except OSError:
        pass
    raise ValueError(f"Cannot write {path}. Another program has the file open, or it is "
                     f"read-only. Close the program and run again. The run uses the levels "
                     f"that are saved.") from error


def is_in_report(folder) -> bool:
    """False if levels in the folder of a flux were saved after the last report and
    record were written, because a run did not finish. The record then does not
    describe the saved levels."""
    return (read_steps(folder) or {}).get('in_report', True)


def set_in_report(folder) -> None:
    """Note that the report and the record have the saved levels of the flux now."""
    steps = read_steps(folder)
    if steps is not None and not is_in_report(folder):
        _write_steps(Path(folder), steps, in_report=True)


def _changed(old: dict, new: dict) -> list[str]:
    return sorted(k for k in set(old) | set(new)
                  if k not in old or k not in new or old[k] != new[k])


def _settings_message(flux: str, level: str, fields: list) -> str:
    return (f"{flux}: Settings of {level} changed since the saved run ({', '.join(fields)}). "
            f"Run --level {level} first.")


def _first_changed(flux: str, ran: dict, settings: dict, levels) -> str | None:
    """Message for the first level in ``levels`` with other settings than it ran with."""
    for lv in levels:
        fields = _changed(ran.get(lv) or {}, settings.get(lv) or {})
        if fields:
            return _settings_message(flux, lv, fields)
    return None


def first_level_to_run(folder, *, plan: list, settings: dict,
                       input_hash_now: str) -> tuple[str | None, str]:
    """The first level that must run, because its saved result is missing or
    does not fit the site file, the input or the diive version.

    Args:
        folder: Folder of the saved chain of the flux.
        plan: The levels of the flux, in order, as ``prepare_chain`` gives them.
        settings: Settings per level now, see :func:`level_settings`.
        input_hash_now: Hash of the input data now, see :func:`input_hash`.

    Returns:
        ``(level, reason)``. The level is None if all levels of ``plan`` are
        up to date. The reason is ``''`` if the level is only not saved yet.
    """
    from diive.flux.postprocessingchain.levelstore import model_file_problems, saved_levels
    folder = Path(folder)
    steps = read_steps(folder) if folder.is_dir() else None
    saved = saved_levels(folder) if steps else []
    if not saved:
        return plan[0], ''
    if steps.get('diive_version') != _diive_version():
        return plan[0], f"the saved levels are from diive {steps.get('diive_version')}"
    if steps.get('input_hash') != input_hash_now:
        return plan[0], 'the input data changed'
    models = dict(reversed(model_file_problems(folder, [lv for lv in saved if lv in plan])))
    for lv in plan:
        if lv not in saved or lv not in steps['levels']:
            return lv, ''
        dropped = [s for s in saved if s not in plan
                   and CHAIN_LEVELS.index(s) < CHAIN_LEVELS.index(lv)]
        if dropped:
            return lv, f"the settings do not run {dropped[0]} any more"
        fields = _changed(steps['levels'][lv].get('settings') or {}, settings.get(lv) or {})
        if fields:
            return lv, f"settings of {lv} changed: {', '.join(fields)}"
        if lv in models:
            return lv, models[lv]
    return None, ''


def check_saved(folder, level: str, *, plan: list, settings: dict, input_hash_now: str,
                flux: str = '', command: str = 'diive fluxchain run SITE') -> dict:
    """Check that the saved results in ``folder`` fit for a run that starts at ``level``.

    Args:
        folder: Folder of the saved chain of the flux.
        level: First level of the run.
        plan: The levels of the flux up to ``level``, in order, as
            ``prepare_chain`` gives them.
        settings: Settings per level now, see :func:`level_settings`.
        input_hash_now: Hash of the input data now, see :func:`input_hash`.
        flux: Name of the flux, for the messages.
        command: The run command for the messages, see :func:`run_command`.

    Returns:
        The content of ``steps.json``.

    Raises:
        StaleResultError: The level before ``level`` is not saved, the
            saved results are from another diive version, other input data or
            other settings of an earlier level, or a model file of a saved
            level is missing or changed.
    """
    from diive.flux.postprocessingchain.levelstore import LEVELS, model_file_problems, saved_levels
    folder = Path(folder)
    before = plan[plan.index(level) - 1]
    if before not in LEVELS:
        first = next(lv for lv in plan if lv not in LEVELS)
        raise StaleResultError(
            f"{flux}: diive cannot save {before} yet, so {level} cannot start from saved "
            f"results. Run from {first}: {command} --level {first} --until {level}")
    steps = read_steps(folder) if folder.is_dir() else None
    if (steps is None or before not in steps['levels']
            or before not in saved_levels(folder)):
        raise StaleResultError(
            f"{flux}: no saved result of {before}. Run {before} first ({command} "
            f"--level {before}, or {command} --until {before}).")
    version = _diive_version()
    if steps.get('diive_version') != version:
        raise StaleResultError(
            f"{flux}: the saved results were made with diive {steps.get('diive_version')}, "
            f"this is diive {version}. Run again from L2 ({command}).")
    if steps.get('input_hash') != input_hash_now:
        raise StaleResultError(f"{flux}: The input changed since the saved run. "
                               f"Run again from L2.")
    ran = {lv: v.get('settings') for lv, v in steps['levels'].items()}
    message = _first_changed(flux, ran, settings, plan[:plan.index(level)])
    if message:
        raise StaleResultError(message)
    problems = model_file_problems(folder, [lv for lv in plan[:plan.index(level)] if lv in LEVELS])
    if problems:
        lv, problem = problems[0]
        raise StaleResultError(f"{flux}: {problem}. Run {lv} again: {command} --level {lv}")
    return steps


@dataclasses.dataclass
class FluxRun:
    """The chain of one flux during a ``diive fluxchain run``: its data, the levels to
    run and the folder where each level is saved. Made by :func:`open_flux`."""
    name: str
    spec: object
    folder: Path
    data: object
    levels: list
    settings: dict
    ran: dict
    input_hash: str
    fresh: bool = False
    saving: bool = True
    seconds: float = 0.0
    #: Save the trained models of L4.1, from ``[output]`` ``save_models``.
    save_models: bool = True
    #: Why the run starts at its first level, see :func:`first_level_to_run`.
    reason: str = ''
    #: Saved levels that the settings do not run any more.
    dropped: list = dataclasses.field(default_factory=list)
    #: The u* scenarios of the CO2 flux that ``spec`` uses, if it detected them.
    scenarios: object = None
    #: Signs of wrong input data that do not stop the run, see ``inputwarnings.py``.
    warnings: list = dataclasses.field(default_factory=list)

    def take_thresholds(self, spec, scenarios, stop: str | None = None) -> None:
        """Use the u* thresholds that the CO2 flux has now.

        Args:
            spec: The ``FluxSpec`` of this flux in the site file.
            scenarios: ``levels.ustar_scenarios`` of the CO2 flux.
            stop: Last level of the run.
        """
        self.spec, self.scenarios = _with_scenarios(spec, scenarios), scenarios
        self.settings = _settings(self.data, self.spec.config, stop)

    def drop_levels(self) -> None:
        """Delete the saved levels that the settings do not run any more."""
        from diive.flux.postprocessingchain.levelstore import delete_levels
        steps = read_steps(self.folder)
        if not self.dropped or steps is None:
            return
        steps['levels'] = {lv: v for lv, v in steps['levels'].items() if lv not in self.dropped}
        _write_steps(self.folder, steps)
        delete_levels(self.folder, self.dropped)
        self.dropped = []

    def begin(self, start) -> None:
        """Save the start data ``start`` of a run that starts at L2. A run that
        loaded saved levels keeps them."""
        if not self.fresh:
            return
        from diive.flux.postprocessingchain.levelstore import save_start
        # First: if it cannot be written, the saved levels must stay as they are
        self.folder.mkdir(parents=True, exist_ok=True)
        _write_steps(self.folder, {'steps_version': STEPS_VERSION, 'flux': self.name,
                                   'diive_version': _diive_version(),
                                   'input_hash': self.input_hash, 'levels': {}})
        save_start(start, self.folder)
        self.fresh = False
        self.saving = True

    def run_level(self, level: str) -> None:
        """Run ``level`` with ``run_chain_level`` and save it. The saved results
        of the level and of all later levels are deleted when the level is
        finished, so an error in the calculation keeps them. A level that the
        level store cannot save yet stays in memory only."""
        from rich.markup import escape
        from diive.core.utils.console import warn
        from diive.flux.postprocessingchain.levelstore import LEVELS, save_decisions, save_level
        from diive.flux.postprocessingchain.run_chain import run_chain_level
        tic = time.time()
        start = self.data
        # spec.config is after the preset (read_site_file)
        data = run_chain_level(start, self.spec.config, level)
        if level == 'L3.3':
            self._check_records(data)
        self.data = data
        self.seconds += time.time() - tic
        self.begin(start)
        pos = CHAIN_LEVELS.index(level)
        self.ran = {lv: s for lv, s in self.ran.items() if CHAIN_LEVELS.index(lv) < pos}
        self.ran[level] = self.settings[level]
        steps = read_steps(self.folder)
        if steps is None:
            return  # the start data is not saved, see FluxRun.begin
        steps['levels'] = {lv: v for lv, v in steps['levels'].items()
                           if CHAIN_LEVELS.index(lv) < pos}
        # Before the level is saved, so steps.json never has the settings of an earlier
        # run for a new level. A level without settings runs again.
        _write_steps(self.folder, steps)
        if self.saving and level in LEVELS:
            try:
                save_decisions(self.folder, self.data.meta.decisions)
                save_level(self.data, level, self.folder, models=self.save_models)
            except Exception as err:  # a failed save must not cost the results of the run
                warn(escape(f"{self.name}: {level} is not saved ({type(err).__name__}: {err}). "
                            f"A run with --level must start at {level} or earlier."))
                self.saving = False
            else:
                steps['levels'][level] = {'settings': self.settings[level],
                                          'settings_hash': settings_hashes(self.ran)[level]}
        elif self.saving:
            warn(f"{self.name}: {level} is kept in memory only, because diive cannot save "
                 f"{level} yet. A run with --level must start at {level} or earlier.")
            self.saving = False
        _write_steps(self.folder, steps)


    def _check_records(self, data) -> None:
        """Stop if the u* filter removed every record of the flux."""
        if self.spec.config.ustar_reference:
            return  # the highest of the 40 percentiles can leave no records
        for label, series in (data.levels.filteredseries_level33_qcf or {}).items():
            if not series.notna().any():
                raise ValueError(f"{self.name}: no records are left after the u* filter {label}. "
                                 f"Check the thresholds (ustar_thresholds, in m s-1).")


def open_flux(site, name: str, df, outdir, *, first: str | None = 'L2',
              stop: str | None = None, scenarios=None) -> FluxRun:
    """Get one flux ready to run from ``first`` to ``stop``. No level runs here
    and nothing is written (see :meth:`FluxRun.begin`).

    With ``first='L2'`` the run starts from the input data. Else the saved
    levels before ``first`` are loaded, after :func:`check_saved`. With
    ``first=None`` the run starts at the first level that must run
    (:func:`first_level_to_run`). If all levels are up to date, all are loaded
    and ``levels`` of the result is empty.

    Args:
        site: The :class:`~diive.flux.postprocessingchain.site.SiteFile`.
        name: Name of the ``[flux.*]`` table.
        df: Input data from ``load_site_input``.
        outdir: Result folder.
        first: First level to run. ``None``: the first level that must run.
        stop: Last level to run. ``None``: the last level of the settings.
        scenarios: For a flux with the u* thresholds of the CO2 flux, the
            detected ones (``levels.ustar_scenarios``). ``None``: not known
            yet, so Level 3.3 must run (see :meth:`FluxRun.take_thresholds`).

    Returns:
        A :class:`FluxRun`.

    Raises:
        StaleResultError: See :func:`check_saved`.
        ValueError: The settings do not run ``first``, or a setting is
            missing or not valid.
        KeyError: A column the levels need is not in the input data.
    """
    from diive.flux.postprocessingchain.inputwarnings import input_warnings
    from diive.flux.postprocessingchain.levelstore import load_levels, saved_levels
    from diive.flux.postprocessingchain.levels import init_flux_data
    from diive.flux.postprocessingchain.site import flux_decisions
    from diive.flux.postprocessingchain.ustarshare import is_open
    spec = _with_scenarios(site.fluxes[name], scenarios)
    folder = chain_folder(outdir, name)
    start = init_flux_data(df=df, fluxcol=name, site_lat=site.lat, site_lon=site.lon,
                           utc_offset=site.utc_offset, roles=site.roles,
                           decisions=flux_decisions(site, name), derived=site.derived,
                           **site.init)
    prep = _site_prepare(name, start, spec.config, stop)
    plan = prep['levels']
    if first is not None and first not in plan:
        raise LevelNotInSettingsError(
            f"{name}: the settings do not run {first}. Levels with these settings: "
            f"{', '.join(plan)}.")
    _raise_data_problems(name, start, prep, spec.config)
    found = input_warnings(start, prep)
    settings = _settings(start, spec.config, stop)
    h = input_hash(df)
    find, reason = first is None, ''
    if find:
        first, reason = first_level_to_run(folder, plan=plan, settings=settings, input_hash_now=h)
        if first == 'L3.3' and reason and is_open(spec.config):
            reason = f"L3.3 of {spec.ustar_from} runs, which gives the u* thresholds"
    if first != 'L2':
        steps = read_steps(folder) if find else check_saved(
            folder, first, plan=plan, settings=settings, input_hash_now=h, flux=name,
            command=run_command(site, outdir))
        levels = plan[plan.index(first):] if first else []
        before = plan[-len(levels) - 1]
        try:
            data = _with_decisions(load_levels(folder, until=before, start=start.full_df,
                                               verbose=0 if find else None), start)
        except (ValueError, OSError) as err:
            if not find:
                raise
            reason = f"the saved levels cannot be loaded ({err})"
        else:
            ran = {lv: steps['levels'][lv]['settings'] for lv in data.level_ids}
            last = CHAIN_LEVELS.index(stop or CHAIN_LEVELS[-1])
            dropped = [lv for lv in saved_levels(folder)
                       if lv not in plan and CHAIN_LEVELS.index(lv) <= last] if find else []
            return FluxRun(name=name, spec=spec, folder=folder, data=data, levels=levels,
                           settings=settings, ran=ran, input_hash=h, save_models=site.save_models,
                           reason=reason, dropped=dropped, scenarios=scenarios,
                           warnings=found)
    return FluxRun(name=name, spec=spec, folder=folder, data=start, levels=plan,
                   settings=settings, ran={}, input_hash=h, fresh=True,
                   save_models=site.save_models, reason=reason, scenarios=scenarios,
                   warnings=found)


def decision_problems(data) -> dict:
    """Decisions on a variable that is not in the data, so they would do nothing:
    ``{decision: message}``.

    Args:
        data: Container from ``init_flux_data``.
    """
    from diive.core.utils.names import did_you_mean
    out = {}
    for a in data.meta.decisions:
        if a.n_records is not None:
            continue
        d = a.decision
        hint = ('NEE is calculated from the column FC: write variable = "FC".'
                if d.variable == 'NEE' and 'FC' in data.full_df
                else did_you_mean(d.variable, data.full_df.columns))
        out[d] = (f"Decision on {d.variable!r} ({d.start} to {d.end}): the variable is not in "
                  f"the data, so the decision does nothing. {hint}").rstrip()
    return out


def out_of_date(site, name: str, df, outdir, *, stop: str, scenarios=None) -> dict:
    """Why the saved levels of a flux that does not run do not fit the site file, the input
    or the diive version now: ``{'level': first level that does not fit, 'reason': text}``,
    empty if they fit.

    Args:
        site: The :class:`~diive.flux.postprocessingchain.site.SiteFile`.
        name: Name of the flux in the result folder.
        df: Input data from ``load_site_input``.
        outdir: Result folder.
        stop: Last saved level to check.
        scenarios: As in :func:`open_flux`. The u* thresholds are not compared if the
            CO2 flux detects them in this run.
    """
    from diive.core.utils.console import VERBOSE_SILENT
    from diive.flux.postprocessingchain.levels import init_flux_data
    from diive.flux.postprocessingchain.levelstore import saved_levels
    from diive.flux.postprocessingchain.site import flux_decisions
    from diive.flux.postprocessingchain.ustarshare import is_open
    if name not in site.fluxes:
        return {'level': 'L2', 'reason': f"the site file has no [flux.{name}] table any more"}
    folder = chain_folder(outdir, name)
    spec = _with_scenarios(site.fluxes[name], scenarios)
    try:
        with _verbosity(VERBOSE_SILENT):
            start = init_flux_data(df=df, fluxcol=name, site_lat=site.lat, site_lon=site.lon,
                                   utc_offset=site.utc_offset, roles=site.roles,
                                   decisions=flux_decisions(site, name), derived=site.derived,
                                   **site.init)
        plan = _site_prepare(name, start, spec.config, stop)['levels']
        settings = _settings(start, spec.config, stop)
    except (ValueError, KeyError) as err:
        text = str(err.args[0] if isinstance(err, KeyError) and err.args else err)
        return {'level': 'L2',
                'reason': f"the settings are not valid now: {text.removeprefix(f'{name}: ')}"}
    if is_open(spec.config) and 'L3.3' in settings:
        ran = ((read_steps(folder) or {}).get('levels', {}).get('L3.3') or {}).get('settings') or {}
        settings['L3.3']['ustar_thresholds'] = ran.get('ustar_thresholds')
    first, reason = first_level_to_run(folder, plan=plan, settings=settings,
                                       input_hash_now=input_hash(df))
    if first is not None:
        return {'level': first, 'reason': reason or f"{first} did not run"}
    gone = [lv for lv in saved_levels(folder) if lv not in plan
            and CHAIN_LEVELS.index(lv) <= CHAIN_LEVELS.index(stop)]
    return ({'level': gone[0], 'reason': f"the settings do not run {gone[0]} any more"}
            if gone else {})


def _raise_data_problems(name: str, start, prep: dict, config) -> None:
    problems = [*data_problems(start, prep, config), *decision_problems(start).values()]
    if problems:
        raise ValueError('\n'.join(f"{name}: {p}" for p in problems))


def reopen_flux(run: FluxRun, site, df, level: str, *, stop: str | None = None,
                rerun: bool = True, scenarios=None) -> dict:
    """Check the settings of a site file that was read again, before ``level``
    runs. Nothing changes here: pass the result to :func:`apply_reopen`.

    A re-run of ``'L2'`` starts again from the input data. A later level needs
    the same input data and the same settings of the earlier levels as when
    they ran.

    Args:
        run: The flux, as :func:`open_flux` made it.
        site: The site file, read again.
        df: Input data of ``site`` from ``load_site_input``.
        level: The level that runs next.
        stop: Last level of the run. ``None``: the last level of the settings.
        rerun: ``level`` ran already and runs again, so the settings must
            still run it. With False, a flux whose settings do not run
            ``level`` goes on with its next level.
        scenarios: As in :func:`open_flux`.

    Returns:
        The new values of the :class:`FluxRun`.

    Raises:
        StaleResultError: The input or the settings of an earlier level changed.
        ValueError: The site file has no table for the flux, the settings do
            not run ``level``, or a setting is missing or not valid.
        KeyError: A column the levels need is not in the input data.
    """
    from diive.flux.postprocessingchain.levels import init_flux_data
    from diive.flux.postprocessingchain.site import flux_decisions
    if run.name not in site.fluxes:
        raise ValueError(f"{site.path}: no [flux.{run.name}] table any more.")
    spec = _with_scenarios(site.fluxes[run.name], scenarios)
    h = input_hash(df)
    if level != 'L2' and h != run.input_hash:
        raise StaleResultError(f"{run.name}: The input changed since the saved run. "
                               f"Run again from L2.")
    start = init_flux_data(df=df, fluxcol=run.name, site_lat=site.lat, site_lon=site.lon,
                           utc_offset=site.utc_offset, roles=site.roles,
                           decisions=flux_decisions(site, run.name), derived=site.derived,
                           **site.init)
    prep = _site_prepare(run.name, start, spec.config, stop)
    plan = prep['levels']
    _raise_data_problems(run.name, start, prep, spec.config)
    if rerun and level not in plan:
        raise ValueError(f"{run.name}: the settings do not run {level}. Levels with these "
                         f"settings: {', '.join(plan)}.")
    settings = _settings(start, spec.config, stop)
    if level != 'L2':
        earlier = [lv for lv in run.data.level_ids
                   if CHAIN_LEVELS.index(lv) < CHAIN_LEVELS.index(level)]
        message = _first_changed(run.name, run.ran, settings, earlier)
        if message:
            raise StaleResultError(message)
    pos = CHAIN_LEVELS.index(level)
    new = {'spec': spec, 'settings': settings, 'scenarios': scenarios, 'input_hash': h,
           'save_models': site.save_models,
           'levels': [lv for lv in plan if CHAIN_LEVELS.index(lv) >= pos]}
    if level == 'L2':
        new.update(data=start, ran={}, fresh=True)
    else:
        new['data'] = _with_decisions(run.data, start)
    return new


def apply_reopen(run: FluxRun, new: dict) -> None:
    """Take the values from :func:`reopen_flux`."""
    for key, value in new.items():
        setattr(run, key, value)


def step_answer(answer) -> str | None:
    """``'c'``, ``'r'`` or ``'q'`` for an answer to the question after a
    level (``continue``, ``re-run``, ``quit`` or their first letter), else None."""
    text = str(answer or '').strip().lower()
    for key, word in (('c', 'continue'), ('r', 're-run'), ('q', 'quit')):
        if text in (key, word) or (key == 'r' and text == 'rerun'):
            return key
    return None
