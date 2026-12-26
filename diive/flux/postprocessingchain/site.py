"""
POSTPROCESSINGCHAIN.SITE: RUN THE CHAIN FROM A SITE FILE
========================================================

One TOML file per site declares the site, the input files and one
``FluxConfig`` per flux. :func:`run_site` reads the files, runs
``run_chain`` for each flux and writes the results to a diive project folder
that the GUI can open. The command line runs it with
``diive fluxchain run CH-LAE.toml``.

Site file::

    workflow = "fluxchain"                     # optional: a file of another workflow is refused

    [site]
    id = "CH-LAE"
    lat = 47.478333
    lon = 8.364389
    utc_offset = 1

    [input]
    files = ["data/eddypro_*_fluxnet_*.csv"]   # glob patterns, relative to this file
    filetype = "EDDYPRO-FLUXNET-CSV-30MIN"     # a diive filetype, or "PARQUET"
    decisions = "CH-LAE_decisions.toml"        # optional: manual decisions, relative to this file

    [input.derived]                            # optional: new column = from * factor + offset
    VPD_kPa = { from = "VPD_EP", factor = 0.1 }

    [[input.source]]                           # optional: files in another format
    files = ["meteo/meteo_*.csv"]
    timestamp = "TIMESTAMP"                    # the time column
    timestamp_is = "end"                       # start, middle or end of the averaging period

    [init]                                     # optional: init_flux_data settings
    nighttime_threshold = 20

    [roles]                                    # optional: driver roles, see roles.py
    convention = "fluxnet"                     # FLUXNET/ICOS names (TA, SW_IN, VPD in hPa, ...)
    ta_f = "TA_1_1_1"                          # a column, unit of the convention
    vpd_f = { column = "VPD_EP", unit = "hPa" }

    [flux.FC]                                  # one table per flux, named after the flux column
    preset = "diive"                           # optional, see presets.py
    mds_swin = "SW_IN_1_1_1"
    mds_ta = "TA_1_1_1"
    mds_vpd = "VPD_kPa"

    [output]                                   # optional: what the result folder keeps
    save_models = false                        # no trained L4.1 models in chain/ (default true)

A water or heat flux (``LE``, ``ET``, ``FH2O``, ``H``) without a ``ustar_*``
key gets no u* filter, as with ``ustar_thresholds = [0]`` and ``ustar_labels =
["CUT_NONE"]``. The u* filter is only for CO2, CH4 and N2O fluxes. ``FCH4``
and ``FN2O`` without u* thresholds use those of ``FC`` (see ``ustarshare.py``).

The keys of ``[init]`` are the optional arguments of ``init_flux_data``
(except ``roles``), the keys of a ``[flux.*]`` table are the ``FluxConfig``
fields (as written by ``FluxConfig.to_toml``) plus ``preset``. ``[roles]`` is
read with ``Roles.from_dict`` and passed to ``init_flux_data(roles=...)``:
``run_chain`` then fills the empty column fields of each flux from the roles.
Units are converted only where ``[roles]`` or ``[input.derived]`` declare it.
Each ``[[input.source]]`` table adds the columns of files in another format, for
example meteo data, to the records of ``[input]`` (see ``inputsource.py``).
``decisions`` names a decision file (see ``diive.preprocessing.decisions``),
passed to ``init_flux_data(decisions=...)`` for every flux.
``[output]`` ``save_models = false`` leaves the trained models of the L4.1
machine-learning gap-fillers out of the saved levels in ``chain/`` (see
``levelstore.py``). Random forest models are large. The results do not
change, but code that needs a model after a load says to run L4.1 again.

Result folder ``<site file name>_fluxchain.diive`` (next to the site file by
default, see :func:`result_folder`): the diive
project files (``data.parquet`` with the input columns and the results of all
fluxes, ``project.json``), a copy of the site file (``site.toml``) and of the
decision file (``decisions.toml``), the run
record of each flux (``record.json``, see ``record.py``), the console text of
the last run (``run.log``) and the run report (``report.md``,
``report.html``). The report starts with the sums per year, the records that
each level kept and the cumulative sums. Then come a summary per level (see
``summary.py``), a methods paragraph, references and the annual sums with
their range. With ``figures=True`` (default) the report
shows the annual budget and the cumulative sums of each flux, saved as PNG
files in ``figures/``: ``report.md`` links them, ``report.html`` embeds them,
so the HTML file alone shows the run. ``results.csv`` holds the main results
with short names (``shortnames.py``), and ``results_columns.csv`` the unit and
the content of its columns.

The chain of each flux is saved level by level in ``chain/<flux>/`` (one
folder per level and ``steps.json`` with the diive version, the input hash and
the settings per level, see ``stepwise.py``). Its start data are the input
columns in ``data.parquet``. A run uses the saved levels that fit the site
file, the input and the diive version, and runs only the other levels. With
``fresh=True`` (``--fresh``) it runs all levels. A run with
``level='L3.2'`` (``diive fluxchain run CH-LAE.toml --level L3.2``) loads the saved
levels before L3.2 and runs from there. It stops if the saved results do not
fit the site file, the input or the diive version. A run with ``ask``
(``diive fluxchain run CH-LAE.toml --step``) asks after each level whether to continue,
to run the level again after a change of the site file, or to quit.

A run into a result folder of an earlier run compares the new records with
the old ones (``compare_records``): the changes go to ``changes.txt`` and to
the report, and the old ``record.json`` is kept in ``history/``.
New input files or changed settings give the same results as a run into a new
folder.

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

import base64
import contextlib
import dataclasses
import html
import json
import os
import re
import shutil
import time
import tomllib
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import pandas as pd
from rich.markup import escape

from diive.core.io.tomlfile import decode_toml, encode_toml, parse_toml
from diive.core.utils.console import _elapsed, info, quiet_console, show, warn
from diive.core.utils.names import did_you_mean
from diive.core.utils.paths import (expand_home, hide_home, names_in_folder, read_stored_path,
                                    stored_path)
from diive.flux.postprocessingchain.container import FluxConfig
from diive.flux.postprocessingchain.inputsource import (PARQUET, add_source, check_filetype,
                                                        file_patterns, parse_sources, read_files)
from diive.flux.postprocessingchain.levels.level32 import (bad_months_text,
                                                           months_outside_limits)
from diive.flux.postprocessingchain.roles import Roles
from diive.flux.postprocessingchain.run_chain import _GAPFILL_FLAGS

#: Folder in the result folder for the records of earlier runs.
HISTORY_DIR = 'history'

_SITE_KEYS = ('id', 'lat', 'lon', 'utc_offset')
_INPUT_KEYS = ('files', 'filetype', 'derived', 'decisions', 'source')
_DERIVED_KEYS = ('from', 'factor', 'offset')
_OUTPUT_KEYS = ('save_models',)
_TOP_KEYS = ('workflow', 'site', 'input', 'init', 'roles', 'flux', 'output')

#: Workflow of a site file for the flux post-processing chain (``diive fluxchain``).
WORKFLOW = 'fluxchain'


@dataclass(frozen=True)
class FluxSpec:
    """One ``[flux.*]`` table: the ``FluxConfig`` and the optional preset.

    ``config`` is the config after the preset: the preset sets every field
    that the table does not give. A key in the table keeps its value, also
    the default value. Run the chain with ``config`` and without ``preset``.

    ``ustar_from`` is the flux that gives the u* thresholds, None if the table
    sets them. For a CH4 or N2O flux it is ``'FC'``. If FC detects its
    thresholds, ``config`` has NaN as thresholds until Level 3.3 of FC ran (see
    :mod:`~diive.flux.postprocessingchain.ustarshare`).
    """
    config: FluxConfig
    preset: str | None = None
    ustar_from: str | None = None


@dataclass(frozen=True)
class SiteFile:
    """The content of a site file, checked by :func:`read_site_file`."""
    path: Path
    site_id: str
    lat: float
    lon: float
    utc_offset: int
    files: tuple[str, ...]
    filetype: str
    derived: Mapping
    init: Mapping
    fluxes: Mapping
    roles: Roles | None = None
    decisions: Path | None = None
    save_models: bool = True
    #: The ``[[input.source]]`` tables.
    sources: tuple = ()

    def input_paths(self) -> list[Path]:
        """Files that match the ``files`` patterns, sorted, then the files of the
        ``[[input.source]]`` tables. A pattern without a match raises
        ``FileNotFoundError``."""
        found = self.matching_files(self.files)
        for source in self.sources:
            found += [m for m in self.matching_files(source.files) if m not in found]
        return found

    def matching_files(self, patterns) -> list[Path]:
        """Files that match ``patterns`` (relative to the site file), sorted."""
        base = self.path.parent
        found = []
        for pattern in patterns:
            pattern = expand_home(pattern)
            p = Path(pattern)
            matches = (sorted(Path(p.anchor).glob(str(p.relative_to(p.anchor))))
                       if p.is_absolute() else sorted(base.glob(pattern)))
            matches = [m for m in matches if m.is_file()]
            if not matches:
                raise FileNotFoundError(f"{self.path}: no file matches {pattern!r} "
                                        f"(relative to {base}).")
            found += [m for m in matches if m not in found]
        return found


def _unknown_keys(table: dict, allowed, where: str) -> list[str]:
    unknown = sorted(set(table) - set(allowed))
    return [f"{where}: unknown key(s) {unknown}. {did_you_mean(unknown, allowed)}"] if unknown else []


def _table(raw: dict, key: str, problems: list, where: str = '') -> dict:
    value = raw.get(key, {})
    if not isinstance(value, dict):
        problems.append(f"[{where}{key}]: must be a table.")
        return {}
    return value


def _error_lines(err: Exception) -> list[str]:
    """The error as one line per problem: a list after a heading gives one line
    per item, with the heading."""
    out, head = [], ''
    for line in str(err).splitlines():
        if line.startswith('  - '):
            if out and out[-1] == head:
                out.pop()
            out.append(f"{head} {line[4:]}")
        else:
            head = line
            out.append(line)
    return out


def _site_value_problems(site: dict) -> list[str]:
    """Values in ``[site]`` that are empty or out of range (the ranges of
    ``potrad``). Missing keys are left out."""
    import math
    import numbers

    def number(v) -> bool:
        return isinstance(v, numbers.Real) and not isinstance(v, bool) and math.isfinite(v)

    problems = []
    if 'id' in site and not (isinstance(site['id'], str) and site['id'].strip()):
        problems.append("[site] id: the site ID, for example \"CH-LAE\"")
    for key, low, high, text in (('lat', -90, 90, 'latitude in decimal degrees'),
                                 ('lon', -180, 180, 'longitude in decimal degrees')):
        v = site.get(key)
        if key in site and not (number(v) and low <= v <= high):
            problems.append(f"[site] {key} = {v!r}: {text}, {low} to {high}")
    v = site.get('utc_offset')
    if 'utc_offset' in site and not (number(v) and float(v).is_integer() and -12 <= v <= 12):
        problems.append(f"[site] utc_offset = {v!r}: UTC offset of the timestamps in whole "
                        f"hours, -12 to 12")
    return problems


def _folder_message(folder: Path) -> str:
    """Message for a folder where a site file is needed."""
    from diive.flux.postprocessingchain.siteedit import site_files
    from diive.flux.postprocessingchain.stepwise import CHAIN_DIR
    text = f"{folder} is a folder. Give the site file (.toml)."
    if (folder / CHAIN_DIR).is_dir() or (folder / 'record.json').is_file():
        try:
            run = json.loads((folder / 'project.json').read_text(encoding='utf-8'))
            used = read_stored_path(run['extras']['diive_run']['site_file'], folder)
        except (OSError, ValueError, KeyError, TypeError):
            used = None
        return (f"{folder} is a result folder. Give the site file (.toml)"
                + (f". The last run used {used}" if used else '.'))
    found = [p.name for p in site_files(folder)]
    return text + (f" In this folder: {', '.join(found)}" if found else '')


def _switched_off_main(config: FluxConfig, table: dict, preset: str | None) -> list[str]:
    """Problems of a table that switches off its main gap-filling or partitioning method.
    The method would run, although the table says false."""
    source = f", from the preset {preset!r}" if preset else ''
    out = []
    flag = _GAPFILL_FLAGS.get(config.gapfill_main)
    if flag is not None and table.get(flag) is False:
        given = '' if 'gapfill_main' in table else source or ', the default'
        out.append(f"{flag} = false, but this is the main gap-filling method (gapfill_main = "
                   f"{format_setting(config.gapfill_main)}{given}). Set gapfill_main to another "
                   f"method, for example gapfill_main = "
                   f"\"{'xgb' if config.gapfill_main == 'mds' else 'mds'}\", or remove {flag}.")
    flag = f"partition_{config.partition_method}_{config.partition_mode}"
    if config.partition_method is not None and table.get(flag) is False:
        given = '' if 'partition_method' in table else source
        out.append(f"{flag} = false, but this is the main partitioning method (partition_method = "
                   f"{format_setting(config.partition_method)}, partition_mode = "
                   f"{format_setting(config.partition_mode)}{given}). Set partition_method or "
                   f"partition_mode to another value, or remove {flag}.")
    return out


def read_site_file(path) -> SiteFile:
    """Read and check a site file. See the module docstring for the format.

    Args:
        path: Path of the TOML site file.

    Returns:
        A :class:`SiteFile`.

    Raises:
        ValueError: The file is not valid TOML, or it has missing, unknown or
            wrong values. The message lists the problems of all tables.
    """
    from diive.flux.postprocessingchain.codegen import _config_from_dict, _init_defaults
    from diive.flux.postprocessingchain.presets import (apply_preset, get_preset,
                                                         with_ustar_lines)
    from diive.flux.postprocessingchain.ustarshare import (CO2_FLUX, uses_co2_thresholds,
                                                           with_co2_thresholds)

    path = Path(path).resolve()
    if path.is_dir():
        raise ValueError(_folder_message(path))
    if not path.is_file():
        raise FileNotFoundError(f"Site file not found: {path}")
    where = str(path)
    raw = parse_toml(decode_toml(path.read_bytes(), where), where)
    # A file without the key is read as a fluxchain file
    workflow = raw.get('workflow', WORKFLOW)
    if workflow != WORKFLOW:
        raise ValueError(f"{where}: workflow = {workflow!r}. The flux post-processing chain "
                         f"(diive {WORKFLOW}) reads only files with workflow = \"{WORKFLOW}\".")

    # Collect the problems of all tables, so the user sees them at once
    problems = [p.removeprefix(': ') for p in _unknown_keys(raw, _TOP_KEYS, '')]
    site = _table(raw, 'site', problems)
    problems += _unknown_keys(site, _SITE_KEYS, '[site]')
    missing = [k for k in _SITE_KEYS if k not in site]
    if missing:
        problems.append(f"[site]: missing key(s) {missing}.")
    problems += _site_value_problems(site)

    inp = _table(raw, 'input', problems)
    problems += _unknown_keys(inp, _INPUT_KEYS, '[input]')
    if 'files' not in inp or 'filetype' not in inp:
        problems.append("[input]: needs 'files' and 'filetype'.")
    files = file_patterns(inp, '[input]', problems)
    filetype = inp.get('filetype', PARQUET)
    check_filetype(filetype, '[input]', problems)
    sources = parse_sources(inp.get('source', []), problems)
    derived = {}
    for name, spec in _table(inp, 'derived', problems, 'input.').items():
        w = f"[input.derived] {name}"
        if not isinstance(spec, dict) or 'from' not in spec:
            problems.append(f"{w}: needs {{ from = \"<column>\", factor = ..., offset = ... }}.")
            continue
        problems += _unknown_keys(spec, _DERIVED_KEYS, w)
        try:
            derived[name] = MappingProxyType({'from': spec['from'],
                                              'factor': float(spec.get('factor', 1.0)),
                                              'offset': float(spec.get('offset', 0.0))})
        except (ValueError, TypeError):
            problems.append(f"{w}: factor and offset must be numbers.")

    decisions = None
    if 'decisions' in inp:
        decisions = (path.parent / expand_home(str(inp['decisions']))).resolve()
        if not decisions.is_file():
            problems.append(f"[input]: decision file {inp['decisions']!r} not found "
                            f"(relative to {path.parent}).")

    init = _table(raw, 'init', problems)
    problems += _unknown_keys(init, [k for k in _init_defaults()
                                     if k not in ('roles', 'decisions', 'derived')], '[init]')
    roles = None
    if 'roles' in raw:
        table = _table(raw, 'roles', problems)
        try:
            roles = Roles.from_dict(table)
        except ValueError as err:
            found = []  # each wrong role, not only the first one
            for role, value in table.items():
                try:
                    Roles.from_dict({role: value})
                except ValueError as e:
                    found.append(f"[roles]: {e}")
            problems += found or [f"[roles]: {err}"]

    output = _table(raw, 'output', problems)
    problems += _unknown_keys(output, _OUTPUT_KEYS, '[output]')
    save_models = output.get('save_models', True)
    if not isinstance(save_models, bool):
        problems.append("[output]: save_models must be true or false.")

    fluxes = {}
    tables = _table(raw, 'flux', problems)
    for name, table in tables.items():
        w = f"[flux.{name}]"
        if not isinstance(table, dict):
            problems.append(f"{w}: must be a table.")
            continue
        table = with_ustar_lines(name, table)
        if 'fluxcol' in table:
            problems.append(f"{w}: the table name is the flux column, remove 'fluxcol'.")
            table.pop('fluxcol')
        preset = table.pop('preset', None)
        config = None
        try:
            config = _config_from_dict({'fluxcol': name, **table}, FluxConfig, source=w)
        except ValueError as err:
            problems += [p.replace('unknown FluxConfig field(s)', 'unknown setting(s)')
                         for p in _error_lines(err)]
        if preset is not None:
            try:
                get_preset(preset)  # raises for an unknown name
            except ValueError as err:
                problems.append(f"{w}: {err}")
                continue
            if config is not None:
                # A key in the table wins over the preset, also with its default value
                config = apply_preset(config, preset, keep=table)
        if config is not None:
            problems += [f"{w}: {p}" for p in _switched_off_main(config, table, preset)]
        shares = name != CO2_FLUX and CO2_FLUX in tables and uses_co2_thresholds(name, table)
        fluxes[name] = FluxSpec(config=config, preset=preset,
                                ustar_from=CO2_FLUX if shares else None)
    if not tables:
        problems.append("needs at least one [flux.<column>] table.")
    if problems:
        raise ValueError(f"{where}: fill in or correct:\n"
                         + '\n'.join(f"  - {p}" for p in problems))
    for name, spec in fluxes.items():
        if spec.ustar_from:
            fluxes[name] = dataclasses.replace(spec, config=with_co2_thresholds(
                spec.config, fluxes[spec.ustar_from].config))

    return SiteFile(path=path, site_id=str(site['id']), lat=float(site['lat']),
                    lon=float(site['lon']), utc_offset=int(site['utc_offset']),
                    files=files, filetype=filetype,
                    derived=MappingProxyType(derived), init=MappingProxyType(dict(init)),
                    fluxes=MappingProxyType(fluxes), roles=roles, decisions=decisions,
                    save_models=save_models, sources=sources)


def format_setting(value) -> str:
    """A setting value as a TOML value, as the site file has it.

    ``None`` gives ``''`` (the key is not in the site file). See
    :func:`parse_setting` for the other direction.
    """
    from diive.flux.postprocessingchain.codegen import _toml_value
    return '' if value is None else _toml_value(value, 'value')


def parse_setting(text: str):
    """A TOML value, as typed for a site file setting, as a Python value.

    Args:
        text: A TOML value, for example ``0.1``, ``"mds"``, ``[0.1, 0.2]``,
            ``true`` or ``{apply = true}``. ``''`` (or only spaces) gives
            ``None``: the key is removed, so the setting gets its default.

    Raises:
        ValueError: If ``text`` is not one TOML value.
    """
    text = str(text).strip()
    if not text:
        return None
    try:
        return tomllib.loads(f"value = {text}")['value']
    except tomllib.TOMLDecodeError as err:
        raise ValueError(f"{text!r} is not a TOML value ({err}). Text needs quotes, "
                         f"for example \"mds\".") from None


def _flux_header(line: str, name: str) -> bool:
    m = re.fullmatch(r'\s*\[\s*flux\s*\.\s*(?:"([^"]*)"|([\w-]+))\s*\]\s*(#.*)?', line)
    return m is not None and (m.group(1) if m.group(1) is not None else m.group(2)) == name


def set_flux_settings(path, flux: str, values: Mapping) -> None:
    """Write settings into the ``[flux.<flux>]`` table of a site file.

    Only the lines of these keys change, so comments and the order of the
    other lines stay. A key that is in the table gets the new value on its
    line. A new key is added after the last key of the table. A value of
    ``None`` removes the key, so the setting gets its default. The keys are
    ``FluxConfig`` fields or ``preset``.

    The file is read again with :func:`read_site_file` after the change, and
    the settings of the table are checked as ``run_chain`` checks them before
    a run: the keys, the type of each value, and values out of their range
    (after the preset). If a check fails, the old file is written back. The
    columns of the input are not checked: :func:`plan_site` (``diive fluxchain check``)
    checks them.

    Args:
        path: Path of the site file.
        flux: Name of the ``[flux.*]`` table.
        values: ``{key: value}``. A dict value is written as an inline table.

    Raises:
        ValueError: If the table is not in the file, a key is defined on more
            than one line (for example as a ``[flux.FC.key]`` table), the file
            cannot be read after the change, or a value is not valid. The
            file is then unchanged.
    """
    path = Path(path)
    old = path.read_bytes()
    newline = '\r\n' if b'\r\n' in old else '\n'  # keep the line ends of the file
    lines = decode_toml(old, str(path)).splitlines()
    where = f"{path.name} [flux.{flux}]"
    start = next((i for i, line in enumerate(lines) if _flux_header(line, flux)), None)
    if start is None:
        raise ValueError(f"{path.name}: no [flux.{flux}] table.")
    for key, value in values.items():
        # The table ends at the next table header, also a [flux.<flux>.<key>] table
        end = next((i for i in range(start + 1, len(lines))
                    if lines[i].lstrip().startswith('[')), len(lines))
        if any(re.match(rf'\s*\[\s*flux\.{re.escape(flux)}\.{re.escape(key)}\s*[.\]]', line)
               for line in lines):
            raise ValueError(f"{where}: {key} is a table in the site file. Change it there.")
        found = [i for i in range(start + 1, end)
                 if re.match(rf'\s*{re.escape(key)}\s*=', lines[i])]
        if len(found) > 1:
            raise ValueError(f"{where}: {key} is on more than one line.")
        new = None if value is None else f"{key} = {format_setting(value)}"
        if found:
            i = found[0]
            indent = lines[i][:len(lines[i]) - len(lines[i].lstrip())]
            if new is None:
                del lines[i]
            else:
                lines[i] = indent + new
        elif new is not None:
            last = max((i for i in range(start, end)
                        if lines[i].strip() and not lines[i].lstrip().startswith('#')),
                       default=start)
            lines.insert(last + 1, new)
    text = newline.join(lines) + (newline if old.endswith((b'\n', b'\r')) else '')
    path.write_bytes(encode_toml(text, old))
    try:
        site = read_site_file(path)
        if flux not in site.fluxes:
            raise ValueError(f"no [flux.{flux}] table after the change")
        from diive.flux.postprocessingchain.run_chain import CHAIN_LEVELS, _invalid_values
        bad = _invalid_values(site.fluxes[flux].config, len(CHAIN_LEVELS) - 1)
        if bad:
            raise ValueError('; '.join(bad))
    except (ValueError, KeyError, TypeError) as err:
        path.write_bytes(old)
        raise ValueError(f"{where}: the change was not saved: {err}") from None


def set_decision_file(path, decision_file) -> str | None:
    """Write the decision file into the ``[input]`` table of a site file.

    Sets ``decisions = "<path>"``, with the path relative to the folder of the
    site file. Only this line changes, so comments and the order of the
    other lines stay. A missing key is added after the last key of the
    ``[input]`` table. ``None`` removes the key, so the run applies no
    decisions.

    The file is read again with :func:`read_site_file` after the change. If
    that fails, the old file is written back.

    Args:
        path: Path of the site file.
        decision_file: Path of the decision file, absolute or relative to the
            current folder. It must exist. ``None`` removes the key.

    Returns:
        The value written (relative path with ``/``), or None.

    Raises:
        ValueError: If the file has no ``[input]`` table, ``decisions`` is on
            more than one line, or the file cannot be read after the change
            (for example because the decision file does not exist). The file
            is then unchanged.
    """
    import os
    path = Path(path)
    old = path.read_bytes()
    newline = '\r\n' if b'\r\n' in old else '\n'  # keep the line ends of the file
    lines = decode_toml(old, str(path)).splitlines()
    where = f"{path.name} [input]"
    start = next((i for i, line in enumerate(lines)
                  if re.match(r'\s*\[\s*input\s*\]', line)), None)
    if start is None:
        raise ValueError(f"{path.name}: no [input] table.")
    # The table ends at the next table header, also an [input.derived] table.
    end = next((i for i in range(start + 1, len(lines))
                if lines[i].lstrip().startswith('[')), len(lines))
    found = [i for i in range(start + 1, end) if re.match(r'\s*decisions\s*=', lines[i])]
    if len(found) > 1:
        raise ValueError(f"{where}: decisions is on more than one line.")
    value = None
    if decision_file is not None:
        value = Path(os.path.relpath(Path(decision_file).resolve(),
                                     path.resolve().parent)).as_posix()
    new = None if value is None else f"decisions = {format_setting(value)}"
    if found:
        i = found[0]
        indent = lines[i][:len(lines[i]) - len(lines[i].lstrip())]
        if new is None:
            del lines[i]
        else:
            lines[i] = indent + new
    elif new is not None:
        last = max((i for i in range(start, end)
                    if lines[i].strip() and not lines[i].lstrip().startswith('#')),
                   default=start)
        lines.insert(last + 1, new)
    text = newline.join(lines) + (newline if old.endswith((b'\n', b'\r')) else '')
    path.write_bytes(encode_toml(text, old))
    try:
        read_site_file(path)
    except (ValueError, KeyError, TypeError) as err:
        path.write_bytes(old)
        raise ValueError(f"{where}: the change was not saved: {err}") from None
    return value


def ensure_decision_file(path) -> Path:
    """The decision file of a site file. If the site file names none, it names
    ``decisions.toml`` in the same folder after the call. A missing file is made
    from the template.

    Args:
        path: Path of the site file.

    Returns:
        Path of the decision file.

    Raises:
        ValueError: If the site file cannot be read or changed.
    """
    from diive.flux.postprocessingchain.sitetemplate import DECISIONS_FILE, DECISIONS_TEMPLATE
    named = read_site_file(path).decisions
    if named is not None:
        return named
    file = Path(path).resolve().parent / DECISIONS_FILE
    if not file.exists():
        file.write_text(DECISIONS_TEMPLATE, encoding='utf-8')
    set_decision_file(path, file)
    return file


def load_site_input(site: SiteFile) -> tuple[pd.DataFrame, list[str]]:
    """Read the input files of ``site``, add the columns of the
    ``[[input.source]]`` tables and the derived columns.

    Columns that ``init_flux_data`` calculates itself (``SW_IN_POT``,
    ``DAYTIME``, ``NIGHTTIME``) are removed from the input.

    Returns:
        The data and the names of the removed columns.
    """
    return _load_input(site)[:2]


def _load_input(site: SiteFile) -> tuple[pd.DataFrame, list[str], list[str], list[dict], list[str]]:
    """:func:`load_site_input`, the warnings of the file readers, for example
    about records without a readable timestamp, the records and gaps of each
    file (:func:`~diive.core.io.filereader.file_records`), and one line per
    ``[[input.source]]`` table."""
    from diive.flux.postprocessingchain.codegen import _RESERVED
    df, messages, records = read_files(site.matching_files(site.files), site.filetype)
    added = []
    for source in site.sources:
        df, text, more, files = add_source(df, source, site.matching_files(source.files),
                                           skip=_RESERVED)
        added.append(text)
        messages, records = messages + more, records + files
    for name, spec in site.derived.items():
        if name in df.columns:
            raise ValueError(f"{site.path} [input.derived]: column {name!r} is already "
                             f"in the input data. Use another name.")
        if spec['from'] not in df.columns:
            from diive.flux.postprocessingchain.roles import columns_hint
            raise KeyError(f"{site.path} [input.derived] {name}: column "
                           f"{spec['from']!r} is not in the input data. "
                           f"{did_you_mean(str(spec['from']), df.columns, columns_hint(df.columns))}")
        df[name] = df[spec['from']] * spec['factor'] + spec['offset']
    removed = [c for c in _RESERVED if c in df.columns]
    return df.drop(columns=removed), removed, messages, records, added


def flux_decisions(site: SiteFile, name: str, log=None):
    """The manual decisions for the run of the flux ``name``.

    A decision on a flux with its own ``[flux.*]`` table applies only to the run
    of that flux, at Level 3.2. The other fluxes do not need it, so their saved
    levels stay valid. It applies to another flux only if that flux uses the
    column, for example as a driver.

    Args:
        site: The site file.
        name: Name of the ``[flux.*]`` table.
        log: The ``DecisionLog``. ``None``: the decision file of ``site``.

    Returns:
        A ``DecisionLog``, or None without a decision file.
    """
    from diive.preprocessing.decisions import DecisionLog
    if log is None:
        if site.decisions is None:
            return None
        log = DecisionLog.read(site.decisions)
    used = {spec['from'] for spec in site.derived.values()}
    if site.roles is not None:
        used |= {entry.name for entry in site.roles.entries.values()}
    spec = site.fluxes.get(name)
    if spec is not None:
        used |= _texts({k: v for k, v in dataclasses.asdict(spec.config).items() if k != 'fluxcol'})
    other = set(site.fluxes) - {name} - used
    return dataclasses.replace(
        log, decisions=tuple(d for d in log.decisions if d.variable not in other))


def _texts(value) -> set:
    """All texts in nested dicts and lists."""
    if isinstance(value, str):
        return {value}
    if isinstance(value, Mapping):
        return set().union(*(_texts(v) for v in (*value.keys(), *value.values())))
    if isinstance(value, (list, tuple, set)):
        return set().union(*(_texts(v) for v in value))
    return set()


#: Columns of the EddyPro FLUXNET files with the coordinates of the site.
_LOCATION_COLUMNS = {'lat': 'BADM_LOCATION_LAT', 'lon': 'BADM_LOCATION_LONG'}

#: Largest difference (degrees) between the coordinates of the site file and of the input.
_LOCATION_TOLERANCE = 0.1

#: Measured radiation (W m-2) that is not possible at night, and the share of
#: the night records above it that gives a warning.
_NIGHT_SWIN, _NIGHT_SHARE = 20, 0.02


def _location_warnings(site: SiteFile, df: pd.DataFrame, data) -> list[str]:
    """Signs of wrong coordinates or a wrong UTC offset: other coordinates in
    the input files, or measured radiation in many night records."""
    from diive.flux.postprocessingchain.inputwarnings import radiation_advice
    out = []
    for key, col in _LOCATION_COLUMNS.items():
        if col not in df.columns:
            continue
        found = pd.to_numeric(df[col], errors='coerce').median()
        if abs(found - getattr(site, key)) > _LOCATION_TOLERANCE:
            out.append(f"[site] {key} = {getattr(site, key):g}, but the input files have "
                       f"{found:g} ({col}). Check the coordinates.")
    swin = next((m.column for m in data.meta.roles if m.role == 'sw_in'), None)
    if swin is not None and data.meta.night_col in data.fpc_df.columns:
        night = data.full_df.loc[data.fpc_df[data.meta.night_col] == 1, swin].dropna()
        n = int((night > _NIGHT_SWIN).sum())
        if n > _NIGHT_SHARE * len(night):
            out.append(f"{n} of {len(night)} night records have more than {_NIGHT_SWIN} W m-2 "
                       f"measured radiation ({swin}). {radiation_advice(site, swin)}")
    return out


#: Part of the default result folder name after the site file name.
RESULT_SUFFIX = f'_{WORKFLOW}'


def result_folder(site_file) -> Path:
    """Default result folder of a site file: ``<site file name>_fluxchain.diive``
    next to the site file, for example ``CH-LAE_fluxchain.diive`` for
    ``CH-LAE.toml``. Each site file thus has its own result folder. It holds
    the chain results of all fluxes of the site file."""
    from diive.core.io.project import project_name_to_dirname
    site_file = Path(site_file)
    return site_file.parent / project_name_to_dirname(f"{site_file.stem}{RESULT_SUFFIX}")


def select_fluxes(fluxes, available, message: str = 'Unknown flux') -> list[str]:
    """The names of ``fluxes`` as they are written in ``available``.

    A name can have other upper and lower case letters (``'fc'``), and one text
    can hold more than one name (``'FC,LE'``).

    Args:
        fluxes: Names of fluxes, or one text. ``None``: all.
        available: The valid names.
        message: Start of the error message.

    Raises:
        ValueError: A name is not in ``available``.
    """
    available = list(available)
    if fluxes is None:
        return available
    given = [n.strip() for text in ([fluxes] if isinstance(fluxes, str) else fluxes)
             for n in ([text] if text in available else str(text).split(','))]
    names, unknown = [], []
    for name in filter(None, given):
        same = [a for a in available if a.lower() == name.lower()]
        found = name if name in available else same[0] if len(same) == 1 else None
        if found is None:
            unknown.append(name)
        elif found not in names:
            names.append(found)
    if unknown:
        raise ValueError(f"{message} {unknown}. {did_you_mean(unknown, available)}")
    if not names:
        raise ValueError(f"Give the name of a flux. {did_you_mean('', available)}")
    return names


def run_site(site, fluxes=None, outdir=None, until: str | None = None,
             figures: bool = True, level: str | None = None, ask=None,
             fresh: bool = False, verbose: bool = False) -> Path:
    """Run the chain for the fluxes of a site file and write the result folder.

    The levels run one at a time (``run_chain_level``), with the same results
    as one call of ``run_chain``. After each level the result is saved in
    ``chain/<flux>/`` of the result folder (see
    :mod:`~diive.flux.postprocessingchain.stepwise`), so a later run can
    continue from it with ``level``.

    The console shows one line per flux and level, the warnings and the main
    results. All text goes to ``run.log`` in the result folder.

    Args:
        site: Path of the site file, or a :class:`SiteFile`.
        fluxes: Names of the ``[flux.*]`` tables to run (see
            :func:`select_fluxes`). ``None`` (default)
            runs all of them, in file order. The other fluxes of an earlier
            run in ``outdir`` stay in the result folder with their saved
            levels and their record.
        outdir: Result folder. ``None`` (default): :func:`result_folder`,
            ``<site file name>_fluxchain.diive`` next to the site file. An existing diive project there is updated, and
            the changes against its record are reported (``changes.txt``).
            The record and the report of the earlier run are kept in
            ``history/``. A warning names the saved levels that the run
            removes and does not make again (the levels after ``until``).
        until: Last level to run (``'L2'``, ``'L3.1'``, ``'L3.2'``, ``'L3.3'``,
            ``'L4.1'`` or ``'L4.2'``), see ``run_chain``. ``None``: all, or
            only ``level`` if ``level`` is given without ``ask``.
        figures: Save the figures of each flux to ``figures/`` and show them
            in the report.
        level: First level to run. ``None`` (default): for each flux the
            first level that must run, because its saved result is missing or
            does not fit the settings, the input or the diive version. The
            saved levels before it are used. If all levels are up to date, no
            level runs. A given level loads the saved levels before it from
            the result folder and runs from there. When ``level`` is finished,
            its result replaces the saved one, and the saved results of all
            later levels are deleted. The run stops with
            ``StaleResultError`` (a ``ValueError``) if the saved results do
            not fit: the level before is not saved, or the diive version, the
            input data or the settings of an earlier level changed. A flux
            whose settings do not run ``level`` stays as it is, if another
            flux runs.
        ask: Run step by step. A function that gets the level that ran and
            returns the answer: ``'c'`` (continue with the next level),
            ``'r'`` (read the site file again and run the level again) or
            ``'q'`` (quit). After each level the result folder is written,
            the summary of the level is shown and ``ask`` is called. Other
            answers ask again. ``None`` (default): no questions. Without
            ``level``, the steps start at ``'L2'``.
        fresh: Run all levels from the input files, also if saved levels are
            up to date.
        verbose: Show all text on the console, not only in ``run.log``.

    Returns:
        The result folder.
    """
    with quiet_console(verbose=verbose) as log:
        try:
            with contextlib.ExitStack() as stack:
                return _run_site(site, fluxes, outdir, until, figures, level, ask, fresh, log,
                                 stack)
        except Exception:
            info(escape(traceback.format_exc()))  # for the log, the caller shows the error
            raise


def _run_site(site, fluxes, outdir, until, figures, level, ask, fresh, log, stack) -> Path:
    """:func:`run_site` in a ``quiet_console`` block with the log ``log``. ``stack``
    gets the lock of the result folder."""
    from diive.core.utils import console as _console
    from diive.flux.postprocessingchain.run_chain import CHAIN_LEVELS
    from diive.flux.postprocessingchain.stepwise import (
        LevelNotInSettingsError,
        folder_lock,
        mark_unfinished,
        next_command,
        open_flux,
        run_command,
    )
    from diive.flux.postprocessingchain.summary import LEVEL_NAMES, level_line

    if not isinstance(site, SiteFile):
        site = read_site_file(site)
    names = select_fluxes(fluxes, site.fluxes, f"{site.path}: no [flux.*] table for")
    if fluxes is not None:
        fluxes = list(names)
    for name, value in (('level', level), ('until', until)):
        if value is not None and value not in CHAIN_LEVELS:
            raise ValueError(f"{name} must be one of {CHAIN_LEVELS} or None, got {value!r}.")
    if fresh and level is not None:
        raise ValueError("Give a first level or a fresh run of all levels (--fresh), not both.")
    # None: each flux starts at the first level that must run
    first = level or ('L2' if fresh or ask else None)
    if until is not None and CHAIN_LEVELS.index(until) < CHAIN_LEVELS.index(first or 'L2'):
        raise ValueError(f"The last level ({until}) is before the first level ({first}).")
    stop = until if (until or ask or level is None) else level
    _check_outdir(site, outdir)
    outdir = Path(outdir) if outdir is not None else result_folder(site.path)
    stack.enter_context(folder_lock(outdir))  # before the saved levels are read

    started = datetime.now()
    tic = time.time()
    show(f"diive fluxchain run: {site.site_id}")
    df, removed, _, _, added = _load_input(site)
    show(f"Input: {len(site.input_paths())} file(s), {len(df)} records"
         + (f", {df.index.min():%Y-%m-%d} to {df.index.max():%Y-%m-%d}" if len(df) else ''))
    for text in added:
        show(f"Input: {text}")
    # Check every flux before anything runs or is written.
    runs, skipped = {}, {}
    # The flux that gives the u* thresholds first
    for name in sorted(names, key=lambda n: site.fluxes[n].ustar_from is not None):
        try:
            runs[name] = open_flux(site, name, df, outdir, first=first, stop=stop,
                                   scenarios=_co2_scenarios(site, name, runs, df, outdir, stop))
        except LevelNotInSettingsError as err:
            skipped[name] = err  # for example L4.2 of an energy flux
        except ValueError as err:
            hinted = _preset_hint(str(err), site.fluxes[name])
            if hinted == str(err):
                raise
            raise ValueError(hinted) from None
    if not runs:
        raise next(iter(skipped.values()))
    runs = {name: runs[name] for name in names if name in runs}
    if skipped:
        show(f"{', '.join(skipped)}: the settings do not run {first}. The saved levels stay "
             f"as they are.")
        names = list(runs)
    selected, stay = [*names, *skipped], set(skipped)
    if first is None:
        for name, run in runs.items():
            text = _start_text(run)
            if text:
                show(f"{name}: {text}")
        # A flux that is not in the site file any more is left out of the result folder
        current = (not any(r.levels or r.dropped for r in runs.values())
                   and (fluxes is not None or set(_previous_records(outdir)) == set(site.fluxes)))
        later = _with_later_levels(runs, outdir)
        if current and (len(later) == len(runs)
                        or _is_current(site, outdir, {n: r for n, r in runs.items()
                                                      if n not in later}, figures)):
            show("Nothing to run. diive fluxchain run --fresh runs all levels again.")
            _print_results(_previous_records(outdir, selected), outdir,
                           next_command(site, runs, outdir, fluxes), log=False)
            return outdir
        # The result up to --until is up to date, and later levels are saved: keep all
        stay |= later
        names = [n for n in names if n not in later]
        runs = {n: runs[n] for n in names}
    for run in list(runs.values())[:1]:
        for text in _location_warnings(site, df, run.data):
            warn(escape(text))  # keep [site] as text
    for run in runs.values():
        text = bad_months_text(run.data.meta.fluxcol, months_outside_limits(run.data))
        if text:
            warn(escape(text))
    for text in dict.fromkeys(t for run in runs.values() for t in run.warnings):
        warn(escape(text))
    if level not in (None, 'L2'):
        show(f"Loaded the saved levels before {level} from {outdir / 'chain'}")
    _warn_removed_levels(runs, outdir, first, step=ask is not None)
    # With --flux the other fluxes of the folder stay. A full run follows the site file.
    kept = _kept_fluxes(outdir, names) if fluxes is not None or stay else {}
    if fluxes is None:
        kept = {name: v for name, v in kept.items() if name in stay}
    for run in runs.values():
        run.drop_levels()
    finished = _finished_fluxes(site, names, outdir, runs, df, kept)
    if kept or finished:
        show(f"Kept from the earlier run (not run now): {', '.join([*kept, *finished])}")
    outdir.mkdir(parents=True, exist_ok=True)
    log.open(outdir / LOG_FILE)

    stale = _kept_out_of_date(site, kept, outdir, runs, df)
    out = _Output(outdir=outdir, names=[*names, *finished], started=started, tic=tic, figures=figures,
                  kept=kept, stale=stale)
    seen = _site_bytes(site)
    width = max(len(name) for name in names) if names else 0
    pos, last = CHAIN_LEVELS.index(first or 'L2'), CHAIN_LEVELS.index(stop or CHAIN_LEVELS[-1])
    ran_last = None
    while pos <= last:
        lv = CHAIN_LEVELS[pos]
        todo = sorted((r for r in runs.values() if lv in r.levels),
                      key=lambda r: lv == 'L3.3' and r.spec.ustar_from is not None)
        if not todo:
            pos += 1
            continue
        command = run_command(site, outdir, fluxes)
        if level is None and ask is None:
            # The next run finds the level itself
            command += (f" --until {until}" if until else '') + (
                ' --fresh' if fresh and lv == 'L2' else '')
        elif lv != 'L2':
            command += f" --level {lv}" + (f" --until {until or CHAIN_LEVELS[-1]}"
                                           if until or ask is None else '')
        command += ' --step' if ask else ''
        for r in todo:
            state = {'started': started.isoformat(sep=' ', timespec='minutes'), 'fluxes': names,
                     'level': lv, 'flux': r.name, 'command': command}
            mark_unfinished(outdir, **state)
            line = f"{r.name:<{width}}  {lv:<4}  {LEVEL_NAMES[lv]:<13}"
            tic_level = time.time()
            log.start(line)
            try:
                source = runs.get(r.spec.ustar_from) if lv == 'L3.3' else None
                if source is not None and lv in source.levels:
                    r.take_thresholds(site.fluxes[r.name], source.data.levels.ustar_scenarios, stop)
                r.run_level(lv)
            except Exception as err:
                mark_unfinished(outdir, **state, error=str(err) or type(err).__name__)
                err.add_note(f"The saved levels before {lv} stay. Correct the problem, then "
                             f"continue with:\n    {command}")
                raise
            finally:
                log.stop()
            show(f"{line}  {level_line(r.data, lv):<42}  {_elapsed(time.time() - tic_level)}")
        ran_last = lv
        if ask is None:
            pos += 1
            continue
        out.write(site, df, removed, {**runs, **finished}, until=_stopped(runs, lv))
        _print_level(out.records, lv)
        following = [x for x in CHAIN_LEVELS[pos + 1:last + 1]
                     if any(x in r.levels for r in runs.values())]
        while True:
            answer = _ask(ask, lv)
            if answer == 'q':
                break
            target = lv if answer == 'r' else (following[0] if following else None)
            # On 'c' the site file is read again only if it changed meanwhile.
            if target is None or (answer == 'c' and _site_bytes(site) == seen):
                break
            reread = _reread(site, runs, target, stop, rerun=answer == 'r')
            if reread is not None:
                site, df, removed = reread
                seen = _site_bytes(site)
                break
        if answer == 'q':
            if following:
                # On one line, so that it can be copied
                show(f"  > Stopped after {lv}. Continue with:\n    "
                     f"{run_command(site, outdir, fluxes)} --level {following[0]}"
                     + (f" --until {until}" if until else '') + " --step")
            break
        if answer == 'c':
            pos += 1
    if ask is None:
        report_until = until if level is None else ran_last
        log.start("Writing the results")
        try:
            out.write(site, df, removed, {**runs, **finished}, until=report_until)
        finally:
            log.stop()
        from diive.flux.postprocessingchain.summary import format_summary
        _console.console.print(format_summary(out.records), markup=False, highlight=False,
                               soft_wrap=True)
    for name, found in stale.items():
        again = (f" Run it again: {run_command(site, outdir, [name])}" if name in site.fluxes
                 else " A run without --flux removes it from the results.")
        warn(escape(f"{name} did not run, and its results are out of date: "
                    f"{found['reason']}.{again}"))
    for name in kept:
        if name not in stale and _other_thresholds(out.records, name, runs):
            warn(escape(f"{name} did not run and has other u* thresholds than its flux "
                        f"{site.fluxes[name].ustar_from} now. Run it again: "
                        f"{run_command(site, outdir, [name])}"))
    # After 'q' the command to continue is already on the console
    hinted = ask is not None and answer == 'q' and following
    _print_results({name: r for name, r in out.records.items() if name in selected}, outdir,
                   None if hinted else next_command(site, runs, outdir, fluxes))
    return outdir


def _co2_scenarios(site: SiteFile, name: str, runs: dict, df, outdir: Path, stop: str | None):
    """The detected u* scenarios of the CO2 flux for the flux ``name``. None if it
    needs none, or if the CO2 flux detects them later in this run.

    Raises:
        ValueError: The CO2 flux does not run now, and its saved Level 3.3 is
            missing or out of date.
    """
    from diive.flux.postprocessingchain.run_chain import CHAIN_LEVELS
    from diive.flux.postprocessingchain.stepwise import open_flux, run_command
    from diive.flux.postprocessingchain.ustarshare import is_open
    spec = site.fluxes[name]
    if (spec.ustar_from is None or not is_open(spec.config)
            or CHAIN_LEVELS.index(stop or CHAIN_LEVELS[-1]) < CHAIN_LEVELS.index('L3.3')):
        return None
    source = runs.get(spec.ustar_from)
    if source is None:
        source = open_flux(site, spec.ustar_from, df, outdir, first=None, stop='L3.3')
        if source.levels:
            raise ValueError(
                f"{name} uses the u* thresholds of {spec.ustar_from}, and Level 3.3 of "
                f"{spec.ustar_from} is not saved or not up to date. Run both: "
                f"{run_command(site, outdir, [spec.ustar_from, name])}")
    return None if 'L3.3' in source.levels else source.data.levels.ustar_scenarios


def _other_thresholds(records: dict, name: str, runs: dict) -> bool:
    """True if the flux ``name``, which did not run, has other u* thresholds
    than the flux that gives them and that ran now."""
    own = records.get(name, {}).get('ustar') or {}
    if own.get('flux') not in runs:
        return False
    source = records[own['flux']].get('ustar') or {}
    now = source.get('thresholds') or {}
    return bool(source) and any(now.get(k) != v for k, v in (own.get('thresholds') or {}).items())


def _print_results(records: dict, outdir: Path, command: str | None, log: bool = True) -> None:
    from diive.flux.postprocessingchain.summary import format_results
    folder = outdir.resolve()
    show('\n' + format_results(records, report=folder / 'report.html',
                               table=folder / 'results.csv', command=command,
                               log=folder / LOG_FILE if log else None))


def _start_text(run) -> str:
    """Which levels of a flux run and why, ``''`` for the first run of a flux."""
    done = [] if run.fresh else list(run.data.level_ids)
    if not run.levels:
        return f"{_level_range(done)} up to date"
    because = f", because {run.reason}" if run.reason else ''
    if not done:
        return f"runs {_level_range(run.levels, verb=False)}{because}" if run.reason else ''
    return (f"{_level_range(done)} up to date, runs {_level_range(run.levels, verb=False)}"
            f"{because}")


def _level_range(levels: list, verb: bool = True) -> str:
    """``'L2 to L3.3 are'``, ``'L2 is'`` or without the verb."""
    if len(levels) == 1:
        return levels[0] + (' is' if verb else '')
    return f"{levels[0]} to {levels[-1]}" + (' are' if verb else '')


def _with_later_levels(runs: dict, outdir: Path) -> set:
    """The fluxes without a level to run that have saved levels after the last
    level of this run (``until``) and a record of them."""
    from diive.flux.postprocessingchain.levelstore import saved_levels
    from diive.flux.postprocessingchain.stepwise import is_in_report
    records = _previous_records(outdir)
    return {name for name, run in runs.items() if name in records and not run.levels
            and not run.dropped and set(saved_levels(run.folder)) - set(run.data.level_ids)
            and is_in_report(run.folder)}


def _copy_bytes(path: Path) -> bytes:
    """The content of a site file or decision file for its copy in the result
    folder: with ``~`` for the home folder, which has the user name."""
    return hide_home(path.read_bytes().decode('utf-8', 'surrogateescape')
                     ).encode('utf-8', 'surrogateescape')


def _is_current(site: SiteFile, outdir: Path, runs: dict, figures: bool) -> bool:
    """True if the result folder is complete and from the same site file and
    decision file, so a run without a level to run has nothing to write."""
    from diive.flux.postprocessingchain.stepwise import is_in_report, unfinished_message
    if (unfinished_message(outdir) is not None
            or not all(is_in_report(run.folder) for run in runs.values())):
        return False
    files = [f for f in _RESULT_FILES if f not in ('decisions.toml', 'changes.txt')]
    if not all((outdir / f).is_file() for f in files):
        return False
    copies = [(site.path, outdir / 'site.toml')]
    if site.decisions is not None:
        copies.append((site.decisions, outdir / 'decisions.toml'))
    if any(not b.is_file() or _copy_bytes(a) != b.read_bytes() for a, b in copies):
        return False
    run_file = json.loads((outdir / 'project.json').read_text(encoding='utf-8'))
    if ((run_file.get('extras') or {}).get('diive_run') or {}).get(
            'site_file') != stored_path(site.path, outdir):
        return False  # another folder, or full paths of an older version
    records = _previous_records(outdir)
    if any(records.get(name, {}).get('levels') != list(run.data.level_ids)
           or 'out_of_date' in records[name] for name, run in runs.items()):
        return False
    return not figures or all(_figure_files(outdir, name) for name, run in runs.items()
                              if run.data.levels.has_level41())


#: All console text of the last run, in the result folder.
LOG_FILE = 'run.log'

#: Files in the result folder that a run replaces.
_RESULT_FILES = ('data.parquet', 'results.csv', 'results_columns.csv', 'project.json', '__diive__', 'site.toml', 'decisions.toml',
                 'record.json', 'changes.txt', 'report.md', 'report.html')


def _check_outdir(site: SiteFile, outdir) -> None:
    """Stop before anything is read or written if the run would replace files
    that are not from an earlier run, or cannot replace the files of it.

    Args:
        site: The site file.
        outdir: Result folder that the user gave, None for the default one.
    """
    from diive.flux.postprocessingchain.stepwise import CHAIN_DIR, LOCK_FILE
    folder = Path(outdir) if outdir is not None else result_folder(site.path)
    other = "diive wrote nothing. Give another folder with --out."
    if folder.exists() and not folder.is_dir():
        raise ValueError(f"The result folder {folder} is a file. {other}")
    if not folder.is_dir():
        return
    try:
        used = {site.path, *site.input_paths()}
    except FileNotFoundError:
        used = {site.path}  # the missing input is reported later
    if site.decisions is not None:
        used.add(site.decisions)
    targets = {(folder / name).resolve() for name in _RESULT_FILES}
    clash = sorted(p.name for p in used if p.resolve() in targets)
    if clash:
        raise ValueError(f"The run would replace its own input file(s) {', '.join(clash)} in "
                         f"{folder}. {other}")
    names = sorted(p.name for p in folder.iterdir())
    is_result = (any((folder / CHAIN_DIR).glob('*/init.json'))
                 or ((folder / 'record.json').is_file() and (folder / '__diive__').is_file())
                 or not set(names) - {CHAIN_DIR, 'unfinished.json', LOG_FILE, LOCK_FILE})
    if not is_result:
        shown = ', '.join(names[:5]) + (', ...' if len(names) > 5 else '')
        raise ValueError(f"The folder {folder} is not a result folder of diive fluxchain run "
                         f"and has files in it ({shown}). {other}")
    if outdir is not None:
        try:
            project = json.loads((folder / 'project.json').read_text(encoding='utf-8'))
            saved = project['extras']['site']['name']
        except (OSError, ValueError, KeyError, TypeError):
            saved = site.site_id
        if saved != site.site_id:
            raise ValueError(f"The folder {folder} has the results of the site {saved}, and the "
                             f"site file is for {site.site_id}. {other}")
    locked = [name for name in _RESULT_FILES if not _can_replace(folder / name)]
    if locked:
        raise ValueError(f"Cannot write {', '.join(locked)} in {folder}. Another program has the "
                         f"file(s) open, or they are read-only. Close the program and run again.")


def _can_replace(path: Path) -> bool:
    """False if ``path`` exists and is read-only or open in another program."""
    if not path.is_file():
        return True
    if not os.access(path, os.W_OK):
        return False
    for _ in range(5):  # a sync program can have the file open for a moment
        try:
            os.replace(path, path)
            return True
        except OSError:
            time.sleep(0.2)
    return False


def _warn_removed_levels(runs: dict, outdir: Path, first: str | None, step: bool = False) -> None:
    """Warn about the saved levels that the run removes and does not make
    again: the levels from ``first`` on that the run does not reach (``None``:
    from the first level of each flux) and the levels that the settings do not
    run any more. With
    ``step`` the user can stop after each level, so it can be all levels after
    ``first``."""
    from diive.flux.postprocessingchain.levelstore import saved_levels
    from diive.flux.postprocessingchain.run_chain import CHAIN_LEVELS
    for name, run in runs.items():
        start = first or (run.levels[0] if run.levels else None)
        saved = [lv for lv in saved_levels(run.folder) if lv in run.dropped
                 or (start and CHAIN_LEVELS.index(lv) >= CHAIN_LEVELS.index(start))]
        gone = [lv for lv in saved if lv not in run.levels]
        if step and saved[1:]:
            warn(f"{name}: {outdir} has saved results of {', '.join(saved)}. They are replaced "
                 f"when {first} is finished, and the later levels must run again. To keep them, "
                 f"use another result folder (--out).")
        elif gone:
            why = ("The settings do not run them." if set(gone) <= set(run.dropped)
                   else "It does not run them (see --until).")
            warn(f"{name}: this run removes the saved level(s) {', '.join(gone)} from "
                 f"{outdir}. {why}")


def _kept_fluxes(outdir: Path, names: list) -> dict:
    """The fluxes of an earlier run in ``outdir`` that this run does not run:
    ``{name: (data, record)}`` with their saved levels and their record. They
    stay in the result folder. Saved levels that are not from the run of the
    record are not used (see :func:`_finished_fluxes`)."""
    from diive.flux.postprocessingchain.levelstore import load_levels, saved_levels
    from diive.flux.postprocessingchain.stepwise import chain_folder, is_in_report
    kept = {}
    for name, record in _previous_records(outdir).items():
        folder = chain_folder(outdir, name)
        saved = saved_levels(folder)
        if name in names or not saved or not is_in_report(folder):
            continue
        levels = record.get('levels') or saved
        try:
            # Only the levels of the record: later ones can be from another run
            kept[name] = (load_levels(folder, until=levels[-1], verbose=0), record)
        except (ValueError, FileNotFoundError) as err:
            warn(f"{name}: the saved levels of the earlier run cannot be read ({err}). "
                 f"The flux is not in the new result.")
    return kept


def _kept_out_of_date(site: SiteFile, kept: dict, outdir: Path, runs: dict, df) -> dict:
    """The fluxes in ``kept`` with results that do not fit the site file, the input or the
    diive version now, ``{name: {'level': ..., 'reason': ...}}``, see ``out_of_date``."""
    from diive.flux.postprocessingchain.stepwise import out_of_date
    out = {}
    for name, (data, _) in kept.items():
        stop = data.level_ids[-1]
        try:
            scenarios = (_co2_scenarios(site, name, runs, df, outdir, stop)
                         if name in site.fluxes else None)
        except (ValueError, KeyError):
            found = {'level': 'L3.3', 'reason': f"the u* thresholds of "
                     f"{site.fluxes[name].ustar_from} are out of date"}
        else:
            found = out_of_date(site, name, df, outdir, stop=stop, scenarios=scenarios)
        if found:
            out[name] = found
    return out


def _finished_fluxes(site: SiteFile, names: list, outdir: Path, runs: dict, df, kept: dict
                     ) -> dict:
    """The fluxes that this run does not run, and that an earlier run did not
    write to the report, because it stopped before its end: ``{name: FluxRun}``.

    Their record is from the run before that one, so it does not fit the saved
    levels. If the saved levels fit the site file and the input, the flux gets a
    new record of them. If not, it is not in the new result, with a warning. Its
    saved levels stay."""
    from diive.flux.postprocessingchain.levelstore import saved_levels
    from diive.flux.postprocessingchain.stepwise import (
        chain_folder,
        is_in_report,
        open_flux,
        run_command,
    )
    out = {}
    for name in site.fluxes:
        folder = chain_folder(outdir, name)
        if name in names or name in kept or not saved_levels(folder) or is_in_report(folder):
            continue
        try:
            run = open_flux(site, name, df, outdir, first=None, scenarios=_co2_scenarios(
                site, name, runs, df, outdir, None))
        except (ValueError, KeyError, OSError):
            run = None
        command = f"To finish it: {run_command(site, outdir, [name])}"
        # A reason: a saved level is out of date. Without one, later levels did not run yet.
        if run is None or run.reason or run.dropped or not run.data.level_ids:
            warn(escape(f"{name}: its last run did not finish, so it is not in the new result. "
                        f"The saved levels stay. {command}"))
            continue
        out[name] = run
        old = _previous_records(outdir, [name]).get(name, {}).get('levels') or ()
        if set(old) - set(run.data.level_ids):
            warn(escape(f"{name}: its last run did not finish. The new result has {name} only "
                        f"up to {run.data.level_ids[-1]}. {command}"))
    return out


def _stopped(runs: dict, level: str) -> str | None:
    """The level after which the run stopped, None after the last level."""
    return level if any(r.levels and r.levels[-1] != level for r in runs.values()) else None


def _site_bytes(site: SiteFile) -> bytes:
    """Content of the site file and of the decision file, to see if they changed."""
    out = site.path.read_bytes()
    if site.decisions is not None and site.decisions.is_file():
        out += site.decisions.read_bytes()
    return out


def _ask(ask, level: str) -> str:
    """The answer of ``ask`` as ``'c'``, ``'r'`` or ``'q'``. Asks again for other answers."""
    from diive.flux.postprocessingchain.stepwise import step_answer
    while True:
        answer = step_answer(ask(level))
        if answer is not None:
            return answer
        warn("Answer c (continue), r (re-run this level) or q (quit).")


def _print_level(records: dict, level: str) -> None:
    """The summary of one level of each flux, on the console."""
    from diive.flux.postprocessingchain.summary import level_summary
    lines = [f"Summary of {level}:"]
    for flux, record in records.items():
        lines += [f"  {flux}: {text}" for lv, text in level_summary(record) if lv == level]
    show('\n'.join(lines))


def _reread(site: SiteFile, runs: dict, level: str, stop: str | None, rerun: bool = True):
    """Read the site file again before ``level`` runs (again) and check it.

    Returns:
        ``(site, df, removed)`` if every flux can run ``level``, else None
        after the problem is shown on the console. Nothing changes then.
    """
    from diive.core.utils.console import error
    from diive.flux.postprocessingchain.run_chain import CHAIN_LEVELS
    from diive.flux.postprocessingchain.stepwise import apply_reopen, reopen_flux
    try:
        new_site = read_site_file(site.path)
        df, removed = load_site_input(new_site)
        # The CO2 flux detects its thresholds again if Level 3.3 runs again
        again = CHAIN_LEVELS.index(level) <= CHAIN_LEVELS.index('L3.3')
        updates = {name: reopen_flux(run, new_site, df, level, stop=stop,
                                     rerun=rerun and level in run.levels,
                                     scenarios=None if again and run.spec.ustar_from in runs
                                     else run.scenarios)
                   for name, run in runs.items()}
    except (ValueError, KeyError, FileNotFoundError) as err:
        error(escape(str(err.args[0] if isinstance(err, KeyError) and err.args else err)))
        show("  > Correct the site file and answer again, or answer q.")
        return None
    for name, run in runs.items():
        apply_reopen(run, updates[name])
    show(f"  > Site file read again: {level} runs " + ("again." if rerun else "with the new settings."))
    return new_site, df, removed


@dataclass
class _Output:
    """Writes the result folder of :func:`run_site`. The record of the earlier
    run in the folder is read and kept in ``history/`` once, at the first write."""
    outdir: Path
    names: list
    started: datetime
    tic: float
    figures: bool
    kept: dict = dataclasses.field(default_factory=dict)
    #: The fluxes in ``kept`` with results that are out of date, with the reason.
    stale: dict = dataclasses.field(default_factory=dict)
    records: dict = dataclasses.field(default_factory=dict)
    _previous: list | None = None
    _read_previous: bool = False

    def write(self, site: SiteFile, df: pd.DataFrame, removed: list, runs: dict,
              until: str | None) -> None:
        if not self._read_previous:
            self._read_previous = True
            previous = _previous_records(self.outdir, [*self.names, *self.kept])
            if previous:
                old_created = next(iter(previous.values())).get('created', 'unknown')
                stamp = base = str(old_created).replace(':', '')
                n = 1
                while (self.outdir / HISTORY_DIR / f"record_{stamp}.json").exists():
                    n += 1  # two runs in the same second
                    stamp = f"{base}_{n}"
                history = f"{HISTORY_DIR}/record_{stamp}.json"
                (self.outdir / HISTORY_DIR).mkdir(parents=True, exist_ok=True)
                shutil.copyfile(self.outdir / 'record.json', self.outdir / history)
                # The report too: the run writes it again. Its figures are replaced.
                for ext in ('html', 'md'):
                    report = self.outdir / f'report.{ext}'
                    if report.is_file():
                        shutil.copyfile(report, self.outdir / HISTORY_DIR / f'report_{stamp}.{ext}')
                info(f"The record and the report of the run of {old_created} are kept "
                     f"in {HISTORY_DIR}/")
                # The newest first. A run with fewer levels cannot tell what changed in the
                # later ones, see _compare_with
                paths = sorted((self.outdir / HISTORY_DIR).glob('record_*.json'),
                               key=lambda p: (p.name != Path(history).name, -p.stat().st_mtime))
                self._previous = paths
        _write_results(site, self.outdir, df, removed, runs, self.started,
                       time.time() - self.tic, until, self.figures, self._previous, self.records,
                       kept=self.kept, stale=self.stale)
        from diive.flux.postprocessingchain.stepwise import clear_unfinished, set_in_report
        for run in runs.values():
            set_in_report(run.folder)
        clear_unfinished(self.outdir, self.names)


def _compare_with(paths: list, records: dict) -> tuple:
    """What changed since the last run that has all levels of this run.

    A run with ``until`` or ``level`` can have fewer levels. Compared with it,
    each value of the later levels is new, and a setting that changed before
    that run does not show.

    Args:
        paths: Records of the earlier runs, the previous run first.
        records: Records of this run by flux.

    Returns:
        ``(created, path in the result folder, changes, name of the run)``. Without a
        run with all levels it is the previous run, and the values of the
        levels that only one of the two runs has are left out.
    """
    from diive.flux.postprocessingchain.record import compare_records, read_records
    base = None
    for path in paths:
        try:
            old = {n: r for n, r in read_records(path).items() if n in records}
        except (OSError, ValueError, KeyError):
            continue
        if base is None:
            base = (path, old)
        if old and all(set(records[n].get('levels') or ()) <= set(r.get('levels') or ())
                       for n, r in old.items()):
            base = (path, old)
            break
    path, old = base or (paths[0], {})
    other = {n for n, r in old.items() if r.get('levels') != records[n].get('levels')}
    found = [c for c in compare_records(old, records)
             if c.flux not in other or c.key == 'record' or c.key.startswith('config.')
             or (c.old is not None and c.new is not None)]
    created = next(iter(old.values()), {}).get('created', 'unknown')
    name = 'the previous run' if path == paths[0] else 'the last run with these levels'
    return created, f"{HISTORY_DIR}/{path.name}", found, name


def _input_format(site: SiteFile) -> dict:
    """The settings of the ``[input]`` tables for the record. The files are in
    ``inputs`` of the record."""
    out = {'filetype': site.filetype}
    if site.derived:
        out['derived'] = {name: dict(spec) for name, spec in site.derived.items()}
    for i, s in enumerate(site.sources, start=1):
        out.setdefault('source', {})[str(i)] = {
            k: v for k, v in (
                ('files', [Path(f).name for f in s.files]), ('filetype', s.filetype),
                ('timestamp', list(s.timestamp)), ('timestamp_is', s.timestamp_is),
                ('timestamp_format', s.timestamp_format), ('columns', list(s.columns))) if v}
    return out


def _set_aside_csv(outdir: Path) -> None:
    """Rename the CSV files of ``diive fluxchain export`` in the result folder,
    because they have the data of an earlier run: ``data.csv`` to
    ``data_old.csv``."""
    from diive.flux.postprocessingchain.export import DATA_CSV
    names = [p for p in (outdir / DATA_CSV, *sorted(outdir.glob('chain_*_L*.csv')))
             if p.is_file() and not p.stem.endswith('_old')]
    done = []
    for path in names:
        try:
            os.replace(path, path.with_name(f"{path.stem}_old.csv"))
        except OSError:
            warn(f"{path.name} has the data of an earlier run. Another program has it open. "
                 f"Close it and run diive fluxchain export --force.")
        else:
            done.append(path.name)
    if done:
        show(f"Renamed the CSV files of an earlier run: "
             + ', '.join(f"{n} to {n.removesuffix('.csv')}_old.csv" for n in done)
             + ". For new files run diive fluxchain export.")


def _write_results(site: SiteFile, outdir: Path, df: pd.DataFrame, removed: list, runs: dict,
                   started: datetime, seconds: float, until: str | None, figures: bool,
                   previous: list | None, records: dict, kept: dict | None = None,
                   stale: Mapping = MappingProxyType({})) -> None:
    """Write the project, the records, the change report and the report.
    ``records`` gets the record of each flux. ``kept`` (``{name: (data,
    record)}``) are fluxes of the earlier run that did not run now: their
    saved data and record are written again as they are. ``stale`` has the reason for
    each of them with results that are out of date. It goes into the record."""
    from diive.core.io.project import DiiveProject, save_project
    from diive.flux.postprocessingchain.export import write_results
    from diive.flux.postprocessingchain.record import run_record
    from diive.flux.postprocessingchain.roles import config_with_roles
    from diive.flux.postprocessingchain.stepwise import write_table

    combined = None
    blocks_runs = []
    for name, run in runs.items():
        data, spec = run.data, run.spec
        if not figures:
            _delete_figures(outdir, name)
        images = _flux_figures(data, name, outdir) if figures else []
        if combined is None:
            combined = data.full_df.copy()
        new = [c for c in data.fpc_df.columns if c not in combined.columns]
        combined = pd.concat([combined, data.fpc_df[new]], axis=1)
        config, _ = config_with_roles(spec.config, data.meta.roles)
        blocks_runs.append({'name': name, 'preset': spec.preset, 'config': config,
                            'levels': list(data.level_ids), 'columns': new,
                            'seconds': run.seconds, 'figures': images,
                            'record': run_record(data, config=config, preset=spec.preset,
                                                 inputs=site.input_paths(),
                                                 ustar_from=spec.ustar_from,
                                                 folder=site.path.parent,
                                                 input_format=_input_format(site))})
    for name, (data, record) in (kept or {}).items():
        if combined is None:
            combined = data.full_df.copy()
        new = [c for c in data.fpc_df.columns if c not in combined.columns]
        combined = pd.concat([combined, data.fpc_df[new]], axis=1)
        inputs = record.get('inputs') or []  # a record of an older version has full paths
        names = names_in_folder((i['path'] for i in inputs), site.path.parent)
        record = {**record, 'inputs': [{**i, 'path': n} for i, n
                                       in zip(inputs, names, strict=True)]}
        record.pop('out_of_date', None)
        if name in stale:
            record['out_of_date'] = stale[name]
        blocks_runs.append({'name': name, 'preset': record.get('preset'), 'config': None,
                            'levels': list(data.level_ids), 'columns': new, 'seconds': 0.0,
                            'figures': _saved_figures(outdir, name), 'record': record,
                            'kept': True})
    order = list(site.fluxes)
    blocks_runs.sort(key=lambda b: order.index(b['name']) if b['name'] in order else len(order))
    extras = {
        'site': {'name': site.site_id, 'latitude': site.lat, 'longitude': site.lon,
                 'utc_offset': site.utc_offset, 'configured': True},
        'diive_run': {'site_file': stored_path(site.path, outdir),
                      'fluxes': [b['name'] for b in blocks_runs], 'until': until,
                      'started': started.isoformat(timespec='seconds'),
                      'report': 'report.md', 'record': 'record.json'},
    }
    records.clear()
    records.update({run['name']: run['record'] for run in blocks_runs})
    changes = None
    if previous is not None:
        changes = _compare_with(previous, records)
        extras['diive_run']['previous_record'] = f"{HISTORY_DIR}/{previous[0].name}"
    project = DiiveProject(name=site.site_id, data=combined, extras=extras)
    write_table(outdir, lambda: save_project(outdir, project),
                {**{name: run.data.full_df for name, run in runs.items()},
                 **{name: data.full_df for name, (data, _) in (kept or {}).items()}})
    datas = {**{name: run.data for name, run in runs.items()},
             **{name: data for name, (data, _) in (kept or {}).items()}}
    write_results(outdir, {b['name']: datas[b['name']] for b in blocks_runs})
    (outdir / 'site.toml').write_bytes(_copy_bytes(site.path))
    if site.decisions is not None:
        (outdir / 'decisions.toml').write_bytes(_copy_bytes(site.decisions))
    (outdir / 'record.json').write_text(json.dumps(records, indent=2, ensure_ascii=False) + '\n',
                                        encoding='utf-8')
    if changes is not None:
        from diive.flux.postprocessingchain.record import format_changes
        old_created, history, found, run_text = changes
        (outdir / 'changes.txt').write_text(
            f"Changes since {run_text} ({old_created}, {history}):\n"
            f"{format_changes(found)}\n", encoding='utf-8')
        show(f"{len(found)} change(s) since {run_text} of {old_created} (changes.txt)")
    _set_aside_csv(outdir)
    blocks = _report_blocks(site, df, removed, blocks_runs, started, seconds, until,
                            changes=changes)
    (outdir / 'report.md').write_text(_to_markdown(blocks), encoding='utf-8')
    (outdir / 'report.html').write_text(_to_html(blocks, site.site_id, root=outdir),
                                        encoding='utf-8')


# ------------------------------------------------------------------ plan

@dataclass(frozen=True)
class FluxPlan:
    """What :func:`run_site` would do for one flux: the levels, one line per
    level, the problems that would stop the run and notes that do not stop it."""
    name: str
    preset: str | None
    levels: tuple
    steps: tuple
    problems: tuple
    notes: tuple = ()


@dataclass(frozen=True)
class SitePlan:
    """Result of :func:`plan_site`. ``problems`` lists what would stop the run;
    :meth:`text` gives the plan as text."""
    site: SiteFile
    files: tuple
    records: int
    period: tuple
    columns: int
    roles: tuple
    decisions: tuple
    fluxes: Mapping
    problems: tuple
    resolution: str = ''
    #: Signs of wrong input that do not stop the run.
    warnings: tuple = ()
    #: Range and missing values of the column of each role, as text.
    role_values: Mapping = MappingProxyType({})
    #: Records and gaps of each input file, see ``file_records`` in ``diive.core.io.filereader``.
    file_records: tuple = ()
    #: One line per ``[[input.source]]`` table: its columns and records.
    sources: tuple = ()

    @property
    def ok(self) -> bool:
        """True if no problem would stop the run."""
        return not self.problems and not any(f.problems for f in self.fluxes.values())

    def text(self) -> str:
        s = self.site
        lines = [f"Site {s.site_id}: lat {s.lat}, lon {s.lon}, UTC offset {s.utc_offset:+d} h",
                 f"Site file: {s.path}", "Input:"]
        shown = set()  # a file can match two patterns
        for pattern, found in self.files:
            lines.append(f"  {pattern}: {len(found)} file(s)" if found
                         else f"  {pattern}: NO FILE FOUND")
            lines += _file_lines([r for r in self.file_records if r['path'] in found
                                  and r['path'] not in shown])
            shown.update(found)
        if self.records:
            lines.append(f"  {self.records} records, {self.period[0]} to {self.period[1]}, "
                         f"{self.columns} columns")
            lines.append(f"  Time resolution: {self.resolution or 'not detected'}")
            lines += [f"  {text}" for text in self.sources]
        if self.roles:
            lines.append("Roles:")
            for m in self.roles:
                lines.append(f"  {m.role} = {m.column}"
                             + (f" -> {m.chain_column}" if m.chain_column != m.column else '')
                             + (f": {self.role_values[m.role]}" if m.role in self.role_values
                                else ''))
        if s.decisions is not None:
            lines.append(f"Decisions: {len(self.decisions)} in {s.decisions.name}")
            for a in self.decisions:
                d = a.decision
                n = 'variable not in the data' if a.n_records is None else f"{a.n_records} records"
                lines.append(f"  {d.variable} {d.start} to {d.end}: {d.action} ({n})")
        for f in self.fluxes.values():
            lines.append(f"Flux {f.name}" + (f" (preset {f.preset})" if f.preset else '') + ":")
            lines += [f"  {level}: {text}" for level, text in f.steps]
            lines += [f"  NOTE: {n}" for n in f.notes]
            lines += [f"  PROBLEM: {p}" for p in f.problems]
        lines += [f"WARNING: {w}" for w in self.warnings]
        lines += [f"PROBLEM: {p}" for p in self.problems]
        lines.append("Not ready: fix the problems above." if not self.ok else
                     "Ready to run." + (" Read the WARNING lines first: the results can be wrong."
                                        if self.warnings else ''))
        return '\n'.join(lines)


#: Up to this number of files, ``diive fluxchain check`` shows each file of a pattern.
_MAX_FILES = 30


def _file_lines(records: list) -> list[str]:
    """One line per input file with its records and gaps. With many files only
    the files with gaps or without records."""
    many = len(records) > _MAX_FILES
    chosen = [r for r in records if not many or r['gaps'] or not r['records']]
    lines = []
    for r in chosen[:_MAX_FILES]:
        text = 'no records'
        if r['records']:
            gaps = 'no gaps' if not r['gaps'] else (
                f"{r['gaps']} gap(s) with {r['missing']} missing record(s), "
                f"the longest {_duration(r['longest'])}")
            text = f"{r['records']} records, {r['start']} to {r['end']}, {gaps}"
        lines.append(f"    {r['path'].name}: {text}")
    if len(chosen) > _MAX_FILES:
        lines.append(f"    {len(chosen) - _MAX_FILES} more file(s) with gaps or without records")
    if many:
        lines.append(f"    {len(records) - len(chosen)} file(s) without gaps")
    return lines


def _duration(delta) -> str:
    """A time span as text, for example ``'30 min'``, ``'4.5 h'`` or ``'12 days'``."""
    hours = delta.total_seconds() / 3600
    return (f"{hours * 60:.3g} min" if hours < 1 else f"{hours:.3g} h" if hours < 48
            else f"{hours / 24:.1f} days")


_VARIANT_NAMES = {'partition_nighttime_oneflux': 'nighttime ONEFlux',
                  'partition_nighttime_reddyproc': 'nighttime REddyProc',
                  'partition_nighttime_diive': 'nighttime diive',
                  'partition_daytime_oneflux': 'daytime ONEFlux',
                  'partition_daytime_reddyproc': 'daytime REddyProc',
                  'partition_daytime_diive': 'daytime diive'}


def _steps(prep: dict, data, ustar_from: str | None = None) -> list:
    from diive.flux.lowres.storage_correction import STORAGE_LIMITS, screens_storage_by_default
    from diive.flux.postprocessingchain.levels.level32 import FLUXIT_FLUX_LIMITS
    from diive.flux.postprocessingchain.presets import no_ustar_filter
    c = prep['config']
    steps = []
    for level in prep['levels']:
        if level == 'L2':
            tests = [t for t, v in prep['level2'].items() if v['apply']]
            text = 'quality tests ' + (', '.join(tests) if tests else 'none (missing values only)')
        elif level == 'L3.1':
            screen = c.screen_storage_outliers
            if screen is None:
                screen = screens_storage_by_default(c.fluxcol)
            limits = STORAGE_LIMITS.get(c.fluxcol) if screen else None
            text = ('storage term set to zero' if c.set_storage_to_zero else
                    f"storage term {c.storage_col or 'detected from the flux name'}"
                    + (f", outliers removed ({limits[0]:g} to {limits[1]:g}, 3 interquartile "
                       f"ranges)" if limits else '')
                    + (', gaps filled' if c.gapfill_storage_term else ''))
        elif level == 'L3.2':
            n = sum(1 for a in data.meta.decisions
                    if a.decision.variable == c.fluxcol and a.decision.action == 'remove')
            limits = FLUXIT_FLUX_LIMITS.get(c.fluxcol) if c.outlier_absolute_limits else None
            text = ((f"manual removal ({n} period(s)), " if n else '')
                    + (f"absolute limits ({limits[0]:g} to {limits[1]:g}), " if limits else '')
                    + 'Hampel filter')
        elif level == 'L3.3':
            if ustar_from:
                text = f"u* thresholds of {ustar_from}"
            elif c.ustar_detection_mode == 'bootstrap':
                text = (f"u* detection {c.ustar_bootstrap_detection_mode}, "
                        f"{c.ustar_threshold_type.upper()}, percentiles "
                        f"{', '.join(map(str, c.ustar_bootstrap_percentiles))}")
            elif isinstance(c.ustar_thresholds, dict):
                thr = c.ustar_thresholds
                if any(isinstance(v, dict) for v in thr.values()):  # per year (VUT)
                    pcts = sorted({p for v in thr.values() for p in v}, key=float)
                    text = (f"given u* thresholds per year ({', '.join(map(str, thr))}) "
                            f"for percentiles {', '.join(map(str, pcts))}")
                else:
                    text = f"given u* thresholds for percentiles {', '.join(map(str, thr))}"
            elif no_ustar_filter(c):
                text = (f"no u* filter ({', '.join(c.ustar_labels or ['CUT_0'])}), because it is only "
                        f"for CO2, CH4 and N2O fluxes")
            else:
                text = (f"given u* thresholds {', '.join(map(str, c.ustar_thresholds))}"
                        + (f" ({', '.join(c.ustar_labels)})" if c.ustar_labels else ''))
            if c.ustar_reference:
                text += ', REF with the 40 ONEFlux percentiles'
        elif level == 'L4.1':
            names = {'xgb': 'XGBoost', 'mds': f"MDS ({c.mds_mode})", 'rf': 'random forest',
                     'xgbwn': 'XGBoost wet nights'}
            ran = [m for m, on in (('xgb', c.gapfill_xgb), ('mds', c.gapfill_mds),
                                   ('rf', c.gapfill_rf), ('xgbwn', c.gapfill_xgb_wetnight)) if on]
            ran = sorted(ran, key=lambda m: m != c.gapfill_main)
            text = 'gap-filling ' + ', '.join(
                names[m] + (' (main)' if m == c.gapfill_main else '') for m in ran)
        else:
            text = 'partitioning ' + ', '.join(_VARIANT_NAMES[f] for f in prep['partitioning'])
            if c.partition_reference:
                text += ', GPP and RECO REF'
        steps.append((level, text))
    return steps


def _unit_notes(prep: dict, roles: tuple) -> tuple:
    """A note that lists the driver columns not declared in ``[roles]``, with
    the unit the chain reads them in. The unit is not checked, only stated."""
    from diive.flux.postprocessingchain.inputwarnings import driver_fields
    from diive.flux.postprocessingchain.roles import CHAIN_UNITS
    c = prep['config']
    declared = {m.column for m in roles} | {m.chain_column for m in roles}
    found = {}
    for fld, kind, _ in driver_fields(prep):
        col = getattr(c, fld)
        if col and col not in declared:
            unit = 'hPa' if fld == 'partition_vpd_f' and not c.partition_vpd_in_kpa \
                else CHAIN_UNITS[kind]
            found[f"{fld} = {col} ({unit})"] = None
    if not found:
        return ()
    return (f"not declared in [roles], so read in these units: {', '.join(found)}",)


def _preset_hint(message: str, spec: FluxSpec) -> str:
    """``message`` with a hint when the preset of the flux set VUT, which needs
    the given u* thresholds per year."""
    if spec.preset is None or "ustar_threshold_type='vut'" not in message:
        return message
    return (f"{message} The preset {spec.preset!r} sets ustar_threshold_type='vut'. Give the "
            f"thresholds per year, or write ustar_threshold_type = \"cut\" in the "
            f"[flux.{spec.config.fluxcol}] table.")


def _preset_notes(spec: FluxSpec) -> tuple:
    """A note that lists the settings of the site file that the preset would
    set otherwise: they keep the value of the site file."""
    if spec.preset is None:
        return ()
    from diive.flux.postprocessingchain.presets import no_ustar_filter, preset_fields
    # The preset then sets no u* field, or the u* fields come from the CO2 flux
    no_filter = no_ustar_filter(spec.config) or spec.ustar_from is not None
    own = [f"{name} = {format_setting(getattr(spec.config, name)) or 'none'} "
           f"(preset: {format_setting(value) or 'none'})"
           for name, value in preset_fields(spec.preset, spec.config.fluxcol).items()
           if getattr(spec.config, name) != value
           and not (no_filter and name.startswith('ustar_'))]
    if not own:
        return ()
    return (f"the site file sets, instead of the preset: {', '.join(own)}",)


#: Valid nighttime records per year that the ONEFlux change point detection needs.
_USTAR_MIN_NIGHT = 4000


def _ustar_notes(prep: dict, data) -> tuple:
    """A note for each year with few nighttime records of the flux when the
    chain detects the u* thresholds. The detection can then fail."""
    from diive.flux.postprocessingchain.budget import short_years
    c = prep['config']
    if 'L3.3' not in prep['levels'] or c.ustar_detection_mode != 'bootstrap':
        return ()
    night = data.full_df.get(data.meta.night_col)
    if night is None:
        return ()
    flux = data.full_df[data.meta.fluxcol]
    counts = (flux.notna() & (night == 1)).groupby(flux.index.year).sum()
    short = short_years(flux.index)
    few = {int(y): int(n) for y, n in counts.items()
           if n < _USTAR_MIN_NIGHT and int(y) not in short}
    if not few:
        return ()
    years = ', '.join(f"{y}: {n}" for y, n in few.items())
    return (f"u* detection: few nighttime records with a flux value ({years}). The detection "
            f"can fail (ONEFlux change point needs {_USTAR_MIN_NIGHT} valid ones per year). "
            f"Then give the thresholds: ustar_thresholds and ustar_labels.",)


def _role_values(data) -> dict:
    """The range of the values and the missing records of the column of each
    role, in the unit of the chain. The unit is as declared, not checked."""
    from diive.flux.postprocessingchain.roles import CHAIN_UNITS, ROLE_KINDS
    out = {}
    for m in data.meta.roles:
        values = pd.to_numeric(data.full_df[m.chain_column], errors='coerce')
        missing = int(values.isna().sum())
        unit = CHAIN_UNITS.get(ROLE_KINDS[m.role], '')
        out[m.role] = ('no values' if missing == len(values) else
                       f"{values.min():.4g} to {values.max():.4g} {unit}".rstrip()
                       + (f", {missing} missing" if missing else ''))
    return out


def _resolution(index) -> str:
    """Time resolution of the input, as set on the index or detected."""
    if index is None or len(index) < 3:
        return ''
    freq = getattr(index, 'freqstr', None)
    if freq:
        return freq
    try:
        from diive.core.times.times import DetectFrequency
        return str(DetectFrequency(index).get() or '')
    except Exception:  # an irregular index is reported by init_flux_data
        return ''


def plan_site(site, fluxes=None, until: str | None = None) -> SitePlan:
    """Check a site file and its input without running the chain.

    Reads the input files, matches the roles and the decisions, and for each
    flux runs the checks of ``run_chain`` (:func:`prepare_chain`): which
    levels will run, and every missing setting or column that would stop the
    run. ``diive fluxchain plan SITE_FILE`` prints the result.

    Args:
        site: Path of the site file, or a :class:`SiteFile`.
        fluxes: Names of the ``[flux.*]`` tables. ``None``: all.
        until: Last level to run, as in :func:`run_site`.

    Returns:
        A :class:`SitePlan`. A site file that cannot be read raises
        ``ValueError`` as in :func:`read_site_file`.
    """
    from diive.flux.postprocessingchain.inputwarnings import input_warnings
    from diive.flux.postprocessingchain.levels import init_flux_data
    from diive.flux.postprocessingchain.run_chain import prepare_chain
    from diive.flux.postprocessingchain.stepwise import (data_problems, decision_problems,
                                                         site_message)
    from diive.flux.postprocessingchain.ustarshare import for_checks

    if not isinstance(site, SiteFile):
        site = read_site_file(site)
    problems = []
    try:
        names = select_fluxes(fluxes, site.fluxes, "no [flux.*] table for")
    except ValueError as err:
        names = [n for n in fluxes if n in site.fluxes]
        problems.append(str(err))

    files = []
    for pattern in (*site.files, *(p for s in site.sources for p in s.files)):
        try:
            found = tuple(site.matching_files((pattern,)))
        except FileNotFoundError:
            found = ()
            problems.append(f"no file matches {pattern!r}")
        files.append((pattern, found))

    df, found_warnings, records, added = None, [], [], []
    if not problems or all(found for _, found in files):
        try:
            df, _, found_warnings, records, added = _load_input(site)
        except (ValueError, KeyError, FileNotFoundError) as err:
            problems.append(str(err.args[0] if isinstance(err, KeyError) else err))

    plans, roles, decisions, role_values = {}, (), {}, {}
    without_variable = {}
    located = False
    for name in names:
        spec = site.fluxes[name]
        steps, levels, flux_problems, notes = (), (), [], ()
        if df is not None:
            data = None
            try:
                data = init_flux_data(df=df, fluxcol=name, site_lat=site.lat,
                                      site_lon=site.lon, utc_offset=site.utc_offset,
                                      roles=site.roles, decisions=flux_decisions(site, name),
                                      derived=site.derived, **site.init)
                roles = data.meta.roles
                decisions.update({a.decision: a for a in data.meta.decisions})
                if not located:  # the same for each flux
                    located = True
                    role_values = _role_values(data)
                    found_warnings = found_warnings + _location_warnings(site, df, data)
                text = bad_months_text(name, months_outside_limits(data))
                if text:
                    found_warnings = [*found_warnings, text]
                without_variable = decision_problems(data) | without_variable
                found_warnings = [*found_warnings, *(
                    a.no_records_text() for a in data.meta.decisions
                    if a.n_records == 0 and a.no_records_text() not in found_warnings)]
                prep = prepare_chain(data, for_checks(spec.config), until=until)
                flux_problems += data_problems(data, prep, spec.config)
                # The same driver is in more than one flux
                found_warnings = [*found_warnings, *(
                    t for t in input_warnings(data, prep) if t not in found_warnings)]
                levels, steps = tuple(prep['levels']), tuple(
                    _steps(prep, data, spec.ustar_from))
                notes = (_preset_notes(spec) + _unit_notes(prep, data.meta.roles)
                         + _ustar_notes(prep, data))
            except (ValueError, KeyError) as err:
                flux_problems.append(_preset_hint(site_message(err, name, data), spec))
        plans[name] = FluxPlan(name=name, preset=spec.preset, levels=levels, steps=steps,
                               problems=tuple(flux_problems), notes=notes)
    problems += without_variable.values()
    if decisions:  # each flux has its own, show them in the order of the file
        from diive.preprocessing.decisions import DecisionLog
        order = DecisionLog.read(site.decisions).decisions
        decisions = {d: decisions[d] for d in order if d in decisions}
    idx = df.index if df is not None else None
    return SitePlan(site=site, files=tuple(files),
                    records=0 if idx is None else len(idx),
                    period=() if idx is None or not len(idx) else (idx.min(), idx.max()),
                    columns=0 if df is None else len(df.columns), roles=roles,
                    decisions=tuple(decisions.values()), fluxes=MappingProxyType(plans),
                    problems=tuple(problems), resolution=_resolution(idx),
                    warnings=tuple(found_warnings), role_values=MappingProxyType(role_values),
                    file_records=tuple(records), sources=tuple(added))


# ------------------------------------------------------------------ report
# A report is a list of blocks, rendered once as Markdown and once as HTML:
# ('h1'|'h2'|'h3'|'p', text), ('table', [(key, value), ...]), ('list', [item, ...]),
# ('code', text), ('refs', [text, ...]), ('grid', (header, rows)) for a table with a header,
# ('image', (caption, path)) with the path relative to the result folder.

FIGURES_DIR = 'figures'


def _flux_figures(data, name: str, outdir: Path) -> list:
    """Save the figures of one flux as PNG files in ``outdir/figures`` and
    return ``[(caption, relative path), ...]``: the annual budget of each
    variable with more than one source of the range, and the cumulative sums of the gap-filled fluxes. Empty before
    Level 4.1. A figure that fails gives a warning, so the run results are
    still saved."""
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure
    from diive.flux.postprocessingchain.budget import annual_units, chain_budgets, short_years
    from diive.flux.postprocessingchain.reports import plot_gapfilled_cumulative

    _delete_figures(outdir, name)
    if not data.levels.has_level41():
        return []
    folder = outdir / FIGURES_DIR
    folder.mkdir(parents=True, exist_ok=True)
    out = []

    def save(fig, key, caption):
        rel = f"{FIGURES_DIR}/{_file_stem(name)}_{_file_stem(key)}.png"
        fig.savefig(outdir / rel, dpi=100, bbox_inches='tight')  # keep long titles whole
        out.append((caption, rel))

    try:
        for var, budget in chain_budgets(data).items():
            if sum(len(levels) > 1 for levels in budget.levels.values()) < 2:
                continue  # one source of the range: the table has all of it
            fig = Figure(figsize=(9, 3.2), layout='constrained')
            budget.plot(ax=fig.add_subplot(), showplot=False)
            save(fig, f"budget_{var}", f"Annual {var}: range over all members and per source.")
        gain, units = annual_units(data) or (1, '')
        short = short_years(data.fpc_df.index)
        years = [y for y in data.fpc_df.index.year.unique() if y not in short]
        fig = plot_gapfilled_cumulative(data, gain=gain, units=units, start_year=min(years),
                                        end_year=max(years), showplot=False)
        try:
            save(fig, 'cumulative', 'Cumulative sums of the gap-filled fluxes, one line per year.')
        finally:
            plt.close(fig)
    except Exception as err:  # a figure must not cost the results of the run
        warn(f"{name}: figures stopped after {len(out)}: {type(err).__name__}: {err}")
    return out


def _file_stem(text: str) -> str:
    return re.sub(r'[^\w.-]', '_', str(text))


def _previous_records(outdir: Path, names: list | None = None) -> dict:
    """Records of the fluxes in ``names`` (``None``: all) from an earlier run
    in ``outdir``, empty if there is none or it cannot be read."""
    from diive.flux.postprocessingchain.record import read_records
    path = outdir / 'record.json'
    if not path.is_file():
        return {}
    try:
        old = read_records(path)
    except (ValueError, KeyError) as err:
        warn(f"The record of the previous run cannot be read ({err}). No change report.")
        return {}
    if names is None:
        return dict(old)
    return {name: old[name] for name in names if name in old}


def _figure_files(outdir: Path, name: str) -> list[Path]:
    """The figures of the flux ``name`` in ``outdir/figures``."""
    folder, stem = outdir / FIGURES_DIR, _file_stem(name)
    return sorted([*folder.glob(f"{stem}_budget_*.png"), *folder.glob(f"{stem}_cumulative.png")])


def _delete_figures(outdir: Path, name: str) -> None:
    """Delete the figures of an earlier run: they do not show the new results."""
    for path in _figure_files(outdir, name):
        try:
            path.unlink()
        except OSError as err:
            warn(f"{path.name} is from an earlier run and cannot be deleted ({err}).")


def _saved_figures(outdir: Path, name: str) -> list:
    """``[(caption, relative path), ...]`` of the figures of ``name`` that an
    earlier run saved in ``outdir/figures``."""
    prefix = f"{_file_stem(name)}_"
    return [(p.stem[len(prefix):].replace('_', ' '), f"{FIGURES_DIR}/{p.name}")
            for p in _figure_files(outdir, name)]


def _report_blocks(site: SiteFile, df: pd.DataFrame, removed: list, runs: list,
                   started: datetime, seconds: float, until: str | None = None,
                   changes: tuple | None = None) -> list:
    from diive import __version__
    from diive.flux.postprocessingchain.summary import results_blocks
    idx = df.index
    blocks = [
        ('h1', f"diive fluxchain run: {site.site_id}"),
        ('p', (f"{len(df)} records, {idx.min():%Y-%m-%d} to {idx.max():%Y-%m-%d}. " if len(df)
               else '') + f"Run of {started:%Y-%m-%d %H:%M} with diive {__version__}."
              + (f" The run stopped after {until}." if until else '')),
        ('h2', 'Results'),
    ]
    for run in runs:
        blocks += [('h3', run['name']),
                   *([('p', _kept_text(run))] if run['record'].get('out_of_date') else []),
                   *results_blocks(run['record']),
                   *(('image', i) for i in run.get('figures', []) if _is_cumulative(i))]
    blocks += [
        *_change_blocks(changes),
        ('h2', 'Run'),
        ('table', [
            ('Site', f"{site.site_id}, lat {site.lat}, lon {site.lon}, "
                     f"UTC offset {site.utc_offset:+d} h"),
            ('diive version', __version__),
            ('Started', started.isoformat(sep=' ', timespec='seconds')),
            ('Run time', f"{seconds:.1f} s"),
            ('Site file', site.path.name),
            *([('Stopped after', until)] if until else []),
        ]),
        ('h2', 'Input'),
        ('table', [
            ('Filetype', site.filetype),
            *((s.where, f"{', '.join(Path(f).name for f in s.files)}: {s.text()}")
              for s in site.sources),
            ('Records', f"{len(df)}, {idx.min()} to {idx.max()}" if len(df) else '0'),
            ('Time resolution', str(getattr(idx, 'freqstr', None) or 'not detected')),
            ('Columns', str(len(df.columns))),
        ]),
        ('p', 'Files:'),
        ('list', names_in_folder(site.input_paths(), site.path.parent)),
    ]
    if site.derived:
        blocks += [('p', 'Derived columns:'),
                   ('list', [f"{n} = {s['from']}"
                             + (f" * {s['factor']:g}" if s['factor'] != 1 else '')
                             + (f" + {s['offset']:g}" if s['offset'] else '')
                             for n, s in site.derived.items()])]
    roles = runs[0]['record']['roles'] if runs else {}
    if roles:
        blocks += [('p', 'Driver roles:'),
                   ('list', [f"{r} = {v['column']} ({v['unit']})"
                             + (f" -> {v['chain_column']}" if 'chain_column' in v else '')
                             for r, v in roles.items()])]
    if removed:
        blocks += [('p', f"Removed from the input, because init_flux_data calculates "
                         f"them: {', '.join(removed)}.")]
    from diive.flux.postprocessingchain.record import methods_text, references
    for run in runs:
        methods = methods_text(run['record'])
        blocks += [
            ('h2', f"Flux {run['name']}"),
            ('table', [
                ('Preset', run['preset'] or 'none'),
                ('Levels', ', '.join(run['levels'])),
                ('Run time', f"{run['seconds']:.1f} s"),
                ('New columns', str(len(run['columns']))),
            ]),
            *([('p', _kept_text(run))] if run.get('kept') else []),
            *_summary_blocks(run['record']),
            ('p', 'Settings (FluxConfig after the preset, fields that differ from the default):'),
            ('code', run['config'].to_toml() if run['config'] is not None
             else '\n'.join(f"{k} = {format_setting(v)}"
                            for k, v in (run['record'].get('config') or {}).items())),
        ]
        if methods:
            blocks += [('p', 'Methods:'), ('p', methods),
                       ('p', 'References:'), ('refs', references(run['record']))]
        blocks += _decision_blocks(run['record'].get('decisions') or [])
        blocks += _budget_blocks(run['record'].get('budget') or {})
        blocks += [('image', i) for i in run.get('figures', []) if not _is_cumulative(i)]
        blocks += [('p', 'Columns:'), ('list', run['columns'])]
    return blocks


def _kept_text(run: dict) -> str:
    return ("Not run in this run: the results and the record of the earlier run."
            + (f" WARNING: They are out of date: "
               f"{run['record']['out_of_date']['reason']}."
               if run['record'].get('out_of_date') else ''))


def _is_cumulative(image: tuple) -> bool:
    """True for the figure of the cumulative sums, which is with the results."""
    return image[1].endswith('_cumulative.png')


def _summary_blocks(record: dict) -> list:
    """The short summary per level of one flux, as a table."""
    from diive.flux.postprocessingchain.summary import level_summary
    rows = [[level, text] for level, text in level_summary(record)]
    if not rows:
        return []
    note = (" * Incomplete year or missing records." if any(' *' in t for _, t in rows)
            else '')
    return [('p', f"Summary per level:{note}"), ('grid', (['Level', 'Summary'], rows))]


def _decision_blocks(decisions: list) -> list:
    """One table of the manual decisions, with the records each changed."""
    if not decisions:
        return []
    header = ['Variable', 'Period', 'Action', 'Records', 'Reason', 'Author', 'Decided']
    rows = [[d['variable'], f"{d['start']} to {d['end']}",
             d['action'] + (f" ({d['value']:g})" if 'value' in d else ''),
             '-' if d['n_records'] is None else str(d['n_records']),
             d['reason'], d.get('author', ''), d.get('decided', '')] for d in decisions]
    return [('p', 'Manual decisions from the decision log (records: records with data in the '
                  'period):'), ('grid', (header, rows))]


_MAX_CHANGES = 200


def _change_blocks(changes) -> list:
    """The changes since the previous run, as a list (at most ``_MAX_CHANGES``
    lines, the rest is in ``changes.txt``)."""
    if changes is None:
        return []
    from diive.flux.postprocessingchain.record import format_changes
    old_created, history, found, run_text = changes
    lines = format_changes(found).splitlines() if found else []
    blocks = [('h2', f"Changes since {run_text}"),
              ('p', f"Run of {old_created}, record kept as {history}. "
                    + (f"{len(found)} change(s)." if found else "No changes."))]
    if lines:
        more = len(lines) - _MAX_CHANGES
        blocks.append(('list', lines[:_MAX_CHANGES]
                       + ([f"... {more} more in changes.txt"] if more > 0 else [])))
    return blocks


_SOURCE_NAMES = {'ustar': 'u*', 'gapfilling': 'gap-filling', 'partitioning': 'partitioning',
                 'interaction': 'interaction'}


def _budget_blocks(budget: dict) -> list:
    """One table per variable: the main sum, median, range and the shares of
    the variance. With one member only the sum."""
    blocks = []

    def fmt(v):
        return '-' if v is None else f"{v:,.0f}"

    def share(v):
        return '-' if v is None else f"{v:.0%}"

    for var, b in budget.items():
        years = b['years']
        many = any(y['n'] > 1 for y in years.values())
        # A source with one level has no share, and one source has all of the variance
        varied = [s for s, v in b['levels'].items() if len(v) > 1]
        sources = [*varied, 'interaction'] if len(varied) > 1 else []
        main = (b.get('main_member') or {}).get('ustar')
        header = ['Year', f"{main or 'Median'} ({b['units']})",
                  *((['Median'] if main else []) + ['Range', 'Members'] if many else []),
                  *(f"{_SOURCE_NAMES[s]} share" for s in sources)]
        rows = []
        for year, y in years.items():
            cells = [fmt(y['main'])] if main else []
            if many or not main:
                cells.append(fmt(y['median']))
            if many:
                cells += [f"{fmt(y['min'])} to {fmt(y['max'])}", str(y['n'])]
            rows.append([year + ('' if y['complete'] else ' *'), *cells,
                         *(share(y['shares'].get(s)) for s in sources)])
        levels = '; '.join(
            f"{_SOURCE_NAMES[s]}: " + (', '.join(map(str, v)) if len(v) <= 6
                                       else f"{len(v)} scenarios, {v[0]} to {v[-1]}")
            for s, v in b['levels'].items())
        blocks += [('p', f"Annual {var} over the members ({levels})."
                         + (" The shares are fractions of the variance across the members."
                            if sources else '')
                         + " * Incomplete year or missing records."),
                   ('grid', (header, rows))]
    return blocks


def _md_cell(text: str) -> str:
    return str(text).replace('|', '\\|')


def _to_markdown(blocks: list) -> str:
    out = []
    for kind, content in blocks:
        if kind == 'h1':
            out.append(f"# {content}")
        elif kind == 'h2':
            out.append(f"## {content}")
        elif kind == 'h3':
            out.append(f"### {content}")
        elif kind == 'p':
            out.append(content)
        elif kind == 'table':
            out.append('\n'.join(['| | |', '|---|---|',
                                  *(f"| {_md_cell(k)} | {_md_cell(v)} |" for k, v in content)]))
        elif kind == 'list':
            out.append('\n'.join(f"- `{item}`" for item in content) or '- none')
        elif kind == 'refs':
            out.append('\n'.join(f"- {item}" for item in content))
        elif kind == 'code':
            out.append(f"```toml\n{content.rstrip()}\n```")
        elif kind == 'grid':
            header, rows = content
            out.append('\n'.join(['| ' + ' | '.join(map(_md_cell, header)) + ' |',
                                   '|' + '---|' * len(header),
                                   *('| ' + ' | '.join(map(_md_cell, r)) + ' |' for r in rows)]))
        elif kind == 'image':
            caption, path = content
            out.append(f"![{caption}]({path})\n\n*{caption}*")
    return '\n\n'.join(out) + '\n'


def _to_html(blocks: list, title: str, root: Path | None = None) -> str:
    """HTML page of the blocks. With ``root`` (the result folder), images are
    embedded as data URIs, so the page needs no other file. Without, they are linked."""
    e = html.escape
    body = []
    for kind, content in blocks:
        if kind in ('h1', 'h2', 'h3', 'p'):
            body.append(f"<{kind}>{e(content)}</{kind}>")
        elif kind == 'table':
            rows = ''.join(f"<tr><th>{e(str(k))}</th><td>{e(str(v))}</td></tr>"
                           for k, v in content)
            body.append(f"<table>{rows}</table>")
        elif kind == 'list':
            items = ''.join(f"<li><code>{e(str(i))}</code></li>" for i in content)
            body.append(f"<ul>{items or '<li>none</li>'}</ul>")
        elif kind == 'refs':
            body.append(f"<ul>{''.join(f'<li>{e(str(i))}</li>' for i in content)}</ul>")
        elif kind == 'code':
            body.append(f"<pre><code>{e(content)}</code></pre>")
        elif kind == 'grid':
            header, rows = content
            head = ''.join(f"<th>{e(str(h))}</th>" for h in header)
            cells = ''.join('<tr>' + ''.join(f"<td>{e(str(c))}</td>" for c in r) + '</tr>'
                            for r in rows)
            body.append(f"<table><tr>{head}</tr>{cells}</table>")
        elif kind == 'image':
            caption, path = content
            src = path
            if root is not None:
                src = ('data:image/png;base64,'
                       + base64.b64encode((Path(root) / path).read_bytes()).decode('ascii'))
            body.append(f"<figure><img src=\"{e(src)}\" alt=\"{e(caption)}\">"
                        f"<figcaption>{e(caption)}</figcaption></figure>")
    style = ("body{font-family:sans-serif;max-width:60rem;margin:2rem auto;color:#263238}"
             "th,td{text-align:left;padding-right:1.5rem;vertical-align:top}"
             "pre{background:#ECEFF1;padding:0.8rem;overflow-x:auto}"
             "figure{margin:1rem 0}img{max-width:100%}figcaption{font-size:0.9rem}")
    return ("<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            f"<title>diive fluxchain run: {e(title)}</title><style>{style}</style></head>"
            f"<body>\n{chr(10).join(body)}\n</body></html>\n")
