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

The keys of ``[init]`` are the optional arguments of ``init_flux_data``
(except ``roles``), the keys of a ``[flux.*]`` table are the ``FluxConfig``
fields (as written by ``FluxConfig.to_toml``) plus ``preset``. ``[roles]`` is
read with ``Roles.from_dict`` and passed to ``init_flux_data(roles=...)``:
``run_chain`` then fills the empty column fields of each flux from the roles.
Units are converted only where ``[roles]`` or ``[input.derived]`` declare it.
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
record of each flux (``record.json``, see ``record.py``) and the run report
with a summary per level (see ``summary.py``, also shown on the console), a
methods paragraph, references and the annual sums with their range
(``report.md``, ``report.html``). With ``figures=True`` (default) the report
shows the annual budget and the cumulative sums of each flux, saved as PNG
files in ``figures/``: ``report.md`` links them, ``report.html`` embeds them,
so the HTML file alone shows the run.

The chain of each flux is saved level by level in ``chain/<flux>/`` (one
folder per level and ``steps.json`` with the diive version, the input hash and
the settings per level, see ``stepwise.py``). Its start data are the input
columns in ``data.parquet``. A run with
``level='L3.2'`` (``diive fluxchain run CH-LAE.toml --level L3.2``) loads the saved
levels before L3.2 and runs from there. It stops if the saved results do not
fit the site file, the input or the diive version. A run with ``ask``
(``diive fluxchain run CH-LAE.toml --step``) asks after each level whether to continue,
to run the level again after a change of the site file, or to quit.

A run into a result folder of an earlier run compares the new records with
the old ones (``compare_records``): the changes go to ``changes.txt`` and to
the top of the report, and the old ``record.json`` is kept in ``history/``.
A run without ``level`` runs every level from the input files, so new input
files or changed settings give the same results as a run into a new folder.

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

import base64
import dataclasses
import html
import json
import os
import re
import shutil
import time
import tomllib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import pandas as pd

from diive.core.utils.console import info, rule, warn
from diive.flux.postprocessingchain.container import FluxConfig
from diive.flux.postprocessingchain.roles import Roles

#: Folder in the result folder for the records of earlier runs.
HISTORY_DIR = 'history'

#: Filetype name for diive parquet input (read with ``load_parquet_many``).
PARQUET = 'PARQUET'

_SITE_KEYS = ('id', 'lat', 'lon', 'utc_offset')
_INPUT_KEYS = ('files', 'filetype', 'derived', 'decisions')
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
    """
    config: FluxConfig
    preset: str | None = None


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

    def input_paths(self) -> list[Path]:
        """Files that match the ``files`` patterns, sorted. A pattern without a
        match raises ``FileNotFoundError``."""
        base = self.path.parent
        found = []
        for pattern in self.files:
            p = Path(pattern)
            matches = (sorted(Path(p.anchor).glob(str(p.relative_to(p.anchor))))
                       if p.is_absolute() else sorted(base.glob(pattern)))
            matches = [m for m in matches if m.is_file()]
            if not matches:
                raise FileNotFoundError(f"{self.path}: no file matches {pattern!r} "
                                        f"(relative to {base}).")
            found += [m for m in matches if m not in found]
        return found


def _check_keys(table: dict, allowed, where: str) -> None:
    unknown = sorted(set(table) - set(allowed))
    if unknown:
        raise ValueError(f"{where}: unknown key(s) {unknown}. Valid keys: {list(allowed)}.")


def _table(raw: dict, key: str, where: str) -> dict:
    value = raw.get(key, {})
    if not isinstance(value, dict):
        raise ValueError(f"{where}: [{key}] must be a table.")
    return value


def _site_value_problems(site: dict) -> list[str]:
    """Values in ``[site]`` that are empty or out of range (the ranges of
    ``potrad``)."""
    import math
    import numbers

    def number(v) -> bool:
        return isinstance(v, numbers.Real) and not isinstance(v, bool) and math.isfinite(v)

    problems = []
    if not (isinstance(site['id'], str) and site['id'].strip()):
        problems.append("[site] id: the site ID, for example \"CH-LAE\"")
    for key, low, high, text in (('lat', -90, 90, 'latitude in decimal degrees'),
                                 ('lon', -180, 180, 'longitude in decimal degrees')):
        v = site[key]
        if not (number(v) and low <= v <= high):
            problems.append(f"[site] {key} = {v!r}: {text}, {low} to {high}")
    v = site['utc_offset']
    if not (number(v) and float(v).is_integer() and -12 <= v <= 12):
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
            used = run['extras']['diive_run']['site_file']
        except (OSError, ValueError, KeyError, TypeError):
            used = None
        return (f"{folder} is a result folder. Give the site file (.toml)"
                + (f". The last run used {used}" if used else '.'))
    found = [p.name for p in site_files(folder)]
    return text + (f" In this folder: {', '.join(found)}" if found else '')


def read_site_file(path) -> SiteFile:
    """Read and check a site file. See the module docstring for the format.

    Args:
        path: Path of the TOML site file.

    Returns:
        A :class:`SiteFile`. Raises ``ValueError`` for a missing or unknown key.
    """
    from diive.configs.filetypes import get_filetypes
    from diive.flux.postprocessingchain.codegen import _config_from_dict, _init_defaults
    from diive.flux.postprocessingchain.presets import apply_preset, get_preset

    path = Path(path).resolve()
    if path.is_dir():
        raise ValueError(_folder_message(path))
    if not path.is_file():
        raise FileNotFoundError(f"Site file not found: {path}")
    with open(path, 'rb') as f:
        raw = tomllib.load(f)
    where = str(path)
    _check_keys(raw, _TOP_KEYS, where)
    # A file without the key is read as a fluxchain file
    workflow = raw.get('workflow', WORKFLOW)
    if workflow != WORKFLOW:
        raise ValueError(f"{where}: workflow = {workflow!r}. The flux post-processing chain "
                         f"(diive {WORKFLOW}) reads only files with workflow = \"{WORKFLOW}\".")

    site = _table(raw, 'site', where)
    _check_keys(site, _SITE_KEYS, f"{where} [site]")
    missing = [k for k in _SITE_KEYS if k not in site]
    if missing:
        raise ValueError(f"{where} [site]: missing key(s) {missing}.")
    problems = _site_value_problems(site)

    inp = _table(raw, 'input', where)
    _check_keys(inp, _INPUT_KEYS, f"{where} [input]")
    if 'files' not in inp or 'filetype' not in inp:
        raise ValueError(f"{where} [input]: needs 'files' and 'filetype'.")
    files = (inp['files'],) if isinstance(inp['files'], str) else tuple(inp['files'])
    if not files or not all(isinstance(f, str) and f.strip() for f in files):
        problems.append("[input] files: give at least one file name or glob pattern, "
                        "relative to the site file")
    if problems:
        raise ValueError(f"{where}: fill in or correct:\n"
                         + '\n'.join(f"  - {p}" for p in problems))
    filetypes = sorted(k for k, v in get_filetypes().items() if v.suffix == '.yml')
    if inp['filetype'] not in (*filetypes, PARQUET):
        raise ValueError(f"{where} [input]: unknown filetype {inp['filetype']!r}. "
                         f"Valid: {[PARQUET, *filetypes]}.")
    derived = {}
    for name, spec in _table(inp, 'derived', f"{where} [input]").items():
        w = f"{where} [input.derived] {name}"
        if not isinstance(spec, dict) or 'from' not in spec:
            raise ValueError(f"{w}: needs {{ from = \"<column>\", factor = ..., offset = ... }}.")
        _check_keys(spec, _DERIVED_KEYS, w)
        derived[name] = MappingProxyType({'from': spec['from'],
                                          'factor': float(spec.get('factor', 1.0)),
                                          'offset': float(spec.get('offset', 0.0))})

    decisions = None
    if 'decisions' in inp:
        decisions = (path.parent / inp['decisions']).resolve()
        if not decisions.is_file():
            raise ValueError(f"{where} [input]: decision file {inp['decisions']!r} not found "
                             f"(relative to {path.parent}).")

    init = _table(raw, 'init', where)
    _check_keys(init, [k for k in _init_defaults() if k not in ('roles', 'decisions', 'derived')],
                f"{where} [init]")
    roles = None
    if 'roles' in raw:
        try:
            roles = Roles.from_dict(_table(raw, 'roles', where))
        except ValueError as e:
            raise ValueError(f"{where} [roles]: {e}") from None

    output = _table(raw, 'output', where)
    _check_keys(output, _OUTPUT_KEYS, f"{where} [output]")
    save_models = output.get('save_models', True)
    if not isinstance(save_models, bool):
        raise ValueError(f"{where} [output]: save_models must be true or false.")

    fluxes = {}
    for name, table in _table(raw, 'flux', where).items():
        w = f"{where} [flux.{name}]"
        if not isinstance(table, dict):
            raise ValueError(f"{w}: must be a table.")
        table = dict(table)
        if 'fluxcol' in table:
            raise ValueError(f"{w}: the table name is the flux column, remove 'fluxcol'.")
        preset = table.pop('preset', None)
        if preset is not None:
            get_preset(preset)  # raises for an unknown name
        config = _config_from_dict({'fluxcol': name, **table}, FluxConfig, source=w)
        if preset is not None:
            # A key in the table wins over the preset, also with its default value
            config = apply_preset(config, preset, keep=table)
        fluxes[name] = FluxSpec(config=config, preset=preset)
    if not fluxes:
        raise ValueError(f"{where}: needs at least one [flux.<column>] table.")

    return SiteFile(path=path, site_id=str(site['id']), lat=float(site['lat']),
                    lon=float(site['lon']), utc_offset=int(site['utc_offset']),
                    files=files, filetype=inp['filetype'],
                    derived=MappingProxyType(derived), init=MappingProxyType(dict(init)),
                    fluxes=MappingProxyType(fluxes), roles=roles, decisions=decisions,
                    save_models=save_models)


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
    lines = old.decode('utf-8').splitlines()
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
    path.write_bytes(text.encode('utf-8'))
    try:
        site = read_site_file(path)
        if flux not in site.fluxes:
            raise ValueError(f"no [flux.{flux}] table after the change")
        from diive.flux.postprocessingchain.run_chain import CHAIN_LEVELS, _invalid_values
        bad = _invalid_values(site.fluxes[flux].config, len(CHAIN_LEVELS) - 1)
        if bad:
            raise ValueError('; '.join(bad))
    except (ValueError, KeyError, TypeError, tomllib.TOMLDecodeError) as err:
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
    lines = old.decode('utf-8').splitlines()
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
    path.write_bytes(text.encode('utf-8'))
    try:
        read_site_file(path)
    except (ValueError, KeyError, TypeError, tomllib.TOMLDecodeError) as err:
        path.write_bytes(old)
        raise ValueError(f"{where}: the change was not saved: {err}") from None
    return value


def load_site_input(site: SiteFile) -> tuple[pd.DataFrame, list[str]]:
    """Read the input files of ``site`` and add the derived columns.

    Columns that ``init_flux_data`` calculates itself (``SW_IN_POT``,
    ``DAYTIME``, ``NIGHTTIME``) are removed from the input.

    Returns:
        The data and the names of the removed columns.
    """
    return _load_input(site)[:2]


def _load_input(site: SiteFile) -> tuple[pd.DataFrame, list[str], list[str]]:
    """:func:`load_site_input` and the warnings of the file readers, for
    example about records without a readable timestamp."""
    from diive.flux.postprocessingchain.codegen import _RESERVED
    paths = site.input_paths()
    messages = []
    if site.filetype == PARQUET:
        from diive.core.io.files import load_parquet_many
        df = load_parquet_many([str(p) for p in paths], messages=messages)
    else:
        from diive.core.io.filereader import MultiDataFileReader
        reader = MultiDataFileReader(filepaths=[str(p) for p in paths], filetype=site.filetype)
        df, messages = reader.data_df, reader.messages_
    for name, spec in site.derived.items():
        if name in df.columns:
            raise ValueError(f"{site.path} [input.derived]: column {name!r} is already "
                             f"in the input data. Use another name.")
        if spec['from'] not in df.columns:
            raise KeyError(f"{site.path} [input.derived] {name}: column "
                           f"{spec['from']!r} is not in the input data.")
        df[name] = df[spec['from']] * spec['factor'] + spec['offset']
    removed = [c for c in _RESERVED if c in df.columns]
    return df.drop(columns=removed), removed, messages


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
                       f"measured radiation ({swin}). Check lat, lon and utc_offset in [site].")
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


def run_site(site, fluxes=None, outdir=None, until: str | None = None,
             figures: bool = True, level: str | None = None, ask=None) -> Path:
    """Run the chain for the fluxes of a site file and write the result folder.

    The levels run one at a time (``run_chain_level``), with the same results
    as one call of ``run_chain``. After each level the result is saved in
    ``chain/<flux>/`` of the result folder (see
    :mod:`~diive.flux.postprocessingchain.stepwise`), so a later run can
    continue from it with ``level``.

    Args:
        site: Path of the site file, or a :class:`SiteFile`.
        fluxes: Names of the ``[flux.*]`` tables to run. ``None`` (default)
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
        level: First level to run. ``None`` (default): ``'L2'``, from the
            input files. A later level loads the saved levels before it from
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
            answers ask again. ``None`` (default): no questions.

    Returns:
        The result folder.
    """
    from rich.markup import escape
    from diive.core.utils import console as _console
    from diive.flux.postprocessingchain.run_chain import CHAIN_LEVELS
    from diive.flux.postprocessingchain.stepwise import (
        LevelNotInSettingsError,
        mark_unfinished,
        open_flux,
        run_command,
    )

    if not isinstance(site, SiteFile):
        site = read_site_file(site)
    names = list(site.fluxes) if fluxes is None else list(fluxes)
    unknown = [n for n in names if n not in site.fluxes]
    if unknown:
        raise ValueError(f"{site.path}: no [flux.*] table for {unknown}. "
                         f"Available: {list(site.fluxes)}.")
    for name, value in (('level', level), ('until', until)):
        if value is not None and value not in CHAIN_LEVELS:
            raise ValueError(f"{name} must be one of {CHAIN_LEVELS} or None, got {value!r}.")
    first = level or 'L2'
    if until is not None and CHAIN_LEVELS.index(until) < CHAIN_LEVELS.index(first):
        raise ValueError(f"The last level ({until}) is before the first level ({first}).")
    stop = until if (until or ask or level is None) else level
    _check_outdir(site, outdir)
    outdir = Path(outdir) if outdir is not None else result_folder(site.path)

    started = datetime.now()
    tic = time.time()
    rule(f"diive fluxchain run: {site.site_id}")
    df, removed = load_site_input(site)
    info(f"Input: {len(site.input_paths())} file(s), {len(df)} records, "
         f"{len(df.columns)} columns")
    # Check every flux before anything runs or is written.
    runs, skipped = {}, {}
    for name in names:
        try:
            runs[name] = open_flux(site, name, df, outdir, first=first, stop=stop)
        except LevelNotInSettingsError as err:
            skipped[name] = err  # for example L4.2 of an energy flux
        except ValueError as err:
            hinted = _preset_hint(str(err), site.fluxes[name])
            if hinted == str(err):
                raise
            raise ValueError(hinted) from None
    if not runs:
        raise next(iter(skipped.values()))
    if skipped:
        info(f"{', '.join(skipped)}: the settings do not run {first}. The saved levels stay "
             f"as they are.")
        names = list(runs)
    for text in _location_warnings(site, df, next(iter(runs.values())).data):
        warn(escape(text))  # keep [site] as text
    if level not in (None, 'L2'):
        info(f"Loaded the saved levels before {level} from {outdir / 'chain'}")
    _warn_removed_levels(runs, outdir, first, step=ask is not None)
    # With --flux the other fluxes of the folder stay. A full run follows the site file.
    kept = _kept_fluxes(outdir, names) if fluxes is not None or skipped else {}
    if fluxes is None:
        kept = {name: v for name, v in kept.items() if name in skipped}
    if kept:
        info(f"Kept from the earlier run (not run now): {', '.join(kept)}")

    out = _Output(outdir=outdir, names=names, started=started, tic=tic, figures=figures,
                  kept=kept)
    seen = _site_bytes(site)
    pos, last = CHAIN_LEVELS.index(first), CHAIN_LEVELS.index(stop or CHAIN_LEVELS[-1])
    ran_last = None
    while pos <= last:
        lv = CHAIN_LEVELS[pos]
        todo = [r for r in runs.values() if lv in r.levels]
        if not todo:
            pos += 1
            continue
        command = run_command(site, outdir, fluxes)
        if lv != 'L2':
            command += f" --level {lv}" + (f" --until {until or CHAIN_LEVELS[-1]}"
                                           if until or ask is None else '')
        command += ' --step' if ask else ''
        for r in todo:
            state = {'started': started.isoformat(sep=' ', timespec='minutes'), 'fluxes': names,
                     'level': lv, 'flux': r.name, 'command': command}
            mark_unfinished(outdir, **state)
            try:
                r.run_level(lv)
            except Exception as err:
                mark_unfinished(outdir, **state, error=str(err) or type(err).__name__)
                err.add_note(f"The saved levels before {lv} stay. Correct the problem, then "
                             f"continue with:\n    {command}")
                raise
        ran_last = lv
        if ask is None:
            pos += 1
            continue
        out.write(site, df, removed, runs, until=_stopped(runs, lv))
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
                _console.console.print(
                    f"  > Stopped after {lv}. Continue with:\n    "
                    f"{run_command(site, outdir, fluxes)} --level {following[0]}"
                    + (f" --until {until}" if until else '') + " --step",
                    markup=False, highlight=False, soft_wrap=True)
            break
        if answer == 'c':
            pos += 1
    if ask is None:
        report_until = until if level is None else ran_last
        out.write(site, df, removed, runs, until=report_until)
        from diive.flux.postprocessingchain.summary import format_summary
        _console.console.print(format_summary(out.records), markup=False, highlight=False,
                               soft_wrap=True)
    info(f"Results: {outdir}")
    return outdir


#: Files in the result folder that a run replaces.
_RESULT_FILES = ('data.parquet', 'project.json', '__diive__', 'site.toml', 'decisions.toml',
                 'record.json', 'changes.txt', 'report.md', 'report.html')


def _check_outdir(site: SiteFile, outdir) -> None:
    """Stop before anything is read or written if the run would replace files
    that are not from an earlier run, or cannot replace the files of it.

    Args:
        site: The site file.
        outdir: Result folder that the user gave, None for the default one.
    """
    from diive.flux.postprocessingchain.stepwise import CHAIN_DIR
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
                 or not set(names) - {CHAIN_DIR, 'unfinished.json'})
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


def _warn_removed_levels(runs: dict, outdir: Path, first: str, step: bool = False) -> None:
    """Warn about the saved levels that the run removes and does not make
    again: the levels from ``first`` on that the run does not reach. With
    ``step`` the user can stop after each level, so it can be all levels after
    ``first``."""
    from diive.flux.postprocessingchain.levelstore import saved_levels
    from diive.flux.postprocessingchain.run_chain import CHAIN_LEVELS
    for name, run in runs.items():
        saved = [lv for lv in saved_levels(run.folder)
                 if CHAIN_LEVELS.index(lv) >= CHAIN_LEVELS.index(first)]
        gone = [lv for lv in saved if lv not in run.levels]
        if step and saved[1:]:
            warn(f"{name}: {outdir} has saved results of {', '.join(saved)}. They are replaced "
                 f"when {first} is finished, and the later levels must run again. To keep them, "
                 f"use another result folder (--out).")
        elif gone:
            warn(f"{name}: this run removes the saved level(s) {', '.join(gone)} from "
                 f"{outdir}. It does not run them (see --until).")


def _kept_fluxes(outdir: Path, names: list) -> dict:
    """The fluxes of an earlier run in ``outdir`` that this run does not run:
    ``{name: (data, record)}`` with their saved levels and their record. They
    stay in the result folder."""
    from diive.flux.postprocessingchain.levelstore import load_levels, saved_levels
    from diive.flux.postprocessingchain.stepwise import chain_folder
    kept = {}
    for name, record in _previous_records(outdir).items():
        folder = chain_folder(outdir, name)
        if name in names or not saved_levels(folder):
            continue
        try:
            kept[name] = (load_levels(folder, verbose=0), record)
        except (ValueError, FileNotFoundError) as err:
            warn(f"{name}: the saved levels of the earlier run cannot be read ({err}). "
                 f"The flux is not in the new result.")
    return kept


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
    from diive.core.utils import console as _console
    from diive.flux.postprocessingchain.summary import level_summary
    lines = [f"Summary of {level}:"]
    for flux, record in records.items():
        lines += [f"  {flux}: {text}" for lv, text in level_summary(record) if lv == level]
    _console.console.print('\n'.join(lines), markup=False, highlight=False, soft_wrap=True)


def _reread(site: SiteFile, runs: dict, level: str, stop: str | None, rerun: bool = True):
    """Read the site file again before ``level`` runs (again) and check it.

    Returns:
        ``(site, df, removed)`` if every flux can run ``level``, else None
        after the problem is shown on the console. Nothing changes then.
    """
    from rich.markup import escape
    from diive.core.utils.console import error
    from diive.flux.postprocessingchain.stepwise import apply_reopen, reopen_flux
    try:
        new_site = read_site_file(site.path)
        df, removed = load_site_input(new_site)
        updates = {name: reopen_flux(run, new_site, df, level, stop=stop,
                                     rerun=rerun and level in run.levels)
                   for name, run in runs.items()}
    except (ValueError, KeyError, FileNotFoundError) as err:
        error(escape(str(err.args[0] if isinstance(err, KeyError) and err.args else err)))
        info("Correct the site file and answer again, or answer q.")
        return None
    for name, run in runs.items():
        apply_reopen(run, updates[name])
    info(f"Site file read again: {level} runs " + ("again." if rerun else "with the new settings."))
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
    records: dict = dataclasses.field(default_factory=dict)
    _previous: tuple | None = None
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
                self._previous = (previous, old_created, history)
        _write_results(site, self.outdir, df, removed, runs, self.started,
                       time.time() - self.tic, until, self.figures, self._previous, self.records,
                       kept=self.kept)
        from diive.flux.postprocessingchain.stepwise import clear_unfinished
        clear_unfinished(self.outdir, self.names)


def _write_results(site: SiteFile, outdir: Path, df: pd.DataFrame, removed: list, runs: dict,
                   started: datetime, seconds: float, until: str | None, figures: bool,
                   previous: tuple | None, records: dict, kept: dict | None = None) -> None:
    """Write the project, the records, the change report and the report.
    ``records`` gets the record of each flux. ``kept`` (``{name: (data,
    record)}``) are fluxes of the earlier run that did not run now: their
    saved data and record are written again as they are."""
    from diive.core.io.project import DiiveProject, save_project
    from diive.flux.postprocessingchain.record import run_record
    from diive.flux.postprocessingchain.roles import config_with_roles
    from diive.flux.postprocessingchain.stepwise import write_table

    combined = None
    blocks_runs = []
    for name, run in runs.items():
        data, spec = run.data, run.spec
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
                                                 inputs=site.input_paths())})
    for name, (data, record) in (kept or {}).items():
        if combined is None:
            combined = data.full_df.copy()
        new = [c for c in data.fpc_df.columns if c not in combined.columns]
        combined = pd.concat([combined, data.fpc_df[new]], axis=1)
        blocks_runs.append({'name': name, 'preset': record.get('preset'), 'config': None,
                            'levels': list(data.level_ids), 'columns': new, 'seconds': 0.0,
                            'figures': _saved_figures(outdir, name), 'record': record,
                            'kept': True})
    order = list(site.fluxes)
    blocks_runs.sort(key=lambda b: order.index(b['name']) if b['name'] in order else len(order))
    extras = {
        'site': {'name': site.site_id, 'latitude': site.lat, 'longitude': site.lon,
                 'utc_offset': site.utc_offset, 'configured': True},
        'diive_run': {'site_file': str(site.path),
                      'fluxes': [b['name'] for b in blocks_runs], 'until': until,
                      'started': started.isoformat(timespec='seconds'),
                      'report': 'report.md', 'record': 'record.json'},
    }
    records.clear()
    records.update({run['name']: run['record'] for run in blocks_runs})
    changes = None
    if previous is not None:
        from diive.flux.postprocessingchain.record import compare_records
        old, old_created, history = previous
        changes = (old_created, history, compare_records(old, records))
        extras['diive_run']['previous_record'] = history
    project = DiiveProject(name=site.site_id, data=combined, extras=extras)
    write_table(outdir, lambda: save_project(outdir, project),
                {**{name: run.data.full_df for name, run in runs.items()},
                 **{name: data.full_df for name, (data, _) in (kept or {}).items()}})
    shutil.copyfile(site.path, outdir / 'site.toml')
    if site.decisions is not None:
        shutil.copyfile(site.decisions, outdir / 'decisions.toml')
    (outdir / 'record.json').write_text(json.dumps(records, indent=2, ensure_ascii=False) + '\n',
                                        encoding='utf-8')
    if changes is not None:
        from diive.flux.postprocessingchain.record import format_changes
        old_created, history, found = changes
        (outdir / 'changes.txt').write_text(
            f"Changes since the previous run ({old_created}, {history}):\n"
            f"{format_changes(found)}\n", encoding='utf-8')
        info(f"{len(found)} change(s) since the previous run of {old_created} (changes.txt)")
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

    @property
    def ok(self) -> bool:
        """True if no problem would stop the run."""
        return not self.problems and not any(f.problems for f in self.fluxes.values())

    def text(self) -> str:
        s = self.site
        lines = [f"Site {s.site_id}: lat {s.lat}, lon {s.lon}, UTC offset {s.utc_offset:+d} h",
                 f"Site file: {s.path}", "Input:"]
        for pattern, found in self.files:
            lines.append(f"  {pattern}: {len(found)} file(s)" if found
                         else f"  {pattern}: NO FILE FOUND")
        if self.records:
            lines.append(f"  {self.records} records, {self.period[0]} to {self.period[1]}, "
                         f"{self.columns} columns")
            lines.append(f"  Time resolution: {self.resolution or 'not detected'}")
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


_VARIANT_NAMES = {'partition_nighttime_oneflux': 'nighttime ONEFlux',
                  'partition_nighttime_reddyproc': 'nighttime REddyProc',
                  'partition_nighttime_diive': 'nighttime diive',
                  'partition_daytime_oneflux': 'daytime ONEFlux',
                  'partition_daytime_reddyproc': 'daytime REddyProc',
                  'partition_daytime_diive': 'daytime diive'}


def _steps(prep: dict, data) -> list:
    from diive.flux.lowres.storage_correction import STORAGE_LIMITS, screens_storage_by_default
    from diive.flux.postprocessingchain.levels.level32 import FLUXIT_FLUX_LIMITS
    c = prep['config']
    steps = []
    for level in prep['levels']:
        if level == 'L2':
            tests = [t for t, v in prep['level2'].items() if v.get('apply', True)]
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
            if c.ustar_detection_mode == 'bootstrap':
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


# Driver fields of FluxConfig and their kind of quantity (see roles.py), per feature.
_DRIVER_FIELDS = {
    'mds': (('mds_swin', 'sw_in'), ('mds_ta', 'ta'), ('mds_vpd', 'vpd')),
    'ustar': (('ustar_bootstrap_ta_col', 'ta'), ('ustar_bootstrap_swin_col', 'sw_in')),
    'partitioning': (('partition_ta', 'ta'), ('partition_sw_in', 'sw_in'),
                     ('partition_ta_f', 'ta'), ('partition_sw_in_f', 'sw_in'),
                     ('partition_vpd_f', 'vpd')),
}


def _unit_notes(prep: dict, roles: tuple) -> tuple:
    """A note that lists the driver columns not declared in ``[roles]``, with
    the unit the chain reads them in. The unit is not checked, only stated."""
    from diive.flux.postprocessingchain.roles import CHAIN_UNITS
    c = prep['config']
    declared = {m.column for m in roles} | {m.chain_column for m in roles}
    active = []
    if c.gapfill_mds:
        active += _DRIVER_FIELDS['mds']
    if 'L3.3' in prep['levels'] and c.ustar_detection_mode == 'bootstrap':
        active += _DRIVER_FIELDS['ustar']
    if prep['partitioning']:
        active += _DRIVER_FIELDS['partitioning']
    found = {}
    for fld, kind in active:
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
    from diive.flux.postprocessingchain.presets import preset_fields
    own = [f"{name} = {format_setting(getattr(spec.config, name)) or 'none'} "
           f"(preset: {format_setting(value) or 'none'})"
           for name, value in preset_fields(spec.preset, spec.config.fluxcol).items()
           if getattr(spec.config, name) != value]
    if not own:
        return ()
    return (f"the site file sets, instead of the preset: {', '.join(own)}",)


#: Valid nighttime records per year that the ONEFlux change point detection needs.
_USTAR_MIN_NIGHT = 4000


def _ustar_notes(prep: dict, data) -> tuple:
    """A note for each year with few nighttime records of the flux when the
    chain detects the u* thresholds. The detection can then fail."""
    c = prep['config']
    if 'L3.3' not in prep['levels'] or c.ustar_detection_mode != 'bootstrap':
        return ()
    night = data.full_df.get(data.meta.night_col)
    if night is None:
        return ()
    flux = data.full_df[data.meta.fluxcol]
    counts = (flux.notna() & (night == 1)).groupby(flux.index.year).sum()
    few = {int(y): int(n) for y, n in counts.items() if n < _USTAR_MIN_NIGHT}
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


def _short_columns(message: str, n_columns: int) -> str:
    """The message without the list of all input columns."""
    head, sep, _ = message.partition('Available columns:')
    return f"{head.rstrip()} (the input has {n_columns} columns)" if sep else message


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
    from diive.flux.postprocessingchain.levels import init_flux_data
    from diive.flux.postprocessingchain.run_chain import prepare_chain
    from diive.flux.postprocessingchain.stepwise import data_problems

    if not isinstance(site, SiteFile):
        site = read_site_file(site)
    names = list(site.fluxes) if fluxes is None else list(fluxes)
    problems = [f"no [flux.*] table for {n!r}" for n in names if n not in site.fluxes]
    names = [n for n in names if n in site.fluxes]

    files = []
    for pattern in site.files:
        try:
            found = tuple(dataclasses.replace(site, files=(pattern,)).input_paths())
        except FileNotFoundError:
            found = ()
            problems.append(f"no file matches {pattern!r}")
        files.append((pattern, found))

    df, found_warnings = None, []
    if not problems or all(found for _, found in files):
        try:
            df, _, found_warnings = _load_input(site)
        except (ValueError, KeyError, FileNotFoundError) as err:
            problems.append(str(err))

    plans, roles, decisions, role_values = {}, (), (), {}
    located = False
    for name in names:
        spec = site.fluxes[name]
        steps, levels, flux_problems, notes = (), (), [], ()
        if df is not None:
            try:
                data = init_flux_data(df=df, fluxcol=name, site_lat=site.lat,
                                      site_lon=site.lon, utc_offset=site.utc_offset,
                                      roles=site.roles, decisions=site.decisions,
                                      derived=site.derived, **site.init)
                roles, decisions = data.meta.roles, data.meta.decisions
                if not located:  # the same for each flux
                    located = True
                    role_values = _role_values(data)
                    found_warnings = found_warnings + _location_warnings(site, df, data)
                prep = prepare_chain(data, spec.config, until=until)
                flux_problems += data_problems(data, prep, spec.config)
                levels, steps = tuple(prep['levels']), tuple(_steps(prep, data))
                notes = (_preset_notes(spec) + _unit_notes(prep, data.meta.roles)
                         + _ustar_notes(prep, data))
            except (ValueError, KeyError) as err:
                flux_problems.append(_preset_hint(_short_columns(
                    str(err.args[0] if isinstance(err, KeyError) else err), len(df.columns)),
                    spec))
        plans[name] = FluxPlan(name=name, preset=spec.preset, levels=levels, steps=steps,
                               problems=tuple(flux_problems), notes=notes)
    idx = df.index if df is not None else None
    return SitePlan(site=site, files=tuple(files),
                    records=0 if idx is None else len(idx),
                    period=() if idx is None or not len(idx) else (idx.min(), idx.max()),
                    columns=0 if df is None else len(df.columns), roles=roles,
                    decisions=decisions, fluxes=MappingProxyType(plans),
                    problems=tuple(problems), resolution=_resolution(idx),
                    warnings=tuple(found_warnings), role_values=MappingProxyType(role_values))


# ------------------------------------------------------------------ report
# A report is a list of blocks, rendered once as Markdown and once as HTML:
# ('h1'|'h2'|'p', text), ('table', [(key, value), ...]), ('list', [item, ...]),
# ('code', text), ('refs', [text, ...]), ('grid', (header, rows)) for a table with a header,
# ('image', (caption, path)) with the path relative to the result folder.

FIGURES_DIR = 'figures'


def _flux_figures(data, name: str, outdir: Path) -> list:
    """Save the figures of one flux as PNG files in ``outdir/figures`` and
    return ``[(caption, relative path), ...]``: the annual budget of each
    variable and the cumulative sums of the gap-filled fluxes. Empty before
    Level 4.1. A figure that fails gives a warning, so the run results are
    still saved."""
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure
    from diive.flux.postprocessingchain.budget import annual_units, chain_budgets
    from diive.flux.postprocessingchain.reports import plot_gapfilled_cumulative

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
            fig = Figure(figsize=(9, 3.2), layout='constrained')
            budget.plot(ax=fig.add_subplot(), showplot=False)
            save(fig, f"budget_{var}", f"Annual {var}: range over all members and per source.")
        gain, units = annual_units(data) or (1, '')
        fig = plot_gapfilled_cumulative(data, gain=gain, units=units, showplot=False)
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


def _saved_figures(outdir: Path, name: str) -> list:
    """``[(caption, relative path), ...]`` of the figures of ``name`` that an
    earlier run saved in ``outdir/figures``."""
    prefix = f"{_file_stem(name)}_"
    folder = outdir / FIGURES_DIR
    if not folder.is_dir():
        return []
    return [(p.stem[len(prefix):].replace('_', ' '), f"{FIGURES_DIR}/{p.name}")
            for p in sorted(folder.glob(f"{prefix}*.png"))]


def _report_blocks(site: SiteFile, df: pd.DataFrame, removed: list, runs: list,
                   started: datetime, seconds: float, until: str | None = None,
                   changes: tuple | None = None) -> list:
    from diive import __version__
    idx = df.index
    blocks = [
        ('h1', f"diive fluxchain run: {site.site_id}"),
        ('table', [
            ('Site', f"{site.site_id}, lat {site.lat}, lon {site.lon}, "
                     f"UTC offset {site.utc_offset:+d} h"),
            ('diive version', __version__),
            ('Started', started.isoformat(sep=' ', timespec='seconds')),
            ('Run time', f"{seconds:.1f} s"),
            ('Site file', str(site.path)),
            *([('Stopped after', until)] if until else []),
        ]),
        *_change_blocks(changes),
        ('h2', 'Input'),
        ('table', [
            ('Filetype', site.filetype),
            ('Records', f"{len(df)}, {idx.min()} to {idx.max()}" if len(df) else '0'),
            ('Time resolution', str(getattr(idx, 'freqstr', None) or 'not detected')),
            ('Columns', str(len(df.columns))),
        ]),
        ('p', 'Files:'),
        ('list', [str(p) for p in site.input_paths()]),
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
            *([('p', 'Not run in this run: the results and the record of the earlier run.')]
              if run.get('kept') else []),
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
        blocks += [('image', image) for image in run.get('figures', [])]
        blocks += [('p', 'Columns:'), ('list', run['columns'])]
    return blocks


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
    old_created, history, found = changes
    lines = format_changes(found).splitlines() if found else []
    blocks = [('h2', 'Changes since the previous run'),
              ('p', f"Previous run: {old_created}, record kept as {history}. "
                    + (f"{len(found)} change(s)." if found else "No changes."))]
    if lines:
        more = len(lines) - _MAX_CHANGES
        blocks.append(('list', lines[:_MAX_CHANGES]
                       + ([f"... {more} more in changes.txt"] if more > 0 else [])))
    return blocks


_SOURCE_NAMES = {'ustar': 'u*', 'gapfilling': 'gap-filling', 'partitioning': 'partitioning',
                 'interaction': 'interaction'}


def _budget_blocks(budget: dict) -> list:
    """One table per variable: median, range and the shares of the variance."""
    blocks = []

    def fmt(v):
        return '-' if v is None else f"{v:,.0f}"

    def share(v):
        return '-' if v is None else f"{v:.0%}"

    for var, b in budget.items():
        sources = list(b['levels']) + ['interaction']
        header = ['Year', f"Median ({b['units']})", 'Range', 'Members',
                  *(f"{_SOURCE_NAMES[s]} share" for s in sources)]
        rows = []
        for year, y in b['years'].items():
            rows.append([year + ('' if y['complete'] else ' *'), fmt(y['median']),
                         f"{fmt(y['min'])} to {fmt(y['max'])}", str(y['n']),
                         *(share(y['shares'].get(s)) for s in sources)])
        levels = '; '.join(
            f"{_SOURCE_NAMES[s]}: " + (', '.join(map(str, v)) if len(v) <= 6
                                       else f"{len(v)} scenarios, {v[0]} to {v[-1]}")
            for s, v in b['levels'].items())
        blocks += [('p', f"Annual {var} over the members ({levels}). The shares are "
                         f"fractions of the variance across the members. "
                         f"* Incomplete year or missing records."),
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
        if kind in ('h1', 'h2', 'p'):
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
             "th{text-align:left;padding-right:1.5rem;vertical-align:top}"
             "pre{background:#ECEFF1;padding:0.8rem;overflow-x:auto}"
             "figure{margin:1rem 0}img{max-width:100%}figcaption{font-size:0.9rem}")
    return ("<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            f"<title>diive fluxchain run: {e(title)}</title><style>{style}</style></head>"
            f"<body>\n{chr(10).join(body)}\n</body></html>\n")
