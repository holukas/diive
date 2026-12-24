"""
POSTPROCESSINGCHAIN.SITEEDIT: EDIT AND CHECK A SITE FILE
========================================================

Functions to set up a site file step by step, for the site setup of the run
viewer (``diive fluxchain view``). They do the work of ``diive fluxchain
setup`` and ``diive fluxchain check`` for a form: change single values, read
the input columns, match the roles, list the settings of a flux and connect
each check problem to the value it belongs to.

Part of the diive library: https://github.com/holukas/diive

The edit functions work on the text of the site file, not on the file. Only
the lines of the changed keys change, so the comments and the order of the
other lines stay (as in :func:`~diive.flux.postprocessingchain.site.set_flux_settings`).
A value can span more than one line, and a comment at the end of its line
stays. :func:`save_site_text` writes the text to the file.

- :func:`set_values` sets or removes keys of one table (``'site'``,
  ``'input'``, ``'init'``, ``'roles'`` or ``'flux.<name>'``).
- :func:`add_flux` and :func:`remove_flux` add and remove a ``[flux.*]`` table.
- :func:`read_input` reads the input files and gives their columns.
- :func:`role_rows` and :func:`role_value` show and write the ``[roles]`` table.
- :func:`flux_rows` lists the ``FluxConfig`` fields of a flux by level, with
  the value in the site file, the preset value and the default value.
- :func:`settings_text` gives these settings as text, for ``diive fluxchain
  settings``.
- :func:`check_setup` runs the checks of ``diive fluxchain check`` on the
  text and gives each problem with the key it belongs to
  (:class:`SetupProblem`).
- :func:`setup_target` tells whether a path opens as a result folder or in
  the site setup.

Example::

    from diive.flux.postprocessingchain import siteedit
    from diive.flux.postprocessingchain.sitetemplate import write_site_template

    path = write_site_template('CH-AWS', site_id='CH-AWS')[0]
    text = path.read_text(encoding='utf-8')
    text = siteedit.set_values(text, 'site', {'lat': 46.583, 'lon': 9.791, 'utc_offset': 1})
    text = siteedit.set_values(text, 'input', {'files': ['data/*.csv']})
    check = siteedit.check_setup(path, text)
    for problem in check.problems:
        print(problem.key, problem.text)
    siteedit.save_site_text(path, text)
"""
from __future__ import annotations

import ast
import dataclasses
import inspect
import math
import os
import re
import tempfile
import textwrap
import tomllib
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from diive.core.io.tomlfile import TomlError, decode_toml, encode_toml, parse_toml

#: Roles shown in the site setup: the drivers, measured and gap-filled.
SETUP_ROLES = ('ustar', 'ta', 'ta_f', 'sw_in', 'sw_in_f', 'vpd', 'vpd_f')

#: Tables before the ``[flux.*]`` tables, in the order of the template.
_FRONT_TABLES = ('site', 'input', 'init', 'roles')

_HEADER = re.compile(r'\s*\[\s*([^\]\[]+?)\s*\]\s*(#.*)?$')
_BARE_KEY = re.compile(r'^[A-Za-z0-9_-]+$')


# ------------------------------------------------------------------ edit text

def _table_name(line: str) -> str | None:
    """Name of the table that ``line`` opens (``'flux.FC'``), None if it is
    not a table header. Quoted parts lose their quotes."""
    if line.lstrip().startswith('[['):
        return '[['  # an array of tables: ends a table, has no name here
    m = _HEADER.match(line)
    if m is None:
        return None
    parts = re.findall(r'"([^"]*)"|([^.\s"]+)', m.group(1))
    return '.'.join(a or b for a, b in parts)


def _key(name: str) -> str:
    return name if _BARE_KEY.match(name) else '"' + name.replace('"', '\\"') + '"'


def _header(table: str) -> str:
    return '[' + '.'.join(_key(p) for p in _split_table(table)) + ']'


def _split_table(table: str) -> list[str]:
    head, _, rest = table.partition('.')
    return [head, rest] if head == 'flux' and rest else table.split('.')


def _find_table(lines: list[str], table: str) -> tuple[int | None, int]:
    """Line of the ``[table]`` header (None if there is none) and the line
    after its last line (the next header or the end)."""
    start = next((i for i, line in enumerate(lines) if _table_name(line) == table), None)
    if start is None:
        return None, len(lines)
    end = next((i for i in range(start + 1, len(lines)) if _table_name(lines[i])), len(lines))
    return start, end


def _value_lines(lines: list[str], i: int, end: int) -> tuple[int, str]:
    """End line (exclusive) of the value of ``key`` that starts on line ``i``,
    and the comment at the end of its last line (``''`` if none)."""
    for j in range(i + 1, end + 1):
        chunk = '\n'.join(lines[i:j])
        try:
            tomllib.loads(chunk)
        except tomllib.TOMLDecodeError:
            continue
        last = lines[j - 1]
        comment = ''
        for pos in [m.start() for m in re.finditer('#', last)]:
            try:
                tomllib.loads('\n'.join(lines[i:j - 1] + [last[:pos]]))
            except tomllib.TOMLDecodeError:
                continue
            comment = last[pos:]
            break
        return j, comment
    return i + 1, ''


def _format(value) -> str:
    from diive.flux.postprocessingchain.site import format_setting
    return format_setting(value)


def set_values(text: str, table: str, values: Mapping) -> str:
    """Set or remove keys of one table of a site file text.

    A key in the table gets the new value in place of the old one (also a
    value on more than one line), with the comment at the end of its line. A
    new key goes after the last key of the table. ``None`` removes the key. A
    missing table is added: ``site``, ``input``, ``init`` and ``roles`` before
    the first ``[flux.*]`` table, other tables at the end.

    Args:
        text: Text of the site file.
        table: ``'site'``, ``'input'``, ``'init'``, ``'roles'`` or
            ``'flux.<name>'``. Also a sub-table, for example ``'input.derived'``.
        values: ``{key: value}``. Lists and dicts are written as TOML arrays
            and inline tables.

    Returns:
        The new text. The text must read as TOML after the change.

    Raises:
        ValueError: The key is defined as a table of its own
            (``[flux.FC.key]``), or the new text is not valid TOML.
    """
    lines = text.splitlines()
    for key, value in values.items():
        start, end = _find_table(lines, table)
        if any(_table_name(line) in (f"{table}.{key}",) for line in lines):
            raise ValueError(f"[{table}] {key} is a table in the site file. Change it there.")
        new = None if value is None else f"{_key(key)} = {_format(value)}"
        if start is None:
            if new is None:
                continue
            block = ([] if not lines or not lines[-1].strip() else ['']) + [_header(table), new]
            first_flux = next((i for i, line in enumerate(lines)
                               if (_table_name(line) or '').startswith('flux.')), None)
            if table.split('.')[0] in _FRONT_TABLES and first_flux is not None:
                at = first_flux
                # Keep the comment lines just above the flux header with the flux table
                while at > 0 and lines[at - 1].lstrip().startswith('#'):
                    at -= 1
                lines[at:at] = block[1:] + ['']
            else:
                lines += block
            continue
        found = [i for i in range(start + 1, end)
                 if re.match(rf'\s*{re.escape(_key(key))}\s*=', lines[i])]
        if found:
            i = found[0]
            stop, comment = _value_lines(lines, i, end)
            if comment.startswith('# MISSING'):  # of a site file from setup --data
                comment = ''
            indent = lines[i][:len(lines[i]) - len(lines[i].lstrip())]
            lines[i:stop] = [] if new is None else [
                indent + new + (f"  {comment}" if comment else '')]
        elif new is not None:
            last = max((i for i in range(start, end)
                        if lines[i].strip() and not lines[i].lstrip().startswith('#')),
                       default=start)
            lines.insert(last + 1, new)
    out = '\n'.join(lines) + ('\n' if text.endswith('\n') or not text else '')
    try:
        tomllib.loads(out)
    except tomllib.TOMLDecodeError as err:
        raise ValueError(f"[{table}]: the change gives a file that is not valid TOML "
                         f"({err}).") from None
    return out


def set_source(text: str, number: int, values: Mapping) -> str:
    """Set or remove keys of one ``[[input.source]]`` table, as :func:`set_values`.

    Args:
        text: Text of the site file.
        number: Position of the table, 0 for the first one.
        values: ``{key: value}``. ``None`` removes the key.

    Raises:
        ValueError: There is no such table, or the new text is not valid TOML.
    """
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines)
              if re.match(r'\s*\[\[\s*input\s*\.\s*source\s*\]\]', line)]
    if not 0 <= number < len(starts):
        raise ValueError(f"The site file has no [[input.source]] table {number + 1}.")
    start = starts[number]
    end = next((i for i in range(start + 1, len(lines)) if _table_name(lines[i])), len(lines))
    block = set_values('\n'.join(['[source]', *lines[start + 1:end]]), 'source', values)
    lines[start + 1:end] = block.split('\n')[1:]
    out = '\n'.join(lines) + ('\n' if text.endswith('\n') else '')
    read_values(out)
    return out


def add_flux(text: str, name: str, preset: str | None = None) -> str:
    """Add a ``[flux.<name>]`` table at the end of the text.

    Args:
        text: Text of the site file.
        name: Flux column, for example ``'FC'`` or ``'LE'``.
        preset: Preset of the flux (see :mod:`~diive.flux.postprocessingchain.presets`),
            None for no preset.

    Raises:
        ValueError: ``name`` is empty or the table is already in the text.
    """
    name = str(name).strip()
    if not name:
        raise ValueError("Give the flux column, for example FC.")
    if _find_table(text.splitlines(), f"flux.{name}")[0] is not None:
        raise ValueError(f"The site file has a [flux.{name}] table already.")
    if preset is not None:
        from diive.flux.postprocessingchain.presets import get_preset
        get_preset(preset)
    lines = text.rstrip('\n').splitlines()
    lines += ['', _header(f"flux.{name}")]
    if preset is not None:
        lines.append(f"preset = {_format(preset)}")
    out = '\n'.join(lines) + '\n'
    tomllib.loads(out)
    return out


def remove_flux(text: str, name: str) -> str:
    """Remove the ``[flux.<name>]`` table and its sub-tables from the text.
    The comment lines directly above the header go too.

    Raises:
        ValueError: The table is not in the text.
    """
    lines = text.splitlines()
    start, end = _find_table(lines, f"flux.{name}")
    if start is None:
        raise ValueError(f"The site file has no [flux.{name}] table.")
    # Sub-tables of the flux follow it
    while end < len(lines) and (_table_name(lines[end]) or '').startswith(f"flux.{name}."):
        end = _find_table(lines, _table_name(lines[end]))[1]
    # The comment lines of the next table stay with it
    while end > start + 1 and (lines[end - 1].lstrip().startswith('#')
                               or not lines[end - 1].strip()) and end < len(lines):
        end -= 1
    while start > 0 and lines[start - 1].lstrip().startswith('#'):
        start -= 1
    del lines[start:end]
    while start < len(lines) and start > 0 and not lines[start].strip() \
            and not lines[start - 1].strip():
        del lines[start]
    out = '\n'.join(lines).rstrip('\n') + '\n'
    tomllib.loads(out)
    return out


def read_values(text: str) -> dict:
    """The tables of a site file text as a dict (``tomllib``), not checked.

    Raises:
        ValueError: The text is not valid TOML.
    """
    return parse_toml(text, 'The site file')


def read_site_text(path) -> str:
    """Text of the site file ``path``, with ``\\n`` line ends."""
    return decode_toml(Path(path).read_bytes(), str(path)).replace('\r\n', '\n')


def save_site_text(path, text: str) -> None:
    """Write ``text`` to the site file ``path``.

    The line ends of an existing file stay (``\\r\\n`` or ``\\n``), and its byte
    order mark.

    Raises:
        ValueError: ``text`` is not valid TOML. The file is then unchanged.
    """
    read_values(text)
    path = Path(path)
    old = path.read_bytes() if path.is_file() else b''
    crlf = b'\r\n' in old
    data = text.replace('\r\n', '\n')
    path.write_bytes(encode_toml(data.replace('\n', '\r\n') if crlf else data, old))


# ------------------------------------------------------------------ input

@dataclass(frozen=True)
class InputPreview:
    """The input files of a site file, read.

    Attributes:
        files: The files that the patterns match, sorted.
        columns: Columns of the input, with the derived columns.
        records: Number of records.
        start: First timestamp, None without records.
        end: Last timestamp, None without records.
        resolution: Time resolution, ``''`` if not detected.
    """
    files: tuple
    columns: tuple
    records: int
    start: object = None
    end: object = None
    resolution: str = ''

    def text(self) -> str:
        """One line that describes the input."""
        n = len(self.files)
        parts = [f"{n} file" + ('' if n == 1 else 's'), f"{self.records:,} records"]
        if self.records:
            parts.append(f"{self.start:%Y-%m-%d %H:%M} to {self.end:%Y-%m-%d %H:%M}")
        if self.resolution:
            parts.append(f"time resolution {self.resolution}")
        parts.append(f"{len(self.columns)} columns")
        return ', '.join(parts)


def read_input(site_path, files, filetype: str, derived: Mapping | None = None,
               source: list | None = None) -> InputPreview:
    """Read the input files as ``diive fluxchain run`` reads them.

    Args:
        site_path: Path of the site file. Relative patterns are relative to
            its folder.
        files: Glob patterns of ``[input] files``.
        filetype: A diive filetype, or ``'PARQUET'``.
        derived: The ``[input.derived]`` table, ``{name: {from, factor,
            offset}}``. Its columns are added.
        source: The ``[[input.source]]`` tables. Their columns are added.

    Returns:
        An :class:`InputPreview`.

    Raises:
        FileNotFoundError: A pattern matches no file.
        ValueError: No pattern is given, or the files cannot be read.
    """
    from diive.flux.postprocessingchain.inputsource import parse_sources
    from diive.flux.postprocessingchain.site import SiteFile, _resolution, load_site_input
    patterns = (files,) if isinstance(files, str) else tuple(files or ())
    if not patterns:
        raise ValueError("Give at least one input file or glob pattern.")
    spec = {name: MappingProxyType({'from': d['from'], 'factor': float(d.get('factor', 1.0)),
                                    'offset': float(d.get('offset', 0.0))})
            for name, d in (derived or {}).items() if isinstance(d, Mapping) and 'from' in d}
    problems = []
    sources = parse_sources(source or [], problems)
    if problems:
        raise ValueError(' '.join(problems))
    site = SiteFile(path=Path(site_path).resolve(), site_id='', lat=math.nan, lon=math.nan,
                    utc_offset=0, files=patterns, filetype=filetype,
                    derived=MappingProxyType(spec), init=MappingProxyType({}),
                    fluxes=MappingProxyType({}), sources=sources)
    df, _ = load_site_input(site)
    idx = df.index
    return InputPreview(files=tuple(site.input_paths()), columns=tuple(str(c) for c in df.columns),
                        records=len(df), start=idx.min() if len(idx) else None,
                        end=idx.max() if len(idx) else None, resolution=_resolution(idx))


def relative_pattern(site_path, file) -> str:
    """A file as a pattern for ``[input] files``: relative to the folder of
    the site file if it is in that folder or below, else the absolute path.
    Always with ``/``."""
    file, base = Path(file).resolve(), Path(site_path).resolve().parent
    try:
        return file.relative_to(base).as_posix()
    except ValueError:
        return file.as_posix()


# ------------------------------------------------------------------ roles

@dataclass(frozen=True)
class RoleRow:
    """One role of the ``[roles]`` table, for the site setup.

    Attributes:
        role: Role name, for example ``'ta_f'``.
        kind: Kind of quantity (``'ta'``, ``'sw_in'``, ``'vpd'``, ``'ustar'``).
        column: Column named in the site file, ``''`` if the role is not in
            the table (the convention then finds it), None if the site file
            removes the role (``ta_f = false``).
        unit: Unit of the role (declared, else of the convention or the chain).
        units: The units that the role can be declared in.
        default_unit: Unit of the role without a declaration.
        convention_name: Name that the convention looks for, ``''`` without
            a convention.
        found: Column of the data that the role matches, ``''`` if none or
            the columns are not known.
        problem: Why the role does not match, ``''`` if it matches or the
            columns are not known.
    """
    role: str
    kind: str
    column: str | None
    unit: str
    units: tuple
    default_unit: str
    convention_name: str = ''
    found: str = ''
    problem: str = ''


def _default_entry(role: str, convention: str | None):
    from diive.flux.postprocessingchain.roles import Roles
    return Roles.fluxnet().entries.get(role) if convention == 'fluxnet' else None


def role_rows(roles_table: Mapping | None, columns=None) -> list[RoleRow]:
    """The roles of :data:`SETUP_ROLES` with their column, unit and match.

    Args:
        roles_table: The ``[roles]`` table of the site file (None or empty:
            no roles).
        columns: Columns of the input, from :func:`read_input`. None: the
            roles are not matched.

    Returns:
        One :class:`RoleRow` per role.
    """
    from diive.flux.postprocessingchain.roles import (CHAIN_UNITS, ROLE_KINDS, UNITS, RoleEntry,
                                                       Roles)
    table = dict(roles_table or {})
    convention = table.get('convention')
    rows = []
    for role in SETUP_ROLES:
        kind = ROLE_KINDS[role]
        ref = _default_entry(role, convention)
        default_unit = ref.unit if ref is not None else CHAIN_UNITS[kind]
        value = table.get(role)
        problem = ''
        if value is False:
            column, unit, entry = None, default_unit, None
        elif isinstance(value, Mapping):
            column, unit = str(value.get('column', '')), str(value.get('unit', default_unit))
            entry = RoleEntry(column, unit, exact=True)
        elif isinstance(value, str):
            column, unit, entry = value, default_unit, RoleEntry(value, default_unit, exact=True)
        else:
            column, unit, entry = '', default_unit, ref
        if unit not in UNITS[kind]:
            problem = f"Unknown unit {unit!r}. Valid: {', '.join(UNITS[kind])}."
        found = ''
        if columns is not None and entry is not None and not problem:
            try:
                matched = Roles(entries=MappingProxyType({role: entry})).resolve(columns)
                found = matched[0].column if matched else ''
            except (KeyError, ValueError) as err:
                problem = str(err.args[0] if isinstance(err, KeyError) else err)
        rows.append(RoleRow(role=role, kind=kind, column=column, unit=unit,
                            units=tuple(UNITS[kind]), default_unit=default_unit,
                            convention_name=ref.name if ref is not None else '',
                            found=found, problem=problem))
    return rows


def role_value(role: str, column, unit: str | None, convention: str | None):
    """The value to write for a role in the ``[roles]`` table.

    Args:
        role: Role name.
        column: Column of the role. ``''`` or None: the role is not named
            (the convention finds it). ``False``: remove the role of the
            convention.
        unit: Unit of the column. None: the default unit of the role.
        convention: ``'fluxnet'`` or None.

    Returns:
        None (no key), ``False``, the column name (the unit is the default
        unit) or ``{'column': ..., 'unit': ...}``.
    """
    from diive.flux.postprocessingchain.roles import CHAIN_UNITS, ROLE_KINDS
    ref = _default_entry(role, convention)
    default_unit = ref.unit if ref is not None else CHAIN_UNITS[ROLE_KINDS[role]]
    if column is False:
        return False if ref is not None else None
    if not column:
        return None
    if unit is None or unit == default_unit:
        return str(column)
    return {'column': str(column), 'unit': unit}


# ------------------------------------------------------------------ flux settings

@dataclass(frozen=True)
class FieldRow:
    """One ``FluxConfig`` field of a ``[flux.*]`` table, for the site setup.

    Attributes:
        level: Level of the chain that uses the field first.
        name: Field name.
        value: Value in the site file, None if the key is not in the table.
        preset: Value that the preset sets, None if the preset does not set
            the field (or there is no preset).
        default: Default value of ``FluxConfig``.
        effective: Value that the run uses: the site file, else the preset
            (when it applies), else the default.
        help: First sentence of the field documentation.
    """
    level: str
    name: str
    value: object
    preset: object
    default: object
    effective: object
    help: str = ''


def config_field_help() -> dict:
    """First sentence of the documentation of each ``FluxConfig`` field."""
    from diive.flux.postprocessingchain.container import FluxConfig
    tree = ast.parse(textwrap.dedent(inspect.getsource(FluxConfig)))
    body = tree.body[0].body
    out = {}
    for node, after in zip(body, body[1:], strict=False):
        if (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
                and isinstance(after, ast.Expr) and isinstance(after.value, ast.Constant)
                and isinstance(after.value.value, str)):
            text = ' '.join(after.value.value.split())
            first = re.split(r'(?<!e\.g)(?<!et al)\. ', text)[0]
            out[node.target.id] = first.rstrip('.') + '.'
    return out


def flux_rows(name: str, table: Mapping | None) -> list[FieldRow]:
    """The ``FluxConfig`` fields of one ``[flux.*]`` table, in level order.

    ``fluxcol`` is left out (the table name is the flux column).

    Args:
        name: Name of the flux table (the flux column).
        table: The ``[flux.<name>]`` table as read from the site file, with
            ``preset`` if any.

    Returns:
        One :class:`FieldRow` per field.
    """
    from diive.flux.postprocessingchain.codegen import _config_defaults, _config_from_dict
    from diive.flux.postprocessingchain.container import FluxConfig
    from diive.flux.postprocessingchain.presets import (PRESETS, apply_preset, preset_fields,
                                                         with_ustar_lines)
    from diive.flux.postprocessingchain.run_chain import config_fields_by_level
    from diive.flux.postprocessingchain.ustarshare import uses_co2_thresholds
    table = dict(table or {})
    preset = table.pop('preset', None)
    defaults = _config_defaults()
    from_preset = preset_fields(preset, name) if preset in PRESETS else {}
    given = with_ustar_lines(name, table)
    try:
        config = _config_from_dict({'fluxcol': name, **given}, FluxConfig, source=name)
        if preset in PRESETS:
            config = apply_preset(config, preset, keep=given)
        effective = {f.name: getattr(config, f.name) for f in dataclasses.fields(config)}
        if uses_co2_thresholds(name, table):  # they come from [flux.FC]
            effective.update({f: defaults[f] for f in ('ustar_detection_mode', 'ustar_thresholds',
                                                       'ustar_labels', 'ustar_threshold_type')})
    except (ValueError, TypeError, KeyError):
        # The table has a value that is not valid: the simple rule
        effective = {k: given.get(k, from_preset.get(k, d)) for k, d in defaults.items()}
    help_ = config_field_help()
    rows = []
    for level, fields in config_fields_by_level().items():
        for field in fields:
            if field == 'fluxcol':
                continue
            rows.append(FieldRow(level=level, name=field, value=table.get(field),
                                 preset=from_preset.get(field), default=defaults.get(field),
                                 effective=effective.get(field), help=help_.get(field, '')))
    return rows


def settings_text(site_file=None, what: str | None = None, fluxes=None) -> str:
    """The settings of the ``[flux.*]`` tables as text, as ``diive fluxchain
    settings`` shows them: name, value, source of the value and meaning.

    Args:
        site_file: Path of a site file, which can be incomplete. ``None``:
            the defaults of ``FluxConfig``.
        what: A level (``'L3.3'``) or the name of a setting. ``None``: all.
        fluxes: Names of the ``[flux.*]`` tables. ``None``: all.

    Raises:
        FileNotFoundError: The site file does not exist.
        ValueError: The site file is not valid TOML, it has no such flux, or
            ``what`` is not a level or a setting.
    """
    from diive.core.utils.names import did_you_mean
    from diive.flux.lowres.common import fluxbasevars_fluxnetfile
    from diive.flux.postprocessingchain.run_chain import config_fields_by_level
    from diive.flux.postprocessingchain.settingdefaults import setting_defaults
    from diive.flux.postprocessingchain.site import select_fluxes
    from diive.flux.postprocessingchain.ustarshare import CO2_FLUX, uses_co2_thresholds
    tables = {'FC': {}}
    if site_file is not None:
        if not Path(site_file).is_file():
            raise FileNotFoundError(f"Site file not found: {site_file}")
        tables = read_values(read_site_text(site_file)).get('flux')
        if not isinstance(tables, dict) or not tables:
            raise ValueError(f"{site_file} has no [flux.*] table.")
    if fluxes and site_file is None:
        names = select_fluxes(fluxes, fluxbasevars_fluxnetfile)
    else:
        names = select_fluxes(fluxes, tables, 'No [flux.*] table for')
    levels = config_fields_by_level()
    if what is not None:
        level = 'L' + what.upper().removeprefix('L')
        settings = [f for fields in levels.values() for f in fields if f != 'fluxcol']
        if level in levels:
            what = level
        elif what not in settings:
            hint = did_you_mean(what, settings, f"Levels: {', '.join(levels)}. diive fluxchain "
                                                f"settings lists all settings.")
            raise ValueError(f"No level or setting {what!r}. {hint}")
    lines = [] if site_file is None else [
        "A column setting that is not set gets its column from [roles]."]
    for name in names:
        table = tables.get(name, {})
        if not isinstance(table, dict):
            raise ValueError(f"[flux.{name}] must be a table.")
        rows = flux_rows(name, table)
        mode = 'ustar_bootstrap_detection_mode'  # selects a default, see setting_defaults
        unset = setting_defaults({'fluxcol': name, **{
            r.name: r.effective if r.name == mode else r.default for r in rows}})
        title = 'Default settings' if site_file is None else f"Settings of [flux.{name}]"
        if site_file is not None and table.get('preset'):
            title += f", preset {table['preset']}"
        lines += ([''] if lines else []) + [title]
        if uses_co2_thresholds(name, table):
            lines.append(f"The u* thresholds are those of [flux.{CO2_FLUX}] in the site file.")
        shown = None
        for row in rows:
            if what not in (None, row.level, row.name):
                continue
            if row.level != shown:
                shown = row.level
                lines += ['', shown]
            lines += _setting_lines(row, unset.get(row.name))
    return '\n'.join(lines)


def _setting_lines(row: FieldRow, unset: str | None) -> list[str]:
    """The lines of one setting for :func:`settings_text`, up to 100 characters."""
    default = _format(row.default) or unset or 'not set'
    value = _format(row.effective) or unset or 'not set'
    if row.value is not None:
        source = f"site file, default {default}"
    elif row.preset is not None and row.effective == row.preset:
        source = f"preset, default {default}"
    elif row.effective != row.default:  # see with_ustar_lines in presets.py
        source = f"no u* filter for this flux, default {default}"
    else:
        source = 'default'
    wrap = {'width': 100, 'break_long_words': False, 'break_on_hyphens': False}
    return (textwrap.wrap(f"{row.name} = {value}  ({source})", initial_indent='  ',
                          subsequent_indent='      ', **wrap)
            + textwrap.wrap(re.sub(r'``|\*\*', '', row.help), initial_indent='      ',
                            subsequent_indent='      ', **wrap))


# ------------------------------------------------------------------ check

@dataclass(frozen=True)
class SetupProblem:
    """One problem of the check, with the key it belongs to.

    ``key`` is ``'site.lat'``, ``'input.files'``, ``'roles.ta_f'``,
    ``'flux.FC.ustar_thresholds'``, the table (``'roles'``, ``'flux.FC'``)
    if no key is known, or ``''`` for the whole file.
    """
    key: str
    text: str


@dataclass(frozen=True)
class SetupCheck:
    """Result of :func:`check_setup`.

    Attributes:
        problems: The problems that stop the run.
        notes: Notes of ``diive fluxchain check`` that do not stop the run,
            as problems with their key.
        text: The text of ``diive fluxchain check``, or the error that
            stopped the check.
        warnings: Signs of wrong input that do not stop the run, as text.
    """
    problems: tuple
    notes: tuple = ()
    text: str = ''
    warnings: tuple = ()

    @property
    def ok(self) -> bool:
        """True if no problem would stop the run."""
        return not self.problems

    def for_key(self, key: str) -> list[str]:
        """Texts of the problems of ``key``."""
        return [p.text for p in self.problems if p.key == key]


#: A line to add to the site file, from ``site_message`` in ``stepwise.py``.
_ADD_LINE = re.compile(r'^\s+(\w+) = .*  # (.*)$')


def _config_fields() -> list[str]:
    from diive.flux.postprocessingchain.container import FluxConfig
    return [f.name for f in dataclasses.fields(FluxConfig)]


def _short(text: str) -> str:
    """The text without the suggestions, whose names are not those of the problem."""
    return re.split(r' The data have \d+ columns| Did you mean| For \S+ did you mean', text)[0]


def _flux_key(text: str, flux: str) -> str:
    """Key of a problem of one flux: a role, a field, else the flux table."""
    text = _short(text)
    m = re.search(r"Role '(\w+)'", text)
    if m:
        return f"roles.{m.group(1)}"
    for field in sorted(_config_fields(), key=len, reverse=True):
        if re.search(rf'(?<![\w.]){re.escape(field)}(?![\w])', text):
            return f"flux.{flux}.{field}"
    return f"flux.{flux}"


def _flux_problems(text: str, flux: str) -> list[SetupProblem]:
    """Problems of one flux: one per missing field or role when the text lists them."""
    from diive.flux.postprocessingchain.roles import ROLE_KINDS
    lines = text.splitlines()
    out = []
    if text.startswith('settings are missing.'):
        for key, reason in (m.groups() for m in map(_ADD_LINE.match, lines) if m):
            if key not in ROLE_KINDS:
                out.append(SetupProblem(f"flux.{flux}.{key}", f"{key} is missing: {reason}"))
                continue
            fields = reason.rpartition(', for ')[2].split(', ')
            out.append(SetupProblem(f"roles.{key}", f"{flux} needs this column for "
                                                    f"{', '.join(fields)}."))
            out += [SetupProblem(f"flux.{flux}.{f}",
                                 f"{f} is missing. Name the column of {key} in the roles.")
                    for f in fields]
    if out:
        return out
    if len(lines) > 1 and all(line.startswith("Role '") for line in lines):
        return [SetupProblem(_flux_key(line, flux), line) for line in lines]
    return [SetupProblem(_flux_key(text, flux), text.strip())]


def _file_problems(text: str) -> list[SetupProblem]:
    """Problems of an error of ``read_site_file``, one per line."""
    lines = [line.strip()[2:] if line.strip().startswith('- ') else line.strip()
             for line in text.splitlines()]
    lines = [line for line in lines if line and not line.endswith('fill in or correct:')]
    out = []
    for line in lines:
        m = re.search(r'\[(site|input\.derived|input\.source|input|init|roles|flux\.([^\]]+))\]:?\s*(\w+)?', line)
        if m is None:
            m_role = re.search(r"Role '(\w+)'", line)
            out.append(SetupProblem(f"roles.{m_role.group(1)}" if m_role else '', line))
            continue
        table, flux, word = m.group(1), m.group(2), m.group(3)
        if flux:
            out.append(SetupProblem(_flux_key(line, flux), line))
            continue
        key = table
        if table == 'input':
            if 'decision file' in line:
                key = 'input.decisions'
            elif 'filetype' in line:
                key = 'input.filetype'
            elif word in ('files', 'filetype', 'decisions'):
                key = f"input.{word}"
        elif table == 'site' and word in ('id', 'lat', 'lon', 'utc_offset'):
            key = f"site.{word}"
        elif table == 'roles':
            m_role = re.search(r"Role '(\w+)'", line)
            key = f"roles.{m_role.group(1)}" if m_role else 'roles'
        out.append(SetupProblem(key, line))
    return out


def _strip_where(text: str, names) -> str:
    """The text without the path of the site file at its start."""
    for name in names:
        text = text.replace(f"{name} ", '').replace(f"{name}: ", '').replace(str(name), '')
    return text.lstrip(': ').strip()


def check_setup(path, text: str | None = None, until: str | None = None) -> SetupCheck:
    """Check a site file as ``diive fluxchain check`` does, and give each
    problem with the key it belongs to.

    Args:
        path: Path of the site file. Relative input patterns and the decision
            file are relative to its folder.
        text: Text to check instead of the file, for example with changes
            that are not saved. It is written to a temporary file in the
            folder of the site file for the check, and removed after it.
        until: Last level to run, as in ``diive fluxchain check --until``.

    Returns:
        A :class:`SetupCheck`. A file that cannot be read gives its problems
        (with all empty or wrong ``[site]`` and ``[input]`` values) and no
        plan text.
    """
    from diive.flux.postprocessingchain.site import plan_site, read_site_file
    path = Path(path).resolve()
    tmp = None
    if text is not None:
        fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}-check-", suffix='.toml')
        with os.fdopen(fd, 'wb') as f:
            f.write(text.encode('utf-8'))
        tmp = Path(name)
    target = tmp or path
    names = [str(target), target.name]
    try:
        try:
            site = read_site_file(target)
        except TomlError as err:
            message = _strip_where(str(err), names)
            return SetupCheck(problems=(SetupProblem('', message),), text=message)
        except (ValueError, KeyError, FileNotFoundError) as err:
            message = _strip_where(str(err.args[0] if isinstance(err, KeyError) else err), names)
            return SetupCheck(problems=tuple(_file_problems(message)), text=message)
        plan = plan_site(site, until=until)
        problems, notes = [], []
        for p in plan.problems:
            key = 'input.files' if p.startswith('no file matches') else ''
            if not key and '[input.derived]' in p:
                key = 'input.derived'
            if not key and '[[input.source]]' in p:
                key = 'input.source'
            problems.append(SetupProblem(key, _strip_where(p, names)))
        for flux in plan.fluxes.values():
            for p in flux.problems:
                problems += _flux_problems(_strip_where(p, names), flux.name)
            notes += [SetupProblem(f"flux.{flux.name}", n) for n in flux.notes]
        report = plan.text()
        if tmp is not None:
            report = report.replace(str(tmp), str(path))
        return SetupCheck(problems=tuple(problems), notes=tuple(notes), text=report,
                          warnings=plan.warnings)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


# ------------------------------------------------------------------ open

@dataclass(frozen=True)
class SetupTarget:
    """What ``diive fluxchain view PATH`` opens.

    ``kind`` is ``'result'`` (a result folder, ``path`` is the folder),
    ``'site'`` (a site file, ``path`` is the file) or ``'new'`` (no site file
    yet, ``path`` is the folder for a new site or None).
    """
    kind: str
    path: Path | None


def site_files(folder) -> list[Path]:
    """The site files of the flux post-processing chain in ``folder``: the
    TOML files with ``workflow = "fluxchain"``, or without ``workflow`` but
    with a ``[site]`` and a ``[flux.*]`` table. Sorted by name."""
    from diive.flux.postprocessingchain.site import WORKFLOW
    out = []
    for p in sorted(Path(folder).glob('*.toml')):
        try:
            raw = parse_toml(decode_toml(p.read_bytes(), p.name), p.name)
        except (OSError, TomlError):
            continue
        if raw.get('workflow') == WORKFLOW or ('workflow' not in raw and 'site' in raw
                                                and 'flux' in raw):
            out.append(p)
    return out


def setup_target(path=None) -> SetupTarget:
    """What the run viewer opens for ``path``.

    - None: the site setup, without a site file.
    - A ``.toml`` file: the site setup with this site file.
    - A result folder of ``diive fluxchain run``: the result view.
    - Another folder: the site setup with the site file of the folder, or,
      if it has none, with the folder for a new site.

    Raises:
        FileNotFoundError: ``path`` does not exist.
        ValueError: A folder has more than one site file.
    """
    if path is None:
        return SetupTarget('new', None)
    path = Path(path)
    if path.is_file():
        return SetupTarget('site', path.resolve())
    if not path.is_dir():
        raise FileNotFoundError(f"Not found: {path}")
    from diive.flux.postprocessingchain.stepwise import CHAIN_DIR
    chain = path / CHAIN_DIR
    if chain.is_dir() and any(p.is_dir() for p in chain.iterdir()):
        return SetupTarget('result', path.resolve())
    found = site_files(path)
    if len(found) > 1:
        raise ValueError(f"{path} has more than one site file: "
                         f"{', '.join(p.name for p in found)}. Give the site file.")
    return SetupTarget('site', found[0].resolve()) if found else SetupTarget('new', path.resolve())
