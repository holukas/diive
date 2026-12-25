"""
POSTPROCESSINGCHAIN.SETUPSOURCES: SORT INPUT FILES INTO FLUXES AND METEO DATA
=============================================================================

Helpers of :func:`~diive.flux.postprocessingchain.sitetemplate.write_site_from_data`
(``diive fluxchain setup --data``) for files of more than one format.

:func:`sort_files` finds the files with the fluxes, which go into ``[input]``,
and groups the other files by format. :func:`read_sources` reads each group and
adds its columns for the drivers: radiation, air temperature and VPD. A column
is found by its name, never by its values.

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

import csv
import dataclasses
import re
from dataclasses import dataclass
from pathlib import Path

from diive.flux.postprocessingchain.inputsource import (PARQUET, DoubleColumnError, InputSource,
                                                        add_source, csv_config, read_files)

#: Fluxes that ``setup --data`` looks for, in the order of the site file.
SETUP_FLUXES = ('FC', 'LE', 'H', 'FCH4', 'FN2O')

#: Names of the drivers in meteo files, in capital letters.
_NAMES = {'ta': ('TA', 'TAIR', 'T_AIR'), 'sw_in': ('SW_IN', 'SWIN', 'RG'), 'vpd': ('VPD',)}

#: Parts of a column name that is not the driver itself, for example ``SW_IN_POT``,
#: ``RG_OUT`` or ``TA_SOIL``.
_OTHER = {'POT', 'DIF', 'DIFF', 'DIR', 'QC', 'FLAG', 'ISFILLED', 'SD', 'STD', 'ERR', 'ERROR', 'N',
          'MIN', 'MAX', 'ERA', 'EP', 'DAY', 'NIGHT', 'RANDUNC', 'OUT', 'UP', 'REFL', 'REFLECTED',
          'NET', 'BELOW', 'BC', 'SOIL', 'SURF', 'SURFACE', 'GROUND', 'SNOW', 'WATER', 'LEAF',
          'CANOPY', 'DEW', 'DEWPOINT', 'WET', 'WETBULB', 'PANEL', 'LOGGER', 'BOX', 'CASE', 'BODY',
          'SONIC'}

#: A format that needs ``timestamp_format`` in the site file. With points, the day is first.
_DAY_FIRST = ('%d.%m.%Y %H:%M', '%d.%m.%Y %H:%M:%S')


@dataclass
class FileGroup:
    """Files of one format without fluxes.

    Attributes:
        files: The files.
        source: Format of the files, for :func:`add_source`. ``timestamp_is``
            is None if the files do not tell it.
        names: Columns of the files.
        reason: Where ``timestamp_is`` is from, ``''`` with a filetype.
    """
    files: list
    source: InputSource
    names: list
    reason: str = ''

    def label(self) -> str:
        """Names of the files as text."""
        more = f" and {len(self.files) - 1} more" if len(self.files) > 1 else ''
        return f"{self.files[0].name}{more}"


# ------------------------------------------------------------------ sort

def sort_files(files: list[Path]) -> tuple[str, list[Path], list[FileGroup], list[str]]:
    """Find the files with the fluxes and group the others by format.

    Args:
        files: The input files.

    Returns:
        The file type and the files of ``[input]``, the groups of the other
        files, and one text per file that cannot be used.

    Raises:
        ValueError: No file has a known file type, the flux files have more
            than one, or they are the full output of EddyPro.
    """
    from diive.configs.filetypes import get_filetypes
    from diive.core.io.filereader import ConfigFileReader
    configs = {name: ConfigFileReader(path, validation='filetype').read()
               for name, path in sorted(get_filetypes().items()) if path.suffix == '.yml'}
    typed, others, unknown, full = [], [], [], []
    for file in files:
        filetype, names = _known_filetype(file, configs)
        if filetype is None:
            try:
                others.append((file, *_csv_source(file)))
            except (ValueError, OSError) as err:
                unknown.append((file, str(err)))
        elif filetype.startswith('EDDYPRO-FULL-OUTPUT'):
            full.append(file)
        else:
            typed.append((file, filetype, names))
    main = [t for t in typed if _fluxes(t[2])]
    if not main and full:
        raise ValueError("The input is the full output of EddyPro. The chain needs the FLUXNET "
                         "output of EddyPro (*_fluxnet_*.csv).")
    strange = [file for file, _, names, _ in others if _fluxes(names)]
    main = main or ([] if strange else typed)
    types = {}
    for file, filetype, _ in main:
        types.setdefault(filetype, file.name)
    if not main:
        file = (strange or [f for f, _ in unknown] or [o[0] for o in others])[0]
        raise ValueError(f"{file.name}: the file type is not known. Give at least one file with "
                         f"fluxes, for example \"data/*_fluxnet_*.csv\". For another file type, "
                         f"use diive fluxchain setup without --data and write files and filetype "
                         f"in [input].")
    if len(types) > 1:
        raise ValueError("The files with the fluxes have more than one file type: "
                         + ', '.join(f"{t} ({name})" for t, name in types.items())
                         + ". Give flux files of one type.")
    notes = [f"Not used: {f.name}. It is the full output of EddyPro." for f in full]
    notes += [f"Not used: {text if text.startswith(f.name) else f'{f.name}: {text}'}"
              for f, text in unknown]
    groups = {}
    for file, filetype, names in typed:
        if (file, filetype, names) not in main:
            _add_file(groups.setdefault(filetype, FileGroup(
                [], InputSource(where='', files=(), filetype=filetype), [])), file, names)
    for file, source, names, key in others:
        if _fluxes(names):
            notes.append(f"Not used: {file.name}. It has fluxes, but its file type is not known.")
            continue
        reason = '' if source.timestamp_is is None else 'from the column name'
        _add_file(groups.setdefault(key, FileGroup([], source, [], reason)), file, names)
    return next(iter(types)), [f for f, _, _ in main], list(groups.values()), notes


def _add_file(group: FileGroup, file: Path, names: list[str]) -> None:
    group.files.append(file)
    group.names += [n for n in names if n not in group.names]


def _fluxes(names) -> list[str]:
    return [f for f in SETUP_FLUXES if f in names]


def _known_filetype(file: Path, configs: dict) -> tuple[str | None, list[str]]:
    """The file type of ``file`` and its columns, ``(None, [])`` if not known."""
    if file.suffix.lower() == '.parquet':
        from pyarrow.parquet import read_schema
        try:
            return PARQUET, list(read_schema(file).names)
        except (ValueError, OSError):
            raise ValueError(f"{file.name}: the parquet file cannot be read.") from None
    for name, config in configs.items():
        names = _filetype_columns(file, config)
        if names is not None:
            return name, names
    return None, []


def _filetype_columns(file: Path, config: dict) -> list[str] | None:
    """Columns of ``file`` if its first rows have the timestamp and the time
    resolution of a filetype definition, else None."""
    from datetime import datetime
    from itertools import islice
    from pandas import Timedelta
    from pandas.tseries.frequencies import to_offset
    stamp, data = config['TIMESTAMP'], config['DATA']
    if config['FILE']['COMPRESSION'] or not file.match(config['FILE']['EXTENSION']):
        return None
    try:
        with open(file, encoding='utf-8', errors='replace', newline='') as f:
            rows = list(islice(csv.reader(f, delimiter=data['DELIMITER']), 30))
        rows = [r for i, r in enumerate(rows) if i not in data['SKIP_ROWS']]
        names = rows[data['VARNAMES_ROW']]
        columns = [c if isinstance(c, int) else names.index(c) for c in stamp['INDEX_COLUMN']]
        times = []
        for r in rows[max(data['HEADER_ROWS']) + 1:]:
            try:
                times.append(datetime.strptime(' '.join(r[c] for c in columns),
                                               stamp['DATETIME_FORMAT']))
            except (ValueError, IndexError):  # the reader removes such a row and warns
                continue
        steps = sorted(b - a for a, b in zip(times, times[1:], strict=False))
        if Timedelta(to_offset(data['FREQUENCY'])) == steps[len(steps) // 2]:
            return names
    except (OSError, ValueError, IndexError, TypeError, csv.Error):
        pass
    return None


def _csv_source(file: Path) -> tuple[InputSource, list[str], str]:
    """The timestamp of a CSV file with one header row, its columns and a key
    that is the same for files of the same format. Raises ``ValueError`` if
    there is no readable timestamp."""
    with open(file, encoding='utf-8-sig', errors='replace', newline='') as f:
        first = f.readline()
    names = max((next(csv.reader([first], delimiter=d), []) for d in (',', ';', '\t')), key=len)
    upper = [n.upper() for n in names]
    found = [tuple(names[upper.index(n)] for n in ('DATE', 'TIME'))] if {
        'DATE', 'TIME'} <= set(upper) else []
    # A time column with its part of the averaging period in the name first
    times = [n for n in names if re.search('TIME|DATE', n.upper())]
    times.sort(key=lambda n: _part_of_period(n) is None)
    found += [(n,) for n in dict.fromkeys([*times, *names[:1]]) if n.strip()]
    problem = ''
    for timestamp in found:
        part = _part_of_period(timestamp[0]) if len(timestamp) == 1 else None
        for fmt in (None, *_DAY_FIRST):
            source = InputSource(where='', files=(file.name,), timestamp=timestamp,
                                 timestamp_is=part, timestamp_format=fmt)
            try:
                config = csv_config(source, file)
            except ValueError as err:
                problem = problem or str(err)
                continue
            return source, names, repr(config)
    raise ValueError(problem or 'no column with timestamps.')


def _part_of_period(name: str) -> str | None:
    """``'start'``, ``'middle'`` or ``'end'`` if the name of a time column ends with it."""
    m = re.search(r'_(START|MIDDLE|END)$', name.upper())
    return m.group(1).lower() if m else None


# ------------------------------------------------------------------ drivers

def driver_columns(kind: str, columns) -> tuple[list[str], list[str]]:
    """The columns with a name of a driver, for example ``Rg_1_1_1`` or
    ``SW_IN_T1_1_1`` for ``'sw_in'``.

    Args:
        kind: ``'ta'``, ``'sw_in'`` or ``'vpd'``.
        columns: Names of the columns.

    Returns:
        The measured and the gap-filled columns. The name of a gap-filled
        column has a part ``F`` or one that starts with ``gf``.
    """
    pattern = re.compile(rf"(?:{'|'.join(_NAMES[kind])})(?:_(.+))?$")
    measured, filled = [], []
    for column in map(str, columns):
        m = pattern.match(column.upper())
        parts = (m.group(1) or '').split('_') if m else []
        if m is None or _OTHER & set(parts):
            continue
        gapfilled = any(p == 'F' or p.startswith('GF') for p in parts)
        (filled if gapfilled else measured).append(column)
    return measured, filled


def usual_name(column: str) -> bool:
    """True if a driver column has only its name and parts with a number or for
    gap-filling, for example ``Rg_1_1_1``, and not ``TA_XY``."""
    parts = str(column).upper().split('_')
    names = sorted({n for found in _NAMES.values() for n in found}, key=len, reverse=True)
    name = next((n.split('_') for n in names if parts[:n.count('_') + 1] == n.split('_')), [])
    return bool(name) and all(p == 'F' or p.startswith('GF') or re.fullmatch(r'[A-Z]?\d+', p)
                              for p in parts[len(name):])


def read_sources(df, groups: list[FileGroup]) -> tuple[object, list[FileGroup], dict, list[str]]:
    """Add the driver columns of the other files to the flux data.

    Args:
        df: Data of ``[input]``.
        groups: The other files, from :func:`sort_files`.

    Returns:
        The data, the groups that were read (``source.columns`` are their
        driver columns, ``source.timestamp_is`` stays None if it is not
        known), ``{column: file name}`` of the added columns, and one text per
        group that cannot be used.
    """
    used, origin, notes = [], {}, []
    for group in groups:
        drivers = [c for kind in _NAMES for found in driver_columns(kind, group.names)
                   for c in found]
        # A column of an earlier meteo file can go on in this one, for other records
        columns = [c for c in drivers
                   if c in origin or c not in df.columns or df[c].isna().all()]
        if not columns:
            notes.append(f"Not used: {group.label()}. " + (
                f"The flux files already have its column(s) {', '.join(drivers)}." if drivers else
                "No column with a name for radiation, air temperature or VPD."))
            continue
        source = dataclasses.replace(group.source, columns=tuple(columns))
        # Timestamps between those of the start and the end are the middle
        parts = ((source.timestamp_is,) if source.filetype or source.timestamp_is
                 else ('middle', 'end'))
        problem = ''
        for part in parts:
            try:
                try:
                    df, _, _, _ = add_source(df, dataclasses.replace(source, timestamp_is=part),
                                             group.files)
                except DoubleColumnError as err:
                    columns = [c for c in columns if c not in err.columns]
                    if not columns:
                        raise ValueError(
                            f"its column(s) {', '.join(map(str, err.columns))} have values at the "
                            f"same timestamps as "
                            f"{' and '.join(dict.fromkeys(origin[c] for c in err.columns))}.") from None
                    source = dataclasses.replace(source, columns=tuple(columns))
                    df, _, _, _ = add_source(df, dataclasses.replace(source, timestamp_is=part),
                                             group.files)
            except ValueError as err:
                problem = str(err).removeprefix(': ')
                continue
            reason = group.reason
            if part == 'middle' and not reason:
                source = dataclasses.replace(source, timestamp_is=part)
                reason = 'from the times of the flux files'
            used.append(dataclasses.replace(group, source=source, reason=reason))
            for c in columns:
                origin[c] = f"{origin[c]} and {group.label()}" if c in origin else group.label()
            break
        else:
            notes.append(f"Not used: {group.label()}: {problem}")
    return df, used, origin, notes


def read_flux_files(files: list[Path], filetype: str):
    """All flux files as one table, with the columns that the chain
    calculates itself (``SW_IN_POT``)."""
    return read_files(files, filetype)[0]
