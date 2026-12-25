"""
POSTPROCESSINGCHAIN.INPUTSOURCE: INPUT FILES IN ANOTHER FORMAT
==============================================================

``[[input.source]]`` tables of a site file: files in another format next to
the files of ``[input]``, for example meteo data next to EddyPro files.

One table per format::

    [[input.source]]
    files = ["meteo/meteo_*.csv"]       # glob patterns, relative to the site file
    timestamp = "TIMESTAMP"             # the time column, or ["DATE", "TIME"]
    timestamp_is = "end"                # start, middle or end of the averaging period
    timestamp_format = "%d.%m.%Y %H:%M" # optional, only for other than ISO formats
    columns = ["SW_IN", "TA"]           # optional: use only these columns

    [[input.source]]
    files = ["meteo/radiation.parquet"]
    filetype = "PARQUET"                # or a diive filetype, in place of the timestamp keys

A source adds columns to the records of ``[input]``. The period stays the one
of ``[input]``. The timestamps must have the same UTC offset and the same time
resolution. A column can be in more than one input, for example in the files of two
loggers, if only one of them has a value at each timestamp.

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from datetime import datetime
from itertools import islice
from pathlib import Path

import pandas as pd
from pandas.tseries.frequencies import to_offset

from diive.core.utils.names import did_you_mean

#: Filetype name for diive parquet input (read with ``load_parquet_many``).
PARQUET = 'PARQUET'

_SOURCE_KEYS = ('files', 'filetype', 'timestamp', 'timestamp_is', 'timestamp_format', 'columns')
_TIMESTAMP_IS = ('start', 'middle', 'end')

#: Timestamps that are read without ``timestamp_format``. Day and month have
#: one possible order in each of them.
_FORMATS = ('%Y-%m-%d %H:%M:%S', '%Y-%m-%d %H:%M', '%Y-%m-%dT%H:%M:%S', '%Y-%m-%dT%H:%M',
            '%Y-%m-%d %H%M', '%Y%m%d%H%M', '%Y%m%d%H%M%S')
_DELIMITERS = (',', ';', '\t')
_NA_VALUES = [-9999, -6999, -999, 'nan', 'NaN', 'NAN', 'NA', 'inf', '-inf', '-']
#: Time columns of a source that are not data.
_TIME_COLUMNS = ('TIMESTAMP', 'TIMESTAMP_START', 'TIMESTAMP_MIDDLE', 'TIMESTAMP_END')
#: Rows at the start of a file for the format of its timestamps.
_N_ROWS = 200


class DoubleColumnError(ValueError):
    """Columns with values at the same timestamps in two inputs (``columns``)."""

    def __init__(self, message: str, columns: list):
        super().__init__(message)
        self.columns = columns


@dataclass(frozen=True)
class InputSource:
    """One ``[[input.source]]`` table. Either ``filetype`` or ``timestamp`` is set."""
    where: str
    files: tuple[str, ...]
    filetype: str | None = None
    timestamp: tuple[str, ...] = ()
    timestamp_is: str | None = None
    timestamp_format: str | None = None
    columns: tuple[str, ...] = ()

    def text(self) -> str:
        """The format of the files, for the report."""
        return self.filetype or (f"CSV, timestamp {' '.join(self.timestamp)} is the "
                                 f"{self.timestamp_is} of the averaging period")


# ------------------------------------------------------------------ site file

def _texts(value) -> tuple:
    """A text or a list of texts as a tuple, empty for another value."""
    values = (value,) if isinstance(value, str) else value if isinstance(value, list) else ()
    return tuple(values) if all(isinstance(v, str) and v.strip() for v in values) else ()


def file_patterns(table: dict, where: str, problems: list) -> tuple[str, ...]:
    """The ``files`` of an input table. Adds what is wrong to ``problems``."""
    files = _texts(table.get('files', ['-']))
    if not files:
        problems.append(f"{where} files: give at least one file name or glob pattern, "
                        f"relative to the site file")
    elif any(c < ' ' for f in files for c in f):
        problems.append(f"{where} files: a backslash has a special meaning in text in quotes. "
                        f"Write the path with /, for example \"C:/data/*.csv\"")
    return files


def check_filetype(filetype, where: str, problems: list) -> None:
    """Add a problem if ``filetype`` is not a diive filetype or ``PARQUET``."""
    from diive.configs.filetypes import get_filetypes
    filetypes = sorted(k for k, v in get_filetypes().items() if v.suffix == '.yml')
    if filetype not in (*filetypes, PARQUET):
        hint = did_you_mean(str(filetype), (PARQUET, *filetypes),
                            "The site setup (diive fluxchain view) lists the file types. "
                            "EddyPro FLUXNET files have \"EDDYPRO-FLUXNET-CSV-30MIN\".")
        problems.append(f"{where}: unknown filetype {filetype!r}. {hint}")


def parse_sources(tables, problems: list) -> tuple[InputSource, ...]:
    """The ``[[input.source]]`` tables of a site file.

    Args:
        tables: The value of ``source`` in ``[input]``.
        problems: List that gets the text of each problem.

    Returns:
        One :class:`InputSource` per table.
    """
    if not isinstance(tables, list) or not all(isinstance(t, dict) for t in tables):
        problems.append("[[input.source]]: must be a table with two brackets on each side: "
                        "[[input.source]].")
        return ()
    out = []
    for i, table in enumerate(tables, start=1):
        where = "[[input.source]]" + (f" {i}" if len(tables) > 1 else '')
        unknown = sorted(set(table) - set(_SOURCE_KEYS))
        if unknown:
            problems.append(f"{where}: unknown key(s) {unknown}. "
                            f"{did_you_mean(unknown, _SOURCE_KEYS)}")
        if 'files' not in table:
            problems.append(f"{where}: needs 'files'.")
        files = file_patterns(table, where, problems)
        if ('filetype' in table) == ('timestamp' in table):
            problems.append(f"{where}: give timestamp and timestamp_is (a CSV file with one "
                            f"header row), or filetype (a diive filetype, or \"PARQUET\"), "
                            f"not both.")
        stamp_is = str(table.get('timestamp_is', '')).lower()
        if 'timestamp' in table:
            if not _texts(table['timestamp']):
                problems.append(f"{where}: timestamp must be the name of the time column, or a "
                                f"list of names, for example [\"DATE\", \"TIME\"].")
            if stamp_is not in _TIMESTAMP_IS:
                problems.append(f"{where}: timestamp_is must be \"start\", \"middle\" or \"end\": "
                                f"the part of the averaging period that the timestamp gives.")
        elif 'filetype' in table:
            check_filetype(table['filetype'], where, problems)
            extra = [k for k in ('timestamp_is', 'timestamp_format') if k in table]
            if extra:
                problems.append(f"{where}: remove {' and '.join(extra)}. The filetype sets the "
                                f"timestamp.")
        fmt = table.get('timestamp_format')
        if fmt is not None and (not isinstance(fmt, str) or '%' not in fmt):
            problems.append(f"{where}: timestamp_format must be a format such as "
                            f"\"%d.%m.%Y %H:%M\".")
        if 'columns' in table and not _texts(table['columns']):
            problems.append(f"{where}: columns must be a list of column names.")
        out.append(InputSource(where=where, files=files, filetype=table.get('filetype'),
                               timestamp=_texts(table.get('timestamp')),
                               timestamp_is=stamp_is or None, timestamp_format=fmt,
                               columns=_texts(table.get('columns'))))
    return tuple(out)


# ------------------------------------------------------------------ read

def csv_config(source: InputSource, file: Path) -> dict:
    """Settings of the file reader for a CSV file with one header row, and an
    optional row with units. The delimiter, the timestamp format and the time
    resolution come from the first rows."""
    with open(file, encoding='utf-8-sig', errors='replace', newline='') as f:
        lines = list(islice(f, _N_ROWS))
    if not lines:
        raise ValueError(f"{file.name}: the file is empty.")
    headers = {d: next(csv.reader(lines[:1], delimiter=d)) for d in _DELIMITERS}
    delimiter = next((d for d, names in headers.items()
                      if all(c in names for c in source.timestamp)), None)
    if delimiter is None:
        names = max(headers.values(), key=len)
        missing = [c for c in source.timestamp if c not in names]
        hint = did_you_mean(missing, names, f"The first row has: {', '.join(names[:8])}"
                                            + (' ...' if len(names) > 8 else '') + '.')
        raise ValueError(f"{file.name}: no column {', '.join(map(repr, missing))} for the "
                         f"timestamp in the first row. {hint}")
    names = headers[delimiter]
    rows = [r for r in csv.reader(lines[1:], delimiter=delimiter) if len(r) >= len(names)]
    comma = _decimal_comma(file, delimiter)
    if comma:
        raise ValueError(f"{file.name}: the numbers have a decimal comma (for example "
                         f"{comma!r}). Save the file with decimal points.")
    places = [names.index(c) for c in source.timestamp]
    stamps = [' '.join(r[p] for p in places) for r in rows]
    for fmt in (source.timestamp_format,) if source.timestamp_format else _FORMATS:
        times = [_time(s, fmt) for s in stamps]
        if any(times[:2]):  # the first row can have the units
            break
    else:
        example = f" The first is {stamps[0]!r}." if stamps else ''
        raise ValueError(f"{file.name}: the timestamps cannot be read.{example} "
                         + ("Correct timestamp_format." if source.timestamp_format else
                            "Give their format, for example timestamp_format = "
                            "\"%d.%m.%Y %H:%M\"."))
    n_header = 1 if times[0] else 2
    times = sorted({t for t in times if t})
    steps = sorted(b - a for a, b in zip(times, times[1:], strict=False))
    if not steps:
        raise ValueError(f"{file.name}: needs at least two records.")
    return {
        'FILE': {'COMPRESSION': None},
        'TIMESTAMP': {'INDEX_COLUMN': list(source.timestamp), 'DATETIME_FORMAT': fmt,
                      'SHOWS_START_MIDDLE_OR_END_OF_RECORD': source.timestamp_is},
        'DATA': {'HEADER_SECTION_ROWS': list(range(n_header)), 'SKIP_ROWS': [],
                 'HEADER_ROWS': list(range(n_header)), 'VARNAMES_ROW': 0,
                 'VARUNITS_ROW': None if n_header == 1 else 1, 'NA_VALUES': _NA_VALUES,
                 'FREQUENCY': to_offset(steps[len(steps) // 2]).freqstr,
                 'DELIMITER': delimiter},
    }


def _decimal_comma(file: Path, delimiter: str) -> str | None:
    """The first number with a decimal comma in the file, None if there is none.
    All rows are read, because the first ones can be whole numbers or empty."""
    d = re.escape(delimiter)
    # In a file with commas between the columns, such a number is in quotes
    quote = '"' if delimiter == ',' else '"?'
    number = re.compile(rf'(?:^|{d}){quote}\s*([+-]?\d*,\d+(?:[eE][+-]?\d+)?)\s*{quote}(?={d}|$)')
    with open(file, encoding='utf-8-sig', errors='replace') as f:
        for line in f:
            found = ',' in line and number.search(line.rstrip('\r\n'))
            if found:
                return found[1]
    return None


def _time(text: str, fmt: str):
    try:
        return datetime.strptime(text, fmt)
    except ValueError:
        return None


def read_files(paths: list, filetype: str | None = None,
               config: dict | None = None) -> tuple[pd.DataFrame, list, list]:
    """Read files of one format.

    Args:
        paths: The files.
        filetype: A diive filetype, or ``'PARQUET'``.
        config: Settings of the file reader, in place of ``filetype``.

    Returns:
        The data, the warnings of the reader, and the records and gaps of each
        file (:func:`~diive.core.io.filereader.file_records`).
    """
    names = [str(p) for p in paths]
    if filetype == PARQUET:
        from diive.core.io.files import load_parquet_many
        messages, records = [], []
        return load_parquet_many(names, messages=messages, records=records), messages, records
    from diive.core.io.filereader import MultiDataFileReader
    reader = MultiDataFileReader(filepaths=names, filetype=filetype, filetypeconfig=config)
    return reader.data_df, reader.messages_, reader.file_records_


def _step(index) -> pd.Timedelta | None:
    return pd.Series(index).diff().median() if len(index) > 1 else None


def _minutes(delta) -> str:
    return f"{delta.total_seconds() / 60:g} min"


def add_source(df: pd.DataFrame, source: InputSource, paths: list, skip=()
               ) -> tuple[pd.DataFrame, str, list, list]:
    """Add the columns of ``source`` to ``df``, at the same timestamps.

    Args:
        df: The data of ``[input]``, with the columns of earlier sources.
        source: The source.
        paths: Files of the source.
        skip: Columns that are not taken from the source, unless ``df`` does
            not have them.

    Returns:
        The data, one line that describes the added columns, the warnings of
        the file reader, and the records and gaps of each file.

    Raises:
        ValueError: The files cannot be read or do not fit to ``df``. The
            message starts with the name of the table.
    """
    try:
        config = None
        if source.filetype is None:
            configs = [csv_config(source, Path(p)) for p in paths]
            config = configs[0]
            other = next((i for i, c in enumerate(configs) if c != config), None)
            if other is not None:
                raise ValueError(f"{Path(paths[0]).name} and {Path(paths[other]).name} have "
                                 f"another format or time resolution. Use one "
                                 f"[[input.source]] table per format.")
        new, messages, records = read_files(paths, source.filetype, config)
        new = _checked(df, new, source, skip)
    except DoubleColumnError as err:
        raise DoubleColumnError(f"{source.where}: {err}", err.columns) from err
    except (ValueError, KeyError, RuntimeError, OSError) as err:
        text = str(err.args[0]) if isinstance(err, KeyError) and err.args else str(err)
        raise ValueError(f"{source.where}: {text}") from err
    n_in = int(new.reindex(df.index).notna().any(axis=1).sum())
    n_all = int(new.notna().any(axis=1).sum())
    names = ', '.join(Path(p).name for p in source.files)
    text = f"{len(new.columns)} column(s) from {names}: values in {n_in} of {len(df)} records"
    if n_all > n_in:
        text += f" ({n_all - n_in} records outside the period of [input] are not used)"
    new = new.reindex(df.index)
    both = [c for c in new.columns if c in df.columns and df[c].notna().any()]
    if both:
        text += f". {', '.join(map(str, both))} also from another input, for other records"
        new = new.assign(**{c: df[c].combine_first(new[c]) for c in both})
    out = pd.concat([df.drop(columns=[c for c in new.columns if c in df.columns]), new], axis=1)
    out.index = df.index  # keeps the frequency
    return out, text, messages, records


def _checked(df: pd.DataFrame, new: pd.DataFrame, source: InputSource, skip) -> pd.DataFrame:
    """The columns of ``new`` to add to ``df``. Raises ``ValueError`` if the
    time grid or a column does not fit."""
    step, step_new = _step(df.index), _step(new.index)
    if step is not None and step_new is not None and step != step_new:
        raise ValueError(f"the time resolution is {_minutes(step_new)}, but [input] has "
                         f"{_minutes(step)}. Resample the data to {_minutes(step)} first.")
    if step is not None and len(new):
        shift = (new.index[0] - df.index[0]) % step
        if shift:
            shift = min(shift, step - shift)
            raise ValueError(f"the timestamps are {_minutes(shift)} off the timestamps of "
                             f"[input]. "
                             + ("Check timestamp_is." if source.timestamp else
                                "Check if they give the start, the middle or the end of the "
                                "averaging period."))
    if source.columns:
        missing = [c for c in source.columns if c not in new.columns]
        if missing:
            raise ValueError(f"no column {', '.join(map(repr, missing))} in the files. "
                             f"{did_you_mean(missing, [str(c) for c in new.columns])}")
        new = new[list(dict.fromkeys(source.columns))]
    else:
        new = new.drop(columns=[c for c in new.columns if c in _TIME_COLUMNS
                                or (c in skip and c in df.columns)])
    # Two inputs can have the same column, for example of two loggers, for other records
    double = [c for c in new.columns if c in df.columns
              and (df[c].notna() & new[c].reindex(df.index).notna()).any()]
    if double:
        shown = ', '.join(map(str, double[:5])) + (
            f" and {len(double) - 5} more" if len(double) > 5 else '')
        raise DoubleColumnError(
            f"column(s) {shown} are also in another input, with values at the same timestamps. "
            f"Give the columns to use from these files, for example columns = [\"SW_IN\"].",
            double)
    if not new.reindex(df.index).notna().any(axis=None):
        raise ValueError(f"no values in the period of [input] ({df.index[0]} to "
                         f"{df.index[-1]}). The files have {new.index[0]} to {new.index[-1]}.")
    return new
