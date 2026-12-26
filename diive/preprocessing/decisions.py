"""
DECISIONS: A LOG OF MANUAL QC DECISIONS
=======================================

Manual decisions about the data (remove a period, set a period to a value),
each with the variable, the period, a reason, the author and the date. The
log is kept in a TOML file per site and applied again on every processing,
so the decisions are not lost in notebook cells and the reasons stay with the
data.

Periods are points in time in the data's own time zone, as the timestamps of
the data (one UTC offset for the whole dataset). A record is in the period
when the middle of its averaging period is in ``[start, end]``. A bare date
covers the whole day: ``start = "2024-07-03"``, ``end = "2024-07-09"``
removes the seven days. An index named ``TIMESTAMP_START`` or
``TIMESTAMP_END`` is shifted by half a time step for the comparison, so the
same decision gives the same records with every timestamp convention.

Decision file::

    utc_offset = 1                       # optional: checked against the data

    [[decision]]
    variable = "FC"
    action = "remove"                    # or "set_value" with value = ...
    start = "2024-07-03"
    end = "2024-07-09"
    reason = "analyser window dirty, logbook 2024-07-08"
    author = "LH"
    decided = 2024-07-10

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from diive.core.io.tomlfile import decode_toml, encode_toml, parse_toml
from diive.core.utils.console import warn
from diive.core.utils.names import did_you_mean

#: Actions a decision can take.
ACTIONS = ('remove', 'set_value')

_KEYS = ('variable', 'action', 'start', 'end', 'reason', 'author', 'decided', 'value')


@dataclass(frozen=True)
class Decision:
    """One manual decision.

    Attributes:
        variable: Column the decision applies to.
        action: ``'remove'`` (set missing) or ``'set_value'`` (set to ``value``).
        start: First moment of the period, a date or date and time.
        end: Last moment of the period. A bare date includes the whole day.
        reason: Why, in a few words. Required.
        author: Who decided.
        decided: Date of the decision (ISO, ``YYYY-MM-DD``).
        value: The value for ``action='set_value'``.
    """
    variable: str
    action: str
    start: str
    end: str
    reason: str
    author: str = ''
    decided: str = ''
    value: float | None = None

    def __post_init__(self):
        if self.action not in ACTIONS:
            raise ValueError(f"Decision on {self.variable!r}: unknown action {self.action!r}. "
                             f"Valid: {list(ACTIONS)}.")
        if not str(self.reason).strip():
            raise ValueError(f"Decision on {self.variable!r} ({self.start} to {self.end}): "
                             f"a reason is required.")
        if (self.action == 'set_value') != (self.value is not None):
            raise ValueError(f"Decision on {self.variable!r}: 'value' is required for "
                             f"action 'set_value' and not allowed otherwise.")
        if _bounds(self.start, self.end)[0] > _bounds(self.start, self.end)[1]:
            raise ValueError(f"Decision on {self.variable!r}: start {self.start} is after "
                             f"end {self.end}.")

    def mask(self, index: pd.DatetimeIndex) -> np.ndarray:
        """True for the records of ``index`` in the period. See the module
        docstring for the timestamp conventions."""
        lo, hi = _bounds(self.start, self.end)
        mid = _middle(index)
        return np.asarray((mid >= lo) & (mid <= hi))

    def overlaps(self, start: str, end: str) -> bool:
        """True if the period of the decision and the period ``start`` to
        ``end`` have a moment in common. A bare date as ``end`` includes the
        whole day, as in a decision."""
        lo, hi = _bounds(self.start, self.end)
        other_lo, other_hi = _bounds(str(start), str(end))
        return bool(lo <= other_hi and other_lo <= hi)


@dataclass(frozen=True)
class AppliedDecision:
    """A decision and the number of records with data it changed. ``n_records``
    is None where the variable is not in the data."""
    decision: Decision
    n_records: int | None

    @property
    def has_effect(self) -> bool:
        """False if the decision changed nothing: its variable is not in the data, or
        it removes a period that has no records with data. A decision that sets a value
        also fills records without data."""
        return self.n_records is not None and (self.n_records > 0
                                               or self.decision.action != 'remove')

    def no_records_text(self) -> str:
        """Message for a decision that changed no record with data."""
        d = self.decision
        return (f"Decision on {d.variable!r} ({d.start} to {d.end}) changes no record "
                f"with data. Check whether it still fits the data.")


@dataclass(frozen=True)
class DecisionLog:
    """An ordered list of :class:`Decision`. Each change returns a new log.

    Attributes:
        decisions: The decisions, in the order they are applied.
        utc_offset: UTC offset (hours) of the timestamps in the decisions, if
            stated. :meth:`check_utc_offset` compares it to the data.
    """
    decisions: tuple = ()
    utc_offset: int | None = None

    @classmethod
    def read(cls, path) -> DecisionLog:
        """Read a decision file (see the module docstring). An empty or
        missing ``[[decision]]`` list gives an empty log."""
        path = Path(path)
        return cls.from_toml(decode_toml(path.read_bytes(), str(path)), where=str(path))

    @classmethod
    def from_toml(cls, text: str, where: str = 'decision file') -> DecisionLog:
        """Read a decision log from TOML text, as :meth:`to_toml` writes it.
        ``where`` names the source in the error messages."""
        raw = parse_toml(text, where)
        unknown = sorted(set(raw) - {'utc_offset', 'decision'})
        if unknown:
            raise ValueError(f"{where}: unknown key(s) {unknown}. "
                             f"{did_you_mean(unknown, ('utc_offset', 'decision'))}")
        if not isinstance(raw.get('decision', []), list):
            number = next((f" line {i}:" for i, line in enumerate(text.splitlines(), start=1)
                           if re.match(r'\s*\[\s*decision\s*\]', line)), '')
            raise ValueError(f"{where}:{number} write [[decision]] with two brackets on each side.")
        decisions = []
        for i, d in enumerate(raw.get('decision', []), start=1):
            at = f"{where} decision {i}"
            unknown = sorted(set(d) - set(_KEYS))
            if unknown:
                raise ValueError(f"{at}: unknown key(s) {unknown}. {did_you_mean(unknown, _KEYS)}")
            missing = [k for k in ('variable', 'action', 'start', 'end', 'reason') if k not in d]
            if missing:
                raise ValueError(f"{at}: missing key(s) {missing}.")
            d = {k: (v.isoformat() if isinstance(v, (dt.date, dt.datetime)) else v)
                 for k, v in d.items()}
            try:
                decisions.append(Decision(**d))
            except ValueError as e:
                raise ValueError(f"{at}: {e}") from None
        return cls(decisions=tuple(decisions), utc_offset=raw.get('utc_offset'))

    def to_toml(self) -> str:
        """The log as TOML text, as :meth:`read` reads it."""
        lines = []
        if self.utc_offset is not None:
            lines += [f"utc_offset = {int(self.utc_offset)}", ""]
        for d in self.decisions:
            lines += _decision_lines(d) + [""]
        return '\n'.join(lines)

    def write(self, path) -> None:
        """Write the log to a TOML file (UTF-8)."""
        Path(path).write_text(self.to_toml(), encoding='utf-8')

    def add(self, variable: str, action: str, start: str, end: str, reason: str,
            author: str = '', decided: str | None = None, value: float | None = None
            ) -> DecisionLog:
        """Return a new log with one more decision at the end. ``decided``
        defaults to today."""
        decision = Decision(variable=variable, action=action, start=str(start), end=str(end),
                            reason=reason, author=author,
                            decided=decided or dt.date.today().isoformat(), value=value)
        return dataclasses.replace(self, decisions=self.decisions + (decision,))

    def remove(self, index: int) -> DecisionLog:
        """Return a new log without the decision at position ``index`` (0 is
        the first decision).

        Raises:
            IndexError: The log has no decision at ``index``.
        """
        if not 0 <= index < len(self.decisions):
            raise IndexError(f"The decision log has no decision {index} "
                             f"({len(self.decisions)} decisions).")
        return dataclasses.replace(
            self, decisions=self.decisions[:index] + self.decisions[index + 1:])

    def for_variable(self, variable: str) -> tuple:
        """The decisions on ``variable``, in order."""
        return tuple(d for d in self.decisions if d.variable == variable)

    def check_utc_offset(self, utc_offset) -> None:
        """Raise ``ValueError`` if the log states a UTC offset other than
        ``utc_offset``."""
        if self.utc_offset is not None and utc_offset is not None \
                and float(self.utc_offset) != float(utc_offset):
            raise ValueError(f"The decision log uses UTC offset {self.utc_offset}, the data "
                             f"{utc_offset}. All timestamps of a dataset must use one offset.")

    def apply(self, df: pd.DataFrame, skip: tuple = (),
              linked: Mapping | None = None) -> tuple[pd.DataFrame, tuple]:
        """Apply the decisions to ``df``, in order.

        Args:
            df: Data with a timestamp index. Not changed.
            skip: Variables to leave out (e.g. a flux whose removals are applied
                as a Level 3.2 test instead).
            linked: Columns calculated from another column, as ``{column:
                [(calculated column, factor, offset), ...]}`` with ``calculated
                = column * factor + offset``. A decision on the column also
                changes its calculated columns, for example ``VPD_F_kPa`` for a
                decision on ``VPD_F`` in hPa.

        Returns:
            The new data and one :class:`AppliedDecision` per decision that was
            not skipped. A decision on a variable that is not in ``df``, or
            one that changes no record with data, gives a warning: it may no
            longer fit the data.
        """
        out = df.copy()
        applied = []

        def assign(variable, mask, value) -> None:
            out.loc[mask, variable] = value
            for col, factor, offset in (linked or {}).get(variable, ()):
                if col in out.columns:
                    assign(col, mask, value * factor + offset)

        for d in self.decisions:
            if d.variable in skip:
                continue
            if d.variable not in out.columns:
                hint = did_you_mean(d.variable, out.columns)
                warn(f"Decision on {d.variable!r} ({d.start} to {d.end}): the variable is "
                     f"not in the data." + (f" {hint}" if hint else ''))
                applied.append(AppliedDecision(d, None))
                continue
            mask = d.mask(out.index)
            n = int((mask & out[d.variable].notna().to_numpy()).sum())
            assign(d.variable, mask, np.nan if d.action == 'remove' else d.value)
            applied.append(AppliedDecision(d, n))
            if not n:
                warn(applied[-1].no_records_text())
        return out, tuple(applied)

    def count(self, df: pd.DataFrame, variable: str) -> tuple:
        """One :class:`AppliedDecision` per decision on ``variable``, with the
        records with data in its period. Does not change anything. A decision
        with no record with data gives a warning, as in :meth:`apply`."""
        out = []
        for d in self.for_variable(variable):
            n = int((d.mask(df.index) & df[variable].notna().to_numpy()).sum())
            out.append(AppliedDecision(d, n))
            if not n:
                warn(out[-1].no_records_text())
        return tuple(out)

    def remove_dates(self, variable: str) -> list:
        """The removal periods of ``variable`` as ``[[start, end], ...]``
        timestamps (a bare end date runs to the end of the day), in the form of
        ``ManualRemoval(remove_dates=...)``. Valid for an index of middle
        timestamps, as in the flux chain."""
        return [list(_bounds(d.start, d.end)) for d in self.for_variable(variable)
                if d.action == 'remove']


def add_decision(path, variable: str, action: str, start: str, end: str, reason: str,
                 author: str = '', decided: str | None = None, value: float | None = None
                 ) -> DecisionLog:
    """Add one decision at the end of a decision file and return the new log.

    The text of the file stays as it is, comments included: the decision is
    added as a new ``[[decision]]`` table at the end of the file. A missing
    file is made. The arguments are those of :meth:`DecisionLog.add`.

    Raises:
        ValueError: The decision is not valid, or the file is not a valid
            decision file. The file is then not changed.
    """
    path = Path(path)
    text = decode_toml(path.read_bytes(), str(path)) if path.is_file() else ''
    log = DecisionLog.from_toml(text, where=str(path))
    new = log.add(variable=variable, action=action, start=start, end=end, reason=reason,
                  author=author, decided=decided, value=value)
    if text and not text.endswith('\n'):
        text += '\n'
    if text.strip() and not text.endswith('\n\n'):
        text += '\n'
    _write_checked(path, text + '\n'.join(_decision_lines(new.decisions[-1])) + '\n', new)
    return new


def remove_decision(path, index: int) -> DecisionLog:
    """Remove the decision at position ``index`` (0 is the first decision)
    from a decision file and return the new log.

    Only the lines of that ``[[decision]]`` table go. The other lines of the
    file stay as they are. Comment lines directly above the next table belong
    to the next table and stay.

    Raises:
        IndexError: The file has no decision at ``index``.
        ValueError: The file is not a valid decision file, or the table of the
            decision cannot be found in the text. The file is then not changed.
    """
    path = Path(path)
    text = decode_toml(path.read_bytes(), str(path))
    new = DecisionLog.from_toml(text, where=str(path)).remove(index)
    lines = text.splitlines(keepends=True)
    headers = [i for i, line in enumerate(lines) if line.lstrip().startswith('[')]
    tables = [i for i in headers if _is_decision_header(lines[i])]
    if len(tables) != len(new.decisions) + 1:
        raise ValueError(f"{path}: the [[decision]] tables cannot be found in the text. "
                         f"Edit the file in a text editor.")
    first = tables[index]
    end = next((i for i in headers if i > first), len(lines))
    # Comment and empty lines above the next table belong to it
    while end - 1 > first and (not lines[end - 1].strip() or lines[end - 1].lstrip().startswith('#')):
        end -= 1
    # The empty lines after the table go with it
    while end < len(lines) and not lines[end].strip():
        end += 1
    _write_checked(path, ''.join(lines[:first] + lines[end:]), new)
    return new


def _is_decision_header(line: str) -> bool:
    """True if ``line`` is the header of a ``[[decision]]`` table."""
    return line.strip().replace(' ', '').startswith('[[decision]]')


def _decision_lines(d: Decision) -> list:
    lines = ["[[decision]]"]
    for key in _KEYS:
        value = getattr(d, key)
        if value is None or value == '':
            continue
        lines.append(f"{key} = {_toml(value)}")
    return lines


def _write_checked(path: Path, text: str, expected: DecisionLog) -> None:
    """Write ``text`` only if it reads as ``expected``."""
    if DecisionLog.from_toml(text, where=str(path)) != expected:
        raise ValueError(f"{path}: the changed text does not give the expected decisions. "
                         f"The file is not changed. Edit it in a text editor.")
    path.write_bytes(encode_toml(text, path.read_bytes() if path.is_file() else b''))


def _toml(value) -> str:
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str) and _is_date(value):
        return value
    return json.dumps(str(value), ensure_ascii=False)


def _is_date(text: str) -> bool:
    try:
        dt.date.fromisoformat(text)
        return True
    except ValueError:
        return False


#: A date, or a date and a time. pandas reads other forms too, but "03.07.2024"
#: as 7 March.
_ISO_TIME = re.compile(r'\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?)?')


def _timestamp(text) -> pd.Timestamp:
    text = str(text).strip()
    if _ISO_TIME.fullmatch(text):
        try:
            return pd.Timestamp(text)
        except ValueError:  # for example month 13
            pass
    raise ValueError(f"{text!r} is not a valid date. Write YYYY-MM-DD, or YYYY-MM-DD hh:mm "
                     f"with a time, for example 2024-07-03 or 2024-07-03 14:30.")


def _bounds(start: str, end: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Period as two timestamps; a bare date as end runs to the end of the day."""
    lo, hi = _timestamp(start), _timestamp(end)
    if _is_date(str(end)):
        hi = hi + pd.Timedelta(days=1) - pd.Timedelta(1, 'ns')
    return lo, hi


def period_bounds(start, end) -> tuple[pd.Timestamp, pd.Timestamp]:
    """First and last moment of a decision period. A bare date as ``end``
    includes the whole day.

    Raises:
        ValueError: A text is not a valid date (``YYYY-MM-DD``, optional with a time).
    """
    return _bounds(str(start), str(end))


def selected_period(index: pd.DatetimeIndex, lo, hi) -> tuple[str, str]:
    """Start and end of a decision for a period selected in a plot.

    The start and the end are the nearest limits between two records, so the
    decision covers the records with their middle between ``lo`` and ``hi``. A
    period of whole days gives dates without a time.

    Args:
        index: Timestamps of the data.
        lo: First selected moment.
        hi: Last selected moment.

    Returns:
        ``(start, end)`` as text, for :func:`add_decision`.
    """
    middle = _middle(index)
    step = pd.Timedelta(index.freq) if index.freq is not None else pd.Series(index).diff().median()
    origin = middle[0] - step / 2

    def limit(time) -> pd.Timestamp:
        n = round((pd.Timestamp(time) - origin) / step)
        return origin + min(max(n, 0), len(index)) * step

    start, end = limit(lo), limit(hi)
    if end <= start:  # less than one record: the record at this place
        start = min(start, origin + (len(index) - 1) * step)
        end = start + step
    if start == start.normalize() and end == end.normalize():
        return f"{start:%Y-%m-%d}", f"{end - pd.Timedelta(days=1):%Y-%m-%d}"
    return f"{start:%Y-%m-%d %H:%M}", f"{end:%Y-%m-%d %H:%M}"


def _middle(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    name = index.name
    if name not in ('TIMESTAMP_START', 'TIMESTAMP_END') or len(index) < 2:
        return index
    step = (pd.Timedelta(index.freq) if index.freq is not None
            else pd.Series(index).diff().median())
    half = step / 2
    return index + half if name == 'TIMESTAMP_START' else index - half
