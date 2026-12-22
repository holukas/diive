"""
POSTPROCESSINGCHAIN.REVIEW: PERIODS AND RESULTS THAT NEED A DECISION
====================================================================

After a chain run, :func:`review_queue` lists the periods and results that a
person should look at, ranked by the number of records they affect. Each item
converts to an entry of the decision log
(:class:`~diive.preprocessing.decisions.DecisionLog`), with the reason left for
the person who decides.

The queue uses only what the run already holds, with no new runs. Four checks:

- ``'qcf'``: periods (days, or blocks of ``qcf_period_days`` days) in which the
  QCF rejects a large share of the measured records, for daytime and nighttime
  separately (the chain's ``NIGHTTIME`` column). Consecutive periods are one
  item.
- ``'gaps'``: long gaps in the flux before gap-filling, in the u* scenario
  nearest the 50th percentile.
- ``'budget'``: years in which the annual sums of the u* scenarios and the
  gap-filling methods (NEE) or partitioning variants (GPP, RECO) spread widely
  (:func:`~diive.flux.postprocessingchain.budget.annual_budget`).
- ``'ustar'``: years in which the u* threshold detection found no threshold.

The thresholds are arguments with stated defaults. They are starting points,
not recommendations: what needs a decision depends on the site and the data.

The rank of an item is the number of records it affects: the rejected records
(``'qcf'``), the missing records (``'gaps'``), the gap-filled records of the
year (``'budget'``) or the records with a measured flux in the year
(``'ustar'``). It is a cheap proxy for the effect on the results, not the
effect itself.

:func:`item_view` gives the series to show for an item, cut to its period.
:func:`covering_decisions` gives the decisions of a log that already cover
an item.

Example::

    from diive.flux.postprocessingchain import DecisionLog, review_queue, review_table

    queue = review_queue(data)
    print(review_table(queue))
    log = DecisionLog.read('decisions.toml')
    log = log.add(**queue[0].decision_args(reason='analyser window dirty', author='LH'))
    log.write('decisions.toml')

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from diive.core.utils.console import info

#: Checks :func:`review_queue` runs by default.
CHECKS = ('qcf', 'gaps', 'budget', 'ustar')

_KIND_ORDER = {'ustar_failed': 0, 'budget_spread': 1, 'long_gap': 2, 'qcf_rejection': 3}


@dataclass(frozen=True)
class ReviewItem:
    """One period or result that needs a decision.

    Attributes:
        kind: ``'qcf_rejection'``, ``'long_gap'``, ``'budget_spread'`` or
            ``'ustar_failed'``.
        variable: The variable the item is about (a column, or ``'NEE'``,
            ``'GPP'``, ``'RECO'`` for an annual sum).
        start: First moment of the period, a date (whole days) or an ISO
            timestamp, in the form the decision log reads.
        end: Last moment of the period. A bare date includes the whole day.
        measure: The value the check found: the rejected share (0-1), the gap
            length in days, the range of the annual sums or the number of
            valid bootstrap thresholds.
        measure_name: What ``measure`` is, with its unit.
        rank: Number of records the item affects (see the module docstring).
        suggestion: What to check and the possible decisions, in words.
        decision_variable: Input column a decision on this item applies to,
            by default the flux (``data.meta.fluxcol``).
        part: ``'daytime'`` or ``'nighttime'`` for ``'qcf_rejection'``, else
            empty.
    """
    kind: str
    variable: str
    start: str
    end: str
    measure: float
    measure_name: str
    rank: int
    suggestion: str
    decision_variable: str
    part: str = ''

    def decision_args(self, reason: str = '', author: str = '', action: str = 'remove',
                      value: float | None = None, start: str | None = None,
                      end: str | None = None, variable: str | None = None) -> dict:
        """Keyword arguments for :meth:`DecisionLog.add
        <diive.preprocessing.decisions.DecisionLog.add>`.

        The reason is left to the person who decides: ``DecisionLog.add``
        refuses an empty reason. A decision covers day and night of its
        period. To narrow or widen it, give ``start`` and ``end``.

        Args:
            reason: Why, in a few words.
            author: Who decided.
            action: ``'remove'`` (default) or ``'set_value'``.
            value: The value for ``action='set_value'``.
            start: Start of the period. Default: the item's start.
            end: End of the period. Default: the item's end.
            variable: Column. Default: ``decision_variable``.

        Returns:
            ``dict`` for ``log.add(**args)``.
        """
        return {'variable': variable or self.decision_variable, 'action': action,
                'start': start or self.start, 'end': end or self.end, 'reason': reason,
                'author': author, 'value': value}

    def to_dict(self) -> dict:
        """The item as a ``dict``."""
        return asdict(self)


def covering_decisions(item: ReviewItem, log) -> tuple:
    """The decisions of ``log`` on the item's ``decision_variable`` whose
    period overlaps the period of the item.

    Args:
        item: A :class:`ReviewItem`.
        log: A :class:`~diive.preprocessing.decisions.DecisionLog`.

    Returns:
        ``tuple`` of :class:`~diive.preprocessing.decisions.Decision`, in the
        order of the log.
    """
    return tuple(d for d in log.for_variable(item.decision_variable)
                 if d.overlaps(item.start, item.end))


def item_view(data, item: ReviewItem, margin_days: float = 3.0):
    """The series to show for a review item, cut to its period.

    - ``'qcf_rejection'``: the flux after the QCF of the last QCF level that
      ran, the flux before it as reference (the rejected records are marked).
    - ``'long_gap'`` and ``'budget_spread'`` of NEE: the gap-filled flux of
      the main method in the u* scenario nearest the 50th percentile, the
      measured flux as reference. Before Level 4.1: the measured flux only.
    - ``'budget_spread'`` of GPP or RECO: the first partitioning variant in
      that u* scenario.
    - ``'ustar_failed'``: the flux after the last QCF level that ran.

    Args:
        data: Chain result (``FluxLevelData``), the one the queue came from.
        item: A :class:`ReviewItem` of :func:`review_queue`.
        margin_days: Days before and after the period, for the items that
            are not whole years. Default 3.

    Returns:
        :class:`~diive.flux.postprocessingchain.resultview.LevelView`, None
        if the run has no series for the item.
    """
    from diive.flux.postprocessingchain.resultview import FILLED, REMOVED, LevelView
    whole_year = item.kind in ('budget_spread', 'ustar_failed')
    lo, hi = pd.Timestamp(item.start), pd.Timestamp(item.end)
    if len(item.end) == 10:  # a bare date includes the whole day
        hi = hi + pd.Timedelta(days=1) - pd.Timedelta(1, 'ns')
    if not whole_year:
        lo, hi = lo - pd.Timedelta(days=margin_days), hi + pd.Timedelta(days=margin_days)

    def cut(series):
        return None if series is None else series.loc[lo:hi]

    if item.kind == 'qcf_rejection':
        qcf = _last_qcf(data)
        if qcf is None:
            return None
        return LevelView(f"{item.variable} after the QCF, day and night (the item is about "
                         f"the {item.part} records)",
                         cut(qcf.filteredseries), reference=cut(qcf.series), marks=REMOVED)
    if item.kind == 'ustar_failed':
        qcf = _last_qcf(data)
        series = qcf.filteredseries if qcf is not None else data.fpc_df[data.meta.fluxcol]
        return LevelView(f"{data.meta.fluxcol} in {item.start[:4]}", cut(series))
    found = _scenario_series(data)
    if found is None:
        return None
    scen, measured = found
    if item.kind == 'budget_spread' and item.variable != data.meta.outname:
        for variant, by_scen in data.partitioned_cols().items():
            col = next((c for c in by_scen.get(scen, ()) if c.startswith(f'{item.variable}_')),
                       None)
            if col is not None:
                return LevelView(f"{item.variable}, {variant}, {scen}", cut(data.fpc_df[col]))
        return None
    cols = data.gapfilled_cols() if data.levels.has_level41() else {}
    method = data.main_gapfill_method() if cols else None
    col = cols.get(method, {}).get(scen) if method else None
    if col is None:
        return LevelView(f"{measured.name}, measured ({scen})", cut(measured))
    return LevelView(f"Gap-filled flux, {method.upper()}, {scen}", cut(data.fpc_df[col]),
                     reference=cut(measured.rename('measured')), marks=FILLED)


def _last_qcf(data):
    """The QCF result of the last QCF level that ran, None if none ran."""
    for level in ('L3.2', 'L3.1', 'L2'):
        qcf = getattr(data.levels, _QCF_LEVELS[level])
        if qcf is not None:
            return qcf
    return None


def review_table(items) -> pd.DataFrame:
    """The items of :func:`review_queue` as a table, one row per item, in
    queue order."""
    columns = [f.name for f in ReviewItem.__dataclass_fields__.values()]
    return pd.DataFrame([i.to_dict() for i in items], columns=columns)


def review_queue(data, checks=CHECKS, qcf_level: str | None = None, qcf_period_days: int = 1,
                 qcf_max_rejected: float = 0.5, qcf_min_records: int = 10,
                 gap_min_days: float = 7.0, budget_max_spread: float = 0.25,
                 max_items: int | None = None, verbose: int | bool | None = None
                 ) -> list[ReviewItem]:
    """Periods and results of a chain run that need a decision, ranked by the
    number of records they affect.

    See the module docstring for the checks and the rank. A check whose level
    did not run is skipped.

    Args:
        data: Chain result (``FluxLevelData``).
        checks: Checks to run, any of ``'qcf'``, ``'gaps'``, ``'budget'``,
            ``'ustar'``. Default: all.
        qcf_level: QCF to check, ``'L2'``, ``'L3.1'`` or ``'L3.2'``. ``None``
            (default): the last of them that ran.
        qcf_period_days: Length of the periods in days. Default 1.
        qcf_max_rejected: A period is listed when the QCF rejects at least this
            share of its measured records. Default 0.5.
        qcf_min_records: Periods with fewer measured records (daytime or
            nighttime) are not checked. Default 10.
        gap_min_days: Shortest gap listed, in days. Default 7.
        budget_max_spread: A year is listed when the range of its annual sums
            (highest minus lowest member) is at least this fraction of the
            absolute median. Default 0.25. Near a median of zero (an NEE close
            to neutral) the fraction is large even for a small range.
        max_items: Keep only the first items of the queue. ``None``: all.
        verbose: Console verbosity.

    Returns:
        List of :class:`ReviewItem`, highest rank first.

    Raises:
        ValueError: An unknown check or QCF level.
    """
    if isinstance(checks, str):
        checks = (checks,)
    unknown = [c for c in checks if c not in CHECKS]
    if unknown:
        raise ValueError(f"review_queue: unknown check(s) {unknown}. Valid: {list(CHECKS)}.")
    items = []
    if 'qcf' in checks:
        items += _qcf_items(data, qcf_level, qcf_period_days, qcf_max_rejected, qcf_min_records)
    if 'gaps' in checks:
        items += _gap_items(data, gap_min_days)
    if 'budget' in checks:
        items += _budget_items(data, budget_max_spread)
    if 'ustar' in checks:
        items += _ustar_items(data)
    items.sort(key=lambda i: (-i.rank, _KIND_ORDER[i.kind], i.start))
    if max_items is not None:
        items = items[:max_items]
    info(f"Review queue: {len(items)} item(s) from the checks {list(checks)}.", verbose=verbose)
    return items


# ---------------------------------------------------------------- QCF

_QCF_LEVELS = {'L2': 'level2_qcf', 'L3.1': 'level31_qcf', 'L3.2': 'level32_qcf'}


def _qcf_items(data, level, period_days, max_rejected, min_records) -> list:
    if level is None:
        found = [lv for lv in ('L3.2', 'L3.1', 'L2')
                 if getattr(data.levels, _QCF_LEVELS[lv]) is not None]
        if not found:
            return []
        level = found[0]
    elif level not in _QCF_LEVELS:
        raise ValueError(f"review_queue: unknown QCF level {level!r}. "
                         f"Valid: {list(_QCF_LEVELS)}.")
    qcf = getattr(data.levels, _QCF_LEVELS[level])
    if qcf is None:
        return []
    if int(period_days) < 1:
        raise ValueError("review_queue: qcf_period_days must be 1 or more.")
    measured = qcf.series.notna()
    rejected = measured & qcf.filteredseries.isna()
    night = data.fpc_df[data.meta.night_col].reindex(measured.index) == 1
    # One origin for day and night, so the periods of both parts coincide
    origin = measured.index.normalize().min()
    items = []
    for part, mask in (('daytime', ~night), ('nighttime', night)):
        items += _qcf_periods(measured[mask], rejected[mask], part, str(qcf.series.name),
                              level, data.meta.fluxcol, origin, int(period_days),
                              max_rejected, min_records)
    return items


def _qcf_periods(measured, rejected, part, variable, level, fluxcol, first, period_days,
                 max_rejected, min_records) -> list:
    if not len(measured):
        return []
    block = ((measured.index.normalize() - first).days // period_days).to_numpy()
    n_meas = measured.groupby(block).sum()
    n_rej = rejected.groupby(block).sum()
    flagged = ((n_meas >= min_records) & (n_rej >= max_rejected * n_meas)).sort_index()
    items = []
    run = []
    for b in list(flagged.index[flagged]) + [None]:
        if run and (b is None or b != run[-1] + 1):
            meas, rej = int(n_meas.loc[run].sum()), int(n_rej.loc[run].sum())
            start = first + pd.Timedelta(days=run[0] * period_days)
            end = first + pd.Timedelta(days=(run[-1] + 1) * period_days - 1)
            items.append(ReviewItem(
                kind='qcf_rejection', variable=variable, part=part,
                start=start.date().isoformat(), end=end.date().isoformat(),
                measure=rej / meas, measure_name=f'rejected share of the {part} records',
                rank=rej, decision_variable=fluxcol,
                suggestion=(f"The {level} QCF rejects {rej} of {meas} measured {part} records "
                            f"({rej / meas:.0%}). Check the period for an instrument problem. "
                            f"If the accepted records are also suspect, remove the period. "
                            f"Else keep it as it is.")))
            run = []
        if b is not None:
            run.append(b)
    return items


# ---------------------------------------------------------------- gaps

def _scenario_series(data) -> tuple[str, pd.Series] | None:
    """The flux before gap-filling in the u* scenario nearest the 50th
    percentile, and the scenario label."""
    from diive.flux.postprocessingchain.levels._shared import middle_scenario
    targets = data.nongapfilled_cols() if data.levels.has_level41() else {}
    if targets:
        by_scenario = {}
        for scen_cols in targets.values():
            for scen, col in scen_cols.items():
                by_scenario.setdefault(scen, col)
        scen = middle_scenario(data, list(by_scenario))
        return scen, data.fpc_df[by_scenario[scen]]
    filtered = data.levels.filteredseries_level33_qcf
    if filtered:
        scen = middle_scenario(data, list(filtered))
        return scen, filtered[scen]
    return None


def _gap_items(data, min_days) -> list:
    found = _scenario_series(data)
    if found is None:
        return []
    scen, series = found
    missing = series.isna().to_numpy()
    if not missing.any():
        return []
    step = series.index.to_series().diff().median()
    edges = np.diff(np.concatenate(([0], missing.astype(int), [0])))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    items = []
    for a, b in zip(starts, ends):
        n = int(b - a)
        days = n * step / pd.Timedelta(days=1)
        if days < min_days:
            continue
        items.append(ReviewItem(
            kind='long_gap', variable=str(series.name),
            start=series.index[a].isoformat(sep=' '), end=series.index[b - 1].isoformat(sep=' '),
            measure=float(days), measure_name='gap length (days)', rank=n,
            decision_variable=data.meta.fluxcol,
            suggestion=(f"Gap of {days:.1f} days ({n} records) in the flux before "
                        f"gap-filling (u* scenario {scen}). Check whether the gap-filled "
                        f"values are plausible and whether the records next to the gap are "
                        f"valid. To remove records next to the gap, pass start and end to "
                        f"decision_args().")))
    return items


# ---------------------------------------------------------------- budget

def _budget_items(data, max_spread) -> list:
    from diive.flux.postprocessingchain.budget import PARTITIONED, annual_budget, annual_units
    if not data.levels.has_level41():
        return []
    gain, units = annual_units(data) or (1.0, '')
    variables = [data.meta.outname]
    if data.levels.has_level42():
        variables += list(PARTITIONED)
    found = _scenario_series(data)
    filled = (found[1].isna().groupby(found[1].index.year).sum()
              if found is not None else pd.Series(dtype=int))
    items = []
    for var in variables:
        b = annual_budget(data, variable=None if var == data.meta.outname else var,
                          gain=gain, units=units)
        for year, row in b.table.iterrows():
            if row['n'] < 2 or not np.isfinite(row['max'] - row['min']):
                continue
            spread = row['max'] - row['min']
            rel = spread / abs(row['median']) if row['median'] else np.inf
            if not spread > 0 or rel < max_spread:
                continue
            shares = {s: row[f'share_{s}'] for s in b.sources if np.isfinite(row[f'share_{s}'])}
            u = f" {units}" if units else ""
            text = (f"Annual {var} {year} ranges from {row['min']:,.1f} to "
                    f"{row['max']:,.1f}{u} over {int(row['n'])} members "
                    f"({rel:.0%} of the absolute median)")
            if shares:
                top = max(shares, key=shares.get)
                text += f". The largest share of the variance comes from the {_SOURCE[top]} " \
                        f"({shares[top]:.0%})"
            if not row['complete']:
                text += ". The year is incomplete"
            text += (". Compare the members in the periods where they differ. A removal of "
                     "bad records there can reduce the range.")
            items.append(ReviewItem(
                kind='budget_spread', variable=var,
                start=f"{year}-01-01", end=f"{year}-12-31", measure=float(spread),
                measure_name=f"range of the annual sums{f' ({units})' if units else ''}",
                rank=int(filled.get(year, 0)), decision_variable=data.meta.fluxcol,
                suggestion=text))
    return items


_SOURCE = {'ustar': 'u* threshold', 'gapfilling': 'gap-filling method',
           'partitioning': 'partitioning variant'}


# ---------------------------------------------------------------- u*

def _ustar_items(data) -> list:
    det = data.levels.ustar_detection
    stats = getattr(det, 'annual_stats_', None)
    if stats is None:
        return []
    failures = getattr(det, 'failures_', {}) or {}
    samples = getattr(det, 'samples_', {}) or {}
    flux = data.fpc_df[data.meta.fluxcol]
    measured = flux.notna().groupby(flux.index.year).sum()
    items = []
    for year, row in stats.iterrows():
        if not row.isna().all():
            continue
        reasons = failures.get(year, {})
        why = ", ".join(f"{m.upper()}: {r}" for m, r in reasons.items()) if reasons else ""
        n_valid = int(sum(np.isfinite(np.asarray(s, dtype=float)).sum()
                          for s in samples.get(year, {}).values()))
        text = f"The u* threshold detection found no threshold for {year}"
        text += f" ({why})." if why else "."
        text += (" Check the nighttime records of the year (u*, flux, temperature). Either "
                 "give the threshold of the year (run_level33_ustar_detection(thresholds=...)) "
                 "or use a constant threshold from the other years.")
        items.append(ReviewItem(
            kind='ustar_failed', variable=data.meta.ustarcol,
            start=f"{year}-01-01", end=f"{year}-12-31", measure=float(n_valid),
            measure_name='valid bootstrap thresholds', rank=int(measured.get(year, 0)),
            decision_variable=data.meta.fluxcol, suggestion=text))
    return items
