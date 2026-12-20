"""
ML: TEST RECORDS FROM ARTIFICIAL GAPS
=====================================

Hold out the test records of a gap-filling model as artificial gaps with the lengths of the
real gaps of the target, and score the predictions by gap length and by day and night.

Part of the diive library: https://github.com/holukas/diive
"""

import numpy as np
import pandas as pd
from pandas import DataFrame, Series

#: Gap-length classes of :func:`gap_class_scores`: label and longest gap of the class.
GAP_CLASSES = (
    ('1 record', None),
    ('up to 6 h', pd.Timedelta('6h')),
    ('6 h to 1 d', pd.Timedelta('1D')),
    ('longer than 1 d', None),
)

#: A cell of :func:`gap_class_scores` with fewer gaps than this is flagged.
MIN_GAPS_PER_CELL = 5

# Random start positions tried for one gap before the exact search over all positions.
_TRIES_PER_GAP = 64


def record_step(index: pd.DatetimeIndex) -> pd.Timedelta:
    """Return the time step of the records: the index frequency, else the median step."""
    if getattr(index, 'freq', None) is not None:
        return pd.Timedelta(index.freq)
    if len(index) < 2:
        raise ValueError("The index needs at least two timestamps to find the time step.")
    return pd.Timedelta(int(np.median(np.diff(index.asi8))), unit='ns')


def _free_run(available: np.ndarray) -> np.ndarray:
    """For each position, the number of available positions from it to the next unavailable one."""
    m = available.size
    pos = np.arange(m)
    next_unavailable = np.minimum.accumulate(np.where(available, m, pos)[::-1])[::-1]
    return next_unavailable - pos


def _runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start positions and lengths of the runs of True in ``mask``."""
    edges = np.diff(np.concatenate(([0], mask.view(np.int8), [0])))
    starts = np.flatnonzero(edges == 1)
    return starts, np.flatnonzero(edges == -1) - starts


def gap_shaped_test_records(target: Series,
                            test_size: float = 0.25,
                            max_gap: str | pd.Timedelta = '14D',
                            random_state: int | None = None) -> DataFrame:
    """Select the test records of a gap-filling model as artificial gaps.

    A random split of single records is easy for a gap-filling model: the measured
    neighbours 30 min before and after a test record are in the training data. Real gaps are
    hours or days long. This function holds out whole runs of records instead, so the test
    score describes the error for gaps like the real gaps of the dataset (Irvin et al. 2021,
    https://doi.org/10.1016/j.agrformet.2021.108528).

    The method:

    1. Find the real gaps of ``target``: the runs of missing values with a measured value
       on both sides. Gaps at the start and at the end of the record are not used.
    2. Draw gap lengths from the real gaps. Each real gap has the same probability, so that
       the long gaps get their share of the missing records. Real gaps longer than
       ``max_gap`` are not drawn.
    3. Put each artificial gap at a random position. Artificial gaps do not overlap or
       touch each other, but they can overlap or touch real gaps. The measured records
       inside the artificial gaps are the test records.
    4. Stop when the artificial gaps hold ``test_size`` of the measured records.

    A model sees a test record and the real gaps next to it as one gap. The returned gap
    length is the length of this merged gap, so it is often longer than the drawn length.
    If ``target`` has no real gap of ``max_gap`` or shorter, the drawn gaps are one day long
    (or ``max_gap``, if it is shorter).

    Args:
        target: Series on a regular time grid, with missing values (NaN) at the real gaps.
        test_size: Share of the measured records in the artificial gaps. The result is close
            to ``test_size``: the last gap can make it a little larger. In a short record
            with many real gaps there can be too little room for all gaps, and the share
            is then smaller.
        max_gap: Longest drawn gap. Default 14 days.
        random_state: Seed of the random draws. None gives a new draw for each call.

    Returns:
        DataFrame with the timestamps of the test records as index, in time order, and two
        columns: ``GAP_ID`` (number of the merged gap, from 0) and ``GAP_LENGTH`` (length of
        the merged gap, number of records).

    Example::

        test = gap_shaped_test_records(df['NEE'], test_size=0.25, random_state=42)
        model = XGBoostTS(input_df=df, target_col='NEE', test_records=test)
    """
    if not 0 < test_size < 1:
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}.")
    valid = target.notna().to_numpy()
    m = valid.size
    step = record_step(target.index)
    max_len = max(1, int(pd.Timedelta(max_gap) // step))

    gap_starts, gap_lengths = _runs(~valid)
    interior = (gap_starts > 0) & (gap_starts + gap_lengths < m)
    pool = gap_lengths[interior & (gap_lengths <= max_len)]
    if pool.size == 0:
        pool = np.array([max(1, min(max_len, int(pd.Timedelta('1D') // step)))])
    budget = int(round(test_size * valid.sum()))

    # Number of measured records before each position: the measured records of a span in O(1).
    measured_before = np.concatenate(([0], np.cumsum(valid)))
    # Free positions: not in an artificial gap. One free position at each end lets a gap
    # start at the first or end at the last record. Positions here are shifted by one.
    free = _free_run(np.ones(m + 2, dtype=bool))
    test = np.zeros(m, dtype=bool)

    # The loop runs once per gap (thousands of times), so it uses scalar operations and random
    # numbers drawn in batches: small numpy calls would cost more than the work they do.
    rng = np.random.default_rng(random_state)
    total = 0
    longest_possible = int(pool.max())  # lowered when a length finds no free span
    shortest = int(pool.min())
    draws = rng.choice(pool, size=1024).tolist()
    uniform = rng.random(8192).tolist()
    i_draw = i_uni = 0
    back = np.arange(max_len + 2, 0, -1)  # distances to the gap start, for the update below
    while total < budget and longest_possible >= shortest:
        if i_draw == len(draws):
            draws = rng.choice(pool, size=len(draws)).tolist()
            i_draw = 0
        length = draws[i_draw]
        i_draw += 1
        if length > longest_possible:
            continue
        need = length + 2  # the gap and one free position on each side
        span = m + 3 - need  # number of possible positions of the free position before the gap
        before = -1
        for _ in range(_TRIES_PER_GAP):
            if i_uni == len(uniform):
                uniform = rng.random(len(uniform)).tolist()
                i_uni = 0
            b = int(uniform[i_uni] * span)
            i_uni += 1
            if free[b] >= need:
                before = b
                break
        if before < 0:
            candidates = np.flatnonzero(free[:span] >= need)
            if candidates.size == 0:
                longest_possible = length - 1
                continue
            before = int(candidates[rng.integers(candidates.size)])
        start = before + 1  # first position of the gap in the shifted array
        free[start:start + length] = 0
        # Free spans that started before the gap now end at it. Spans that start further
        # back than max_len + 2 stay long enough for every gap, so they need no update.
        lo = max(0, start - max_len - 2)
        free[lo:start] = np.minimum(free[lo:start], back[max_len + 2 - (start - lo):])
        first, end = start - 1, start - 1 + length  # positions in target
        test[first:end] = valid[first:end]
        total += int(measured_before[end] - measured_before[first])

    # The gap a model sees: the run of records that are missing or held out for the test.
    run_starts, run_lengths = _runs(test | ~valid)
    run_id = np.repeat(np.arange(run_starts.size), run_lengths)
    run_len = np.repeat(run_lengths, run_lengths)
    in_run = np.zeros(m, dtype=bool)
    in_run[np.repeat(run_starts, run_lengths) + _ranges(run_lengths)] = True
    positions = np.flatnonzero(test)
    rank = np.cumsum(in_run) - 1  # position of each record among the records in a run
    ids = run_id[rank[positions]]
    _, ids = np.unique(ids, return_inverse=True)
    out = DataFrame({'GAP_ID': ids.astype('int64'),
                     'GAP_LENGTH': run_len[rank[positions]].astype('int64')},
                    index=target.index[positions])
    out.attrs['step'] = step
    return out


def _ranges(lengths: np.ndarray) -> np.ndarray:
    """Concatenated ranges 0..length-1 for each length, without a Python loop."""
    offsets = np.repeat(np.cumsum(lengths) - lengths, lengths)
    return np.arange(int(lengths.sum())) - offsets


def gap_class_scores(observed: Series,
                     predicted: Series,
                     test_gaps: DataFrame,
                     night: Series | None = None,
                     step: pd.Timedelta | None = None) -> DataFrame:
    """Score test predictions by gap length and, with ``night``, by day and night.

    The gap-length classes are 1 record, up to 6 h, 6 h to 1 d and longer than 1 d. The
    duration of a gap is its number of records times the time step of the records.

    Args:
        observed: Measured values of the test records.
        predicted: Predicted values of the test records, with the index of ``observed``.
        test_gaps: ``GAP_ID`` and ``GAP_LENGTH`` of the test records, as from
            :func:`gap_shaped_test_records`.
        night: Optional flag, 1 (or True) at night and 0 (or False) by day. A record with a
            missing flag is only in the rows of the period ``all``.
        step: Time step of the records. Default: from ``test_gaps``.

    Returns:
        DataFrame with the index levels ``period`` (all, day, night) and ``gap_class`` (all
        and the four classes), and the columns ``n_gaps``, ``n``, ``MAE``, ``RMSE``, ``bias``
        (mean of predicted minus observed) and ``few_gaps`` (True for fewer than 5 gaps). A
        cell without test records is not in the table.
    """
    idx = observed.index
    obs = observed.to_numpy(dtype=float)
    err = predicted.reindex(idx).to_numpy(dtype=float) - obs
    gaps = test_gaps.reindex(idx)
    gap_id = gaps['GAP_ID'].to_numpy()
    length = gaps['GAP_LENGTH'].to_numpy(dtype=float)
    step = _step_of(test_gaps, step)

    duration = length * step.value
    cls = np.full(idx.size, len(GAP_CLASSES) - 1)
    cls[duration <= pd.Timedelta('1D').value] = 2
    cls[duration <= pd.Timedelta('6h').value] = 1
    cls[length == 1] = 0

    periods = {'all': np.ones(idx.size, dtype=bool)}
    if night is not None:
        flag = night.reindex(idx).to_numpy(dtype=float)
        periods['day'] = flag == 0
        periods['night'] = flag == 1

    rows, keys = [], []
    for period, in_period in periods.items():
        cells = [('all', in_period)] + [(label, in_period & (cls == k))
                                        for k, (label, _) in enumerate(GAP_CLASSES)]
        for label, mask in cells:
            if not mask.any():
                continue
            e = err[mask]
            n_gaps = np.unique(gap_id[mask]).size
            rows.append((n_gaps, int(mask.sum()), float(np.mean(np.abs(e))),
                         float(np.sqrt(np.mean(e ** 2))), float(np.mean(e)),
                         n_gaps < MIN_GAPS_PER_CELL))
            keys.append((period, label))
    return DataFrame(rows, index=pd.MultiIndex.from_tuples(keys, names=['period', 'gap_class']),
                     columns=['n_gaps', 'n', 'MAE', 'RMSE', 'bias', 'few_gaps'])


def _step_of(test_gaps: DataFrame, step: pd.Timedelta | None) -> pd.Timedelta:
    # The test records alone are not on a regular grid, so the step comes from the draw.
    if step is not None:
        return pd.Timedelta(step)
    return test_gaps.attrs.get('step') or record_step(test_gaps.index)


def describe_test_gaps(test_gaps: DataFrame, n_measured: int,
                       step: pd.Timedelta | None = None) -> str:
    """Return one line that describes the artificial gaps of a test set, for reports."""
    if test_gaps.empty:
        return "no artificial gaps"
    step = _step_of(test_gaps, step)
    lengths = test_gaps.groupby('GAP_ID', sort=False)['GAP_LENGTH'].first().to_numpy()
    median = pd.Timedelta(int(step.value * float(np.median(lengths))), unit='ns')
    longest = pd.Timedelta(int(step.value * int(lengths.max())), unit='ns')
    share = 100 * len(test_gaps) / max(1, n_measured)
    return (f"{lengths.size} gaps with test records, median gap length {_fmt(median)}, "
            f"longest {_fmt(longest)}, {share:.0f} % of the measured records")


def _fmt(td: pd.Timedelta) -> str:
    hours = td / pd.Timedelta('1h')
    return f"{hours / 24:.1f} d" if hours >= 48 else f"{hours:g} h"
