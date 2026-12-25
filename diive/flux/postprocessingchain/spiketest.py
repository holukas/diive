"""
POSTPROCESSINGCHAIN.SPIKETEST: SYNTHETIC SPIKE TEST FOR THE OUTLIER SETTINGS
============================================================================

Checks the Level 3.2 outlier settings on the data they screen. Artificial
spikes of known size are added to a copy of the input of the Hampel filter (the
flux after the Level 3.1 quality flag and after the Level 3.2 tests before the
Hampel filter, such as the absolute limits), the Hampel filter of the chain runs on the
copy with the same settings, and the result says how many spikes were found
and how many real records the settings remove. The real data are not changed.

Spike sizes are multiples of the robust standard deviation of the double
differences of the flux (``1.4826 * MAD``), the quantity the Hampel filter
of the chain tests (Papale et al. 2006). A spike of height ``h`` changes the
double difference of its record by ``2 h``. Each spike is added to one
record whose two neighbours on each side have data, and spikes are at least
three records apart, so that every spike is seen on its own. By default the
spikes are 1 % of the records with data: many more spikes widen the robust
spread in the filter window and hide each other.

A spike also changes the double differences of the record before and after
it (by ``-h``), so the filter can remove these two neighbours with the spike.
The result counts them apart from the other real records.

Example::

    from diive.flux.postprocessingchain import spike_test

    result = spike_test(data, n_spikes=200)
    print(result.summary())
    result.by_size

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

#: Hampel settings of run_chain and their FluxConfig overrides.
_CONFIG_KEYS = {'outlier_window_length': 'window_length',
                'outlier_sigma_daytime': 'n_sigma_daytime',
                'outlier_sigma_nighttime': 'n_sigma_nighttime'}
_MIN_GAP = 3  # records between two spikes


@dataclass(frozen=True, eq=False)
class SpikeTestResult:
    """Result of :func:`spike_test`.

    Attributes:
        spikes: One row per spike: ``size_sd`` (size in robust standard
            deviations of the double differences), ``added`` (value added to
            the flux), ``night`` (True at night) and ``found`` (removed by the
            outlier settings). The index is the timestamp of the record.
        by_size: Spikes found per size class: ``n``, ``found``, ``rate``.
        by_period: The same for daytime and nighttime.
        records: Records with data in the input of the Hampel filter.
        removed_real: Real records the settings remove from the data without
            spikes, as Level 3.2 does.
        removed_real_with_spikes: Real records (not spikes) removed from the
            copy with spikes. More than ``removed_real`` means the spikes
            pull good records out with them, fewer means they hide outliers.
        removed_neighbours: Of ``removed_real_with_spikes``, the records
            next to a spike that are kept in the data without spikes.
        settings: The Hampel settings used.
        sd_doublediff: Robust standard deviation of the double differences
            (flux units), the unit of ``size_sd``.
    """
    spikes: pd.DataFrame
    by_size: pd.DataFrame
    by_period: pd.DataFrame
    records: int
    removed_real: int
    removed_real_with_spikes: int
    removed_neighbours: int = 0
    settings: dict = field(default_factory=dict)
    sd_doublediff: float = np.nan

    @property
    def detection_rate(self) -> float:
        """Share of the spikes the settings found."""
        return float(self.spikes['found'].mean()) if len(self.spikes) else np.nan

    def summary(self) -> str:
        """The result in a few lines of text."""
        n = len(self.spikes)
        def rate(value):
            return '-' if pd.isna(value) else f"{value:.0%}"

        sizes = ", ".join(f"{round(iv.left, 2):g} to {iv.right:g} SD: {rate(row['rate'])}"
                          for iv, row in self.by_size.iterrows())  # pandas gives 3 as 2.999
        diff = self.removed_real_with_spikes - self.removed_real
        return '\n'.join([
            f"Spike test: {n} spikes, {int(self.spikes['found'].sum())} found "
            f"({self.detection_rate:.0%}).",
            f"Found per size (robust SD of the double differences, "
            f"1 SD = {self.sd_doublediff:.3g}): {sizes}.",
            "Found by day and night: " + ", ".join(
                f"{idx}: {rate(row['rate'])}" for idx, row in self.by_period.iterrows()) + ".",
            f"Real records removed by these settings: {self.removed_real} of {self.records} "
            f"({self.removed_real / self.records:.1%}).",
            f"With the spikes added: {self.removed_real_with_spikes} ({diff:+d} real records, "
            f"{self.removed_neighbours} of them next to a spike).",
        ])


def spike_test(data, config=None, n_spikes: int | None = None, size_range: tuple = (3.0, 10.0),
               random_state: int | None = 42, size_bins: tuple = (3, 4, 5, 7, 10),
               **hampel) -> SpikeTestResult:
    """Test the Level 3.2 outlier settings with synthetic spikes.

    Args:
        data: Chain result after Level 3.1 (Level 3.2 and later may have run).
            If Level 3.2 ran, the records that its tests before the Hampel
            filter removed are left out (manual removals, absolute limits).
        config: Optional ``FluxConfig``. Its ``outlier_window_length``,
            ``outlier_sigma_daytime`` and ``outlier_sigma_nighttime`` replace
            the Hampel defaults, as in ``run_chain``.
        n_spikes: Number of spikes. ``None`` (default): 1 % of the records
            with data, at least 10. Fewer are placed if the data have too few
            suitable records.
        size_range: Smallest and largest spike size, in robust standard
            deviations of the double differences. Sizes are drawn uniformly,
            with a random sign.
        random_state: Seed for the spike positions, sizes and signs.
        size_bins: Edges of the size classes in ``by_size``.
        **hampel: Hampel settings that replace those of ``run_chain`` and
            ``config`` (arguments of
            ``StepwiseOutlierDetection.flag_outliers_hampel_test``).

    Returns:
        :class:`SpikeTestResult`.

    Raises:
        RuntimeError: Level 3.1 has not run.
    """
    from diive.preprocessing.outlier_detection.stepwiseoutlierdetection import (
        StepwiseOutlierDetection)

    series = data.levels.filteredseries_level31_qcf
    if series is None:
        raise RuntimeError("spike_test needs the Level 3.1 result: run run_level31() first.")
    series = _without_earlier_tests(series.astype(float), getattr(data.levels, 'level32', None))
    night = data.fpc_df[data.meta.night_col].reindex(series.index)

    settings = _settings(StepwiseOutlierDetection, config, hampel)
    rng = np.random.default_rng(random_state)

    values = series.to_numpy()
    dd = 2 * values[1:-1] - values[:-2] - values[2:]
    dd = dd[np.isfinite(dd)]
    sd = float(1.4826 * np.median(np.abs(dd - np.median(dd)))) if len(dd) else np.nan

    if n_spikes is None:
        n_spikes = max(10, round(0.01 * np.isfinite(values).sum()))
    positions = _positions(values, n_spikes, rng)
    sizes = rng.uniform(size_range[0], size_range[1], len(positions))
    signs = rng.choice([-1.0, 1.0], len(positions))
    added = sizes * signs * sd
    spiked = series.copy()
    spiked.iloc[positions] = values[positions] + added

    removed_plain = _removed(StepwiseOutlierDetection, data, series, night, settings)
    removed_spiked = _removed(StepwiseOutlierDetection, data, spiked, night, settings)

    is_spike = np.zeros(len(series), dtype=bool)
    is_spike[positions] = True
    neighbour = np.zeros(len(series), dtype=bool)
    neighbour[positions - 1] = True
    neighbour[positions + 1] = True
    real_spiked = removed_spiked & ~is_spike
    spikes = pd.DataFrame({'size_sd': sizes, 'added': added,
                           'night': night.to_numpy()[positions] == 1,
                           'found': removed_spiked[positions]},
                          index=series.index[positions]).sort_index()
    classes = pd.cut(spikes['size_sd'], bins=list(size_bins), include_lowest=True)
    by_size = _rates(spikes.groupby(classes, observed=False)['found'])
    by_period = _rates(spikes.groupby(spikes['night'].map({False: 'daytime', True: 'nighttime'}))
                       ['found'])
    return SpikeTestResult(
        spikes=spikes, by_size=by_size, by_period=by_period,
        records=int(series.notna().sum()),
        removed_real=int(removed_plain.sum()),
        removed_real_with_spikes=int(real_spiked.sum()),
        removed_neighbours=int((real_spiked & neighbour & ~removed_plain).sum()),
        settings=settings, sd_doublediff=sd)


def _without_earlier_tests(series: pd.Series, level32) -> pd.Series:
    """``series`` without the records that the Level 3.2 tests before the first
    Hampel filter removed. Unchanged if Level 3.2 did not run or has no Hampel filter."""
    columns = [] if level32 is None else list(level32.flags.columns)
    hampel = next((i for i, c in enumerate(columns) if '_OUTLIER_HAMPEL' in str(c)), 0)
    for col in columns[:hampel]:
        series = series.mask(level32.flags[col].reindex(series.index) == 2)
    return series


def _settings(cls, config, hampel: dict) -> dict:
    """The Hampel settings of run_chain, with the config and the caller's changes."""
    params = inspect.signature(cls.flag_outliers_hampel_test).parameters
    out = {k: p.default for k, p in params.items()
           if k not in ('self', 'showplot', 'verbose') and p.default is not inspect.Parameter.empty}
    if config is not None:
        for field_name, key in _CONFIG_KEYS.items():
            value = getattr(config, field_name)
            if value is not None:
                out[key] = value
    unknown = sorted(set(hampel) - set(out))
    if unknown:
        raise TypeError(f"spike_test: unknown Hampel setting(s) {unknown}. Valid: {sorted(out)}.")
    out.update(hampel)
    return out


def _positions(values: np.ndarray, n: int, rng) -> np.ndarray:
    """Up to ``n`` record positions whose two neighbours on each side have data,
    at least ``_MIN_GAP`` records apart, in random order of choice."""
    ok = np.isfinite(values)
    candidates = [i for i in range(2, len(values) - 2) if ok[i - 2:i + 3].all()]
    chosen = []
    taken = np.zeros(len(values), dtype=bool)
    for i in rng.permutation(candidates):
        if len(chosen) == n:
            break
        if taken[max(0, i - _MIN_GAP):i + _MIN_GAP + 1].any():
            continue
        chosen.append(int(i))
        taken[i] = True
    return np.array(sorted(chosen), dtype=int)


def _removed(cls, data, series: pd.Series, night: pd.Series, settings: dict) -> np.ndarray:
    """True where the Hampel filter with ``settings`` removes a record of ``series``."""
    name = str(series.name)
    frame = pd.DataFrame({name: series, data.meta.night_col: night}, index=series.index)
    sod = cls(dfin=frame, col=name, site_lat=data.meta.site_lat, site_lon=data.meta.site_lon,
              utc_offset=data.meta.utc_offset, idstr='SPIKETEST',
              nighttime_threshold=data.meta.nighttime_threshold, night=data.meta.night_col)
    sod.flag_outliers_hampel_test(showplot=False, verbose=False, **settings)
    flag = sod.last_flag.reindex(series.index)
    return (flag == 2).to_numpy()


def _rates(grouped) -> pd.DataFrame:
    out = pd.DataFrame({'n': grouped.size(), 'found': grouped.sum().astype(int)})
    out['rate'] = out['found'] / out['n'].where(out['n'] > 0)
    return out
