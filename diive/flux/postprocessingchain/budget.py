"""
POSTPROCESSINGCHAIN.BUDGET: ANNUAL SUMS WITH THE SPREAD BY SOURCE
=================================================================

Annual sums of a chain result with a range, and the share of the range that
comes from each processing choice: the u* threshold, the gap-filling method
(NEE) or the partitioning variant (GPP, RECO).

:func:`annual_budget` uses what one chain run already holds, with no new runs.
Each combination of a u* scenario and a gap-filling method (or partitioning
variant) is one member of the ensemble. Per year the budget gives the median,
the lowest and the highest member, and the share of the variance across the
members from each source. The shares are the main effects of the full grid:
the variance of the means over one source (the other source averaged), divided
by the variance of all members. The rest is the interaction of the two
sources. The choices are varied together, not added in quadrature, because
they are not independent (a higher u* threshold makes more gaps).

The range is the spread over processing choices, not a statistical
confidence interval. The random error of the flux is not part of the budget.

Example::

    from diive.flux.postprocessingchain import annual_budget

    b = annual_budget(data, gain=12.011e-6 * 1800, units='gC m-2')
    print(b.table)
    b.plot(year=2024)

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

#: Variables that come from Level 4.2 partitioning.
PARTITIONED = ('GPP', 'RECO')

_COLORS = {'range': '#455A64', 'ustar': '#2196F3', 'gapfilling': '#FFC107',
           'partitioning': '#F44336'}
_NAMES = {'ustar': 'u* threshold', 'gapfilling': 'gap-filling method',
          'partitioning': 'partitioning variant'}


@dataclass(frozen=True, eq=False)
class AnnualBudget:
    """Annual sums of one variable over the members of a chain result.

    Attributes:
        variable: Variable name (``'NEE'``, ``'GPP'``, ``'RECO'``, ``'H'``, ...).
        units: Unit of the sums, as given to :func:`annual_budget`.
        sources: The two sources, ``('ustar', 'gapfilling')`` or
            ``('ustar', 'partitioning')``.
        levels: The levels of each source, e.g.
            ``{'ustar': ['CUT_16', 'CUT_50', 'CUT_84'], 'gapfilling': ['mds', 'rf']}``.
        members: One row per member and year, with the columns ``year``,
            ``ustar``, the second source, ``column`` (the ``fpc_df`` column),
            ``sum`` and ``unfilled`` (records the sum skips because they are
            missing).
        table: One row per year, with ``median``, ``min``, ``max``, ``n``
            (members), ``share_<source>`` for both sources and
            ``share_interaction`` (fractions of the variance, NaN when a
            member has no sum or all members are equal) and ``complete``
            (False for a year with missing records or a part year).
    """
    variable: str
    units: str
    sources: tuple
    levels: dict
    members: pd.DataFrame
    table: pd.DataFrame

    def level_means(self, year: int) -> dict:
        """Mean annual sum per level of each source in ``year``, the other
        source averaged: ``{source: {level: mean}}``."""
        m = self.members[self.members['year'] == year]
        return {s: m.groupby(s, sort=False)['sum'].mean().to_dict() for s in self.sources}

    def to_dict(self, decimals: int = 2) -> dict:
        """JSON-safe summary for the run record: units, levels and the table
        per year (sums rounded to ``decimals``, shares to 3 digits)."""
        years = {}
        for year, row in self.table.iterrows():
            years[str(year)] = {
                'median': _round(row['median'], decimals),
                'min': _round(row['min'], decimals),
                'max': _round(row['max'], decimals),
                'n': int(row['n']),
                'complete': bool(row['complete']),
                'shares': {k[len('share_'):]: _round(row[k], 3)
                           for k in self.table.columns if k.startswith('share_')},
            }
        return {'units': self.units, 'levels': {k: list(v) for k, v in self.levels.items()},
                'years': years}

    def plot(self, year: int | None = None, ax=None, showplot: bool = True):
        """Tornado plot of one year: the range of all members, and for each
        source the range of its level means, with the share of the variance.

        Args:
            year: Year to plot. ``None``: the last complete year, else the last year.
            ax: Axes to draw on. ``None`` creates a figure.
            showplot: Call ``plt.show()`` when the figure was created here.

        Returns:
            The axes.
        """
        import matplotlib.pyplot as plt
        from diive.core.plotting.styles import chainplots as cp

        if year is None:
            complete = self.table.index[self.table['complete']]
            year = int(complete[-1] if len(complete) else self.table.index[-1])
        if year not in self.table.index:
            raise ValueError(f"No year {year} in the budget. Years: {list(self.table.index)}.")
        row = self.table.loc[year]
        means = self.level_means(year)
        created = ax is None
        if created:
            fig, ax = plt.subplots(figsize=(9, 3.2), layout='constrained')
        bars = [('all members', row['min'], row['max'], 'range', None)]
        for s in self.sources:
            values = list(means[s].values())
            bars.append((_NAMES[s], min(values), max(values), s, row[f'share_{s}']))
        u = f" {self.units}" if self.units else ""
        for i, (label, lo, hi, key, share) in enumerate(bars):
            y = len(bars) - 1 - i
            ax.barh(y, hi - lo, left=lo, height=0.55, color=_COLORS[key])
            text = f"{lo:,.0f} to {hi:,.0f}{u}"
            if share is not None and np.isfinite(share):
                text += f", {share:.0%} of the variance"
            ax.annotate(text, (hi, y), xytext=(6, 0), textcoords='offset points',
                        va='center', fontsize=9, color=cp.INK, annotation_clip=False)
        ax.axvline(row['median'], color=cp.INK, linewidth=1.2, linestyle='--')
        ax.set_yticks(range(len(bars)), [b[0] for b in reversed(bars)])
        ax.set_xlabel(f"Annual {self.variable}{f' ({self.units})' if self.units else ''}")
        ax.use_sticky_edges = False
        ax.margins(x=0.35)
        cp.style_axes(ax, grid_axis='x')
        title = (f"{self.variable} {year}: median {row['median']:,.0f}{u}, "
                 f"{int(row['n'])} members")
        if not row['complete']:
            title += " (incomplete year)"
        ax.set_title(title, loc='left', fontsize=11, color=cp.INK)
        if created and showplot:
            plt.show()
        return ax


def _round(value, decimals):
    return None if value is None or not np.isfinite(value) else round(float(value), decimals)


def annual_budget(data, variable: str | None = None, gain: float = 1.0, units: str = '',
                  scenarios: list | None = None, methods: list | None = None,
                  variants: list | None = None) -> AnnualBudget:
    """Annual sums with the spread over the u* scenarios and the gap-filling
    methods or partitioning variants of a chain result.

    See the module docstring for how the range and the shares are calculated.

    Args:
        data: Chain result after Level 4.1 (and Level 4.2 for GPP and RECO).
        variable: ``'GPP'`` or ``'RECO'`` for the partitioning results, else the
            gap-filled flux (``data.meta.outname``, the default, e.g. ``'NEE'``).
        gain: Multiply every value by this factor before summing. For 30-min
            NEE in umol CO2 m-2 s-1 to gC m-2, use ``12.011e-6 * 1800``.
        units: Unit of the sums, for the table and the plot.
        scenarios: u* scenarios to use. ``None`` (default): the 40 ONEFlux
            REF versions if every method (or variant) has them, else all
            scenarios every method has, without the REF (``*_REF``), which is
            one of the versions.
        methods: Gap-filling methods (``'mds'``, ``'rf'``, ``'xgb'``,
            ``'xgbwn'``). ``None``: all that ran.
        variants: Partitioning variants (``'nt_of'``, ...), for GPP and RECO.
            ``None``: all that ran.

    Returns:
        :class:`AnnualBudget`.

    Raises:
        RuntimeError: The level the variable needs did not run.
        ValueError: An unknown variable, scenario, method or variant.
    """
    var = variable or data.meta.outname
    if var in PARTITIONED:
        second = 'partitioning'
        found = data.partitioned_cols()
        if not found:
            raise RuntimeError(f"annual_budget: {var} needs Level 4.2 partitioning.")
        chosen = _choose(variants, found, 'variant')
        cols = {(v, s): f"{var}_{v.upper()}_{s}" for v in chosen for s in found[v]}
    elif var == data.meta.outname:
        second = 'gapfilling'
        found = data.gapfilled_cols()
        if not found:
            raise RuntimeError(f"annual_budget: {var} needs Level 4.1 gap-filling.")
        chosen = _choose(methods, found, 'method')
        cols = {(m, s): found[m][s] for m in chosen for s in found[m]}
    else:
        raise ValueError(f"annual_budget: unknown variable {var!r}. "
                         f"Valid: {data.meta.outname!r}, {PARTITIONED}.")

    common = [s for s in found[chosen[0]] if all(s in found[c] for c in chosen)]
    if scenarios is None:
        sc = data.levels.ustar_scenarios
        ref = list(sc.reference_labels) if sc is not None else []
        scenarios = (ref if ref and all(s in common for s in ref)
                     else [s for s in common if not str(s).endswith('_REF')])
    else:
        missing = [s for s in scenarios if s not in common]
        if missing:
            raise ValueError(f"annual_budget: scenario(s) {missing} not run for every "
                             f"{second} choice. Available: {common}.")
    if not scenarios:
        raise ValueError("annual_budget: no u* scenario is common to all choices.")

    df = data.fpc_df
    years = df.index.year
    rows = []
    for level in chosen:
        for scen in scenarios:
            col = cols[(level, scen)]
            values = df[col].astype(float).replace([np.inf, -np.inf], np.nan) * gain
            sums = values.groupby(years).sum(min_count=1)
            unfilled = values.isna().groupby(years).sum()
            for year in sums.index:
                rows.append({'year': int(year), 'ustar': scen, second: level, 'column': col,
                             'sum': sums[year], 'unfilled': int(unfilled[year])})
    members = pd.DataFrame(rows)

    freq = df.index.to_series().diff().median()
    table = {}
    for year, m in members.groupby('year'):
        full = pd.Timestamp(f"{year + 1}-01-01") - pd.Timestamp(f"{year}-01-01")
        row = {'median': m['sum'].median(), 'min': m['sum'].min(), 'max': m['sum'].max(),
               'n': int(m['sum'].notna().sum())}
        row.update(_shares(m, ('ustar', second)))
        row['complete'] = bool((years == year).sum() * freq >= full and not m['unfilled'].any())
        table[year] = row
    table = pd.DataFrame.from_dict(table, orient='index')
    table.index.name = 'year'
    return AnnualBudget(variable=var, units=units, sources=('ustar', second),
                        levels={'ustar': list(scenarios), second: list(chosen)},
                        members=members, table=table)


def _choose(requested, found: dict, what: str) -> list:
    if requested is None:
        return list(found)
    unknown = [r for r in requested if r not in found]
    if unknown:
        raise ValueError(f"annual_budget: {what}(s) {unknown} did not run. Ran: {list(found)}.")
    return list(requested)


def _shares(m: pd.DataFrame, sources: tuple) -> dict:
    """Main-effect shares of the variance of a full grid. NaN for all if a
    member has no sum or the members do not vary, and for a source with one
    level (not varied)."""
    out = {f'share_{s}': np.nan for s in sources}
    out['share_interaction'] = np.nan
    total = m['sum'].var(ddof=0)
    if m['sum'].isna().any() or not total > 0:
        return out
    varied = [s for s in sources if m[s].nunique() > 1]
    for s in varied:
        out[f'share_{s}'] = m.groupby(s)['sum'].mean().var(ddof=0) / total
    if len(varied) > 1:
        out['share_interaction'] = 1 - sum(out[f'share_{s}'] for s in varied)
    return out


def chain_budgets(data) -> dict:
    """The budgets of a chain result in the units of :func:`annual_units`:
    the gap-filled flux after Level 4.1, and GPP and RECO after Level 4.2.
    Empty for a flux without known units or before Level 4.1.

    Returns:
        ``{variable: AnnualBudget}``.
    """
    units = annual_units(data)
    if units is None or not data.levels.has_level41():
        return {}
    gain, unit = units
    out = {data.meta.outname: annual_budget(data, gain=gain, units=unit)}
    if data.levels.has_level42():
        for var in PARTITIONED:
            out[var] = annual_budget(data, variable=var, gain=gain, units=unit)
    return out


def annual_units(data) -> tuple[float, str] | None:
    """Gain and unit for annual sums of a known flux, from the standard units
    of EddyPro and FLUXNET: ``FC`` (NEE, GPP, RECO) in umol CO2 m-2 s-1 to
    gC m-2, ``H`` and ``LE`` in W m-2 to MJ m-2. The units are taken as
    stated, not checked. ``None`` for any other flux.
    """
    seconds = data.fpc_df.index.to_series().diff().median().total_seconds()
    if data.meta.fluxcol == 'FC':
        return 12.011e-6 * seconds, 'gC m-2'
    if data.meta.fluxcol in ('H', 'LE'):
        return 1e-6 * seconds, 'MJ m-2'
    return None
