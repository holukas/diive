"""
POSTPROCESSINGCHAIN.BUDGET: ANNUAL SUMS WITH THE SPREAD BY SOURCE
=================================================================

Annual sums of a chain result with a range, and the share of the range that
comes from each processing choice: the u* threshold, the gap-filling method
(NEE) or the partitioning variant (GPP, RECO).

:func:`annual_budget` uses what one chain run already holds, with no new runs.
Each combination of a u* scenario and a gap-filling method (or partitioning
variant) is one member of the ensemble. By default the gap-filled flux uses
only the main gap-filling method of the run
(:meth:`~diive.flux.postprocessingchain.container.FluxLevelData.main_gapfill_method`),
so its range is the spread over the u* scenarios. ``methods='all'`` adds the
extra methods as a second source of spread. The annual sums of every method
that ran are in ``method_sums`` for comparison. Per year the budget gives the sum
of the main member (``main``: the REF scenario or the 50th percentile, with the main
gap-filling method or the main partitioning variant, ``partition_main``), the median, the
lowest and the highest member, and
the share of the variance across the members from each source. The shares are the main effects of the full grid:
the variance of the means over one source (the other source averaged), divided
by the variance of all members. The rest is the interaction of the two
sources. The choices are varied together, not added in quadrature, because
they are not independent (a higher u* threshold makes more gaps).

The range is the spread over processing choices, not a statistical
confidence interval.

With ``random_error=True`` the budget also gives the random error of the
annual sum (``random_sd``, 1 sigma) for one reference member (the main gap-filling
method by default), from
:class:`~diive.flux.lowres.uncertainty.RandomUncertaintyPAS20` (Pastorello et
al. 2020). It is a statistical uncertainty and stays apart from the range and
the shares, and no total is given. Only the measured records of the member
count: their per-record errors are added in quadrature (independent errors).
The filled records are left out, because their uncertainty is the gap-filling
uncertainty. The spread over the gap-filling methods (``methods='all'``) covers part of it, and
the filled values come from models fitted to the noisy measured records, so
they already hold part of the random error. A random error for the filled
records would count it twice.

Example::

    from diive.flux.postprocessingchain import annual_budget

    b = annual_budget(data, gain=12.011e-6 * 1800, units='gC m-2')
    print(b.table)
    b.plot(year=2024)

    # With the random error of the reference member
    b = annual_budget(data, gain=12.011e-6 * 1800, units='gC m-2', random_error=True)
    print(b.table['random_sd'])

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
import pandas as pd

#: Variables that come from Level 4.2 partitioning.
PARTITIONED = ('GPP', 'RECO')

_COLORS = {'range': '#455A64', 'ustar': '#2196F3', 'gapfilling': '#FFC107',
           'partitioning': '#F44336', 'random': '#9C27B0'}
_NAMES = {'ustar': 'u* threshold', 'gapfilling': 'gap-filling method',
          'partitioning': 'partitioning variant'}
# Bar colours of further sources (the settings of a sweep), in turn.
_MORE_COLORS = ('#4CAF50', '#795548', '#00BCD4', '#FF5722', '#607D8B')


def _color(source: str, sources: tuple) -> str:
    if source in _COLORS:
        return _COLORS[source]
    more = [s for s in sources if s not in _COLORS]
    return _MORE_COLORS[more.index(source) % len(_MORE_COLORS)]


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
        table: One row per year, with ``main`` (sum of ``main_member``, not
            for a sweep), ``median``, ``min``, ``max``, ``n``
            (members), ``share_<source>`` for both sources and
            ``share_interaction`` (fractions of the variance, NaN when a
            member has no sum or all members are equal) and ``complete``
            (False for a year with missing records or a part year). With
            the random error also ``random_sd``: the random error of the
            reference member's annual sum (1 sigma, measured records only).
        random_member: ``None`` without the random error. Else the reference
            member: ``{'ustar': ..., <second source>: ..., 'column': ...,
            'measured_column': ...}``.
        method_sums: Gap-filled flux only: the annual sums of every
            gap-filling method that ran (columns, in the order of
            ``data.gapfilled_cols()``) at the u* scenario
            ``method_sums_scenario``, one row per year, for comparison. They
            do not enter the range or the shares unless the method is in
            ``levels['gapfilling']``. ``None`` for GPP and RECO, or when no u*
            scenario is common to all methods.
        method_sums_scenario: The u* scenario of ``method_sums``: the one the
            REF maps to, else the percentile nearest to 50, else the middle
            scenario.
        main_member: The member of the column ``main``, ``{'ustar': ...,
            <second source>: ...}``. The u* scenario is chosen as for
            ``method_sums_scenario``. It is the same for NEE, GPP and RECO, so
            their main sums belong together. ``None`` for a sweep.
    """
    variable: str
    units: str
    sources: tuple
    levels: dict
    members: pd.DataFrame
    table: pd.DataFrame
    random_member: dict | None = None
    method_sums: pd.DataFrame | None = None
    method_sums_scenario: str | None = None
    main_member: dict | None = None

    def level_means(self, year: int) -> dict:
        """Mean annual sum per level of each source in ``year``, the other
        source averaged: ``{source: {level: mean}}``."""
        m = self.members[self.members['year'] == year]
        return {s: m.groupby(s, sort=False)['sum'].mean().to_dict() for s in self.sources}

    def to_dict(self, decimals: int = 2) -> dict:
        """JSON-safe summary for the run record: units, levels and the table
        per year (sums rounded to ``decimals``, shares to 3 digits). With the
        random error also ``random_sd`` per year and ``random_error`` (method,
        reference member and the records it covers). With ``method_sums``
        also ``method_sums``: the u* scenario and the annual sum per year and
        gap-filling method."""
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
            if self.main_member is not None:
                years[str(year)]['main'] = _round(row['main'], decimals)
            if self.random_member is not None:
                years[str(year)]['random_sd'] = _round(row['random_sd'], decimals)
        out = {'units': self.units, 'levels': {k: list(v) for k, v in self.levels.items()},
               'years': years}
        if self.main_member is not None:
            out['main_member'] = dict(self.main_member)
        if self.random_member is not None:
            out['random_error'] = {'method': 'PAS20', 'sigma': 1, 'records': 'measured',
                                   'member': dict(self.random_member)}
        if self.method_sums is not None:
            out['method_sums'] = {
                'scenario': self.method_sums_scenario,
                'years': {str(year): {m: _round(v, decimals) for m, v in row.items()}
                          for year, row in self.method_sums.iterrows()}}
        return out

    def plot(self, year: int | None = None, ax=None, showplot: bool = True):
        """Tornado plot of one year: the range of all members, and for each
        source the range of its level means, with the share of the variance.
        A source with one level only (not varied) gets no bar.
        With the random error, a last bar shows the median +/- ``random_sd``,
        labelled as a statistical uncertainty.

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
            if len(self.levels.get(s, ())) < 2:
                continue
            values = list(means[s].values())
            bars.append((_NAMES.get(s, s), min(values), max(values), s, row[f'share_{s}']))
        u = f" {self.units}" if self.units else ""
        if self.random_member is not None:
            sd = row['random_sd']
            bars.append(('random error (1 sigma)', row['median'] - sd, row['median'] + sd,
                         'random', None))
        for i, (label, lo, hi, key, share) in enumerate(bars):
            y = len(bars) - 1 - i
            ax.barh(y, hi - lo, left=lo, height=0.55, color=_color(key, self.sources))
            if key == 'random':
                text = (f"+/-{(hi - lo) / 2:,.0f}{u}, statistical uncertainty "
                        f"of {self.random_member['ustar']} {self.random_member[self.sources[1]]}")
            else:
                text = f"{lo:,.0f} to {hi:,.0f}{u}"
            if share is not None and np.isfinite(share):
                text += f", {share:.0%} of the variance"
            ax.annotate(text, (hi, y), xytext=(6, 0), textcoords='offset points',
                        va='center', fontsize=9, color=cp.INK, annotation_clip=False)
        name, value = 'median', row['median']
        if self.main_member is not None:
            name, value = self.main_member['ustar'], row['main']
        ax.axvline(value, color=cp.INK, linewidth=1.2, linestyle='--')
        ax.set_yticks(range(len(bars)), [b[0] for b in reversed(bars)])
        ax.set_xlabel(f"Annual {self.variable}{f' ({self.units})' if self.units else ''}")
        ax.use_sticky_edges = False
        ax.margins(x=0.35)
        cp.style_axes(ax, grid_axis='x')
        title = (f"{self.variable} {year}: {name} {value:,.0f}{u}, "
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
                  scenarios: list | None = None, methods: list | str | None = None,
                  variants: list | None = None, random_error: bool = False,
                  random_member: tuple | None = None,
                  random_drivers: dict | None = None) -> AnnualBudget:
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
            ``'xgbwn'``). ``None`` (default): the main method of the run
            (``data.main_gapfill_method()``). ``'all'``: all that ran.
        variants: Partitioning variants (``'nt_of'``, ...), for GPP and RECO.
            ``None``: all that ran.
        random_error: Add the random error of the annual sum of the
            reference member (``random_sd`` in the table, 1 sigma), from
            :class:`~diive.flux.lowres.uncertainty.RandomUncertaintyPAS20`
            on the measured records. Only for the gap-filled flux, not for
            GPP and RECO. Default False: the budget is as without the option.
        random_member: Reference member ``(scenario, method)``. ``None``: the
            u* scenario the REF maps to (``run_level41_ustar_reference``), else
            the scenario with the percentile nearest to 50, else the middle
            scenario, and the main gap-filling method, else the first method.
        random_drivers: ``{'ta': ..., 'vpd': ..., 'swin': ...}`` columns of
            ``data.full_df`` for the similarity of PAS20, with an optional
            ``'vpd_in_kpa'`` (default True). ``None``: the drivers of the MDS
            run of the reference scenario. MDS must then have run (as the
            main or as an extra method).

    Returns:
        :class:`AnnualBudget`.

    Raises:
        RuntimeError: The level the variable needs did not run.
        ValueError: An unknown variable, scenario, method or variant.
    """
    var = variable or data.meta.outname
    if random_error and var in PARTITIONED:
        raise ValueError(f"annual_budget: the random error is defined for the measured "
                         f"flux {data.meta.outname!r}, not for {var}.")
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
        if methods is None:
            methods = [data.main_gapfill_method()]
        chosen = _choose(None if methods == 'all' else methods, found, 'method')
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

    table = _budget_table(members, ('ustar', second), df.index)
    main_level = data.main_gapfill_method() if second == 'gapfilling' else None
    main = {'ustar': _reference_scenario(data, scenarios),
            second: main_level if main_level in chosen else chosen[0]}
    own = members[(members['ustar'] == main['ustar']) & (members[second] == main[second])]
    table.insert(0, 'main', own.set_index('year')['sum'].reindex(table.index))
    sums_by_method, sums_scenario = None, None
    if second == 'gapfilling':
        sums_by_method, sums_scenario = _method_sums(data, found, gain)
    ref = None
    if random_error:
        ref = _random_member(data, random_member, scenarios, chosen)
        ref['column'] = cols[(ref['gapfilling'], ref['ustar'])]
        ref['measured_column'] = data.nongapfilled_cols()[ref['gapfilling']][ref['ustar']]
        sigma = _random_sigma(data, ref, random_drivers)
        variance = (sigma * gain) ** 2
        table['random_sd'] = np.sqrt(variance.groupby(years).sum(min_count=1)).reindex(table.index)
    return AnnualBudget(variable=var, units=units, sources=('ustar', second),
                        levels={'ustar': list(scenarios), second: list(chosen)},
                        members=members, table=table, random_member=ref,
                        method_sums=sums_by_method, method_sums_scenario=sums_scenario,
                        main_member=main)


def _reference_scenario(data, scenarios: list) -> str:
    """The u* scenario the REF maps to, else ``middle_scenario``."""
    from diive.flux.postprocessingchain.levels._shared import middle_scenario
    ref = getattr(data.levels, 'ustar_reference', None)
    if ref is not None and ref.scenario in scenarios:
        return ref.scenario
    return middle_scenario(data, scenarios)


def _method_sums(data, found: dict, gain: float) -> tuple:
    """Annual sums of every gap-filling method at one u* scenario common to
    all methods, see ``AnnualBudget.method_sums``."""
    first = next(iter(found.values()))
    common = [s for s in first if all(s in found[m] for m in found)
              and not str(s).endswith('_REF')]
    if not common:
        return None, None
    scen = _reference_scenario(data, common)
    df = data.fpc_df
    sums = {m: (df[found[m][scen]].astype(float).replace([np.inf, -np.inf], np.nan) * gain)
            .groupby(df.index.year).sum(min_count=1) for m in found}
    table = pd.DataFrame(sums)
    table.index.name = 'year'
    return table, scen


def _random_member(data, requested, scenarios: list, methods: list) -> dict:
    """The reference member of the random error, see :func:`annual_budget`."""
    if requested is not None:
        scen, method = requested
        if scen not in scenarios or method not in methods:
            raise ValueError(f"annual_budget: random_member {tuple(requested)} is not a member. "
                             f"Scenarios: {list(scenarios)}, methods: {list(methods)}.")
        return {'ustar': scen, 'gapfilling': method}
    main = data.main_gapfill_method()
    method = main if main in methods else methods[0]
    return {'ustar': _reference_scenario(data, scenarios), 'gapfilling': method}


def _random_sigma(data, ref: dict, drivers: dict | None) -> pd.Series:
    """PAS20 random error of each measured record of the reference member,
    NaN at the filled records."""
    from diive.core.utils.console import (VERBOSE_DEBUG, VERBOSE_ERROR, _vlevel,
                                          get_verbosity, set_verbosity)
    from diive.flux.lowres.uncertainty import RandomUncertaintyPAS20

    if drivers is None:
        mds = (getattr(data.levels, 'level41_mds', None) or {}).get(ref['ustar'])
        if mds is None:
            raise ValueError(f"annual_budget: no MDS run for {ref['ustar']!r} to take the "
                             f"drivers from. Pass random_drivers={{'ta': ..., 'vpd': ..., "
                             f"'swin': ...}}, or run MDS as an extra method "
                             f"(gapfill_mds=True).")
        drivers = {'ta': mds.ta, 'vpd': mds.vpd, 'swin': mds.swin, 'vpd_in_kpa': mds.vpd_in_kpa}
    missing = [k for k in ('ta', 'vpd', 'swin') if k not in drivers]
    if missing:
        raise ValueError(f"annual_budget: random_drivers needs the key(s) {missing}.")
    fpc, full = data.fpc_df, data.full_df
    for col in (drivers['ta'], drivers['vpd'], drivers['swin']):
        if col not in full.columns:
            raise ValueError(f"annual_budget: driver {col!r} is not in data.full_df.")
    measured = fpc[ref['measured_column']].astype(float)
    frame = pd.DataFrame({'flux': measured,
                          'flux_gf': fpc[ref['column']].astype(float),
                          'ta': full[drivers['ta']].reindex(fpc.index),
                          'vpd': full[drivers['vpd']].reindex(fpc.index),
                          'swin': full[drivers['swin']].reindex(fpc.index)})
    pas = RandomUncertaintyPAS20(df=frame, fluxcol='flux', fluxgapfilledcol='flux_gf',
                                 tacol='ta', vpdcol='vpd', swincol='swin',
                                 vpd_in_kpa=drivers.get('vpd_in_kpa', True))
    # PAS20 reports the time of each of its methods; that is debug detail here.
    previous = get_verbosity()
    if _vlevel(None) < VERBOSE_DEBUG:
        set_verbosity(VERBOSE_ERROR)
    try:
        pas.run()
    finally:
        set_verbosity(previous)
    return pas.randunc_series.reindex(fpc.index).where(measured.notna())


def _budget_table(members: pd.DataFrame, sources: tuple, index: pd.DatetimeIndex) -> pd.DataFrame:
    """One row per year: median, min, max, members, shares and whether the
    year is complete. ``index`` is the time index of the data."""
    years = index.year
    freq = index.to_series().diff().median()
    table = {}
    for year, m in members.groupby('year'):
        full = pd.Timestamp(f"{year + 1}-01-01") - pd.Timestamp(f"{year}-01-01")
        row = {'median': m['sum'].median(), 'min': m['sum'].min(), 'max': m['sum'].max(),
               'n': int(m['sum'].notna().sum())}
        row.update(_shares(m, sources))
        row['complete'] = bool((years == year).sum() * freq >= full and not m['unfilled'].any())
        table[year] = row
    table = pd.DataFrame.from_dict(table, orient='index')
    table.index.name = 'year'
    return table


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


def short_years(index: pd.DatetimeIndex) -> dict:
    """Years with less than one day of records at the start or the end of the
    data, as ``{year: records}``, if another year has more.

    The last file of a year from EddyPro can hold the first records of the next
    year. These records stay in the data, but a yearly sum of them says nothing.
    """
    counts = index.year.value_counts().sort_index()
    if len(counts) < 2:
        return {}
    step = index.to_series().diff().median()
    short = {int(y): int(counts.loc[y]) for y in (counts.index[0], counts.index[-1])
             if counts.loc[y] * step < pd.Timedelta(days=1)}
    return short if len(short) < len(counts) else {}


def _without_years(budget: AnnualBudget, years) -> AnnualBudget:
    """``budget`` without the rows of ``years``."""
    sums = budget.method_sums
    return dataclasses.replace(
        budget, members=budget.members[~budget.members['year'].isin(years)],
        table=budget.table[~budget.table.index.isin(years)],
        method_sums=None if sums is None else sums[~sums.index.isin(years)])


def chain_budgets(data) -> dict:
    """The budgets of a chain result in the units of :func:`annual_units`:
    the gap-filled flux of the main gap-filling method after Level 4.1 (with
    the annual sums of all methods in ``method_sums``), and GPP and RECO after
    Level 4.2. Empty for a flux without known units or before Level 4.1.
    The years of :func:`short_years` are left out.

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
    short = short_years(data.fpc_df.index)
    return {var: _without_years(b, short) for var, b in out.items()} if short else out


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
