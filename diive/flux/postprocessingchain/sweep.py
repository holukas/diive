"""
POSTPROCESSINGCHAIN.SWEEP: ANNUAL BUDGET OVER A GRID OF SETTINGS
================================================================

Runs the flux chain for each combination of settings in a grid and gives one
annual budget over all runs.

:func:`annual_budget` gives the spread over the u* scenarios and the
gap-filling methods of one run. :func:`sweep` adds the settings of the grid
as more sources, for example the QC threshold or the sigma of the Hampel
filter. Each run gives its members (u* scenario and gap-filling method). The
budget of the sweep has the members of all runs, and each setting of the
grid is one more source. The shares are the main effects of the full grid,
as in :func:`annual_budget`: the variance of the means over one source,
divided by the variance of all members. The rest is the interaction.

The grid takes ``FluxConfig`` fields and the QC thresholds of
``init_flux_data`` (``daytime_accept_qcf_below``,
``nighttime_accept_qcf_below``). The number of runs is the product of the
numbers of values, and each run is a full chain run. Thus, a grid with three
settings of three values each gives 27 runs.

The range is the spread over processing choices, not a statistical
confidence interval.

Example::

    from diive.flux.postprocessingchain import init_flux_data, sweep

    data = init_flux_data(df, fluxcol='FC', site_lat=47.48, site_lon=8.36, utc_offset=1)
    b = sweep(data, cfg, grid={'outlier_sigma_daytime': [4, 5.5, 7],
                               'daytime_accept_qcf_below': [1, 2]})
    print(b.table)
    b.plot()

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

import dataclasses
import itertools

import pandas as pd

from diive.core.utils.console import info

#: Settings of ``init_flux_data`` that a sweep can change (in ``FluxMeta``).
META_SETTINGS = ('daytime_accept_qcf_below', 'nighttime_accept_qcf_below')


def sweep(data, config, grid: dict, *, preset: str | None = None,
          variable: str | None = None, gain: float | None = None, units: str | None = None,
          scenarios: list | None = None, methods: list | str | None = None):
    """Annual budget over the runs of a grid of settings.

    Args:
        data: Result of ``init_flux_data``, before any level ran.
        config: The ``FluxConfig`` of all runs. The grid changes the settings
            that it names.
        grid: ``{setting: [value, ...]}``. A setting is a ``FluxConfig``
            field or one of ``META_SETTINGS``. Each setting needs at least two
            values.
        preset: Preset of all runs, as in ``run_chain``. A preset keeps the
            settings that differ from the ``FluxConfig`` default. Thus, a grid
            value equal to the default can be replaced by the preset value.
        variable: As in :func:`annual_budget`: ``'GPP'`` or ``'RECO'``, else
            the gap-filled flux.
        gain: As in :func:`annual_budget`. ``None``: from
            :func:`annual_units` (FC to gC m-2, H and LE to MJ m-2), else 1.
        units: As in :func:`annual_budget`. ``None``: from :func:`annual_units`.
        scenarios: u* scenarios, as in :func:`annual_budget`.
        methods: Gap-filling methods, as in :func:`annual_budget`.

    Returns:
        :class:`~diive.flux.postprocessingchain.budget.AnnualBudget` with the
        sources ``ustar``, the gap-filling method (or the partitioning variant)
        and each setting of the grid. ``members`` has one column per setting
        with the value of the run.

    Raises:
        ValueError: An unknown setting, a setting with fewer than two values,
            ``data`` after a level, or runs with different u* scenarios or
            methods.
    """
    from diive.flux.postprocessingchain.budget import (
        AnnualBudget, _budget_table, annual_budget, annual_units)
    from diive.flux.postprocessingchain.run_chain import run_chain

    if data.level_ids:
        raise ValueError(f"sweep needs the result of init_flux_data, before any level ran. "
                         f"These levels ran: {list(data.level_ids)}.")
    fields = {f.name for f in dataclasses.fields(config)}
    unknown = [k for k in grid if k not in fields and k not in META_SETTINGS]
    if unknown:
        raise ValueError(f"sweep: unknown setting(s) {unknown}. Use FluxConfig fields "
                         f"or {list(META_SETTINGS)}.")
    short = [k for k, values in grid.items() if len(values) < 2]
    if short:
        raise ValueError(f"sweep: give at least two values for {short}.")
    clash = [k for k in grid if k in ('ustar', 'gapfilling', 'partitioning', 'year', 'sum',
                                      'column', 'unfilled')]
    if clash:
        raise ValueError(f"sweep: the setting names {clash} are used by the budget.")

    keys = list(grid)
    combos = list(itertools.product(*(grid[k] for k in keys)))
    info(f"sweep: {len(combos)} runs over {', '.join(keys)}")
    parts, levels, first = [], None, None
    for i, values in enumerate(combos, start=1):
        setting = dict(zip(keys, values))
        info(f"sweep: run {i} of {len(combos)}: "
             + ", ".join(f"{k}={v!r}" for k, v in setting.items()))
        meta = {k: v for k, v in setting.items() if k in META_SETTINGS}
        run_data = (dataclasses.replace(data, meta=dataclasses.replace(data.meta, **meta))
                    if meta else data)
        run_config = dataclasses.replace(
            config, **{k: v for k, v in setting.items() if k not in META_SETTINGS})
        result = run_chain(run_data, run_config, preset=preset)
        if first is None:
            first = result
            auto = annual_units(result) or (1.0, '')
            gain = auto[0] if gain is None else gain
            units = auto[1] if units is None else units
        budget = annual_budget(result, variable=variable, gain=gain, units=units,
                               scenarios=scenarios, methods=methods)
        if levels is None:
            levels = budget.levels
        elif budget.levels != levels:
            raise ValueError(f"sweep: run {i} ({setting}) has other u* scenarios or methods "
                             f"({budget.levels}) than run 1 ({levels}). Give scenarios= and "
                             f"methods= that every run has.")
        members = budget.members.copy()
        for k, v in setting.items():
            members[k] = _label(v)
        parts.append(members)

    members = pd.concat(parts, ignore_index=True)
    sources = (*budget.sources, *keys)
    table = _budget_table(members, sources, first.fpc_df.index)
    return AnnualBudget(variable=budget.variable, units=units, sources=sources,
                        levels={**levels, **{k: [_label(v) for v in grid[k]] for k in keys}},
                        members=members, table=table)


def _label(value):
    """The value as a level of the budget: as it is if it can be grouped,
    else its text."""
    try:
        hash(value)
        return value
    except TypeError:
        return repr(value)
