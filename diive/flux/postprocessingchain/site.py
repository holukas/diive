"""
POSTPROCESSINGCHAIN.SITE: RUN THE CHAIN FROM A SITE FILE
========================================================

One TOML file per site declares the site, the input files and one
``FluxConfig`` per flux. :func:`run_site` reads the files, runs
``run_chain`` for each flux and writes the results to a diive project folder
that the GUI can open. The command line runs it with
``diive run CH-LAE.toml``.

Site file::

    [site]
    id = "CH-LAE"
    lat = 47.478333
    lon = 8.364389
    utc_offset = 1

    [input]
    files = ["data/eddypro_*_fluxnet_*.csv"]   # glob patterns, relative to this file
    filetype = "EDDYPRO-FLUXNET-CSV-30MIN"     # a diive filetype, or "PARQUET"
    decisions = "CH-LAE_decisions.toml"        # optional: manual decisions, relative to this file

    [input.derived]                            # optional: new column = from * factor + offset
    VPD_kPa = { from = "VPD_EP", factor = 0.1 }

    [init]                                     # optional: init_flux_data settings
    nighttime_threshold = 20

    [roles]                                    # optional: driver roles, see roles.py
    convention = "fluxnet"                     # FLUXNET/ICOS names (TA, SW_IN, VPD in hPa, ...)
    ta_f = "TA_1_1_1"                          # a column, unit of the convention
    vpd_f = { column = "VPD_EP", unit = "hPa" }

    [flux.FC]                                  # one table per flux, named after the flux column
    preset = "diive"                           # optional, see presets.py
    mds_swin = "SW_IN_1_1_1"
    mds_ta = "TA_1_1_1"
    mds_vpd = "VPD_kPa"

The keys of ``[init]`` are the optional arguments of ``init_flux_data``
(except ``roles``), the keys of a ``[flux.*]`` table are the ``FluxConfig``
fields (as written by ``FluxConfig.to_toml``) plus ``preset``. ``[roles]`` is
read with ``Roles.from_dict`` and passed to ``init_flux_data(roles=...)``:
``run_chain`` then fills the empty column fields of each flux from the roles.
Units are converted only where ``[roles]`` or ``[input.derived]`` declare it.
``decisions`` names a decision file (see ``diive.preprocessing.decisions``),
passed to ``init_flux_data(decisions=...)`` for every flux.

Result folder ``<id>.diive`` (next to the site file by default): the diive
project files (``data.parquet`` with the input columns and the results of all
fluxes, ``project.json``), a copy of the site file (``site.toml``) and of the
decision file (``decisions.toml``), the run
record of each flux (``record.json``, see ``record.py``) and the run report
with a methods paragraph, references and the annual sums with their range
(``report.md``, ``report.html``). With ``figures=True`` (default) the report
shows the annual budget and the cumulative sums of each flux, saved as PNG
files in ``figures/``: ``report.md`` links them, ``report.html`` embeds them,
so the HTML file alone shows the run.

A run into a result folder of an earlier run compares the new records with
the old ones (``compare_records``): the changes go to ``changes.txt`` and to
the top of the report, and the old ``record.json`` is kept in ``history/``.
Each run still runs every level, so new input files or changed settings give
the same results as a run into a new folder.

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

import base64
import dataclasses
import html
import json
import re
import shutil
import time
import tomllib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import pandas as pd

from diive.core.utils.console import info, rule, warn
from diive.flux.postprocessingchain.container import FluxConfig
from diive.flux.postprocessingchain.roles import Roles

#: Folder in the result folder for the records of earlier runs.
HISTORY_DIR = 'history'

#: Filetype name for diive parquet input (read with ``load_parquet_many``).
PARQUET = 'PARQUET'

_SITE_KEYS = ('id', 'lat', 'lon', 'utc_offset')
_INPUT_KEYS = ('files', 'filetype', 'derived', 'decisions')
_DERIVED_KEYS = ('from', 'factor', 'offset')
_TOP_KEYS = ('site', 'input', 'init', 'roles', 'flux')


@dataclass(frozen=True)
class FluxSpec:
    """One ``[flux.*]`` table: the ``FluxConfig`` and the optional preset."""
    config: FluxConfig
    preset: str | None = None


@dataclass(frozen=True)
class SiteFile:
    """The content of a site file, checked by :func:`read_site_file`."""
    path: Path
    site_id: str
    lat: float
    lon: float
    utc_offset: int
    files: tuple[str, ...]
    filetype: str
    derived: Mapping
    init: Mapping
    fluxes: Mapping
    roles: Roles | None = None
    decisions: Path | None = None

    def input_paths(self) -> list[Path]:
        """Files that match the ``files`` patterns, sorted. A pattern without a
        match raises ``FileNotFoundError``."""
        base = self.path.parent
        found = []
        for pattern in self.files:
            p = Path(pattern)
            matches = (sorted(Path(p.anchor).glob(str(p.relative_to(p.anchor))))
                       if p.is_absolute() else sorted(base.glob(pattern)))
            matches = [m for m in matches if m.is_file()]
            if not matches:
                raise FileNotFoundError(f"{self.path}: no file matches {pattern!r} "
                                        f"(relative to {base}).")
            found += [m for m in matches if m not in found]
        return found


def _check_keys(table: dict, allowed, where: str) -> None:
    unknown = sorted(set(table) - set(allowed))
    if unknown:
        raise ValueError(f"{where}: unknown key(s) {unknown}. Valid keys: {list(allowed)}.")


def _table(raw: dict, key: str, where: str) -> dict:
    value = raw.get(key, {})
    if not isinstance(value, dict):
        raise ValueError(f"{where}: [{key}] must be a table.")
    return value


def read_site_file(path) -> SiteFile:
    """Read and check a site file. See the module docstring for the format.

    Args:
        path: Path of the TOML site file.

    Returns:
        A :class:`SiteFile`. Raises ``ValueError`` for a missing or unknown key.
    """
    from diive.configs.filetypes import get_filetypes
    from diive.flux.postprocessingchain.codegen import _config_from_dict, _init_defaults
    from diive.flux.postprocessingchain.presets import get_preset

    path = Path(path).resolve()
    with open(path, 'rb') as f:
        raw = tomllib.load(f)
    where = str(path)
    _check_keys(raw, _TOP_KEYS, where)

    site = _table(raw, 'site', where)
    _check_keys(site, _SITE_KEYS, f"{where} [site]")
    missing = [k for k in _SITE_KEYS if k not in site]
    if missing:
        raise ValueError(f"{where} [site]: missing key(s) {missing}.")

    inp = _table(raw, 'input', where)
    _check_keys(inp, _INPUT_KEYS, f"{where} [input]")
    if 'files' not in inp or 'filetype' not in inp:
        raise ValueError(f"{where} [input]: needs 'files' and 'filetype'.")
    files = (inp['files'],) if isinstance(inp['files'], str) else tuple(inp['files'])
    filetypes = sorted(k for k, v in get_filetypes().items() if v.suffix == '.yml')
    if inp['filetype'] not in (*filetypes, PARQUET):
        raise ValueError(f"{where} [input]: unknown filetype {inp['filetype']!r}. "
                         f"Valid: {[PARQUET, *filetypes]}.")
    derived = {}
    for name, spec in _table(inp, 'derived', f"{where} [input]").items():
        w = f"{where} [input.derived] {name}"
        if not isinstance(spec, dict) or 'from' not in spec:
            raise ValueError(f"{w}: needs {{ from = \"<column>\", factor = ..., offset = ... }}.")
        _check_keys(spec, _DERIVED_KEYS, w)
        derived[name] = MappingProxyType({'from': spec['from'],
                                          'factor': float(spec.get('factor', 1.0)),
                                          'offset': float(spec.get('offset', 0.0))})

    decisions = None
    if 'decisions' in inp:
        decisions = (path.parent / inp['decisions']).resolve()
        if not decisions.is_file():
            raise ValueError(f"{where} [input]: decision file {inp['decisions']!r} not found "
                             f"(relative to {path.parent}).")

    init = _table(raw, 'init', where)
    _check_keys(init, [k for k in _init_defaults() if k not in ('roles', 'decisions')],
                f"{where} [init]")
    roles = None
    if 'roles' in raw:
        try:
            roles = Roles.from_dict(_table(raw, 'roles', where))
        except ValueError as e:
            raise ValueError(f"{where} [roles]: {e}") from None

    fluxes = {}
    for name, table in _table(raw, 'flux', where).items():
        w = f"{where} [flux.{name}]"
        if not isinstance(table, dict):
            raise ValueError(f"{w}: must be a table.")
        table = dict(table)
        if 'fluxcol' in table:
            raise ValueError(f"{w}: the table name is the flux column, remove 'fluxcol'.")
        preset = table.pop('preset', None)
        if preset is not None:
            get_preset(preset)  # raises for an unknown name
        config = _config_from_dict({'fluxcol': name, **table}, FluxConfig, source=w)
        fluxes[name] = FluxSpec(config=config, preset=preset)
    if not fluxes:
        raise ValueError(f"{where}: needs at least one [flux.<column>] table.")

    return SiteFile(path=path, site_id=str(site['id']), lat=float(site['lat']),
                    lon=float(site['lon']), utc_offset=int(site['utc_offset']),
                    files=files, filetype=inp['filetype'],
                    derived=MappingProxyType(derived), init=MappingProxyType(dict(init)),
                    fluxes=MappingProxyType(fluxes), roles=roles, decisions=decisions)


def load_site_input(site: SiteFile) -> tuple[pd.DataFrame, list[str]]:
    """Read the input files of ``site`` and add the derived columns.

    Columns that ``init_flux_data`` calculates itself (``SW_IN_POT``,
    ``DAYTIME``, ``NIGHTTIME``) are removed from the input.

    Returns:
        The data and the names of the removed columns.
    """
    from diive.flux.postprocessingchain.codegen import _RESERVED
    paths = site.input_paths()
    if site.filetype == PARQUET:
        from diive.core.io.files import load_parquet_many
        df = load_parquet_many([str(p) for p in paths])
    else:
        from diive.core.io.filereader import MultiDataFileReader
        df = MultiDataFileReader(filepaths=[str(p) for p in paths],
                                 filetype=site.filetype).data_df
    for name, spec in site.derived.items():
        if name in df.columns:
            raise ValueError(f"{site.path} [input.derived]: column {name!r} is already "
                             f"in the input data. Use another name.")
        if spec['from'] not in df.columns:
            raise KeyError(f"{site.path} [input.derived] {name}: column "
                           f"{spec['from']!r} is not in the input data.")
        df[name] = df[spec['from']] * spec['factor'] + spec['offset']
    removed = [c for c in _RESERVED if c in df.columns]
    return df.drop(columns=removed), removed


def run_site(site, fluxes=None, outdir=None, until: str | None = None,
             figures: bool = True) -> Path:
    """Run the chain for the fluxes of a site file and write the result folder.

    Args:
        site: Path of the site file, or a :class:`SiteFile`.
        fluxes: Names of the ``[flux.*]`` tables to run. ``None`` (default)
            runs all of them, in file order.
        outdir: Result folder. ``None`` (default): ``<site id>.diive`` next to
            the site file. An existing diive project there is updated, and
            the changes against its record are reported (``changes.txt``).
        until: Last level to run (``'L2'``, ``'L3.1'``, ``'L3.2'``, ``'L3.3'``,
            ``'L4.1'`` or ``'L4.2'``), see ``run_chain``. ``None``: all.
        figures: Save the figures of each flux to ``figures/`` and show them
            in the report.

    Returns:
        The result folder.
    """
    from diive.core.io.project import DiiveProject, project_name_to_dirname, save_project
    from diive.flux.postprocessingchain.levels import init_flux_data
    from diive.flux.postprocessingchain.presets import apply_preset
    from diive.flux.postprocessingchain.record import run_record
    from diive.flux.postprocessingchain.roles import config_with_roles
    from diive.flux.postprocessingchain.run_chain import run_chain

    if not isinstance(site, SiteFile):
        site = read_site_file(site)
    names = list(site.fluxes) if fluxes is None else list(fluxes)
    unknown = [n for n in names if n not in site.fluxes]
    if unknown:
        raise ValueError(f"{site.path}: no [flux.*] table for {unknown}. "
                         f"Available: {list(site.fluxes)}.")
    outdir = (Path(outdir) if outdir is not None
              else site.path.parent / project_name_to_dirname(site.site_id))

    started = datetime.now()
    tic = time.time()
    rule(f"diive run: {site.site_id}")
    df, removed = load_site_input(site)
    info(f"Input: {len(site.input_paths())} file(s), {len(df)} records, "
         f"{len(df.columns)} columns")

    combined = None
    runs = []
    for name in names:
        spec = site.fluxes[name]
        tic_flux = time.time()
        data = init_flux_data(df=df, fluxcol=name, site_lat=site.lat, site_lon=site.lon,
                              utc_offset=site.utc_offset, roles=site.roles,
                              decisions=site.decisions, **site.init)
        data = run_chain(data, spec.config, preset=spec.preset, until=until)
        images = _flux_figures(data, name, outdir) if figures else []
        if combined is None:
            combined = data.full_df.copy()
        new = [c for c in data.fpc_df.columns if c not in combined.columns]
        combined = pd.concat([combined, data.fpc_df[new]], axis=1)
        config = apply_preset(spec.config, spec.preset) if spec.preset else spec.config
        config, _ = config_with_roles(config, data.meta.roles)
        runs.append({'name': name, 'preset': spec.preset, 'config': config,
                     'levels': list(data.level_ids), 'columns': new,
                     'seconds': time.time() - tic_flux, 'figures': images,
                     'record': run_record(data, config=config, preset=spec.preset,
                                          inputs=site.input_paths())})

    extras = {
        'site': {'name': site.site_id, 'latitude': site.lat, 'longitude': site.lon,
                 'utc_offset': site.utc_offset, 'configured': True},
        'diive_run': {'site_file': str(site.path), 'fluxes': names, 'until': until,
                      'started': started.isoformat(timespec='seconds'),
                      'report': 'report.md', 'record': 'record.json'},
    }
    records = {run['name']: run['record'] for run in runs}
    previous = _previous_records(outdir, names)
    changes = None
    if previous:
        from diive.flux.postprocessingchain.record import compare_records
        old_created = next(iter(previous.values())).get('created', 'unknown')
        history = f"{HISTORY_DIR}/record_{str(old_created).replace(':', '')}.json"
        (outdir / HISTORY_DIR).mkdir(exist_ok=True)
        shutil.copyfile(outdir / 'record.json', outdir / history)
        changes = (old_created, history, compare_records(previous, records))
        extras['diive_run']['previous_record'] = history
    save_project(outdir, DiiveProject(name=site.site_id, data=combined, extras=extras))
    shutil.copyfile(site.path, outdir / 'site.toml')
    if site.decisions is not None:
        shutil.copyfile(site.decisions, outdir / 'decisions.toml')
    (outdir / 'record.json').write_text(json.dumps(records, indent=2, ensure_ascii=False) + '\n',
                                        encoding='utf-8')
    if changes is not None:
        from diive.flux.postprocessingchain.record import format_changes
        old_created, history, found = changes
        (outdir / 'changes.txt').write_text(
            f"Changes since the previous run ({old_created}, {history}):\n"
            f"{format_changes(found)}\n", encoding='utf-8')
        info(f"{len(found)} change(s) since the previous run of {old_created} (changes.txt)")
    blocks = _report_blocks(site, df, removed, runs, started, time.time() - tic, until,
                            changes=changes)
    (outdir / 'report.md').write_text(_to_markdown(blocks), encoding='utf-8')
    (outdir / 'report.html').write_text(_to_html(blocks, site.site_id, root=outdir),
                                        encoding='utf-8')
    info(f"Results: {outdir}")
    return outdir


# ------------------------------------------------------------------ plan

@dataclass(frozen=True)
class FluxPlan:
    """What :func:`run_site` would do for one flux: the levels, one line per
    level, and the problems that would stop the run."""
    name: str
    preset: str | None
    levels: tuple
    steps: tuple
    problems: tuple


@dataclass(frozen=True)
class SitePlan:
    """Result of :func:`plan_site`. ``problems`` lists what would stop the run;
    :meth:`text` gives the plan as text."""
    site: SiteFile
    files: tuple
    records: int
    period: tuple
    columns: int
    roles: tuple
    decisions: tuple
    fluxes: Mapping
    problems: tuple

    @property
    def ok(self) -> bool:
        """True if no problem would stop the run."""
        return not self.problems and not any(f.problems for f in self.fluxes.values())

    def text(self) -> str:
        s = self.site
        lines = [f"Site {s.site_id}: lat {s.lat}, lon {s.lon}, UTC offset {s.utc_offset:+d} h",
                 f"Site file: {s.path}", "Input:"]
        for pattern, found in self.files:
            lines.append(f"  {pattern}: {len(found)} file(s)" if found
                         else f"  {pattern}: NO FILE FOUND")
        if self.records:
            lines.append(f"  {self.records} records, {self.period[0]} to {self.period[1]}, "
                         f"{self.columns} columns")
        if self.roles:
            lines.append("Roles: " + ", ".join(
                f"{m.role} = {m.column}" + (f" -> {m.chain_column}"
                                            if m.chain_column != m.column else '')
                for m in self.roles))
        if s.decisions is not None:
            lines.append(f"Decisions: {len(self.decisions)} in {s.decisions.name}")
            for a in self.decisions:
                d = a.decision
                n = 'variable not in the data' if a.n_records is None else f"{a.n_records} records"
                lines.append(f"  {d.variable} {d.start} to {d.end}: {d.action} ({n})")
        for f in self.fluxes.values():
            lines.append(f"Flux {f.name}" + (f" (preset {f.preset})" if f.preset else '') + ":")
            lines += [f"  {level}: {text}" for level, text in f.steps]
            lines += [f"  PROBLEM: {p}" for p in f.problems]
        lines += [f"PROBLEM: {p}" for p in self.problems]
        lines.append("Ready to run." if self.ok else "Not ready: fix the problems above.")
        return '\n'.join(lines)


_VARIANT_NAMES = {'partition_nighttime_oneflux': 'nighttime ONEFlux',
                  'partition_nighttime_reddyproc': 'nighttime REddyProc',
                  'partition_nighttime_diive': 'nighttime diive',
                  'partition_daytime_oneflux': 'daytime ONEFlux',
                  'partition_daytime_reddyproc': 'daytime REddyProc',
                  'partition_daytime_diive': 'daytime diive'}


def _steps(prep: dict, data) -> list:
    c = prep['config']
    steps = []
    for level in prep['levels']:
        if level == 'L2':
            tests = [t for t, v in prep['level2'].items() if v.get('apply', True)]
            text = 'quality tests ' + (', '.join(tests) if tests else 'none (missing values only)')
        elif level == 'L3.1':
            text = ('storage term set to zero' if c.set_storage_to_zero else
                    f"storage term {c.storage_col or 'detected from the flux name'}"
                    + (', gaps filled' if c.gapfill_storage_term else ''))
        elif level == 'L3.2':
            n = sum(1 for a in data.meta.decisions
                    if a.decision.variable == c.fluxcol and a.decision.action == 'remove')
            text = (f"manual removal ({n} period(s)), " if n else '') + 'Hampel filter'
        elif level == 'L3.3':
            if c.ustar_detection_mode == 'bootstrap':
                text = (f"u* detection {c.ustar_bootstrap_detection_mode}, percentiles "
                        f"{', '.join(map(str, c.ustar_bootstrap_percentiles))}")
            elif isinstance(c.ustar_thresholds, dict):
                text = f"given u* thresholds for percentiles {', '.join(map(str, c.ustar_thresholds))}"
            else:
                text = (f"given u* thresholds {', '.join(map(str, c.ustar_thresholds))}"
                        + (f" ({', '.join(c.ustar_labels)})" if c.ustar_labels else ''))
            if c.ustar_reference:
                text += ', REF with the 40 ONEFlux percentiles'
        elif level == 'L4.1':
            names = {'xgb': 'XGBoost', 'mds': f"MDS ({c.mds_mode})", 'rf': 'random forest',
                     'xgbwn': 'XGBoost wet nights'}
            ran = [m for m, on in (('xgb', c.gapfill_xgb), ('mds', c.gapfill_mds),
                                   ('rf', c.gapfill_rf), ('xgbwn', c.gapfill_xgb_wetnight)) if on]
            ran = sorted(ran, key=lambda m: m != c.gapfill_main)
            text = 'gap-filling ' + ', '.join(
                names[m] + (' (main)' if m == c.gapfill_main else '') for m in ran)
        else:
            text = 'partitioning ' + ', '.join(_VARIANT_NAMES[f] for f in prep['partitioning'])
            if c.partition_reference:
                text += ', GPP and RECO REF'
        steps.append((level, text))
    return steps


def plan_site(site, fluxes=None, until: str | None = None) -> SitePlan:
    """Check a site file and its input without running the chain.

    Reads the input files, matches the roles and the decisions, and for each
    flux runs the checks of ``run_chain`` (:func:`prepare_chain`): which
    levels will run, and every missing setting or column that would stop the
    run. ``diive plan SITE_FILE`` prints the result.

    Args:
        site: Path of the site file, or a :class:`SiteFile`.
        fluxes: Names of the ``[flux.*]`` tables. ``None``: all.
        until: Last level to run, as in :func:`run_site`.

    Returns:
        A :class:`SitePlan`. A site file that cannot be read raises
        ``ValueError`` as in :func:`read_site_file`.
    """
    from diive.flux.postprocessingchain.levels import init_flux_data
    from diive.flux.postprocessingchain.run_chain import prepare_chain

    if not isinstance(site, SiteFile):
        site = read_site_file(site)
    names = list(site.fluxes) if fluxes is None else list(fluxes)
    problems = [f"no [flux.*] table for {n!r}" for n in names if n not in site.fluxes]
    names = [n for n in names if n in site.fluxes]

    files = []
    for pattern in site.files:
        try:
            found = tuple(dataclasses.replace(site, files=(pattern,)).input_paths())
        except FileNotFoundError:
            found = ()
            problems.append(f"no file matches {pattern!r}")
        files.append((pattern, found))

    df = None
    if not problems or all(found for _, found in files):
        try:
            df, _ = load_site_input(site)
        except (ValueError, KeyError, FileNotFoundError) as err:
            problems.append(str(err))

    plans, roles, decisions = {}, (), ()
    for name in names:
        spec = site.fluxes[name]
        steps, levels, flux_problems = (), (), []
        if df is not None:
            try:
                data = init_flux_data(df=df, fluxcol=name, site_lat=site.lat,
                                      site_lon=site.lon, utc_offset=site.utc_offset,
                                      roles=site.roles, decisions=site.decisions, **site.init)
                roles, decisions = data.meta.roles, data.meta.decisions
                prep = prepare_chain(data, spec.config, preset=spec.preset, until=until)
                levels, steps = tuple(prep['levels']), tuple(_steps(prep, data))
            except (ValueError, KeyError) as err:
                flux_problems.append(str(err.args[0] if isinstance(err, KeyError) else err))
        plans[name] = FluxPlan(name=name, preset=spec.preset, levels=levels, steps=steps,
                               problems=tuple(flux_problems))
    idx = df.index if df is not None else None
    return SitePlan(site=site, files=tuple(files),
                    records=0 if idx is None else len(idx),
                    period=() if idx is None or not len(idx) else (idx.min(), idx.max()),
                    columns=0 if df is None else len(df.columns), roles=roles,
                    decisions=decisions, fluxes=MappingProxyType(plans),
                    problems=tuple(problems))


# ------------------------------------------------------------------ report
# A report is a list of blocks, rendered once as Markdown and once as HTML:
# ('h1'|'h2'|'p', text), ('table', [(key, value), ...]), ('list', [item, ...]),
# ('code', text), ('refs', [text, ...]), ('grid', (header, rows)) for a table with a header,
# ('image', (caption, path)) with the path relative to the result folder.

FIGURES_DIR = 'figures'


def _flux_figures(data, name: str, outdir: Path) -> list:
    """Save the figures of one flux as PNG files in ``outdir/figures`` and
    return ``[(caption, relative path), ...]``: the annual budget of each
    variable and the cumulative sums of the gap-filled fluxes. Empty before
    Level 4.1. A figure that fails gives a warning, so the run results are
    still saved."""
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure
    from diive.flux.postprocessingchain.budget import annual_units, chain_budgets
    from diive.flux.postprocessingchain.reports import plot_gapfilled_cumulative

    if not data.levels.has_level41():
        return []
    folder = outdir / FIGURES_DIR
    folder.mkdir(parents=True, exist_ok=True)
    out = []

    def save(fig, key, caption):
        rel = f"{FIGURES_DIR}/{_file_stem(name)}_{_file_stem(key)}.png"
        fig.savefig(outdir / rel, dpi=100, bbox_inches='tight')  # keep long titles whole
        out.append((caption, rel))

    try:
        for var, budget in chain_budgets(data).items():
            fig = Figure(figsize=(9, 3.2), layout='constrained')
            budget.plot(ax=fig.add_subplot(), showplot=False)
            save(fig, f"budget_{var}", f"Annual {var}: range over all members and per source.")
        gain, units = annual_units(data) or (1, '')
        fig = plot_gapfilled_cumulative(data, gain=gain, units=units, showplot=False)
        try:
            save(fig, 'cumulative', 'Cumulative sums of the gap-filled fluxes, one line per year.')
        finally:
            plt.close(fig)
    except Exception as err:  # a figure must not cost the results of the run
        warn(f"{name}: figures stopped after {len(out)}: {type(err).__name__}: {err}")
    return out


def _file_stem(text: str) -> str:
    return re.sub(r'[^\w.-]', '_', str(text))


def _previous_records(outdir: Path, names: list) -> dict:
    """Records of the fluxes in ``names`` from an earlier run in ``outdir``,
    empty if there is none or it cannot be read."""
    from diive.flux.postprocessingchain.record import read_records
    path = outdir / 'record.json'
    if not path.is_file():
        return {}
    try:
        old = read_records(path)
    except (ValueError, KeyError) as err:
        warn(f"The record of the previous run cannot be read ({err}). No change report.")
        return {}
    return {name: old[name] for name in names if name in old}


def _report_blocks(site: SiteFile, df: pd.DataFrame, removed: list, runs: list,
                   started: datetime, seconds: float, until: str | None = None,
                   changes: tuple | None = None) -> list:
    from diive import __version__
    idx = df.index
    blocks = [
        ('h1', f"diive run: {site.site_id}"),
        ('table', [
            ('Site', f"{site.site_id}, lat {site.lat}, lon {site.lon}, "
                     f"UTC offset {site.utc_offset:+d} h"),
            ('diive version', __version__),
            ('Started', started.isoformat(sep=' ', timespec='seconds')),
            ('Run time', f"{seconds:.1f} s"),
            ('Site file', str(site.path)),
            *([('Stopped after', until)] if until else []),
        ]),
        *_change_blocks(changes),
        ('h2', 'Input'),
        ('table', [
            ('Filetype', site.filetype),
            ('Records', f"{len(df)}, {idx.min()} to {idx.max()}" if len(df) else '0'),
            ('Time resolution', str(getattr(idx, 'freqstr', None) or 'not detected')),
            ('Columns', str(len(df.columns))),
        ]),
        ('p', 'Files:'),
        ('list', [str(p) for p in site.input_paths()]),
    ]
    if site.derived:
        blocks += [('p', 'Derived columns:'),
                   ('list', [f"{n} = {s['from']}"
                             + (f" * {s['factor']:g}" if s['factor'] != 1 else '')
                             + (f" + {s['offset']:g}" if s['offset'] else '')
                             for n, s in site.derived.items()])]
    roles = runs[0]['record']['roles'] if runs else {}
    if roles:
        blocks += [('p', 'Driver roles:'),
                   ('list', [f"{r} = {v['column']} ({v['unit']})"
                             + (f" -> {v['chain_column']}" if 'chain_column' in v else '')
                             for r, v in roles.items()])]
    if removed:
        blocks += [('p', f"Removed from the input, because init_flux_data calculates "
                         f"them: {', '.join(removed)}.")]
    from diive.flux.postprocessingchain.record import methods_text, references
    for run in runs:
        methods = methods_text(run['record'])
        blocks += [
            ('h2', f"Flux {run['name']}"),
            ('table', [
                ('Preset', run['preset'] or 'none'),
                ('Levels', ', '.join(run['levels'])),
                ('Run time', f"{run['seconds']:.1f} s"),
                ('New columns', str(len(run['columns']))),
            ]),
            ('p', 'Settings (FluxConfig after the preset, fields that differ from the default):'),
            ('code', run['config'].to_toml()),
        ]
        if methods:
            blocks += [('p', 'Methods:'), ('p', methods),
                       ('p', 'References:'), ('refs', references(run['record']))]
        blocks += _decision_blocks(run['record'].get('decisions') or [])
        blocks += _budget_blocks(run['record'].get('budget') or {})
        blocks += [('image', image) for image in run.get('figures', [])]
        blocks += [('p', 'Columns:'), ('list', run['columns'])]
    return blocks


def _decision_blocks(decisions: list) -> list:
    """One table of the manual decisions, with the records each changed."""
    if not decisions:
        return []
    header = ['Variable', 'Period', 'Action', 'Records', 'Reason', 'Author', 'Decided']
    rows = [[d['variable'], f"{d['start']} to {d['end']}",
             d['action'] + (f" ({d['value']:g})" if 'value' in d else ''),
             '-' if d['n_records'] is None else str(d['n_records']),
             d['reason'], d.get('author', ''), d.get('decided', '')] for d in decisions]
    return [('p', 'Manual decisions from the decision log (records: records with data in the '
                  'period):'), ('grid', (header, rows))]


_MAX_CHANGES = 200


def _change_blocks(changes) -> list:
    """The changes since the previous run, as a list (at most ``_MAX_CHANGES``
    lines, the rest is in ``changes.txt``)."""
    if changes is None:
        return []
    from diive.flux.postprocessingchain.record import format_changes
    old_created, history, found = changes
    lines = format_changes(found).splitlines() if found else []
    blocks = [('h2', 'Changes since the previous run'),
              ('p', f"Previous run: {old_created}, record kept as {history}. "
                    + (f"{len(found)} change(s)." if found else "No changes."))]
    if lines:
        more = len(lines) - _MAX_CHANGES
        blocks.append(('list', lines[:_MAX_CHANGES]
                       + ([f"... {more} more in changes.txt"] if more > 0 else [])))
    return blocks


_SOURCE_NAMES = {'ustar': 'u*', 'gapfilling': 'gap-filling', 'partitioning': 'partitioning',
                 'interaction': 'interaction'}


def _budget_blocks(budget: dict) -> list:
    """One table per variable: median, range and the shares of the variance."""
    blocks = []

    def fmt(v):
        return '-' if v is None else f"{v:,.0f}"

    def share(v):
        return '-' if v is None else f"{v:.0%}"

    for var, b in budget.items():
        sources = list(b['levels']) + ['interaction']
        header = ['Year', f"Median ({b['units']})", 'Range', 'Members',
                  *(f"{_SOURCE_NAMES[s]} share" for s in sources)]
        rows = []
        for year, y in b['years'].items():
            rows.append([year + ('' if y['complete'] else ' *'), fmt(y['median']),
                         f"{fmt(y['min'])} to {fmt(y['max'])}", str(y['n']),
                         *(share(y['shares'].get(s)) for s in sources)])
        levels = '; '.join(
            f"{_SOURCE_NAMES[s]}: " + (', '.join(map(str, v)) if len(v) <= 6
                                       else f"{len(v)} scenarios, {v[0]} to {v[-1]}")
            for s, v in b['levels'].items())
        blocks += [('p', f"Annual {var} over the members ({levels}). The shares are "
                         f"fractions of the variance across the members. "
                         f"* Incomplete year or missing records."),
                   ('grid', (header, rows))]
    return blocks


def _md_cell(text: str) -> str:
    return str(text).replace('|', '\\|')


def _to_markdown(blocks: list) -> str:
    out = []
    for kind, content in blocks:
        if kind == 'h1':
            out.append(f"# {content}")
        elif kind == 'h2':
            out.append(f"## {content}")
        elif kind == 'p':
            out.append(content)
        elif kind == 'table':
            out.append('\n'.join(['| | |', '|---|---|',
                                  *(f"| {_md_cell(k)} | {_md_cell(v)} |" for k, v in content)]))
        elif kind == 'list':
            out.append('\n'.join(f"- `{item}`" for item in content) or '- none')
        elif kind == 'refs':
            out.append('\n'.join(f"- {item}" for item in content))
        elif kind == 'code':
            out.append(f"```toml\n{content.rstrip()}\n```")
        elif kind == 'grid':
            header, rows = content
            out.append('\n'.join(['| ' + ' | '.join(map(_md_cell, header)) + ' |',
                                   '|' + '---|' * len(header),
                                   *('| ' + ' | '.join(map(_md_cell, r)) + ' |' for r in rows)]))
        elif kind == 'image':
            caption, path = content
            out.append(f"![{caption}]({path})\n\n*{caption}*")
    return '\n\n'.join(out) + '\n'


def _to_html(blocks: list, title: str, root: Path | None = None) -> str:
    """HTML page of the blocks. With ``root`` (the result folder), images are
    embedded as data URIs, so the page needs no other file. Without, they are linked."""
    e = html.escape
    body = []
    for kind, content in blocks:
        if kind in ('h1', 'h2', 'p'):
            body.append(f"<{kind}>{e(content)}</{kind}>")
        elif kind == 'table':
            rows = ''.join(f"<tr><th>{e(str(k))}</th><td>{e(str(v))}</td></tr>"
                           for k, v in content)
            body.append(f"<table>{rows}</table>")
        elif kind == 'list':
            items = ''.join(f"<li><code>{e(str(i))}</code></li>" for i in content)
            body.append(f"<ul>{items or '<li>none</li>'}</ul>")
        elif kind == 'refs':
            body.append(f"<ul>{''.join(f'<li>{e(str(i))}</li>' for i in content)}</ul>")
        elif kind == 'code':
            body.append(f"<pre><code>{e(content)}</code></pre>")
        elif kind == 'grid':
            header, rows = content
            head = ''.join(f"<th>{e(str(h))}</th>" for h in header)
            cells = ''.join('<tr>' + ''.join(f"<td>{e(str(c))}</td>" for c in r) + '</tr>'
                            for r in rows)
            body.append(f"<table><tr>{head}</tr>{cells}</table>")
        elif kind == 'image':
            caption, path = content
            src = path
            if root is not None:
                src = ('data:image/png;base64,'
                       + base64.b64encode((Path(root) / path).read_bytes()).decode('ascii'))
            body.append(f"<figure><img src=\"{e(src)}\" alt=\"{e(caption)}\">"
                        f"<figcaption>{e(caption)}</figcaption></figure>")
    style = ("body{font-family:sans-serif;max-width:60rem;margin:2rem auto;color:#263238}"
             "th{text-align:left;padding-right:1.5rem;vertical-align:top}"
             "pre{background:#ECEFF1;padding:0.8rem;overflow-x:auto}"
             "figure{margin:1rem 0}img{max-width:100%}figcaption{font-size:0.9rem}")
    return ("<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            f"<title>diive run: {e(title)}</title><style>{style}</style></head>"
            f"<body>\n{chr(10).join(body)}\n</body></html>\n")
