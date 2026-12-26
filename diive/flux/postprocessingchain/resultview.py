"""
POSTPROCESSINGCHAIN.RESULTVIEW: READ A RESULT FOLDER OF DIIVE RUN
=================================================================

Read the result folder of ``diive fluxchain run`` for a viewer: the saved levels, the
settings and the summary per level, and the series to show for each level.

Part of the diive library: https://github.com/holukas/diive

:func:`read_result` reads only the small files of the folder
(``project.json``, ``record.json`` and ``steps.json`` of each flux), so it is
fast. :func:`load_flux` loads the saved levels of one flux with the level
store. :func:`level_views` gives the series to show for one level of the
loaded data. :func:`check_site` finds the saved levels that the site file
changed since the run, and :func:`rerun_args` gives the ``diive fluxchain run``
arguments that run them again. :func:`compare_views` matches the series of a
level in two runs, and :func:`pair_stats` counts the records that are not the
same. :func:`level_frame` gives the input data with the results up to one
level, to open in the desktop app.

A level is saved when its folder in ``chain/<flux>/`` has a ``state.json``
(see :mod:`~diive.flux.postprocessingchain.levelstore`). Its settings are the
settings that the run used, from ``steps.json`` (see
:mod:`~diive.flux.postprocessingchain.stepwise`). Its summary is from the run
record (see :mod:`~diive.flux.postprocessingchain.summary`).

Example::

    result = read_result('CH-LAE_fluxchain.diive')
    flux = result.fluxes['FC']
    data = load_flux(flux)
    for view in level_views(data, 'L3.2'):
        print(view.title, view.values.count())
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from diive.core.utils.paths import hide_home, read_stored_path
from diive.flux.postprocessingchain.levelstore import LEVELS, load_levels, saved_levels
from diive.flux.postprocessingchain.stepwise import CHAIN_DIR, read_steps, unfinished_message

#: The level marks a record that the level removed (in ``reference``, not in ``values``).
REMOVED = 'removed'

#: The level marks a record that the level filled (in ``values``, not in ``reference``).
FILLED = 'filled'


@dataclass(frozen=True)
class FluxResult:
    """Saved results of one flux in a result folder.

    Attributes:
        name: Name of the flux table in the site file (``[flux.FC]`` gives
            ``'FC'``).
        folder: Folder of the saved chain, ``<result>/chain/<name>``.
        saved: Saved levels, in chain order.
        settings: Settings that the run used, ``{level: {name: value}}``.
            Empty if the folder has no ``steps.json``.
        summary: Short summary per level, ``{level: text}``. Empty if the
            folder has no run record for this flux.
        diive_version: diive version that saved the levels, None if unknown.
    """
    name: str
    folder: Path
    saved: list[str]
    settings: dict = field(default_factory=dict)
    summary: dict = field(default_factory=dict)
    diive_version: str | None = None
    #: ``{'level': ..., 'reason': ...}`` if the results were out of date when a later
    #: run wrote the folder without this flux, else empty.
    out_of_date: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ResultFolder:
    """Content of a result folder of ``diive fluxchain run``.

    Attributes:
        folder: The result folder.
        site_id: Site ID from the project file, None if unknown.
        started: Start time of the run (ISO text), None if unknown.
        site_file: Path of the site file of the run, None if unknown.
        report: Path of ``report.html``, None if the folder has none.
        fluxes: ``{name: FluxResult}``, in the order of the run.
        site: Site details of the project file (``name``, ``latitude``,
            ``longitude``, ``utc_offset``). Empty if the file has none.
        unfinished: What to know if the last run did not finish, else None.
    """
    folder: Path
    site_id: str | None
    started: str | None
    site_file: str | None
    report: Path | None
    fluxes: dict[str, FluxResult]
    site: dict = field(default_factory=dict)
    unfinished: str | None = None


@dataclass(frozen=True)
class LevelView:
    """One series to show for a level.

    Attributes:
        title: Text that says what the series is.
        values: The series after the level.
        reference: The series before the level, None if the level has no
            series to compare with.
        marks: :data:`REMOVED` (mark the records of ``reference`` that are
            missing in ``values``), :data:`FILLED` (mark the records of
            ``values`` that are missing in ``reference``) or None.
    """
    title: str
    values: pd.Series
    reference: pd.Series | None = None
    marks: str | None = None


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def result_path(path) -> Path:
    """The default result folder of a site file (``.toml``). Another path stays
    as it is.

    Raises:
        FileNotFoundError: The site file does not exist or has no default
            result folder yet.
    """
    from diive.flux.postprocessingchain.site import result_folder
    path = Path(path)
    if path.suffix.lower() != '.toml' or path.is_dir():
        return path
    if not path.is_file():
        raise FileNotFoundError(f"Site file not found: {path}")
    folder = result_folder(path)
    if not folder.is_dir():
        raise FileNotFoundError(f"The site file {path} has no result folder {folder.name} yet. Run "
                                f"diive fluxchain run {path}, or give the folder of --out.")
    return folder


def read_result(folder) -> ResultFolder:
    """Read the small files of a result folder of ``diive fluxchain run``.

    Args:
        folder: The result folder, for example ``CH-LAE_fluxchain.diive``.

    Returns:
        A :class:`ResultFolder`.

    Raises:
        FileNotFoundError: If ``folder`` is not a folder.
        ValueError: If ``folder`` has no saved chain (no ``chain/`` folder
            with a flux in it).
    """
    from diive.flux.postprocessingchain.record import read_records
    from diive.flux.postprocessingchain.summary import level_summary
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Result folder not found: {folder}")
    chain = folder / CHAIN_DIR
    names = sorted(p.name for p in chain.iterdir() if p.is_dir()) if chain.is_dir() else []
    if not names:
        raise ValueError(f"{folder} is not a result folder of diive fluxchain run "
                         f"(no saved chain in {CHAIN_DIR}/).")
    manifest = _read_json(folder / 'project.json') or {}
    extras = manifest.get('extras') or {}
    run = extras.get('diive_run') or {}
    site = extras.get('site') if isinstance(extras.get('site'), dict) else {}
    site_id = site.get('name') or manifest.get('name')
    # The order of the run first, then any other saved flux
    order = [n for n in run.get('fluxes') or [] if n in names]
    names = order + [n for n in names if n not in order]
    try:
        records = read_records(folder) if (folder / 'record.json').is_file() else {}
    except (ValueError, KeyError, TypeError, OSError):
        records = {}
    fluxes = {}
    for name in names:
        steps = read_steps(chain / name) or {}
        record = records.get(name)
        summary = dict(level_summary(record)) if isinstance(record, dict) else {}
        fluxes[name] = FluxResult(
            name=name, folder=chain / name, saved=saved_levels(chain / name),
            settings={lv: (v or {}).get('settings') or {}
                      for lv, v in (steps.get('levels') or {}).items()},
            summary=summary, diive_version=steps.get('diive_version'),
            out_of_date=(record.get('out_of_date') or {}) if isinstance(record, dict) else {})
    report = folder / 'report.html'
    return ResultFolder(folder=folder, site_id=site_id, started=run.get('started'),
                        site_file=(read_stored_path(run['site_file'], folder)
                                   if run.get('site_file') else None),
                        report=report if report.is_file() else None, fluxes=fluxes,
                        site=dict(site), unfinished=unfinished_message(folder))


@dataclass(frozen=True)
class SiteCheck:
    """Saved levels of one flux compared with the site file as it is now.

    Attributes:
        changed: ``{level: [setting, ...]}``, the levels whose own settings
            are not the same as in the saved run. ``'[site]'``, ``'[init]'``,
            ``'[input]'``, ``'[roles]'`` and ``'decisions'`` stand for a
            change in that part of the site file or in the decision file.
        out_of_date: Saved levels that a run would give other results for:
            the first changed level and all saved levels after it.
        problem: Why the check could not be made (for example, the site file
            is missing or a setting is not valid), else None.
        settings: Settings per level from the site file now, ``{level:
            {setting: value}}``, as ``steps.json`` has them. Empty if the
            check could not be made.
    """
    changed: dict
    out_of_date: list
    problem: str | None = None
    settings: dict = field(default_factory=dict)


def _table_of(raw: dict, key: str):
    return raw.get(key) if isinstance(raw, dict) else None


def _with_co2_flux(result: ResultFolder, site, spec) -> tuple:
    """``spec`` with the u* thresholds that the CO2 flux detected in the run, and
    a text if a new run of the CO2 flux can give other ones, else ``''``."""
    from diive.flux.postprocessingchain.stepwise import _with_scenarios
    from diive.flux.postprocessingchain.ustarshare import is_open
    source = result.fluxes.get(spec.ustar_from) if spec.ustar_from else None
    if source is None or 'L3.3' not in source.saved or not is_open(spec.config):
        return spec, ''
    data = load_flux(source, until='L3.3')
    out = check_site(result, source, data).out_of_date
    text = f"u* thresholds of {spec.ustar_from}" if {'L2', 'L3.1', 'L3.2', 'L3.3'} & set(out) else ''
    return _with_scenarios(spec, data.levels.ustar_scenarios), text


def _changed_decisions(result: ResultFolder, site, name: str) -> tuple[bool, bool]:
    """Compare the decision file with its copy in the result folder: True if the
    decisions on the flux ``name`` changed (Level 3.2), and True if the ones on
    other variables that this flux uses changed (Level 2)."""
    from diive.flux.postprocessingchain.site import flux_decisions
    from diive.flux.postprocessingchain.stepwise import _DECISION_KEYS
    from diive.preprocessing.decisions import DecisionLog
    parts = []
    for path in (Path(result.folder) / 'decisions.toml', site.decisions):
        log = DecisionLog.read(path) if path is not None and path.is_file() else DecisionLog()
        found = [(d.variable == name, [getattr(d, k) for k in _DECISION_KEYS])
                 for d in flux_decisions(site, name, log).decisions]
        parts.append(([d for own, d in found if own], [d for own, d in found if not own]))
    (own_old, other_old), (own_now, other_now) = parts
    return own_old != own_now, other_old != other_now


def check_site(result: ResultFolder, flux: FluxResult, data) -> SiteCheck:
    """Compare the saved levels of a flux with the site file as it is now.

    The settings of each level (see
    :func:`~diive.flux.postprocessingchain.stepwise.level_settings`) are
    calculated from the site file now and compared with the settings in
    ``steps.json``. Level 2 also compares the ``[site]``, ``[input]``,
    ``[init]`` and ``[roles]`` tables with the copy of the site file in the
    result folder (``site.toml``), and the decision file with its copy
    (``decisions.toml``). A change of the input data itself is not found
    here: ``diive fluxchain run`` checks it.

    Args:
        result: The result folder, from :func:`read_result`.
        flux: A flux of ``result``.
        data: The loaded levels of ``flux``, from :func:`load_flux`.

    Returns:
        A :class:`SiteCheck`.
    """
    from diive.core.io.tomlfile import TomlError, decode_toml, parse_toml
    from diive.flux.postprocessingchain.site import read_site_file
    from diive.flux.postprocessingchain.stepwise import _changed, _settings, site_message
    if not result.site_file or not Path(result.site_file).is_file():
        return SiteCheck({}, [], f"The site file of the run is not found: {result.site_file}")
    try:
        site = read_site_file(result.site_file)
        spec = site.fluxes.get(flux.name)
        if spec is None:
            return SiteCheck({}, [], f"The site file has no [flux.{flux.name}] table now.")
        last = flux.saved[-1] if flux.saved else None
        spec, source = _with_co2_flux(result, site, spec)
        now = _settings(data, spec.config, last)
    except (ValueError, KeyError, TypeError, OSError) as err:
        return SiteCheck({}, [], f"The site file cannot be checked: "
                                 f"{site_message(err, flux.name, data)}")
    changed = {}
    for level in flux.saved:
        fields = _changed(flux.settings.get(level) or {}, now.get(level) or {})
        if fields:
            changed[level] = fields
    if source and 'L3.3' in flux.saved:
        changed['L3.3'] = sorted({*changed.get('L3.3', []), source})
    # The tables that change the start data, against the copies of the run
    copy = Path(result.folder) / 'site.toml'
    if copy.is_file() and 'L2' in flux.saved:
        try:
            # The copy has ~ for the home folder
            old, new = (parse_toml(hide_home(decode_toml(Path(p).read_bytes(), str(p))), str(p))
                        for p in (copy, result.site_file))
        except (OSError, TomlError):
            old = new = {}
        for raw in (old, new):  # _changed_decisions compares the decisions
            if isinstance(raw.get('input'), dict):
                raw['input'] = {k: v for k, v in raw['input'].items() if k != 'decisions'}
        parts = [f'[{key}]' for key in ('site', 'input', 'init', 'roles')
                 if _table_of(old, key) != _table_of(new, key)]
        own, other = _changed_decisions(result, site, flux.name)
        if other:
            parts.append('decisions')
        if own and 'L3.2' in flux.saved:
            changed['L3.2'] = sorted({*changed.get('L3.2', []), 'decisions'})
        if parts:
            changed['L2'] = sorted(set(changed.get('L2', [])) | set(parts))
    if flux.out_of_date.get('level') in flux.saved:
        # The copies are from a later run without this flux, so they do not show the change
        level = flux.out_of_date['level']
        changed[level] = sorted({*changed.get(level, []), flux.out_of_date['reason']})
    first = next((lv for lv in flux.saved if lv in changed), None)
    out = flux.saved[flux.saved.index(first):] if first else []
    return SiteCheck(changed, out, settings=now)


def rerun_args(result: ResultFolder, level: str) -> list[str]:
    """Arguments of ``diive fluxchain run`` that run ``level`` and the later levels again.

    The run goes into the same result folder and stops at the last level that
    a flux of the result has saved (at least ``level``). All fluxes run, as
    ``diive fluxchain run`` writes the record and the report of all fluxes.

    Args:
        result: The result folder, from :func:`read_result`.
        level: First level to run.

    Returns:
        For example ``['fluxchain', 'run', 'CH-LAE.toml', '--out', 'CH-LAE_fluxchain.diive',
        '--level', 'L3.2', '--until', 'L4.1']``.

    Raises:
        ValueError: If the result folder does not name its site file, or
            ``level`` is not a level of the chain.
    """
    if level not in LEVELS:
        raise ValueError(f"level={level!r} is not valid. Valid: {list(LEVELS)}.")
    if not result.site_file:
        raise ValueError(f"{result.folder} does not name the site file of the run.")
    last = max((LEVELS.index(f.saved[-1]) for f in result.fluxes.values() if f.saved),
               default=0)
    until = LEVELS[max(last, LEVELS.index(level))]
    return ['fluxchain', 'run', str(result.site_file), '--out', str(result.folder),
            '--level', level, '--until', until]


def update_args(result: ResultFolder) -> list[str]:
    """Arguments of ``diive fluxchain run`` that run the levels that changed again.

    As :func:`rerun_args`, but the run finds the first level of each flux
    itself, for example after a change of the decision file.

    Raises:
        ValueError: If the result folder does not name its site file.
    """
    args = rerun_args(result, LEVELS[0])
    i = args.index('--level')
    return args[:i] + args[i + 2:]


def run_args(site_file, until: str | None = None) -> list[str]:
    """Arguments of ``diive fluxchain run`` that run all levels of a site file
    into its default result folder (see
    :func:`~diive.flux.postprocessingchain.site.result_folder`).

    Args:
        site_file: Path of the site file.
        until: Last level to run. None: all levels.

    Returns:
        For example ``['fluxchain', 'run', 'CH-LAE.toml', '--until', 'L3.3']``.

    Raises:
        ValueError: If ``until`` is not a level of the chain.
    """
    if until is not None and until not in LEVELS:
        raise ValueError(f"until={until!r} is not valid. Valid: {list(LEVELS)}.")
    return ['fluxchain', 'run', str(site_file)] + (['--until', until] if until else [])


def load_flux(flux: FluxResult, until: str | None = None):
    """Load the saved levels of one flux.

    Args:
        flux: A flux of :func:`read_result`.
        until: Last level to load. Default None: every saved level.

    Returns:
        ``FluxLevelData``, as after the live run of the last loaded level.
    """
    return load_levels(flux.folder, until=until, verbose=0)


def level_frame(flux: FluxResult, level: str) -> pd.DataFrame:
    """The input data of a flux with the results up to one level.

    The levels up to ``level`` are loaded again, so the frame has the columns
    of these levels only, as after a run that stopped at ``level``.

    Args:
        flux: A flux of :func:`read_result`.
        level: Last level, one of the saved levels of ``flux``.

    Returns:
        The input columns first, then the columns that the levels added (see
        ``FluxLevelData.merged_df``).

    Raises:
        ValueError: If ``level`` is not a saved level of ``flux``.
    """
    if level not in flux.saved:
        raise ValueError(f"Level {level} of {flux.name} is not saved. "
                         f"Saved: {flux.saved}.")
    return load_flux(flux, until=level).merged_df(verbose=0)


def _named(series: pd.Series | None, name: str) -> pd.Series | None:
    return None if series is None else series.rename(name)


def _main_first(keys, main) -> list:
    keys = list(keys)
    return ([main] if main in keys else []) + [k for k in keys if k != main]


def decision_columns(data) -> dict[str, str]:
    """The columns that manual decisions of a flux are usually about: the flux,
    and the drivers from the ``[roles]`` of the site file.

    Args:
        data: ``FluxLevelData``, for example from :func:`load_flux`.

    Returns:
        ``{column: text}``, the flux first. The text is the roles of the column.
    """
    flux = data.meta.fluxcol
    roles: dict = {}
    for m in data.meta.roles:
        if m.column != flux and m.column in data.full_df.columns:
            roles.setdefault(m.column, []).append(m.role)
    return {flux: flux, **{col: ', '.join(names) for col, names in roles.items()}}


def driver_view(data, column: str) -> LevelView:
    """The input series of a driver, with the applied manual decisions."""
    return LevelView(title=f"Input: {column}", values=data.full_df[column])


def level_views(data, level: str) -> list[LevelView]:
    """The series to show for one level of a loaded result.

    - L2: the flux after the quality flags, the input flux as reference.
    - L3.1: the flux after the storage correction.
    - L3.2: the flux after the outlier tests, the L3.1 flux as reference.
    - L3.3: per u* scenario, the flux after the u* filter, the L3.2 flux as
      reference.
    - L4.1: per method (the main method first) and u* scenario, the
      gap-filled flux, the measured L3.3 flux as reference.
    - L4.2: per variant and u* scenario, GPP and RECO.

    Args:
        data: ``FluxLevelData``, for example from :func:`load_flux`.
        level: One of ``'L2'``, ``'L3.1'``, ``'L3.2'``, ``'L3.3'``,
            ``'L4.1'``, ``'L4.2'``.

    Returns:
        ``[LevelView, ...]``, empty if the level did not run.

    Raises:
        ValueError: If ``level`` is not a level of the chain.
    """
    if level not in LEVELS:
        raise ValueError(f"level={level!r} is not valid. Valid: {list(LEVELS)}.")
    if level not in data.level_ids:
        return []
    lvl = data.levels
    if level == 'L2':
        raw = data.fpc_df[data.meta.fluxcol]
        return [LevelView("Flux after the Level 2 quality flags",
                          _named(lvl.filteredseries_level2_qcf, 'L2'),
                          reference=_named(raw, 'input'), marks=REMOVED)]
    if level == 'L3.1':
        return [LevelView("Flux after the storage correction",
                          _named(lvl.filteredseries_level31_qcf, 'L3.1'))]
    if level == 'L3.2':
        return [LevelView("Flux after the outlier tests",
                          _named(lvl.filteredseries_level32_qcf, 'L3.2'),
                          reference=_named(lvl.filteredseries_level31_qcf, 'L3.1'),
                          marks=REMOVED)]
    if level == 'L3.3':
        before = _named(lvl.filteredseries_level32_qcf, 'L3.2')
        return [LevelView(f"Flux after the u* filter, {scen}", _named(s, scen),
                          reference=before, marks=REMOVED)
                for scen, s in lvl.filteredseries_level33_qcf.items()]
    if level == 'L4.1':
        cols = data.gapfilled_cols()
        views = []
        for method in _main_first(cols, data.main_gapfill_method()):
            for scen, col in cols[method].items():
                measured = lvl.filteredseries_level33_qcf.get(scen)
                views.append(LevelView(
                    f"Gap-filled flux, {method.upper()}, {scen}",
                    _named(data.fpc_df[col], col),
                    reference=_named(measured, 'measured'), marks=FILLED))
        return views
    views = []
    for variant, by_scen in data.partitioned_cols().items():
        for scen, cols in by_scen.items():
            for part in ('GPP', 'RECO'):
                col = next((c for c in cols if c.startswith(f'{part}_')), None)
                if col is not None:
                    views.append(LevelView(f"{part}, {variant}, {scen}",
                                           _named(data.fpc_df[col], col)))
    return views


@dataclass(frozen=True)
class ViewPair:
    """One series of a level in two runs.

    Attributes:
        title: Title of the series, as :class:`LevelView` gives it.
        this: The series in this run, None if this run has no such series.
        other: The series in the other run, None if the other run has no such
            series.
    """
    title: str
    this: pd.Series | None
    other: pd.Series | None


@dataclass(frozen=True)
class PairStats:
    """Record counts of a :class:`ViewPair`.

    Attributes:
        n_this: Records with a value in this run.
        n_other: Records with a value in the other run.
        only_this: Records with a value in this run only.
        only_other: Records with a value in the other run only.
        n_changed: Records with a value in both runs, but not the same value.
        max_abs_diff: Largest absolute difference of these records, None if
            ``n_changed`` is 0.
    """
    n_this: int
    n_other: int
    only_this: int
    only_other: int
    n_changed: int
    max_abs_diff: float | None

    @property
    def same(self) -> bool:
        """True if both runs have the same records with the same values."""
        return not (self.only_this or self.only_other or self.n_changed)


def compare_views(this, other, level: str) -> list[ViewPair]:
    """The series of one level in two loaded results, matched by title.

    Args:
        this: ``FluxLevelData`` of this run, for example from
            :func:`load_flux`.
        other: ``FluxLevelData`` of the other run, None if it is not
            available.
        level: One of ``'L2'``, ``'L3.1'``, ``'L3.2'``, ``'L3.3'``,
            ``'L4.1'``, ``'L4.2'``.

    Returns:
        ``[ViewPair, ...]``: the series of this run in the order of
        :func:`level_views`, then the series that only the other run has.
        Empty if the level ran in neither run.

    Raises:
        ValueError: If ``level`` is not a level of the chain.
    """
    mine = level_views(this, level)
    theirs = {v.title: v.values for v in level_views(other, level)} if other is not None else {}
    pairs = [ViewPair(v.title, v.values, theirs.pop(v.title, None)) for v in mine]
    return pairs + [ViewPair(title, None, values) for title, values in theirs.items()]


def align_pair(pair: ViewPair) -> tuple[pd.Series, pd.Series]:
    """The two series of ``pair`` on the records of both, missing series as empty."""
    this = pair.this if pair.this is not None else pd.Series(dtype=float)
    other = pair.other if pair.other is not None else pd.Series(dtype=float)
    index = this.index.union(other.index)
    return this.reindex(index), other.reindex(index)


def pair_difference(pair: ViewPair) -> pd.Series:
    """This run minus the other run, missing where a run has no value.

    Args:
        pair: A :class:`ViewPair`.

    Returns:
        The difference on the records of both series.
    """
    this, other = align_pair(pair)
    return (this.astype(float) - other.astype(float)).rename('difference')


def pair_stats(pair: ViewPair) -> PairStats:
    """Count the records that are not the same in the two runs.

    Values are compared exactly: a difference in the last digit counts.

    Args:
        pair: A :class:`ViewPair`.

    Returns:
        A :class:`PairStats`.
    """
    this, other = align_pair(pair)
    has_this, has_other = this.notna(), other.notna()
    both = has_this & has_other
    changed = both & (this != other)
    diff = (this[changed].astype(float) - other[changed].astype(float)).abs()
    return PairStats(n_this=int(has_this.sum()), n_other=int(has_other.sum()),
                     only_this=int((has_this & ~has_other).sum()),
                     only_other=int((has_other & ~has_this).sum()),
                     n_changed=int(changed.sum()),
                     max_abs_diff=float(diff.max()) if len(diff) else None)
