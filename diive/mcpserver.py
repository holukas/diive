"""
MCPSERVER: LOCAL MCP SERVER FOR AI ASSISTANTS
=============================================

A local Model Context Protocol (MCP) server for AI assistants, with the stdio transport.

An assistant uses the server as a person uses the command line. It writes the
templates for a new site (``diive fluxchain setup``), inspects a data file, gets
the settings of the flux chain, checks a site file (``diive fluxchain check``)
and runs it (``diive fluxchain run``), all levels or one level at a time from the
saved levels (``--level``, ``--until``). It also reads the results, the summary
per level (``diive fluxchain summary``) and compares two runs (``diive fluxchain
diff``). The assistant writes a site file, not free-form code, and diive checks
the site file.

Start the server with ``diive-mcp`` or ``python -m diive.mcpserver``. Install
the optional extra first: ``pip install "diive[mcp]"``. Then register the
command as a stdio server in the assistant. The docs page "AI assistants (MCP
server)" (``docs/ai_assistants.md``) gives the setup for Claude Code and
Claude Desktop.

The server runs on the local computer. It reads and writes only the files that
it gets. It sends nothing to other services and needs no account.

The tool functions (``setup_site``, ``inspect_file``, ``list_filetypes``,
``config_fields``, ``check_site_file``, ``run_site_file``, ``run_site_levels``,
``summarize_levels``, ``read_results``, ``diff_runs``) are plain Python
functions. You can use them without the ``mcp`` package.

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

#: Flux columns looked for by :func:`inspect_file` (EddyPro and FLUXNET names).
FLUX_COLUMNS = ('FC', 'NEE', 'H', 'LE', 'ET', 'FH2O', 'FCH4', 'FN2O', 'TAU')

_INSTRUCTIONS = """\
diive processes averaged eddy covariance data (e.g. EddyPro output) with the
flux post-processing chain (L2 quality flags, L3.1 storage, L3.2 outliers,
L3.3 USTAR filter, L4.1 gap-filling, L4.2 partitioning).

Work in this order: setup_site for the templates of a new site (or use an
existing site file), inspect_file on the input data, config_fields for the
valid settings, fill in the TOML site file, check it with check_site_file
until it reports no problem, then run_site_file and read_results. Use only
setting names that config_fields lists. To go level by level, call
run_site_levels for one level, show its summary to the user and ask before
the next level. The server has no interactive step mode. Units are taken as declared: MDS and the
partitioning need VPD in kPa (declare the unit in a [roles] table, or add a
converted column in [input.derived]).
"""


def list_filetypes() -> list[str]:
    """Names of the input file types diive can read, for ``[input] filetype``
    of a site file. ``PARQUET`` reads diive parquet files."""
    from diive.configs.filetypes import get_filetypes
    from diive.flux.postprocessingchain.site import PARQUET
    return [PARQUET] + sorted(k for k, v in get_filetypes().items() if v.suffix == '.yml')


def inspect_file(path: str, filetype: str | None = None) -> dict:
    """Describe a data file: records, period, time resolution, columns, the
    flux columns found and the driver roles that FLUXNET/ICOS names give.

    Args:
        path: Path of the file.
        filetype: A name from :func:`list_filetypes`. ``None`` for a
            ``.parquet`` file.

    Returns:
        Dict with ``records``, ``start``, ``end``, ``time_resolution``,
        ``columns``, ``flux_columns``, ``roles`` (role to column and unit) and
        ``roles_ambiguous`` (role to all matching columns, choose one in the
        ``[roles]`` table of the site file).
    """
    df = _read(path, filetype)
    from diive.core.times.times import DetectFrequency
    from diive.flux.postprocessingchain.roles import Roles
    try:
        freq = DetectFrequency(df.index).get()
    except Exception:
        freq = None
    from diive.flux.postprocessingchain.roles import qualified_matches
    roles, ambiguous = {}, {}
    columns = [str(c) for c in df.columns]
    for role, entry in Roles.fluxnet().entries.items():
        found = [entry.name] if entry.name in columns else qualified_matches(entry.name, columns)
        if len(found) == 1:
            roles[role] = {'column': found[0], 'unit': entry.unit}
        elif found:
            ambiguous[role] = found
    return {
        'records': int(len(df)),
        'start': str(df.index.min()) if len(df) else None,
        'end': str(df.index.max()) if len(df) else None,
        'time_resolution': freq,
        'columns': [str(c) for c in df.columns],
        'flux_columns': [c for c in FLUX_COLUMNS if c in df.columns],
        'roles': roles,
        'roles_ambiguous': ambiguous,
    }


def config_fields() -> dict:
    """The settings of a ``[flux.<column>]`` table of a site file: every
    ``FluxConfig`` field with its default and the first line of its
    description, the presets and the extra keys of the site file."""
    from diive.flux.postprocessingchain.container import FluxConfig
    from diive.flux.postprocessingchain.presets import PRESETS
    from diive.flux.postprocessingchain.run_chain import CHAIN_LEVELS
    import inspect
    docs = _field_docs(FluxConfig)
    fields = {}
    for f in dataclasses.fields(FluxConfig):
        default = (None if f.default is dataclasses.MISSING else f.default)
        fields[f.name] = {'type': str(f.type), 'default': _jsonable(default),
                          'description': docs.get(f.name, '')}
    return {
        'flux_table_fields': fields,
        'flux_table_extra_keys': {'preset': f"One of {sorted(PRESETS)}."},
        'presets': {name: p.description for name, p in PRESETS.items()},
        'levels': list(CHAIN_LEVELS),
        'site_file_format': inspect.getdoc(_site_module()),
    }


def setup_site(folder: str, site_id: str | None = None, force: bool = False) -> dict:
    """Write the templates for a new site, as ``diive fluxchain setup``: a site
    file to fill in, an empty decision file and a README with the next steps.

    Args:
        folder: Full path of the folder for the templates. It is created if
            needed.
        site_id: Site ID, for example ``'CH-LAE'``. The site file is then
            ``<site_id>.toml``. ``None``: ``site.toml`` with an empty ID.
        force: Overwrite an existing site file and README. An existing
            ``decisions.toml`` always stays. If ``False`` (default) and a
            template file exists, nothing is written.

    Returns:
        Dict with ``site_file``, ``files`` (all written files, the site file
        first) and ``next_steps``.
    """
    if not Path(folder).is_absolute():
        raise ValueError(f"folder must be a full path, got {folder!r}.")
    from diive.flux.postprocessingchain.sitetemplate import write_site_template
    paths = write_site_template(folder, site_id=site_id, force=force)
    return {
        'site_file': str(paths[0]),
        'files': [str(p) for p in paths],
        'next_steps': (
            f"Fill in the values marked 'required' in {paths[0].name}: site ID, latitude, "
            f"longitude, UTC offset and input files. Use inspect_file on the input data "
            f"and config_fields for the settings of the [flux.*] tables. Then check the "
            f"site file with check_site_file until it reports no problem, and run it "
            f"with run_site_file."),
    }


def check_site_file(site_file: str, fluxes: list[str] | None = None,
                    until: str | None = None) -> dict:
    """Check a site file and its input without running the chain, as
    ``diive fluxchain check``.

    Args:
        site_file: Full path of the TOML site file.
        fluxes: Names of the ``[flux.*]`` tables. ``None``: all.
        until: Last level to run (``L2``, ``L3.1``, ``L3.2``, ``L3.3``,
            ``L4.1`` or ``L4.2``). ``None``: all.

    Returns:
        Dict with ``ok`` (no problem would stop the run) and ``plan`` (the
        plan as text: input, decisions, levels per flux, problems).
    """
    from diive.flux.postprocessingchain.site import plan_site
    plan = plan_site(site_file, fluxes=fluxes, until=until)
    return {'ok': plan.ok, 'plan': plan.text()}


def run_site_file(site_file: str, fluxes: list[str] | None = None,
                  until: str | None = None, fresh: bool = False) -> dict:
    """Run the chain from a site file, as ``diive fluxchain run``, and summarize the
    result. Can take minutes, depending on the data and settings.

    Each level is saved in the result folder. The next run uses the saved
    levels that are up to date and runs only the levels that changed. With
    ``fresh=True`` it runs all levels. :func:`run_site_levels` runs given levels
    again.

    Returns:
        Dict with ``folder`` (the result folder) and the summary of
        :func:`read_results`.
    """
    folder = _run_site(site_file, fluxes=fluxes, until=until, fresh=fresh)
    return {'folder': str(folder), **read_results(str(folder))}


def run_site_levels(site_file: str, level: str, until: str | None = None,
                    fluxes: list[str] | None = None) -> dict:
    """Run one level of the chain, or the levels from ``level`` to ``until``,
    from the saved levels of an earlier run, as ``diive fluxchain run
    --level LEVEL --until UNTIL``.

    The run loads the saved levels before ``level`` from the result folder. When
    ``level`` is finished, its result replaces the saved one, and the saved
    results of all later levels are deleted. It stops with a ``StaleResultError`` if the saved results do not fit: the
    level before is not saved, or the diive version, the input data or the
    settings of an earlier level changed. The message names the level to run
    first.

    ``diive fluxchain run --step`` asks the user after each level and does not
    work here. To go level by level, call this tool for one level, give the
    user the summary of the level and ask: continue with the next level,
    change the site file and run the level again, or stop.

    Args:
        site_file: Full path of the TOML site file.
        level: First level to run: ``L2``, ``L3.1``, ``L3.2``, ``L3.3``,
            ``L4.1`` or ``L4.2``. ``L2`` starts from the input files.
        until: Last level to run. ``None``: only ``level``.
        fluxes: Names of the ``[flux.*]`` tables to run. ``None``: all.

    Returns:
        Dict with ``folder`` (the result folder), ``levels`` (per flux the
        levels that ran now with their summary) and ``text`` (the same as
        text).
    """
    from diive.flux.postprocessingchain.record import read_records
    from diive.flux.postprocessingchain.run_chain import CHAIN_LEVELS
    from diive.flux.postprocessingchain.stepwise import StaleResultError
    from diive.flux.postprocessingchain.summary import format_summary, level_summary
    try:
        folder = _run_site(site_file, fluxes=fluxes, until=until, level=level)
    except StaleResultError as err:
        raise StaleResultError(
            f"{err} With the MCP tools, --level X is run_site_levels(level=X) and a run "
            f"without --level is run_site_file.") from err
    first = CHAIN_LEVELS.index(level)
    last = CHAIN_LEVELS.index(until or level)
    ran = set(CHAIN_LEVELS[first:last + 1])
    records = read_records(_record_path(str(folder)))
    if fluxes is not None:
        from diive.flux.postprocessingchain.site import select_fluxes
        names = select_fluxes(fluxes, records)
        records = {n: r for n, r in records.items() if n in names}
    levels = {flux: {lv: text for lv, text in level_summary(record) if lv in ran}
              for flux, record in records.items()}
    shown = {flux: {**record, 'levels': [lv for lv in record.get('levels') or [] if lv in ran]}
             for flux, record in records.items()}
    return {'folder': str(folder), 'levels': levels, 'text': format_summary(shown)}


def summarize_levels(folder: str, fluxes: list[str] | None = None) -> dict:
    """Short summary per level of a run, as ``diive fluxchain summary``: per
    flux and level the main numbers, for example the records removed, the u*
    thresholds and the annual sums.

    Args:
        folder: The result folder (``<site>.diive``) or its ``record.json``.
        fluxes: Only these fluxes. ``None``: all.

    Returns:
        Dict with ``fluxes`` (per flux the summary of each level that ran) and
        ``text`` (the same as text).
    """
    from diive.flux.postprocessingchain.record import read_records
    from diive.flux.postprocessingchain.summary import format_summary, level_summary
    records = read_records(_record_path(folder))
    if not records or not all(isinstance(r, dict) and 'levels' in r for r in records.values()):
        raise ValueError(f"{folder}: not a run record of diive fluxchain run.")
    if fluxes is not None:
        from diive.flux.postprocessingchain.site import select_fluxes
        records = {n: records[n] for n in
                   select_fluxes(fluxes, records, f"{folder}: No record for flux")}
    return {'fluxes': {flux: dict(level_summary(r)) for flux, r in records.items()},
            'text': format_summary(records)}


def read_results(folder: str) -> dict:
    """Summary of a result folder of ``diive fluxchain run``: per flux the levels that
    ran, the u* thresholds, the record counts, the annual budget and the
    methods text with references.

    Args:
        folder: The result folder (``<site>.diive``) or its ``record.json``.
    """
    from diive.flux.postprocessingchain.record import methods_text, read_records, references
    out = {}
    for flux, record in read_records(_record_path(folder)).items():
        out[flux] = {
            'levels': record.get('levels'),
            'preset': record.get('preset'),
            'ustar_thresholds': (record.get('ustar') or {}).get('thresholds'),
            'records': record.get('records'),
            'budget': record.get('budget'),
            'methods': methods_text(record),
            'references': references(record),
        }
    return {'fluxes': out}


def diff_runs(old: str, new: str) -> str:
    """What changed between two runs (settings, versions, inputs, thresholds,
    record counts, annual sums), as ``diive fluxchain diff --all``.

    Args:
        old: Result folder or ``record.json`` of the first run.
        new: Result folder or ``record.json`` of the second run.
    """
    from diive.flux.postprocessingchain.record import compare_records, format_changes
    return format_changes(compare_records(_record_path(old), _record_path(new)))


TOOLS = (setup_site, inspect_file, list_filetypes, config_fields, check_site_file,
         run_site_file, run_site_levels, summarize_levels, read_results, diff_runs)


def build_server():
    """The MCP server with the diive tools. Needs the ``mcp`` package."""
    try:
        from mcp.server.mcpserver import MCPServer
        from mcp.server.mcpserver.exceptions import ToolError
    except ImportError as err:
        raise ImportError('The diive MCP server needs the mcp package: '
                          'pip install "diive[mcp]"') from err
    from diive import __version__

    server = MCPServer(name='diive', version=__version__, instructions=_INSTRUCTIONS)
    for func in TOOLS:
        server.tool(description=func.__doc__)(_as_tool_errors(func, ToolError))
    return server


def main() -> None:
    """Run the server on stdio (console script ``diive-mcp``)."""
    build_server().run('stdio')


def _as_tool_errors(func, tool_error):
    """``func`` with the errors a user can fix turned into MCP tool errors, so
    the assistant gets the message instead of a crash."""
    import functools

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as err:
            if not _is_user_error(err):
                raise
            raise tool_error(f"{type(err).__name__}: {err}") from err
    return wrapper


def _is_user_error(err: Exception) -> bool:
    """True for the errors that a user can fix, for :func:`_as_tool_errors`. A
    u* detection without a threshold is one, as in ``diive fluxchain run``."""
    if isinstance(err, (ValueError, KeyError, FileNotFoundError, FileExistsError, TypeError)):
        return True
    if isinstance(err, RuntimeError):  # import the chain only for this case
        from diive.flux.postprocessingchain.levels.level33 import UstarDetectionError
        return isinstance(err, UstarDetectionError)
    return False


def _run_site(site_file: str, **kwargs):
    """``run_site`` with figures written to files only, as ``diive fluxchain run``."""
    import matplotlib
    matplotlib.use('Agg')
    from diive.flux.postprocessingchain.site import run_site
    return run_site(site_file, **kwargs)


def _read(path: str, filetype: str | None):
    if not Path(path).is_file():
        raise FileNotFoundError(f"No file {path!r}.")
    if filetype in (None, 'PARQUET'):
        if Path(path).suffix.lower() != '.parquet':
            raise ValueError("filetype is needed for a file that is not .parquet. "
                             "See list_filetypes.")
        from diive.core.io.files import load_parquet
        return load_parquet(filepath=path)
    if filetype not in list_filetypes():
        from diive.core.utils.names import did_you_mean
        raise ValueError(f"Unknown filetype {filetype!r}. See list_filetypes. "
                         f"{did_you_mean(filetype, list_filetypes())}")
    from diive.core.io.filereader import MultiDataFileReader
    return MultiDataFileReader(filepaths=[path], filetype=filetype).data_df


def _record_path(folder: str) -> Path:
    path = Path(folder)
    if path.is_dir():
        path = path / 'record.json'
    if not path.is_file():
        raise FileNotFoundError(f"No record.json in {folder!r}.")
    return path


def _site_module():
    from diive.flux.postprocessingchain import site
    return site


def _field_docs(cls) -> dict:
    """First line of the attribute docstring of each dataclass field."""
    import ast
    import inspect
    import textwrap
    tree = ast.parse(textwrap.dedent(inspect.getsource(cls)))
    out = {}
    body = tree.body[0].body
    for node, after in zip(body, body[1:]):
        if (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
                and isinstance(after, ast.Expr) and isinstance(after.value, ast.Constant)
                and isinstance(after.value.value, str)):
            text = ' '.join(after.value.value.split())
            out[node.target.id] = text.split('. ')[0].rstrip('.') + '.'
    return out


def _jsonable(value):
    try:
        json.dumps(value)
        return value
    except TypeError:
        return repr(value)


if __name__ == '__main__':
    main()
