"""
MCPSERVER: LOCAL MCP SERVER FOR AI ASSISTANTS
=============================================

A local Model Context Protocol (MCP) server for AI assistants, with the stdio transport.

An assistant uses the server as a person uses the command line. It inspects a
data file, gets the settings of the flux chain, checks a site file
(``diive fluxchain plan``) and runs it (``diive fluxchain run``). It also reads the results and
compares two runs (``diive fluxchain diff``). The assistant writes a site file, not
free-form code, and diive checks the site file.

Start the server with ``diive-mcp`` or ``python -m diive.mcpserver``. Install
the optional extra first: ``pip install "diive[mcp]"``. Then register the
command as a stdio server in the assistant. The docs page "AI assistants (MCP
server)" (``docs/ai_assistants.md``) gives the setup for Claude Code and
Claude Desktop.

The server runs on the local computer. It reads and writes only the files that
it gets. It sends nothing to other services and needs no account.

The tool functions (``inspect_file``, ``list_filetypes``, ``config_fields``,
``plan_site_file``, ``run_site_file``, ``read_results``, ``diff_runs``) are
plain Python functions. You can use them without the ``mcp`` package.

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

Work in this order: inspect_file on the input data, config_fields for the
valid settings, write a TOML site file, check it with plan_site_file until it
reports no problem, then run_site_file and read_results. Use only setting
names that config_fields lists. Units are taken as declared: MDS and the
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


def plan_site_file(site_file: str, until: str | None = None) -> dict:
    """Check a site file and its input without running the chain, as
    ``diive fluxchain plan``.

    Returns:
        Dict with ``ok`` (no problem would stop the run) and ``plan`` (the
        plan as text: input, decisions, levels per flux, problems).
    """
    from diive.flux.postprocessingchain.site import plan_site
    plan = plan_site(site_file, until=until)
    return {'ok': plan.ok, 'plan': plan.text()}


def run_site_file(site_file: str, fluxes: list[str] | None = None,
                  until: str | None = None) -> dict:
    """Run the chain from a site file, as ``diive fluxchain run``, and summarize the
    result. Can take minutes to hours, depending on the data and settings.

    Returns:
        Dict with ``folder`` (the result folder) and the summary of
        :func:`read_results`.
    """
    from diive.flux.postprocessingchain.site import run_site
    folder = run_site(site_file, fluxes=fluxes, until=until)
    return {'folder': str(folder), **read_results(str(folder))}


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
    record counts, annual sums), as ``diive fluxchain diff``.

    Args:
        old: Result folder or ``record.json`` of the first run.
        new: Result folder or ``record.json`` of the second run.
    """
    from diive.flux.postprocessingchain.record import compare_records, format_changes
    return format_changes(compare_records(_record_path(old), _record_path(new)))


TOOLS = (inspect_file, list_filetypes, config_fields, plan_site_file, run_site_file,
         read_results, diff_runs)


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
        except (ValueError, KeyError, FileNotFoundError, TypeError) as err:
            raise tool_error(f"{type(err).__name__}: {err}") from err
    return wrapper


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
        raise ValueError(f"Unknown filetype {filetype!r}. See list_filetypes.")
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
