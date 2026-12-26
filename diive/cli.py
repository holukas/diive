"""
CLI: DIIVE COMMAND LINE
=======================

Backs the ``diive`` console script and ``python -m diive``. The commands
are grouped by workflow, so the command says what runs: ``diive fluxchain
...`` for the flux post-processing chain. A site file names its workflow
(``workflow = "fluxchain"``), and a command of another workflow refuses it.

- ``diive fluxchain setup [FOLDER] [--site-id ID] [--force]`` writes the templates for
  a new site: a site file to fill in, an empty decision file and a README
  (see :func:`diive.flux.postprocessingchain.sitetemplate.write_site_template`).
  With ``--data "data/*.csv"`` it reads the input files and fills in the site
  file (see
  :func:`diive.flux.postprocessingchain.sitetemplate.write_site_from_data`).
- ``diive fluxchain settings [SITE_FILE] [LEVEL or NAME] [--flux FC]`` lists the
  settings of the ``[flux.*]`` tables with their value, default and meaning (see
  :func:`diive.flux.postprocessingchain.siteedit.settings_text`).
- ``diive fluxchain check SITE_FILE [--flux FC] [--until L3.3]`` checks the site file and
  its input and shows what ``diive fluxchain run`` would do, without running it.
  ``diive fluxchain plan`` is the same command.
- ``diive fluxchain run SITE_FILE [--flux FC] [--out FOLDER] [--until L3.3] [--no-figures]``
  runs the flux post-processing chain from a site file and writes the result
  folder with the report and its figures (see
  :mod:`diive.flux.postprocessingchain.site`). Each level is saved in
  ``chain/<flux>/`` of the result folder. A run uses the saved levels that are
  up to date and runs only the other levels. ``--fresh`` runs all levels.
  The console shows one line per flux and level. All text is in ``run.log`` in
  the result folder, and with ``--verbose`` on the console too.
- ``diive fluxchain run SITE_FILE --level L3.2`` runs one level from the saved levels
  before it, with ``--until`` from that level to the ``--until`` level. It
  stops if the saved results do not fit the site file, the input or the
  diive version (see :mod:`diive.flux.postprocessingchain.stepwise`).
- ``diive fluxchain run SITE_FILE --step`` runs level by level. After each level it
  shows the summary of the level and asks: continue, run the level again
  (after a change of the site file) or quit. With ``--level`` it starts at
  that level.
- ``--level`` and ``--until`` take a level as ``L3.3``, ``l3.3`` or ``3.3``.
  ``--flux`` takes one name or more (``--flux FC,LE``), also in lower case.
- ``diive fluxchain diff OLD NEW [--all]`` shows what changed between two runs: two
  result folders or two ``record.json`` files. It shows the changed settings and the
  sums per year (see :func:`diive.flux.postprocessingchain.summary.format_diff`), with
  ``--all`` each change (see
  :func:`diive.flux.postprocessingchain.record.compare_records`).
- ``diive fluxchain summary RESULT [--flux FC]`` shows the short summary per level of a
  run: a result folder or a ``record.json`` (see
  :func:`diive.flux.postprocessingchain.summary.level_summary`).
- ``diive fluxchain view RESULT [--compare OTHER]`` opens a result folder in the run
  viewer: the levels of each flux, their summary and settings, and their
  series as plots. With ``--compare`` it shows the run next to the run in
  ``OTHER`` (see :mod:`diive.gui.runviewer`). It needs the ``gui`` extra.
  Without ``RESULT``, with a site file or with a folder that is not a result
  folder, it opens the site setup: make a new site, fill in the site file,
  check it, save it and run it (see
  :func:`diive.flux.postprocessingchain.siteedit.setup_target`).
  ``summary``, ``diff``, ``export`` and ``--compare`` also take a site file:
  its default result folder.
- ``diive fluxchain export RESULT [--out FOLDER] [--levels] [--flux FC] [--level L4.1]
  [--na TEXT] [--force]`` writes the data of a result folder to CSV files: ``data.csv``
  and, with ``--levels``, one file per flux and saved level (see
  :func:`diive.flux.postprocessingchain.export.export_csv`).

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

import argparse
import sys


# Levels of run_chain (CHAIN_LEVELS), repeated here so that --help does not
# import the chain.
_LEVELS = ('L2', 'L3.1', 'L3.2', 'L3.3', 'L4.1', 'L4.2')

# Commands of the fluxchain group, for the hint when one is typed without the group
_CHAIN_COMMANDS = ('setup', 'settings', 'run', 'check', 'plan', 'diff', 'summary', 'view',
                   'export')


def _level(text: str) -> str:
    """The level as in ``_LEVELS``, for example for ``l3.3`` or ``3.3``. Another
    text stays as it is, and argparse then lists the valid levels."""
    level = 'L' + text.strip().upper().removeprefix('L')
    return level if level in _LEVELS else text


def _text(err: Exception) -> str:
    """The message of an error. ``str`` of a KeyError adds quotes."""
    return str(err.args[0] if isinstance(err, KeyError) and err.args else err)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog='diive', description='diive command line. The commands '
                                                          'are grouped by workflow.')
    groups = p.add_subparsers(dest='workflow', required=True, metavar='WORKFLOW')
    chain = groups.add_parser(
        'fluxchain', help='Flux post-processing chain: from EddyPro fluxes to gap-filled and '
                          'partitioned fluxes (L2 to L4.2).',
        description='Flux post-processing chain, set up and run from a site file.')
    sub = chain.add_subparsers(dest='command', required=True)
    setup = sub.add_parser('setup', help='Write the templates for a new site into a folder.')
    setup.add_argument('folder', nargs='?', default='.',
                       help='Folder for the templates. Default: the current folder.')
    setup.add_argument('--site-id', metavar='ID',
                       help='Site ID, for example CH-LAE. The site file is then ID.toml.')
    setup.add_argument('--force', action='store_true',
                       help='Overwrite an existing site file and README.md. An existing '
                            'decisions.toml stays as it is.')
    setup.add_argument('--data', nargs='+', metavar='FILES',
                       help='Input files, for example "data/*.csv" "meteo/*.csv". Fill in the '
                            'site file from them: file type, coordinates, UTC offset, drivers '
                            'and fluxes. Meteo files can have another format. Write FOLDER '
                            'before --data.')
    settings = sub.add_parser(
        'settings', help='List the settings of the [flux.*] tables: value, default, meaning.')
    settings.add_argument('what', nargs='*', metavar='SITE_FILE | LEVEL | NAME',
                          help='Site file (default: none, list the defaults), then a level '
                               '(for example L3.3) or a setting name to list only these.')
    settings.add_argument('--flux', action='append', metavar='NAME',
                          help='Only this [flux.NAME] table. For more fluxes: --flux FC,LE. '
                               'Default: all.')
    run = sub.add_parser('run', help='Run the flux post-processing chain from a site file.')
    run.add_argument('site_file', help='TOML site file.')
    run.add_argument('--flux', action='append', metavar='NAME',
                     help='Run only this [flux.NAME] table. For more fluxes: --flux FC,LE. '
                          'Default: all.')
    run.add_argument('--out', metavar='FOLDER',
                     help='Result folder. Default: <site file name>_fluxchain.diive next to '
                          'the site file.')
    run.add_argument('--no-figures', dest='figures', action='store_false',
                     help='Write the report without figures.')
    until_help = f"Stop after this level: {', '.join(_LEVELS)}. Default: all."
    run.add_argument('--until', type=_level, choices=_LEVELS, metavar='LEVEL', help=until_help)
    run.add_argument('--level', type=_level, choices=_LEVELS, metavar='LEVEL',
                     help='Run only this level, from the saved results of the levels before '
                          'it. With --until: run from this level to the --until level.')
    run.add_argument('--fresh', action='store_true',
                     help='Run all levels again. Without it, run uses the saved levels that are '
                          'up to date and runs only the other levels.')
    run.add_argument('--step', action='store_true',
                     help='Run level by level. After each level, show its summary and ask: '
                          'continue, re-run the level after a change of the site file, or '
                          'quit. With --level: start at that level.')
    verbose_help = 'Show all text on the console. '
    run.add_argument('--verbose', action='store_true',
                     help=verbose_help + 'Without it, run shows one line per flux and level, '
                                         'and all text is in run.log in the result folder.')
    plan = sub.add_parser('check', aliases=['plan'],
                          help='Check a site file and its input, and show what diive fluxchain run '
                               'would do, without running it.')
    plan.add_argument('site_file', help='TOML site file.')
    plan.add_argument('--flux', action='append', metavar='NAME',
                      help='Only this [flux.NAME] table. For more fluxes: --flux FC,LE.')
    plan.add_argument('--until', type=_level, choices=_LEVELS, metavar='LEVEL', help=until_help)
    plan.add_argument('--verbose', action='store_true', help=verbose_help.strip())
    diff = sub.add_parser('diff', help='Show what changed between two runs: the settings and '
                                       'the sums per year.')
    diff.add_argument('old', help='Result folder or record.json of the first run, or a site file for '
                                 'its default result folder.')
    diff.add_argument('new', help='Result folder, record.json or site file of the second run.')
    diff.add_argument('--all', action='store_true',
                      help='List each value of the run record that changed.')
    summary = sub.add_parser('summary', help='Show the short summary per level of a run.')
    summary.add_argument('result', help='Result folder or record.json of the run, or a site '
                                        'file for its default result folder.')
    summary.add_argument('--flux', action='append', metavar='NAME',
                         help='Only this flux. For more fluxes: --flux FC,LE. Default: all.')
    view = sub.add_parser('view', help='Open a result folder in the run viewer, or set up '
                                       'a site in it (needs the gui extra).')
    view.add_argument('result', nargs='?',
                      help='Result folder of diive fluxchain run. A site file, a folder '
                           'without a result or no argument opens the site setup.')
    view.add_argument('--compare', metavar='OTHER',
                      help='Result folder (or site file) of another run to compare with.')
    export = sub.add_parser(
        'export', help='Write the data of a result folder to CSV files.',
        description='Write the data of a result folder to CSV files. data.csv holds the '
                    'table of data.parquet: the input columns and the results of all fluxes '
                    'and levels. With --levels, chain_<flux>_<level>.csv holds the columns '
                    'that the level added and the other values of the level objects on the '
                    'timestamps, for example the predictions and the quality of the MDS '
                    'gap-filling. The first column is the timestamp of the data, with its '
                    'name (for example TIMESTAMP_MIDDLE for data from EddyPro files). The '
                    'values keep their full precision. Not written: tables that are not on '
                    'the timestamps (for example scores) and the trained models.')
    export.add_argument('result', help='Result folder of diive fluxchain run, or a site file '
                                       'for its default result folder.')
    export.add_argument('--out', metavar='FOLDER',
                        help='Folder for the CSV files. Default: the result folder.')
    export.add_argument('--levels', action='store_true',
                        help='Also write chain_<flux>_<level>.csv for each flux and saved '
                             'level.')
    export.add_argument('--flux', action='append', metavar='NAME',
                        help='Level files of this flux only. For more fluxes: --flux FC,LE. '
                             'Sets --levels.')
    export.add_argument('--level', type=_level, choices=_LEVELS, metavar='LEVEL',
                        help='Only the level files of this level, without data.csv.')
    export.add_argument('--na', default='', metavar='TEXT',
                        help='Text for missing values. Default: an empty field. FLUXNET files '
                             'use -9999.')
    export.add_argument('--force', action='store_true',
                        help='Replace CSV files that exist. Without --force, nothing is '
                             'written if one of the files exists.')
    return p


def main(argv=None) -> int:
    """Run the command line with ``argv`` (default: ``sys.argv[1:]``). Returns
    the exit code: 0 on success, 1 for an error in the site file, the input or
    a run record, or a plan with problems."""
    from rich.markup import escape
    from diive.core.utils.console import error, success
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] in _CHAIN_COMMANDS:
        error(escape(f"The commands are grouped by workflow. Use: diive fluxchain "
                     f"{' '.join(argv)}"))
        return 2
    args = _parser().parse_args(argv)
    if args.command == 'setup':
        from diive.core.utils import console as _console
        from diive.flux.postprocessingchain.sitetemplate import (write_site_from_data,
                                                                 write_site_template)
        filled = None
        try:
            if args.data:
                filled = write_site_from_data(args.folder, args.data, site_id=args.site_id,
                                              force=args.force)
                paths = list(filled.paths)
            else:
                paths = write_site_template(args.folder, site_id=args.site_id, force=args.force)
        except (ValueError, FileExistsError, FileNotFoundError) as err:
            error(escape(str(err)))  # keep [site], [input] etc. as text
            return 1
        _console.console.print('\n'.join(f"Written: {p}" for p in paths), markup=False,
                               highlight=False, soft_wrap=True)
        kept = [p for p in (paths[0].parent / 'decisions.toml',) if p not in paths]
        if kept:
            success(f"Kept, not changed: {kept[0]}")
        if filled:
            _console.console.print(filled.text(), markup=False, highlight=False, soft_wrap=True)
        success(f"Next: diive fluxchain check {paths[0]}" if filled and not filled.missing else
                f"Fill in {paths[0].name}, then run: diive fluxchain check {paths[0]}")
    elif args.command == 'settings':
        from diive.core.utils import console as _console
        from diive.flux.postprocessingchain.siteedit import settings_text
        what = list(args.what)
        site = what.pop(0) if what and (what[0].endswith('.toml') or len(what) > 1) else None
        try:
            if len(what) > 1:
                raise ValueError(f"Give at most a site file and one level or setting name, "
                                 f"not also {what[1:]}.")
            text = settings_text(site, what[0] if what else None, fluxes=args.flux)
        except (ValueError, OSError) as err:
            error(escape(str(err)))
            return 1
        _console.console.print(text, markup=False, highlight=False, soft_wrap=True)
    elif args.command == 'run':
        import matplotlib
        matplotlib.use('Agg')  # figures go to files, never to a window
        from diive.flux.postprocessingchain.levels.level33 import UstarDetectionError
        from diive.flux.postprocessingchain.site import run_site
        if args.step and not _has_terminal():
            error("--step asks a question after each level, so it needs a terminal. Nothing ran. "
                  "In a script, use --until LEVEL. In Git Bash, use: winpty diive ...")
            return 1
        try:
            run_site(args.site_file, fluxes=args.flux, outdir=args.out,
                     until=args.until, figures=args.figures, level=args.level,
                     ask=_ask if args.step else None, fresh=args.fresh,
                     verbose=args.verbose)
        except (ValueError, KeyError, FileNotFoundError, UstarDetectionError) as err:
            from diive.core.utils import console as _console
            error(escape(_text(err)))  # keep [site], [input] etc. as text
            for note in getattr(err, '__notes__', ()):
                _console.console.print(f"  {note}", markup=False, highlight=False, soft_wrap=True)
            return 1
    elif args.command in ('check', 'plan'):
        from diive.core.utils.console import quiet_console, show, warn
        from diive.flux.postprocessingchain.site import plan_site
        try:
            with quiet_console(verbose=args.verbose, hold=True) as log:
                plan = plan_site(args.site_file, fluxes=args.flux, until=args.until)
        except (ValueError, KeyError, FileNotFoundError) as err:
            error(escape(_text(err)))  # keep [site], [input] etc. as text
            return 1
        text = plan.text()
        for message in dict.fromkeys(log.held):
            if message not in text:  # most of them are WARNING lines of the plan
                warn(escape(message))
        show(text)
        return 0 if plan.ok else 1
    elif args.command == 'diff':
        from diive.core.utils import console as _console
        from diive.flux.postprocessingchain.record import compare_records, format_changes
        from diive.flux.postprocessingchain.resultview import result_path
        from diive.flux.postprocessingchain.summary import format_diff
        try:
            args.old, args.new = result_path(args.old), result_path(args.new)
            text = (format_changes(compare_records(args.old, args.new)) if args.all
                    else format_diff(args.old, args.new))
        except (ValueError, KeyError, FileNotFoundError) as err:
            error(escape(_text(err)))  # keep [site], [input] etc. as text
            return 1
        _console.console.print(text, markup=False, highlight=False, soft_wrap=True)
        _warn_unfinished(args.old)
        _warn_unfinished(args.new)
    elif args.command == 'summary':
        from diive.core.utils import console as _console
        from diive.flux.postprocessingchain.record import read_records
        from diive.flux.postprocessingchain.resultview import result_path
        from diive.flux.postprocessingchain.site import select_fluxes
        from diive.flux.postprocessingchain.stepwise import unfinished_message
        from diive.flux.postprocessingchain.summary import format_summary
        try:
            args.result = result_path(args.result)
        except FileNotFoundError as err:
            error(escape(str(err)))
            return 1
        try:
            records = read_records(args.result)
            if not records or not all(isinstance(r, dict) and 'levels' in r
                                      for r in records.values()):
                raise ValueError("not a run record of diive fluxchain run")
        except (ValueError, KeyError, TypeError, OSError) as err:
            # json.JSONDecodeError is a ValueError, a missing file an OSError
            error(escape(unfinished_message(args.result)
                         or f"Cannot read the run record of {args.result}: {err}"))
            return 1
        if args.flux:
            try:
                names = select_fluxes(args.flux, records, f"{args.result}: No record for flux")
            except ValueError as err:
                error(escape(str(err)))
                return 1
            records = {n: records[n] for n in names}
        _console.console.print(format_summary(records), markup=False, highlight=False,
                               soft_wrap=True)
        _warn_unfinished(args.result)
    elif args.command == 'view':
        from diive.flux.postprocessingchain.resultview import read_result, result_path
        from diive.flux.postprocessingchain.siteedit import setup_target
        try:
            args.compare = result_path(args.compare) if args.compare else None
            target = setup_target(args.result)
            if target.kind == 'result':
                read_result(target.path)  # check the folders before Qt starts
            if args.compare:
                read_result(args.compare)
            from diive.gui import _require_pyside6
            _require_pyside6()
        except (ValueError, OSError, ModuleNotFoundError) as err:
            error(escape(str(err)))
            return 1
        from diive.gui.runviewer import run_viewer
        if target.kind == 'result':
            return run_viewer(target.path, compare=args.compare)
        return run_viewer(site_file=target.path if target.kind == 'site' else None,
                          setup_folder=target.path if target.kind == 'new' else None)
    elif args.command == 'export':
        from diive.core.utils import console as _console
        from diive.flux.postprocessingchain.export import export_csv
        from diive.flux.postprocessingchain.resultview import result_path
        try:
            args.result = result_path(args.result)
            paths = export_csv(args.result, out=args.out, levels=args.levels, fluxes=args.flux,
                               level=args.level, na_rep=args.na, force=args.force)
        except (ValueError, OSError) as err:  # OSError: FileNotFoundError, FileExistsError
            error(escape(str(err)))
            return 1
        _console.console.print('\n'.join(f"Written: {p} ({_size(p.stat().st_size)})"
                                          for p in paths),
                               markup=False, highlight=False, soft_wrap=True)
        _warn_unfinished(args.result)
    return 0


def _warn_unfinished(folder) -> None:
    """Warn if the last run in the result folder did not finish."""
    from rich.markup import escape
    from diive.core.utils.console import warn
    from diive.flux.postprocessingchain.stepwise import unfinished_message
    message = unfinished_message(folder)
    if message:
        warn(escape(f"{folder}: {message}"))


def _size(n: int) -> str:
    """File size as text, for example '3.2 MB'."""
    for unit in ('B', 'kB', 'MB'):
        if n < 1000:
            return f"{n:.0f} {unit}" if unit == 'B' else f"{n:.1f} {unit}"
        n /= 1000
    return f"{n:.1f} GB"


def _has_terminal() -> bool:
    """True if a user can answer questions."""
    return sys.stdin is not None and sys.stdin.isatty()


def _ask(level: str) -> str:
    """The answer of the user after a level of ``diive fluxchain run --step``."""
    try:
        return input(f"After {level}: [c]ontinue, [r]e-run this level, [q]uit: ")
    except (EOFError, KeyboardInterrupt):
        return 'q'


def _main() -> None:
    sys.exit(main())


if __name__ == '__main__':
    _main()
