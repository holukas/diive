"""
CLI: DIIVE COMMAND LINE
=======================

Backs the ``diive`` console script and ``python -m diive``.

- ``diive run SITE_FILE [--flux FC] [--out FOLDER]`` runs the flux
  post-processing chain from a site file and writes the result folder
  (see :mod:`diive.flux.postprocessingchain.site`).
- ``diive diff OLD NEW`` lists what changed between two runs: two result
  folders or two ``record.json`` files (see
  :func:`diive.flux.postprocessingchain.record.compare_records`).

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

import argparse
import sys


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog='diive', description='diive command line.')
    sub = p.add_subparsers(dest='command', required=True)
    run = sub.add_parser('run', help='Run the flux post-processing chain from a site file.')
    run.add_argument('site_file', help='TOML site file.')
    run.add_argument('--flux', action='append', metavar='NAME',
                     help='Run only this [flux.NAME] table. Repeat for more fluxes. '
                          'Default: all.')
    run.add_argument('--out', metavar='FOLDER',
                     help='Result folder. Default: <site id>.diive next to the site file.')
    diff = sub.add_parser('diff', help='List what changed between two runs.')
    diff.add_argument('old', help='Result folder or record.json of the first run.')
    diff.add_argument('new', help='Result folder or record.json of the second run.')
    return p


def main(argv=None) -> int:
    """Run the command line with ``argv`` (default: ``sys.argv[1:]``). Returns
    the exit code: 0 on success, 1 for an error in the site file, the input or
    a run record."""
    args = _parser().parse_args(argv)
    from diive.core.utils.console import error, success
    if args.command == 'run':
        from diive.flux.postprocessingchain.site import run_site
        try:
            folder = run_site(args.site_file, fluxes=args.flux, outdir=args.out)
        except (ValueError, KeyError, FileNotFoundError) as err:
            error(str(err))
            return 1
        success(f"Done: {folder}")
    elif args.command == 'diff':
        from diive.core.utils import console as _console
        from diive.flux.postprocessingchain.record import compare_records, format_changes
        try:
            changes = compare_records(args.old, args.new)
        except (ValueError, KeyError, FileNotFoundError) as err:
            error(str(err))
            return 1
        _console.console.print(format_changes(changes), markup=False, highlight=False,
                               soft_wrap=True)
    return 0


def _main() -> None:
    sys.exit(main())


if __name__ == '__main__':
    _main()
