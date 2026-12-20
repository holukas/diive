"""
CLI: DIIVE COMMAND LINE
=======================

Backs the ``diive`` console script and ``python -m diive``.

- ``diive run SITE_FILE [--flux FC] [--out FOLDER]`` runs the flux
  post-processing chain from a site file and writes the result folder
  (see :mod:`diive.flux.postprocessingchain.site`).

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
    return p


def main(argv=None) -> int:
    """Run the command line with ``argv`` (default: ``sys.argv[1:]``). Returns
    the exit code: 0 on success, 1 for an error in the site file or the input."""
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
    return 0


def _main() -> None:
    sys.exit(main())


if __name__ == '__main__':
    _main()
