"""
POSTPROCESSINGCHAIN.SITETEMPLATE: SITE FILE TEMPLATES
=====================================================

Empty templates for a new site: the site file, the decision file and a short
README with the next steps. ``diive fluxchain setup`` writes them with
:func:`write_site_template`.

The values that you must fill in are placeholders in the site file
(``id = ""``, ``lat = nan``, ``lon = nan``, ``utc_offset = nan`` and
``files = []``). The template is valid TOML, so ``diive fluxchain check`` reads it and
names each placeholder that is still empty.

:func:`write_site_from_data` (``diive fluxchain setup --data``) reads the input
files and fills in the site file. Each value has a comment with its source. The
values that are not in the files stay for you to fill in, with the word
``MISSING`` in the comment. Files without fluxes, for example meteo data, go into
``[[input.source]]`` tables (see ``setupsources.py``).

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

import glob
import os
import re
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from diive.flux.postprocessingchain.setupsources import (SETUP_FLUXES, driver_columns,
                                                         read_flux_files, read_sources,
                                                         sort_files)
from diive.flux.postprocessingchain.site import format_setting

#: File name of the site file when no site ID is given.
SITE_FILE = 'site.toml'

#: File name of the decision file, as named in the site file template.
DECISIONS_FILE = 'decisions.toml'

#: File name of the README with the next steps.
README_FILE = 'README.md'

#: Site file template. ``{site_id}`` is replaced by the quoted site ID.
SITE_TEMPLATE = '''\
# diive site file. Fill in the values marked "required".
# Then run "diive fluxchain check" with this file, and "diive fluxchain run" when the check is OK.

# The workflow of this file: the flux post-processing chain (diive fluxchain).
workflow = "fluxchain"

[site]
# Required: site ID, for example "CH-LAE".
id = {site_id}
# Required: latitude in decimal degrees, -90 to 90 (north is positive).
lat = nan
# Required: longitude in decimal degrees, -180 to 180 (east is positive).
lon = nan
# Required: UTC offset of the timestamps in whole hours, -12 to 12.
# Use one offset for the whole dataset (no summer time).
utc_offset = nan

[input]
# Required: input files as glob patterns, relative to this file.
# Example: files = ["data/eddypro_*_fluxnet_*.csv"]
files = []
# A diive filetype, or "PARQUET" for diive parquet files.
filetype = "EDDYPRO-FLUXNET-CSV-30MIN"
# Manual decisions (remove a period, set a value), relative to this file.
decisions = "decisions.toml"

# Optional: new columns from other columns (new = from * factor + offset).
# [input.derived]
# VPD_kPa = {{ from = "VPD_EP", factor = 0.1 }}

# Optional: files in another format, for example meteo data next to EddyPro files.
# Use one table per format. The UTC offset and the time resolution must be the same.
# [[input.source]]
# files = ["meteo/meteo_*.csv"]
# timestamp = "TIMESTAMP"  # the time column
# timestamp_is = "end"     # start, middle or end of the averaging period

# Optional: settings of the chain start.
# [init]
# Potential radiation (W m-2) below this value is night. Default 20.
# nighttime_threshold = 20

[roles]
# The roles tell the chain which column holds which driver, and in which unit.
# The chain needs u* (ustar), air temperature (ta, ta_f), incoming shortwave
# radiation (sw_in, sw_in_f) and VPD (vpd_f). The roles ending in _f are the
# gap-filled drivers.
# The FLUXNET convention finds the FLUXNET names without a line here:
# USTAR, TA, TA_F, SW_IN, SW_IN_F, VPD, VPD_F (VPD in hPa).
# A position qualifier is allowed, for example TA_1_1_1.
convention = "fluxnet"
# Name a column for a role. The unit is then the unit of the convention.
# ta_f = "TA_1_1_1"
# Name a column and its unit. The chain converts the unit.
# vpd_f = {{ column = "VPD_EP", unit = "hPa" }}

# Optional: what the result folder keeps.
# [output]
# Do not save the trained gap-filling models of L4.1 (random forest models
# are large). The results do not change. Default true.
# save_models = false

# One table per flux, named after the flux column.
[flux.FC]
# Preset: "diive", "oneflux-1.3.7" or "reddyproc-1.3.4".
preset = "diive"
# Optional settings. Remove the "#" to use one.
# Also gap-fill with MDS, for comparison.
# gapfill_mds = true
# Given u* thresholds (m s-1) and their labels. Given thresholds replace the
# u* detection of the preset. The list below fits the preset "diive". The
# presets "oneflux-1.3.7" and "reddyproc-1.3.4" need thresholds per year.
# ustar_thresholds = [0.1]
# ustar_labels = ["CUT_50"]
# Limits of the Hampel outlier filter for day and night. Default 5.5.
# outlier_sigma_daytime = 5.5
# outlier_sigma_nighttime = 5.5
# Do not remove the records outside the absolute flux limits of FluxIT
# (FC -100 to 70 umol m-2 s-1, LE and H -300 to 1000 W m-2). Default true.
# outlier_absolute_limits = false
# Screen the storage term for outliers (range, 3 interquartile ranges per time
# of day). Default: only for FC, as FluxIT. Use true to screen LE or H also,
# and false for no screen. For LE and H it can remove many real values.
# screen_storage_outliers = false
# Largest gap for the linear interpolation of removed storage values.
# storage_interpolation_limit = "2h"
# Set the storage term to zero, for example without a storage measurement.
# set_storage_to_zero = true
# Column of the analyser signal strength, for the signal strength test.
# signal_strength_col = "CUSTOM_SIGNAL_STRENGTH_IRGA72_MEAN"

# Example for an energy flux: no u* filter. The chain adds the storage term.
# [flux.LE]
# ustar_thresholds = [0]
# ustar_labels = ["CUT_NONE"]
'''

#: Decision file template: comments only, so it gives an empty decision log.
DECISIONS_TEMPLATE = '''\
# diive decision file: manual decisions about the data.
# Each decision removes a period of a variable, or sets it to a value.
# diive applies the decisions again on every run.
# Times are in the time zone of the data. A bare date covers the whole day.
# Remove the "#" in front of the lines below to use the example.

# Optional: the UTC offset of the data, checked against the site file.
# utc_offset = 1

# [[decision]]
# variable = "FC"
# action = "remove"                    # or "set_value" with value = ...
# start = "2024-07-03"
# end = "2024-07-09"
# reason = "analyser window dirty, logbook 2024-07-08"
# author = "LH"
# decided = 2024-07-10
'''

#: README template. ``{site_file}`` and ``{result}`` are replaced.
README_TEMPLATE = '''\
# diive site folder

Steps to process the fluxes of this site with diive:

1. Fill in the site file `{site_file}`. These values are required: the site
   ID, the latitude, the longitude, the UTC offset of the timestamps and the
   input files. Check the roles and the `[flux.*]` tables. Write manual
   decisions in `decisions.toml`.
2. Check the site file: `diive fluxchain check {site_file}`. The check reads the input
   files and lists the problems that would stop the run.
3. Run the chain: `diive fluxchain run {site_file}`. To stop after a level, add
   `--until`, for example `diive fluxchain run {site_file} --until L3.3`.
   After a change of the site file, use the same command again. It runs only
   the levels that changed.
4. Open the result folder `{result}`, next to the site file. `report.html`
   shows the run. `results.csv` has the main results. The diive GUI (`diive-gui`) opens the folder as a project.

To compare two runs, use `diive fluxchain diff OLD NEW` with the two result folders.
'''

_BAD_NAME_CHARS = set('/\\:*?"<>|')


def _toml_string(text: str) -> str:
    return '"' + text.replace('\\', '\\\\').replace('"', '\\"') + '"'


def write_site_template(folder, site_id: str | None = None, force: bool = False) -> list[Path]:
    """Write empty templates for a new site into ``folder``.

    Writes three files: the site file, ``decisions.toml`` and ``README.md``.
    The site file is ``site.toml``, or ``<site_id>.toml`` when ``site_id`` is
    given (then the site file has ``id = "<site_id>"``). Fill in the site
    file, then run ``diive fluxchain check`` and ``diive fluxchain run`` with it.

    Args:
        folder: Folder for the files. It is created if needed.
        site_id: Site ID, for example ``'CH-LAE'``. ``None``: the site file is
            ``site.toml`` and the ID stays empty.
        force: Overwrite an existing site file and ``README.md``. An existing
            ``decisions.toml`` always stays as it is, because it can hold
            manual decisions. If ``False`` (default) and one of the three
            files exists, nothing is written.

    Returns:
        The paths of the written files, the site file first.

    Raises:
        FileExistsError: One of the files exists and ``force`` is ``False``.
        ValueError: ``site_id`` is empty or cannot be part of a file name.
    """
    site_id, site_file = _site_names(site_id)
    return _write_files(folder, site_file, SITE_TEMPLATE.format(
        site_id=_toml_string(site_id or '')), force)


def _site_names(site_id: str | None) -> tuple[str | None, str]:
    """The site ID without spaces around it, and the name of its site file."""
    if site_id is not None:
        site_id = site_id.strip()
        if not site_id or _BAD_NAME_CHARS & set(site_id):
            raise ValueError(f"site_id {site_id!r} cannot be part of a file name.")
    return site_id, f"{site_id}.toml" if site_id else SITE_FILE


def _existing_files(folder: Path, site_file: str, force: bool) -> list[Path]:
    """The files of the site folder that exist. Raises ``FileExistsError``
    without ``force``."""
    existing = [p for p in (folder / n for n in (site_file, DECISIONS_FILE, README_FILE))
                if p.exists()]
    if existing and not force:
        raise FileExistsError(
            f"{folder}: file(s) exist: {[p.name for p in existing]}. Nothing was written. "
            f"Use another folder for a new site. diive fluxchain setup --force (force=True) "
            f"overwrites the site file and README.md, and keeps {DECISIONS_FILE}.")
    return existing


def _write_files(folder, site_file: str, site_text: str, force: bool) -> list[Path]:
    """Write the site file, the decision file and the README."""
    folder = Path(folder)
    from diive.flux.postprocessingchain.site import result_folder
    result = result_folder(site_file).name
    texts = {
        site_file: site_text,
        DECISIONS_FILE: DECISIONS_TEMPLATE,
        README_FILE: README_TEMPLATE.format(site_file=site_file, result=result),
    }
    existing = _existing_files(folder, site_file, force)
    texts = {name: text for name, text in texts.items()
             if name != DECISIONS_FILE or folder / name not in existing}
    paths = [folder / name for name in texts]
    folder.mkdir(parents=True, exist_ok=True)
    for path, text in zip(paths, texts.values()):
        path.write_text(text, encoding='utf-8')
    return paths


# ------------------------------------------------------------------ site file from data

#: Site ID of the form of the FLUXNET networks, for example ``CH-LAE``.
_SITE_ID = re.compile(r'(?<![A-Za-z0-9])[A-Z]{2}-(?=[0-9]{0,2}[A-Za-z])[A-Za-z0-9]{3}(?![A-Za-z0-9])')

#: Per kind of driver: name, FLUXNET name and the column that EddyPro
#: calculates (None: EddyPro has none).
_DRIVERS = {
    'ta': ('air temperature', 'TA', 'TA_EP'),
    'sw_in': ('incoming shortwave radiation', 'SW_IN', None),
    'vpd': ('VPD', 'VPD', 'VPD_EP'),
}

#: Line of the template before the roles of the site.
_CONVENTION = 'convention = "fluxnet"\n'


@dataclass(frozen=True)
class DataSetup:
    """Result of :func:`write_site_from_data`.

    Attributes:
        paths: The written files, the site file first.
        found: What was read from the input files, one text per value.
        missing: What the input files do not have, with what to do.
        notes: Other points to know before the run.
    """
    paths: tuple
    found: tuple
    missing: tuple = ()
    notes: tuple = ()

    def text(self) -> str:
        """The result as text, for the console."""
        lines = ["From the input files:", *(f"  {t}" for t in self.found)]
        if self.missing:
            lines += ["MISSING in the input files:", *(f"  - {t}" for t in self.missing)]
        return '\n'.join(lines + [f"NOTE: {t}" for t in self.notes])


def write_site_from_data(folder, data, site_id: str | None = None,
                         force: bool = False) -> DataSetup:
    """Write the files of :func:`write_site_template`, with the site file
    filled in from the input files.

    The function reads all files. It fills in the file type, the coordinates
    (``BADM_LOCATION_LAT``, ``BADM_LOCATION_LONG``), the UTC offset, the roles
    and one ``[flux.*]`` table per flux with values. Each value has a comment
    with its source. A value that is not in the files stays empty.

    - UTC offset: the whole hour for which the calculated potential radiation
      fits ``SW_IN_POT`` of the files best. The value stays empty if the next
      best hour is not clearly worse.
    - Site ID: ``site_id``, else the ID in the file names (form ``CH-LAE``),
      if they have only one.
    - Files without fluxes, for example meteo data: one ``[[input.source]]``
      table per format with the columns for the drivers. The time column of a
      CSV file must have a name with ``TIME`` or ``DATE``, or be the first
      column. If the files do not tell if the timestamps give the start or the
      end of the averaging period, ``timestamp_is`` stays empty.
    - ``FCH4`` and ``FN2O`` use the u* thresholds of ``FC``. Without values of
      ``FC`` in the files, they get a table in comments.

    Args:
        folder: Folder for the files. It is created if needed.
        data: Input files: one glob pattern or file, or a list of them.
            Relative paths are relative to the current folder. The site file
            gets them relative to its folder.
        site_id: Site ID, for example ``'CH-LAE'``.
        force: Overwrite an existing site file, as in :func:`write_site_template`.

    Returns:
        A :class:`DataSetup`.

    Raises:
        FileNotFoundError: A pattern matches no file.
        FileExistsError: One of the files exists and ``force`` is ``False``.
        ValueError: The file type is not known or not for the chain, or the files cannot be read.
    """
    folder = Path(folder).resolve()
    patterns = _data_files([data] if isinstance(data, (str, Path)) else data, folder)
    files = list(dict.fromkeys(f for found in patterns.values() for f in found))
    id_source = ''
    if site_id is None:
        ids = {i for f in files for i in _SITE_ID.findall(f.name)}
        if len(ids) == 1:
            (site_id,) = ids
            id_source = 'from the file names'
    site_id, site_file = _site_names(site_id)
    _existing_files(folder, site_file, force)  # before the files are read
    filetype, files, groups, unused = sort_files(files)
    df = read_flux_files(files, filetype)

    n = f"{len(files)} file" + ('' if len(files) == 1 else 's')
    found = [f"{n}, {filetype}, {len(df)} records, {df.index[0]:%Y-%m-%d %H:%M} to "
             f"{df.index[-1]:%Y-%m-%d %H:%M}"]
    missing, notes = [], []
    df, groups, origin, more = read_sources(df, groups)
    unused += more
    text = SITE_TEMPLATE.format(site_id=_toml_string(site_id or ''))
    head, _, flux_part = text.partition('# One table per flux')
    fc_table = ('# One table per flux' + flux_part).partition('# Example for an energy flux')[0]
    head = head.replace(head[:head.index('# The workflow')],
                        "# diive site file, filled in from the input files. The comment of a "
                        "value gives its source.\n# A value or column that the files do not have "
                        "is marked with MISSING.\n# Run \"diive fluxchain check\" with this file, "
                        "and \"diive fluxchain run\" when the check is OK.\n\n")

    def fill(key: str, old: str, value, source: str) -> None:
        nonlocal head
        new = f"{key} = {format_setting(value)}" if value is not None else old
        head = head.replace(f"{old}\n", f"{new}  # {source}\n", 1)
        if value is not None:
            found.append(f"{new}  ({source})")

    if site_id is None:
        fill('id', 'id = ""', None, 'MISSING: the file names do not have one site ID')
        missing.append('site ID: write id in [site].')
    elif id_source:
        fill('id', f"id = {_toml_string(site_id)}", site_id, id_source)
    lat, lon, source = _location(df)
    fill('lat', 'lat = nan', lat, source.format('BADM_LOCATION_LAT'))
    fill('lon', 'lon = nan', lon, source.format('BADM_LOCATION_LONG'))
    if lat is None:
        missing.append('coordinates: write lat and lon in [site].')
    offset, source = _utc_offset(df, lat, lon)
    fill('utc_offset', 'utc_offset = nan', offset, source)
    if offset is None:
        missing.append(f"UTC offset ({source.removeprefix('MISSING: ')}): write utc_offset in "
                       f"[site].")
    head = head.replace('files = []\n', f"files = {format_setting(_patterns_of(files, patterns, folder))}\n")
    head = head.replace('filetype = "EDDYPRO-FLUXNET-CSV-30MIN"\n',
                        f"filetype = {format_setting(filetype)}  # from the header and the timestamps\n")

    roles, gaps, doubts, last = [], {}, {}, None
    if not _has_values(df, 'USTAR'):
        roles += ["# MISSING: u*. The input files have no column USTAR with values.",
                  "# The u* detection (L3.3) and the u* filter need it.",
                  '# ustar = "USTAR"']
        missing.append("u* (USTAR): name its column in [roles].")
    for kind in _DRIVERS:
        lines, lost = _role_lines(df, kind, gaps, origin, doubts)
        roles += lines
        if lost:
            missing.append(lost)
            last = 'L3.3' if kind == 'vpd' and last is None else 'L3.2'
        else:
            found.append(', '.join(line.split('  #')[0] for line in lines
                                   if not line.startswith('#')))
    head = head.replace(_CONVENTION, _CONVENTION + '\n'.join(roles) + '\n')
    values = tomllib.loads('\n'.join(roles)).values()
    named = {v['column'] if isinstance(v, dict) else v for v in values}
    tables = []
    for group in groups:
        columns = [c for c in group.source.columns if c in named]
        if not columns:
            unused.append(f"Not used: {group.label()}. Other files have better columns for the "
                          f"drivers.")
            continue
        tables.append(_source_table(group, columns, _patterns_of(group.files, patterns, folder)))
        found.append(f"{group.label()}: {', '.join(columns)}  ([[input.source]])")
        if group.source.filetype is None and group.source.timestamp_is is None:
            missing.append(f"timestamp of {group.label()}: write timestamp_is = \"start\" or "
                           f"\"end\" in [[input.source]], the part of the averaging period that "
                           f"the timestamp gives.")
    if tables:
        start = head.index(_SOURCE_EXAMPLE[0])
        stop = head.index(_SOURCE_EXAMPLE[1], start) + len(_SOURCE_EXAMPLE[1])
        head = head[:start] + '\n'.join(tables) + head[stop:]
    notes += unused

    if last:
        notes.append(f"Missing drivers: name their columns in [roles], or first add their "
                     f"files as [[input.source]]. Without them, the chain runs only with "
                     f"--until {last}.")
    if doubts:
        notes.append("Check these columns, diive selected them by their name: "
                     + ', '.join(doubts.values()) + '.')
    if gaps:
        notes.append(f"Drivers with missing records (of {len(df)}): "
                     + ', '.join(f"{c} {n}" for c, n in gaps.items())
                     + ". Use gap-filled columns in the roles that end in _f if you have them.")

    tables, counts = _flux_tables(df, fc_table)
    if counts:
        found.append('fluxes with values: ' + ', '.join(f"{f} ({c})" for f, c in counts.items()))
        gases = [f for f in ('FCH4', 'FN2O') if f in counts]
        if gases and 'FC' not in counts:
            notes.append(f"[flux.{'], [flux.'.join(gases)}]: in comments, because the u* "
                         f"thresholds come from the CO2 flux. See the site file.")
    else:
        missing.append(f"fluxes: no column {', '.join(SETUP_FLUXES)} with values. The chain "
                       f"reads the column names of the EddyPro FLUXNET output (*_fluxnet_*).")
        tables = '# MISSING: the input files have no flux column with values.\n' + tables
    signal = [str(c) for c in df.columns if 'SIGNAL_STRENGTH' in str(c).upper()
              and _has_values(df, c)]
    if signal:
        notes.append(f"Signal strength of the analyser: {', '.join(signal)}. To remove records "
                     f"below 60, write signal_strength_col = \"{signal[0]}\" in the [flux.*] "
                     f"tables of the gases.")
    days = (df.index[-1] - df.index[0]).days
    if 'FC' in counts and days < 360:
        notes.append(f"The data cover {days + 1} days. The u* detection needs about one year and "
                     f"can fail. Then give ustar_thresholds and ustar_labels in [flux.FC].")
    paths = _write_files(folder, site_file, head + tables, force)
    return DataSetup(paths=tuple(paths), found=tuple(found), missing=tuple(missing),
                     notes=tuple(notes))


def _has_values(df, column: str) -> bool:
    return column in df.columns and bool(df[column].notna().any())


def _data_files(data: Iterable, folder: Path) -> dict[str, list[Path]]:
    """The patterns for ``files`` (relative to ``folder``, with ``/``) and the
    files that each of them matches."""
    out = {}
    for item in data:
        path = Path(item)
        if path.is_dir():
            raise ValueError(f"{item} is a folder. Give files or a pattern, for example "
                             f"\"{path.as_posix()}/*.csv\". Write the folder of the site before "
                             f"--data.")
        matches = [path] if path.is_file() else [
            Path(m) for m in sorted(glob.glob(str(item), recursive=True)) if Path(m).is_file()]
        if not matches:
            raise FileNotFoundError(f"No file matches {str(item)!r} (from the folder "
                                    f"{Path.cwd()}).")
        # The name of a file is not a pattern, also with [ ] in it
        text = _relative(Path(glob.escape(str(path.resolve()))) if path.is_file()
                         else path.resolve(), folder)
        out.setdefault(text, [m.resolve() for m in matches])
    if not out:
        raise ValueError("Give at least one input file or pattern.")
    return out


def _relative(path: Path, folder: Path) -> str:
    """``path`` relative to ``folder``, with ``/``."""
    try:
        return Path(os.path.relpath(path, folder)).as_posix()
    except ValueError:  # another drive (Windows)
        return path.as_posix()


def _patterns_of(files: list[Path], patterns: dict, folder: Path) -> list[str]:
    """The patterns for some of the input files. A pattern that also matches
    other files is replaced by a narrower one, or by the names of the files."""
    out = []
    for pattern, matches in patterns.items():
        own = [f for f in matches if f in files]
        if len(own) == len(matches):
            out.append(pattern)
            continue
        for parent in dict.fromkeys(f.parent for f in own):
            here = [f for f in own if f.parent == parent]
            narrow = Path(glob.escape(str(parent))) / f"*_fluxnet_*{here[0].suffix}"
            if {Path(m).resolve() for m in glob.glob(str(narrow))} == set(here):
                out.append(_relative(narrow, folder))
            else:
                out += [_relative(Path(glob.escape(str(f))), folder) for f in here]
    return list(dict.fromkeys(out))


#: First and last line of the ``[[input.source]]`` example of the template.
_SOURCE_EXAMPLE = ('# Optional: files in another format',
                   '# timestamp_is = "end"     # start, middle or end of the averaging period\n')


def _source_table(group, columns: list[str], patterns: list[str]) -> str:
    """The ``[[input.source]]`` table of one group of files."""
    source = group.source
    lines = ['# Files in another format. The UTC offset must be the same as in [site].',
             '[[input.source]]', f"files = {format_setting(patterns)}"]
    if source.filetype:
        lines.append(f"filetype = {format_setting(source.filetype)}")
    else:
        stamp = list(source.timestamp) if len(source.timestamp) > 1 else source.timestamp[0]
        lines.append(f"timestamp = {format_setting(stamp)}")
        lines.append(f"timestamp_is = {format_setting(source.timestamp_is)}  # {group.reason}"
                     if source.timestamp_is else
                     '# The part of the averaging period that the timestamp gives.\n'
                     'timestamp_is = ""  # MISSING: write "start" or "end"')
        if source.timestamp_format:
            lines.append(f"timestamp_format = {format_setting(source.timestamp_format)}")
    others = [n for n in group.names if n not in columns and n not in source.timestamp]
    if others:
        lines.append(f"# Also in the files: {', '.join(others[:10])}"
                     + (f" and {len(others) - 10} more" if len(others) > 10 else ''))
    lines.append(f"columns = {format_setting(columns)}")
    return '\n'.join(lines) + '\n'


def _location(df) -> tuple[float | None, float | None, str]:
    """Latitude and longitude, and their source (``{}`` is the column)."""
    from diive.flux.postprocessingchain.site import _LOCATION_COLUMNS, _LOCATION_TOLERANCE
    out = []
    for column in _LOCATION_COLUMNS.values():
        if not _has_values(df, column):
            return None, None, 'MISSING: no {} in the input files'
        values = df[column].dropna().astype(float)
        if values.max() - values.min() > _LOCATION_TOLERANCE:
            return None, None, 'MISSING: more than one value of {} in the input files'
        out.append(round(float(values.median()), 6))
    return out[0], out[1], 'from {}'


def _utc_offset(df, lat, lon) -> tuple[int | None, str]:
    """The UTC offset of the timestamps, and its source.

    ``SW_IN_POT`` of the files is compared with ``potrad`` for each whole
    hour. The best offset counts only if the mean difference of the next best
    one is at least two times larger. An offset with half an hour (India) or
    a short dataset fails this test.
    """
    from diive.variables.radiation import potrad
    if lat is None:
        return None, 'MISSING: not known without the coordinates'
    if not _has_values(df, 'SW_IN_POT'):
        return None, 'MISSING: no SW_IN_POT in the input files'
    given = df['SW_IN_POT'].dropna().iloc[:17520]  # one year of half-hours is enough
    if len(given) < 2:
        return None, 'MISSING: too few values of SW_IN_POT in the input files'
    diffs = sorted((float((potrad(given.index, lat, lon, h) - given).abs().mean()), h)
                   for h in range(-12, 13))
    (best, offset), (second, other) = diffs[:2]
    if second <= 2 * best:
        return None, (f"MISSING: SW_IN_POT of the files fits {offset:+d} h and {other:+d} h "
                      f"almost equally")
    return offset, (f"from SW_IN_POT: differs by {best:.0f} W m-2 from the calculated "
                    f"radiation, next best {other:+d} h: {second:.0f} W m-2")


def _role_lines(df, kind: str, gaps: dict, origin: dict | None = None,
                doubts: dict | None = None) -> tuple[list[str], str]:
    """The ``[roles]`` lines of one kind of driver, and the text for the
    console if the files do not have it (else ``''``). The number of missing
    records of a gap-filled role goes into ``gaps``. ``origin`` has the columns
    of the ``[[input.source]]`` files and the name of their file. For them, also
    names that are not FLUXNET names count. Such a choice goes into ``doubts``,
    with the other columns that it could be."""
    from diive.flux.postprocessingchain.roles import qualified_matches
    from diive.flux.postprocessingchain.setupsources import usual_name
    from diive.flux.postprocessingchain.siteedit import role_value
    name, column, eddypro = _DRIVERS[kind]
    measured = [c for c in [column, *qualified_matches(column, df.columns)] if _has_values(df, c)]
    origin, doubts = origin or {}, {} if doubts is None else doubts
    exact = set(measured)
    others, gapfilled = ([c for c in found if _has_values(df, c)]
                         for found in driver_columns(kind, origin))
    measured = measured or others

    def by_count(columns):
        # A usual name first (Rg_1_1_1 before Rg_XY), then the most values. Stable on a tie.
        return sorted(columns, key=lambda c: (not usual_name(c), -int(df[c].notna().sum())))

    measured, gapfilled = by_count(measured), by_count(gapfilled)
    if not measured and eddypro and _has_values(df, eddypro):
        measured = [eddypro]
    filled = f"{column}_F" if _has_values(df, f"{column}_F") else (gapfilled or measured
                                                                   or [None])[0]
    if filled is None:
        levels = 'the gap-filling (L4.1) and the partitioning (L4.2)'
        if kind != 'vpd':
            levels = f"the u* detection (L3.3), {levels}"
        similar = [c for c in df.columns if str(c).startswith(f"{column}_")
                   and c != 'SW_IN_POT' and _has_values(df, c)][:5]
        hint = f" Columns with a similar name: {', '.join(similar)}." if similar else ''
        lines = [f"# MISSING: {name}. The input files have no column {column} with values.",
                 f"# It is necessary for {levels}.",
                 *([f"#{hint}"] if hint else []),
                 '# If the files have it under another name, remove the "#" below and correct the',
                 '# column. If not, add the file that has it as [[input.source]] above.',
                 *([] if kind == 'vpd' else [f'# {kind} = "{column}_1_1_1"']),
                 f'# {kind}_f = "{column}_1_1_1"']
        return lines, f"{name} ({column}), necessary for {levels}.{hint}"
    lines = []
    if df[filled].isna().any():
        gaps[filled] = int(df[filled].isna().sum())
    for role, col in ((kind, (measured or [filled])[0]), (f"{kind}_f", filled)):
        unit, comment = _unit(df, kind, col)
        if role == kind:
            if col == eddypro:
                comment = f"calculated by EddyPro, {comment}"
            if not measured:
                comment += ', gap-filled. The files have no measured values'
            elif len(measured) > 1:
                comment += f". Also in the files: {', '.join(measured[1:])}"
        elif filled in gaps:
            comment = f"not gap-filled: {gaps[filled]} of {len(df)} records are missing"
        else:
            comment = 'no gaps' if col in measured else 'gap-filled'
        if col in origin:
            comment += f", from {origin[col]}"
            if col not in exact and col != f"{column}_F":
                comment += '. Check the column, its name is not a FLUXNET name'
                other = [c for c in (measured if col in measured else gapfilled) if c != col]
                doubts.setdefault(col, f"{role} = {col}" + (
                    f" (also in the files: {', '.join(other)})" if other else ''))
        value = role_value(role, col, unit, 'fluxnet')
        lines.append(f"{role} = {format_setting(value)}  # {comment}")
    return lines, ''


def _unit(df, kind: str, column: str) -> tuple[str, str]:
    """Unit of a driver column, checked with the values where possible, and
    a comment about it."""
    if kind == 'sw_in':
        return 'W m-2', 'in W m-2'
    if kind == 'ta':
        kelvin = df[column].median() > 150
        return ('K', 'in K, from the values') if kelvin else ('degC', 'in degC, from the values')
    if _has_values(df, 'TA_EP') and _has_values(df, 'RH_EP'):
        from diive.variables.thermodynamic import calc_vpd_from_ta_rh
        vpd = calc_vpd_from_ta_rh(df, rh_col='RH_EP', ta_col='TA_EP')
        ratio = (df[column] / vpd)[vpd > 0.1].median()
        for unit, factor in (('hPa', 10), ('kPa', 1), ('Pa', 1000)):
            if 0.5 < ratio / factor < 2:
                return unit, f"in {unit}, agrees with TA_EP and RH_EP"
    return 'hPa', 'unit not checked, hPa is the unit of the FLUXNET names'


def _flux_tables(df, fc_table: str) -> tuple[str, dict]:
    """The ``[flux.*]`` tables of the fluxes with values, and the number of
    values per flux. Without any flux: the FC table of the template."""
    from diive.flux.postprocessingchain.levels.level31 import level31_storage_col
    counts = {f: int(df[f].notna().sum()) for f in SETUP_FLUXES if _has_values(df, f)}
    if not counts:
        return fc_table.rstrip('\n') + '\n', counts
    tables = []
    for flux in counts:
        storage = level31_storage_col(flux)
        no_storage = '' if _has_values(df, storage) else (
            f"set_storage_to_zero = true  # no values of the storage term ({storage}) in the "
            f"input files\n")
        if flux == 'FC':
            tables.append(fc_table.rstrip('\n').replace(
                'preset = "diive"\n', f'preset = "diive"\n{no_storage}') + '\n')
        elif flux in ('LE', 'H'):
            tables.append(f"[flux.{flux}]\n# Energy flux: no u* filter, all records stay.\n"
                          f'ustar_thresholds = [0]\nustar_labels = ["CUT_NONE"]\n{no_storage}')
        elif 'FC' in counts:
            tables.append(f"[flux.{flux}]\n# The run takes the u* thresholds from FC.\n"
                          f'preset = "diive"\n{no_storage}')
        else:
            lines = ("Write the u* thresholds of the CO2 flux of the site. Then remove the "
                     "first \"#\" of the lines below.\n"
                     f'[flux.{flux}]\nustar_thresholds = [0.1]\nustar_labels = ["CUT_50"]\n'
                     f"{no_storage}")
            tables.append(''.join(f"# {line}\n" for line in lines.splitlines()))
    return '\n'.join(tables), counts
