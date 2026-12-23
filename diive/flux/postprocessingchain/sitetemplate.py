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

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

from pathlib import Path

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
4. Open the result folder `{result}`, next to the site file. `report.html`
   shows the run. The diive GUI (`diive-gui`) opens the folder as a project.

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
    if site_id is not None:
        site_id = site_id.strip()
        if not site_id or _BAD_NAME_CHARS & set(site_id):
            raise ValueError(f"site_id {site_id!r} cannot be part of a file name.")
    folder = Path(folder)
    site_file = f"{site_id}.toml" if site_id else SITE_FILE
    from diive.flux.postprocessingchain.site import result_folder
    result = result_folder(site_file).name
    texts = {
        site_file: SITE_TEMPLATE.format(site_id=_toml_string(site_id or '')),
        DECISIONS_FILE: DECISIONS_TEMPLATE,
        README_FILE: README_TEMPLATE.format(site_file=site_file, result=result),
    }
    paths = [folder / name for name in texts]
    existing = [p for p in paths if p.exists()]
    if existing and not force:
        raise FileExistsError(
            f"{folder}: file(s) exist: {[p.name for p in existing]}. Nothing was written. "
            f"Use another folder for a new site. diive fluxchain setup --force (force=True) "
            f"overwrites the site file and README.md, and keeps {DECISIONS_FILE}.")
    texts = {name: text for name, text in texts.items()
             if name != DECISIONS_FILE or folder / name not in existing}
    paths = [folder / name for name in texts]
    folder.mkdir(parents=True, exist_ok=True)
    for path, text in zip(paths, texts.values()):
        path.write_text(text, encoding='utf-8')
    return paths
