"""
CORE.IO.PROJECT: DIIVE PROJECT FOLDERS
======================================

A *diive project* is a self-contained, portable folder that bundles a dataset
with everything needed to reopen it in the same state: the data as parquet, the
full per-variable metadata (tags, notes, origin/parent/provenance), and a slot
for caller-owned extras (site coordinates, active date range, ...).

Layout::

    MyProject.diive/
    ├── __diive__        marker -> {"diive_project": true, "format_version": 1}
    ├── project.json     manifest (name, timestamps, metadata, extras, data ref)
    └── data.parquet     the dataset (diive parquet)

The marker file identifies the folder cheaply (no manifest parsing needed). This
module owns the format only; ``extras`` is written/read verbatim, so callers (the
GUI) can stash their own values without this module knowing about them.

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from pandas import DataFrame

from diive.core.io.files import load_parquet
from diive.core.metadata import MetadataStore
from diive.core.utils.console import info

#: Suffix for a project folder and the files inside it.
PROJECT_SUFFIX = ".diive"
MARKER_FILE = "__diive__"
MANIFEST_FILE = "project.json"
DATA_FILE = "data.parquet"
FORMAT_VERSION = 1


@dataclass
class DiiveProject:
    """An in-memory diive project: a dataset plus its metadata and extras."""

    name: str
    data: DataFrame
    metadata: MetadataStore = field(default_factory=MetadataStore)
    extras: dict = field(default_factory=dict)


def is_project(folder) -> bool:
    """True if ``folder`` is a diive project (has the marker file)."""
    try:
        return (Path(folder) / MARKER_FILE).is_file()
    except OSError:
        return False


def project_name_to_dirname(name: str) -> str:
    """Folder name for a project: ``<name>.diive`` (suffix added once)."""
    name = name.strip()
    return name if name.endswith(PROJECT_SUFFIX) else f"{name}{PROJECT_SUFFIX}"


def save_project(folder, project: DiiveProject) -> Path:
    """Write ``project`` into ``folder`` (created if needed). Returns the folder.

    The marker, manifest, and ``data.parquet`` are (re)written. An existing diive
    project at ``folder`` is updated in place. The manifest also stores the
    frequency of the time index (``data_freq``), which parquet does not keep.

    A failed save leaves the previous project on disk unchanged. The manifest is
    converted to JSON before any file is touched, so a metadata or ``extras``
    value that JSON cannot store (for example a numpy integer) raises
    ``TypeError`` and writes nothing. Convert such values to plain Python types
    (``int()``, ``float()``, ``list()``) first. Data and manifest are then
    written to temporary files in ``folder`` and moved over the old files with
    ``os.replace``, first the data, then the manifest, then the marker. If
    writing fails, the temporary files are removed and the old files stay as
    they were.

    Not atomic: the short time between replacing the data and replacing the
    manifest. A crash or power loss exactly then leaves the new data with the
    old manifest.
    """
    folder = Path(folder)
    # Serialise first: a value JSON cannot store must fail before any file is touched.
    manifest_text = _manifest_json(project)
    marker_text = json.dumps({"diive_project": True, "format_version": FORMAT_VERSION})
    folder.mkdir(parents=True, exist_ok=True)

    tic = time.time()
    temps = []
    try:
        tmp_data = _new_temp(folder, DATA_FILE, temps)
        project.data.to_parquet(tmp_data)
        _fsync(tmp_data)
        tmp_manifest = _new_temp(folder, MANIFEST_FILE, temps)
        tmp_manifest.write_text(manifest_text, encoding="utf-8")
        _fsync(tmp_manifest)
        tmp_marker = _new_temp(folder, MARKER_FILE, temps)
        tmp_marker.write_text(marker_text, encoding="utf-8")
        _fsync(tmp_marker)
        # Data before manifest: the manifest is the record of what was saved.
        # The marker comes last, so a first save that fails leaves no project.
        os.replace(tmp_data, folder / DATA_FILE)
        os.replace(tmp_manifest, folder / MANIFEST_FILE)
        os.replace(tmp_marker, folder / MARKER_FILE)
    finally:
        for tmp in temps:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
    info(f"Saved project {folder} ({time.time() - tic:.3f} seconds).")
    return folder


def _manifest_json(project: DiiveProject) -> str:
    """The manifest of ``project`` as JSON text. Raises if a value is not JSON."""
    try:
        from diive import __version__ as diive_version
    except Exception:
        diive_version = ""
    manifest = {
        "name": project.name,
        "format_version": FORMAT_VERSION,
        "diive_version": diive_version,
        "data_file": DATA_FILE,
        "data_freq": getattr(project.data.index, "freqstr", None),
        "metadata": project.metadata.to_dict(),
        "extras": project.extras,
    }
    try:
        return json.dumps(manifest, indent=2)
    except (TypeError, ValueError) as err:
        raise type(err)(
            f"Project not saved, nothing was written: the metadata or extras "
            f"hold a value that JSON cannot store ({err}). Convert it to a plain "
            f"Python type first.") from err


def _new_temp(folder: Path, target: str, temps: list) -> Path:
    """Create an empty temporary file for ``target`` in ``folder``.

    Same folder as the target, so ``os.replace`` is a rename on one filesystem,
    not a copy. The unique name keeps two saves from sharing a temporary file.
    The path is added to ``temps`` at once, so the caller can remove it.
    """
    fd, name = tempfile.mkstemp(prefix=f"{target}.", suffix=".tmp", dir=str(folder))
    os.close(fd)
    tmp = Path(name)
    temps.append(tmp)
    return tmp


def _fsync(path: Path) -> None:
    """Flush ``path`` to disk before it replaces a good file.

    Without it the rename can reach the disk before the content, and a crash
    then leaves an empty file in place of the old one.
    """
    with open(path, "rb+") as f:
        os.fsync(f.fileno())


def load_project(folder) -> DiiveProject:
    """Read a diive project from ``folder``. Raises if it is not a project.

    The data come back as they were saved: the timestamps are not regularized
    and not converted, so data with mixed time resolutions keep all records.
    The frequency of the time index is restored from the manifest. Projects
    saved without it get the frequency only if the index is regular.
    """
    folder = Path(folder)
    if not is_project(folder):
        raise ValueError(f"Not a diive project (no {MARKER_FILE}): {folder}")
    manifest = json.loads((folder / MANIFEST_FILE).read_text(encoding="utf-8"))
    data = load_parquet(filepath=str(folder / manifest.get("data_file", DATA_FILE)),
                        output_middle_timestamp=False, sanitize_timestamp=False)
    data = _restore_freq(data, manifest)
    store = MetadataStore()
    store.load_dict(manifest.get("metadata"))
    return DiiveProject(
        name=manifest.get("name", folder.stem),
        data=data, metadata=store, extras=dict(manifest.get("extras") or {}))


def _restore_freq(data: DataFrame, manifest: dict) -> DataFrame:
    """Set the index frequency that parquet does not store."""
    if not isinstance(data.index, pd.DatetimeIndex):
        return data
    if "data_freq" in manifest:
        freq = manifest["data_freq"]
    else:
        # Older projects: take the frequency only from a fully regular index
        freq = pd.infer_freq(data.index) if len(data.index) >= 3 else None
    if freq:
        try:
            data.index = pd.DatetimeIndex(data.index, freq=freq)
        except ValueError:
            pass  # index does not fit the frequency: keep it as saved
    return data
