# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec for the diive desktop GUI (Windows, one-folder build).

Build with the helper script:  packaging/build_gui.ps1
Or directly:                   uv run pyinstaller packaging/diive_gui.spec --noconfirm

Produces  dist/diive-gui/  containing diive-gui.exe + all dependencies
(dist/diive-gui-internal/ for the internal build with DIIVE_BUILD_DB=1).
Zip that folder and hand it to users; they unzip and run diive-gui.exe.
No Python / uv / pip needed on their machine.

This is a one-FOLDER build on purpose: diive's scientific stack (shap, xgboost,
sklearn, ...) is large, and a one-file exe would unpack all of it to a temp dir
on every launch (slow + flaky). One-folder starts fast.
"""
import os

from PyInstaller.utils.hooks import (
    collect_all,
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

# Embedded EXE/taskbar icon (relative to this spec via PyInstaller's SPECPATH).
_ICON = os.path.join(SPECPATH, "diive.ico")

datas = []
binaries = []
hiddenimports = []


def _no_test_submodules(name):
    """Filter for collect_all: drop bundled test suites.

    collect_all() otherwise pulls in the full *.tests.* / *.testing trees of
    numba/sklearn/statsmodels/pyarrow (thousands of modules the app never runs),
    bloating the build by hundreds of MB. These packages scatter `.tests` under
    many subpackages, so prefix-listing them in `excludes` is unreliable; this
    filters every nesting level at collection time.
    """
    parts = name.split(".")
    return not ({"tests", "testing", "conftest"} & set(parts))

# --- diive package data --------------------------------------------------
# Runtime-required non-.py files: filetype YAMLs (ReadFileType / File > Open),
# the bundled example dataset that auto-loads on startup, and the rendered GUI
# user manual (Help > User manual opens diive/gui/MANUAL.html). Regenerate the
# HTML before building with: uv run python -m diive.gui.build_manual
# (build_gui.ps1 does this automatically).
datas += collect_data_files("diive", includes=["configs/**/*", "gui/MANUAL.html", "gui/_build_info.txt"])

# The diive license and the notices of the third-party code that diive ports
# (ONEFlux, REddyProc, FFP, ...). The BSD and MIT licenses of that code require
# them in every binary distribution.
datas += [(os.path.join(SPECPATH, "..", "LICENSE"), "."),
          (os.path.join(SPECPATH, "..", "NOTICE.md"), ".")]

# diive/__init__.py and diive/io/__init__.py import these on first attribute
# access (PEP 562) to keep `import diive` fast. PyInstaller's static analysis
# cannot follow a __getattr__, and the GUI reaches most of them attribute-style
# (dv.plotting.*, dv.outliers.*), so pin them explicitly.
hiddenimports += [
    "diive.analysis",
    "diive.corrections",
    "diive.events",
    "diive.flux",
    "diive.gapfilling",
    "diive.io.binary",
    "diive.io.formats",
    "diive.outliers",
    "diive.plotting",
    "diive.qaqc",
    "diive.times",
    "diive.variables",
    # Modules behind the top-level utilities (diive/__init__.py, _LAZY_ATTRIBUTES).
    "diive.configs.exampledata",
    "diive.core.dfun.frames",
    "diive.core.dfun.stats",
    "diive.core.io.filereader",
    "diive.core.io.files",
    "diive.core.utils.console",
    "diive.io.binary.extract",
]

# The GUI's menu tabs are registered by module path and imported on first open
# (diive/gui/registry.py, `LazyTab`), so startup doesn't pay for xgboost/sklearn/
# the flux chain. Static analysis cannot see those string imports; bundle every
# module of the tabs package instead. A new menu tab must live in this package.
# This also covers the worker process (diive/gui/widgets/worker.py): it finds a
# job function such as SeasonalTrendTab._compute_payload by importing its module
# by name, so a tab that opts into `use_process` needs no extra entry here.
hiddenimports += collect_submodules("diive.gui.tabs")

# --- heavy / dynamically-imported third-party packages -------------------
# These use lazy/plugin-style imports or ship compiled binaries & data that
# PyInstaller's static analysis misses. collect_all grabs submodules + data +
# binaries for each. Add to this list when a frozen run raises ModuleNotFound
# or a missing-data error for a library.
_collect = [
    "shap",
    "numba",
    "llvmlite",
    "sklearn",
    "statsmodels",
    "pyarrow",
    "matplotlib",
]
for _pkg in _collect:
    _d, _b, _h = collect_all(_pkg, filter_submodules=_no_test_submodules)
    datas += _d
    binaries += _b
    hiddenimports += _h

# xgboost is collected manually: collect_all() walks every submodule, and
# importing xgboost.testing pulls in test-only deps (hypothesis/pytest) that
# aren't installed, which aborts the build. We only need its compiled DLL +
# data files (VERSION, lib/) and the public import path.
binaries += collect_dynamic_libs("xgboost")
datas += collect_data_files("xgboost")
hiddenimports += ["xgboost", "xgboost.core", "xgboost.sklearn"]

# --- 3-D plotting (part of the gui extra: pyvista + pyvistaqt + VTK) ------
# Only bundled if installed in the build env, matching the runtime lazy-import
# design (the 3D tab shows an install notice if VTK is absent). VTK ships hundreds of
# compiled modules + data files that PyInstaller's static analysis misses, so
# collect_all is required. `vtkmodules` is the real package; `vtk` is a thin
# wrapper. qtpy/pyvistaqt route VTK's render window through PySide6, so the
# QtOpenGL(Widgets) modules must NOT be excluded below.
import importlib.util as _ilu

if _ilu.find_spec("pyvista") is not None and _ilu.find_spec("pyvistaqt") is not None:
    for _pkg in ["vtkmodules", "vtk", "pyvista", "pyvistaqt"]:
        _d, _b, _h = collect_all(_pkg, filter_submodules=_no_test_submodules)
        datas += _d
        binaries += _b
        hiddenimports += _h
    # pyvistaqt imports the interactor from vtkmodules.qt at runtime; ensure the
    # static analyzer keeps it (collect_all covers it, but pin it explicitly).
    hiddenimports += ["vtkmodules.qt.QVTKRenderWindowInteractor"]

# --- InfluxDB support (internal builds only) -------------------------------
# The database tabs are for internal use for now, so the public build leaves
# influxdb_client out even when the build env has it installed. Only an internal
# build (build_gui.ps1 -WithDb, which sets DIIVE_BUILD_DB=1) bundles it. Without
# it, influxdb_available() is False in the app and the GUI hides File > Database.
# The client is imported lazily (inside the engine's connection/upload code):
# static analysis would still find those imports, so the public build lists it
# in `excludes` below, and the internal build pins it with collect_all.
# reactivex/certifi are plain imports the analyzer finds once it reaches the client.
_WITH_DB = os.environ.get("DIIVE_BUILD_DB") == "1"
if _WITH_DB:
    if _ilu.find_spec("influxdb_client") is None:
        raise SystemExit("DIIVE_BUILD_DB=1 needs the db extra: "
                         "uv sync --extra all --group build")
    _d, _b, _h = collect_all("influxdb_client", filter_submodules=_no_test_submodules)
    datas += _d
    binaries += _b
    hiddenimports += _h

# --- Qt modules we never use (keep the build smaller) --------------------
# matplotlib's qtagg backend only needs QtWidgets/QtGui/QtCore. Dropping
# WebEngine/Quick/Qml/3D/Multimedia/etc. removes hundreds of MB.
excludes = [
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtWebChannel",
    "PySide6.QtQuick",
    "PySide6.QtQuick3D",
    "PySide6.QtQml",
    "PySide6.QtQmlModels",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtBluetooth",
    "PySide6.QtPositioning",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
    "PySide6.QtNfc",
    "PySide6.QtTextToSpeech",
    # Dev-only / unused-at-runtime heavyweights.
    "tkinter",
    "IPython",
    "jupyterlab",
    "notebook",
    "pytest",
    # Documentation tools. Only matplotlib.sphinxext imports them, and the app
    # never imports that. sphinxcontrib-* wheels also carry no license file.
    "sphinx",
    "sphinx_gallery",
    "sphinxcontrib",
    "alabaster",
    # Bundled test suites are filtered out at collection time instead — see
    # _no_test_submodules() above (handles every nesting level reliably).
]
if not _WITH_DB:
    excludes += ["influxdb_client"]

a = Analysis(
    ["launch_diive_gui.py"],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

# --- License texts of every bundled distribution --------------------------
# The BSD, MIT, Apache and LGPL licenses of the bundled packages require their
# texts in every binary distribution. Only some packages keep a *.dist-info
# folder in the app, so the spec copies the license files of each distribution
# in the build into licenses/<distribution>/. The set of distributions comes
# from this build's own modules and binaries, so it follows the dependencies.
# Wheels without a usable license file get a text from packaging/licenses/.
import importlib.metadata as _md
import re as _re
import sys as _sys

_LICENSE_FILE = _re.compile(r"^(LICEN[CS]E|COPYING|NOTICE|AUTHORS)", _re.IGNORECASE)
_NOT_LICENSE_SUFFIX = {".py", ".pyc", ".pyi", ".pyd", ".dll", ".so", ".c", ".h", ".html"}
_LICENSE_DIR = os.path.join(SPECPATH, "licenses")
_QT_LICENSE = ["LGPL-3.0.txt", "Qt-PySide6-NOTICE.txt"]
_LICENSE_FALLBACK = {  # normalised distribution name -> texts in packaging/licenses/
    "xgboost": ["Apache-2.0.txt"],
    "pyside6": _QT_LICENSE,
    "pyside6-essentials": _QT_LICENSE,
    "pyside6-addons": _QT_LICENSE,
    "shiboken6": _QT_LICENSE,
}
# The PySide6 wheels carry only this file. The app uses Qt under LGPL-3.0.
_LICENSE_SKIP = _re.compile(r"LicenseRef-Qt-Commercial", _re.IGNORECASE)


def _norm(dist_name):
    return _re.sub(r"[-_.]+", "-", dist_name).lower()


def _bundled_distributions(*tocs):
    """Names of the installed distributions that own a module or binary of the build."""
    owners = _md.packages_distributions()
    tops = {_re.split(r"[./\\]", entry[0])[0] for toc in tocs for entry in toc}
    return sorted({dist for top in tops for dist in owners.get(top, [])}, key=str.lower)


def _license_datas(dist_name):
    """(dest, src, 'DATA') entries for the license files of one distribution."""
    dist = _md.distribution(dist_name)
    entries = []
    for f in dist.files or []:
        posix = f.as_posix()
        # PEP 639 wheels keep all license files in *.dist-info/licenses/, also
        # names such as numpy's dragon4_LICENSE.txt.
        in_licenses_dir = ".dist-info/licenses/" in posix
        if ((in_licenses_dir or _LICENSE_FILE.match(f.name)) and not _LICENSE_SKIP.search(f.name)
                and os.path.splitext(f.name)[1].lower() not in _NOT_LICENSE_SUFFIX):
            entries.append((f"licenses/{dist_name}/{posix}", str(f.locate()), "DATA"))
    for text in _LICENSE_FALLBACK.get(_norm(dist_name), []):
        entries.append((f"licenses/{dist_name}/{text}", os.path.join(_LICENSE_DIR, text), "DATA"))
    return entries


_without_license = []
for _dist in _bundled_distributions(a.pure, a.binaries, a.datas):
    if _norm(_dist) == "diive":
        continue  # LICENSE and NOTICE.md are already at the top of the app folder
    _entries = _license_datas(_dist)
    if not _entries:
        _without_license.append(_dist)
    a.datas += _entries
# Python itself, with the libraries of the Windows build (OpenSSL, libffi, SQLite, ...).
a.datas += [("licenses/python/LICENSE.txt", os.path.join(_sys.base_prefix, "LICENSE.txt"), "DATA")]
if _without_license:
    print("WARNING: no license text for these bundled distributions: "
          + ", ".join(_without_license)
          + ". Add a text to packaging/licenses/ and an entry in _LICENSE_FALLBACK.")

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="diive-gui",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,            # UPX often trips antivirus; not worth it here.
    console=False,        # GUI app -> no console window.
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=_ICON,  # generated by packaging/make_icon.py from the splash motif
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    # Separate output folders, so the internal build never shares files with
    # the public one (COLLECT overwrites but never removes old files).
    name="diive-gui-internal" if _WITH_DB else "diive-gui",
)
